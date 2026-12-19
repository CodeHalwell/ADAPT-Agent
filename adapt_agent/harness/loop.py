"""The turn loop: model call, tool calls, the gate at every crossing.

One run, in order::

    start an invoke_agent trace
    gate.review_input(history + input)          blocked -> SecurityBlockedError; nothing runs
    messages = few_shot + history + [user(input)]
    each turn:
        response = model.respond(messages, tools, system, **settings)
        append the response verbatim
        act on its stop reason
        run each tool call (below); append one user message holding every result, in order
    gate.review_output(final text)               blocked -> SecurityBlockedError

and for each tool call, inside an ``execute_tool`` span::

    unknown tool, or arguments that fail the schema -> error result; not run
    gate.check_tool_call                            ask -> the approver, or block
    blocked                                         -> error result carrying decision.reason
    run the tool with its timeout                   exception -> error result
    gate.check_tool_result                          blocked -> "[withheld by ADAPT-Agent: ...]"

The order is fixed. The gate is not a hook: user code cannot reorder or skip
it. A :class:`~adapt_agent.exceptions.SecurityBlockedError` raised inside a
tool is never turned into a tool result; it ends the run.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import logging
import time
import uuid
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from adapt_agent.core.governance import ALLOW, ASK, BLOCK, GovernanceGate, ToolDecision
from adapt_agent.core.messages import (
    TRUNCATED_STOP_REASONS,
    Message,
    ModelResponse,
    ToolResultBlock,
    ToolUseBlock,
)
from adapt_agent.exceptions import SecurityBlockedError
from adapt_agent.harness.hooks import (
    HookContext,
    ModelRequest,
    run_after_model,
    run_after_tool,
    run_before_model,
    run_before_tool,
)
from adapt_agent.harness.result import GateVerdict, RunResult
from adapt_agent.harness.tools import Tool, render_result
from adapt_agent.integrations._common import _end_trace_error, error_summary, gate_view
from adapt_agent.optimization.extractors import ToolCall, Trajectory
from adapt_agent.optimization.providers import TokenUsage, TruncatedResponseError

if TYPE_CHECKING:
    from adapt_agent.harness.agent import Agent

logger = logging.getLogger(__name__)

#: What the model is shown in place of a result the gate withheld. ``{tool}``
#: is the tool's name and ``{threats}`` the gate's threat labels -- never any of
#: the result itself.
WITHHELD = "[withheld by ADAPT-Agent: the result of {tool!r} was flagged: {threats}]"

#: The trace operation for one run.
OPERATION = "harness.run"

_TIMEOUTS = (asyncio.TimeoutError, TimeoutError)


class _NoSpan:
    """Stands in for an observer's tool span when there is no observer."""

    def record(self, decision: Any, phase: str = "call") -> None:
        pass


async def run(
    agent: Agent,
    input_data: Any,
    history: Sequence[Message],
    *,
    sync_model: bool,
) -> RunResult:
    """Run ``agent`` once. ``sync_model`` calls ``respond`` on a worker thread
    instead of ``arespond`` (see :meth:`Agent.run <adapt_agent.harness.Agent.run>`)."""
    return await _Run(agent, sync_model).execute(input_data, history)


class _Run:
    def __init__(self, agent: Agent, sync_model: bool):
        self.agent = agent
        self.provider = agent.provider
        self.sync_model = sync_model
        self.observer = agent.observer
        self.hooks = agent.hooks
        # A view relabels the verdicts with this agent's name. It is built as a
        # plain GovernanceGate, so a subclass (with its own checks) is used as is.
        gate = agent.gate
        self.gate = (
            gate_view(gate, agent_id=agent.name, observer=agent.observer)
            if type(gate) is GovernanceGate
            else gate
        )
        self.run_id = uuid.uuid4().hex
        self.tools: dict[str, Tool] = {t.name: t for t in agent.tools}
        self.specs = tuple(t.spec() for t in agent.tools)
        self.system = agent.system_text()
        self.settings = agent.request_settings()
        self.messages: list[Message] = []
        self.calls: list[ToolCall] = []
        self.decisions: list[GateVerdict] = []
        self.usage = TokenUsage()
        self.turns = 0
        self.processed = 0
        self.model = agent.model_id or self.provider.model
        self.deadline: float | None = None

    # -- the run ------------------------------------------------------------------

    async def execute(self, input_data: Any, history: Sequence[Message]) -> RunResult:
        started = time.monotonic()
        if self.agent.max_seconds is not None:
            self.deadline = started + self.agent.max_seconds
        observer = self.observer
        if observer is not None:
            observer.start_trace(
                self.run_id,
                self.agent.name,
                OPERATION,
                {"model": self.model, "tools": list(self.tools)},
            )
        try:
            output, stop = await self._turns(input_data, history)
            await self.gate.areview_output(output)
        except BaseException as exc:  # CancelledError derives from BaseException
            if observer is not None:
                _end_trace_error(observer, self.run_id, exc)
            raise
        if observer is not None:
            observer.end_trace(self.run_id, status="completed")
        return RunResult(
            output=output,
            messages=list(self.messages),
            trajectory=Trajectory(list(self.calls), self.turns),
            decisions=list(self.decisions),
            usage=self.usage,
            cost_usd=self.usage.cost_usd,
            stop_reason=stop,
            model=self.model,
            run_id=self.run_id,
            duration_s=time.monotonic() - started,
            agent=self.agent.name,
        )

    async def _turns(self, input_data: Any, history: Sequence[Message]) -> tuple[str, str]:
        agent = self.agent
        user = Message.user(_as_text(input_data))
        await self.gate.areview_input(
            _screened_input(history, input_data), state=self._state(0, history)
        )
        self.messages = [*([] if history else agent.example_messages()), *history, user]
        last_text = ""
        pauses = 0
        while True:
            if self.turns >= agent.max_turns:
                return last_text, "max_turns"
            if self._expired():
                return last_text, "timeout"
            try:
                response = await self._call_model()
            except _TIMEOUTS:
                if self._expired():
                    return last_text, "timeout"
                raise
            self.turns += 1
            if response.usage is not None:
                self.usage = self.usage.plus(response.usage)
            if response.model:
                self.model = response.model
            self.messages.append(response.to_message())
            calls = response.tool_calls
            if response.text:
                last_text = response.text
            reason = response.stop_reason
            if reason in TRUNCATED_STOP_REASONS:
                raise TruncatedResponseError(
                    f"{self.provider.name} model {self.model!r} stopped at its token limit "
                    f"(stop_reason={reason}) before finishing; its tool calls were not run. "
                    "Raise max_tokens.",
                    provider=self.provider.name,
                    model=self.model,
                    stop_reason=reason,
                    partial_text=response.text,
                )
            if reason == "refusal":
                if calls:
                    self._answer_unrun(calls, "the model's turn ended in a refusal")
                return response.text, "refusal"
            if not calls:
                if reason == "pause_turn":
                    pauses += 1
                    if pauses > agent.max_pause_turns:
                        return last_text, "pause_turn"
                    continue  # send the history back unchanged; the model resumes
                return response.text, "stop_sequence" if reason == "stop_sequence" else "end_turn"
            results, limit = await self._run_calls(calls)
            self.messages.append(Message("user", tuple(results)))
            if limit is not None:
                return last_text, limit

    async def _call_model(self) -> ModelResponse:
        remaining = self._remaining()
        asked = self._ask_model()
        response: ModelResponse = await (
            asyncio.wait_for(asked, remaining) if remaining is not None else asked
        )
        return response

    async def _ask_model(self) -> ModelResponse:
        """One model turn, with the model hooks around it."""
        snapshot = tuple(self.messages)
        response: ModelResponse | None = None
        if self.hooks:
            request = ModelRequest(snapshot, self.specs, self.system, dict(self.settings))
            response = await run_before_model(self.hooks, self._ctx(), request)
        if response is None:
            kwargs: dict[str, Any] = {"tools": self.specs, "system": self.system, **self.settings}
            if self.sync_model:
                response = await asyncio.to_thread(self.provider.respond, snapshot, **kwargs)
            else:
                response = await self.provider.arespond(snapshot, **kwargs)
        if self.hooks:
            response = await run_after_model(self.hooks, self._ctx(), response)
        return response

    # -- tool calls -----------------------------------------------------------------

    async def _run_calls(
        self, calls: Sequence[ToolUseBlock]
    ) -> tuple[list[ToolResultBlock], str | None]:
        """Answer every call, in order. Returns the results and the limit hit, if any."""
        agent = self.agent
        results: list[ToolResultBlock] = []
        limit: str | None = None
        for call in calls:
            if (
                limit is None
                and agent.max_tool_calls is not None
                and (self.processed >= agent.max_tool_calls)
            ):
                limit = "max_tool_calls"
            if limit is None and self._expired():
                limit = "timeout"
            if limit is not None:
                why = (
                    "the run's tool-call limit was reached"
                    if limit == "max_tool_calls"
                    else "the run's time limit was reached"
                )
                results.append(self._unrun(call, why))
                continue
            self.processed += 1
            remaining = self._remaining()
            try:
                handled = self._handle(call)
                block, value, ran = await (
                    asyncio.wait_for(handled, remaining) if remaining is not None else handled
                )
            except _TIMEOUTS:
                if not self._expired():
                    raise
                limit = "timeout"
                results.append(self._unrun(call, "it did not finish within the run's time limit"))
                continue
            self.calls.append(ToolCall(ran.name, dict(ran.arguments), value, ran.id))
            results.append(block)
        return results, limit

    async def _handle(self, call: ToolUseBlock) -> tuple[ToolResultBlock, Any, ToolUseBlock]:
        """One tool call through every check. Returns the result block, the
        value recorded in the trajectory (the tool's return value after the
        ``after_tool`` hooks, or the error the model was shown) and the call as
        it ran (with the arguments the ``before_tool`` hooks settled on)."""
        if self.observer is not None:
            spans: Any = self.observer.tool_span(
                self.agent.name, call.name, parent_id=self.run_id, tool_call_id=call.id
            )
        else:
            spans = contextlib.nullcontext(_NoSpan())
        with spans as span:
            tool = self.tools.get(call.name)
            if tool is None:
                known = ", ".join(sorted(self.tools)) or "none"
                return self._error(call, f"Unknown tool {call.name!r}. Available tools: {known}.")
            if self.hooks:
                # Before validation and the gate, so both see what will run.
                call = await run_before_tool(self.hooks, self._ctx(), call)
            kwargs, problems = tool.prepare(call.arguments)
            if kwargs is None:
                return self._error(
                    call,
                    f"Invalid arguments for {call.name!r}; the call was not run. "
                    + "; ".join(problems),
                )

            decision = await self.gate.acheck_tool_call(
                call.name, dict(call.arguments), state=self._state(self.turns, self.messages)
            )
            span.record(decision, "call")
            action = decision.resolve(approvals_supported=self.agent.approver is not None)
            refusal = decision.reason
            approved: bool | None = None
            if decision.needs_approval:
                approved = action == ASK and await self._approved(decision, call)
                action = ALLOW if approved else BLOCK
                if not approved:
                    found = ", ".join(decision.threats) or "approval required"
                    refusal = f"Tool call {call.name!r} was not approved: {found}."
            self.decisions.append(GateVerdict("call", call.id, decision, approved))
            if action == BLOCK:
                if self.agent.on_block == "raise":
                    raise SecurityBlockedError(refusal, list(decision.threats))
                return self._error(call, refusal)

            try:
                value = await tool.ainvoke(kwargs)
            except SecurityBlockedError:
                raise
            except _TIMEOUTS as exc:
                if tool.timeout is None:
                    return self._error(call, f"Tool {call.name!r} failed: {error_summary(exc)}")
                return self._error(call, f"Tool {call.name!r} timed out after {tool.timeout:g}s.")
            except Exception as exc:  # noqa: BLE001 - reported to the model, which can recover
                return self._error(call, f"Tool {call.name!r} failed: {error_summary(exc)}")

            if self.hooks:
                # Before the result check, so the gate screens what the model sees.
                value = await run_after_tool(self.hooks, self._ctx(), call, value)
            text, screened = render_result(value)
            verdict = await self.gate.acheck_tool_result(
                call.name, screened, state=self._state(self.turns, self.messages)
            )
            self.decisions.append(GateVerdict("result", call.id, verdict))
            span.record(verdict, "result")
            if verdict.blocked:
                if self.agent.on_block == "raise":
                    raise SecurityBlockedError(verdict.reason, list(verdict.threats))
                withheld = WITHHELD.format(
                    tool=call.name, threats=", ".join(verdict.threats) or "blocked"
                )
                return ToolResultBlock(call.id, withheld, is_error=True), withheld, call
            return ToolResultBlock(call.id, self._capped(text)), value, call

    async def _approved(self, decision: ToolDecision, call: ToolUseBlock) -> bool:
        """Ask the approver. Anything but ``True`` -- an exception included -- is a no."""
        approver = self.agent.approver
        if approver is None:
            return False
        try:
            if inspect.iscoroutinefunction(approver):
                answer = await approver(decision, call)
            else:
                answer = await asyncio.to_thread(approver, decision, call)
                if inspect.isawaitable(answer):
                    answer = await answer
        except Exception as exc:  # noqa: BLE001 - a failing approver denies
            logger.warning(
                "the approver for %r raised %s; the call is refused",
                call.name,
                type(exc).__name__,
            )
            return False
        return answer is True

    def _error(self, call: ToolUseBlock, text: str) -> tuple[ToolResultBlock, Any, ToolUseBlock]:
        return ToolResultBlock(call.id, text, is_error=True), text, call

    def _unrun(self, call: ToolUseBlock, why: str) -> ToolResultBlock:
        text = f"Tool call {call.name!r} was not run: {why}."
        self.calls.append(ToolCall(call.name, dict(call.arguments), text, call.id))
        return ToolResultBlock(call.id, text, is_error=True)

    def _answer_unrun(self, calls: Sequence[ToolUseBlock], why: str) -> None:
        """Answer calls that will not run, so the transcript stays valid as history."""
        self.messages.append(Message("user", tuple(self._unrun(call, why) for call in calls)))

    def _capped(self, text: str) -> str:
        limit = self.agent.max_tool_result_chars
        if not text:
            return "(no output)"
        if limit is None or len(text) <= limit:
            return text
        return f"{text[:limit]}\n[truncated: {limit} of {len(text)} characters shown]"

    # -- helpers ------------------------------------------------------------------

    def _ctx(self) -> HookContext:
        return HookContext(self.agent.name, self.run_id, self.turns, tuple(self.messages))

    def _state(self, turn: int, messages: Sequence[Message]) -> dict[str, Any]:
        """What policy rules see as ``state``.

        ``tool_calls`` are the calls handled so far in this run, and
        ``tool_call_count`` their number (policy conditions cannot call
        ``len()``), so a rule can read ``state['tool_call_count'] > 10`` as
        easily as ``tool['arguments']['amount'] > 500``.
        """
        return {
            "agent_id": self.agent.name,
            "turn": turn,
            "messages": [_plain(message) for message in messages],
            "tool_calls": [{"name": c.name, "arguments": c.arguments} for c in self.calls],
            "tool_call_count": len(self.calls),
        }

    def _remaining(self) -> float | None:
        if self.deadline is None:
            return None
        return max(self.deadline - time.monotonic(), 0.0)

    def _expired(self) -> bool:
        return self.deadline is not None and time.monotonic() >= self.deadline


def _as_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    text, _ = render_result(value)
    return text


def _plain(message: Message) -> dict[str, Any]:
    """A message as ``{"role", "content"}`` text, the shape the gate and policies read."""
    if message.role == "user" and message.tool_results and not message.text:
        return {
            "role": "tool",
            "content": "\n".join(result.content for result in message.tool_results),
        }
    return {"role": message.role, "content": message.text}


def _screened_input(history: Sequence[Message], input_data: Any) -> Any:
    """What ``review_input`` screens: the history, if any, and the new input as given."""
    if not history:
        return input_data
    return [*(_plain(message) for message in history), {"role": "user", "content": input_data}]


__all__ = ["OPERATION", "WITHHELD", "run"]
