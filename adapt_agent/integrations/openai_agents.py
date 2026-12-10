"""Governance bound to the OpenAI Agents SDK's own seams.

The SDK has a seam for every boundary ADAPT-Agent governs, and this module binds
the gate to each of them. Start here:

.. code-block:: python

    from agents import Agent, Runner
    from adapt_agent.core import ToolPolicy
    from adapt_agent.integrations.openai_agents import (
        govern_tools, governance_guardrails, governance_run_hooks,
    )

    agent = Agent(name="triage", tools=[...], handoffs=[billing],
                  **governance_guardrails(firewall=fw, agent_id="triage"))
    govern_tools(agent, firewall=fw, tool_policy=ToolPolicy(require_approval=["refund"]))
    result = await Runner.run(agent, text, hooks=governance_run_hooks(firewall=fw))

==========================  ==================================================
Boundary                    Seam (factory)
==========================  ==================================================
Each tool call / result     ``ToolInputGuardrail`` / ``ToolOutputGuardrail`` on
                            every ``FunctionTool`` and ``MCPServer``
                            (:func:`govern_tools`, :func:`governance_tool_guardrails`)
"Ask" decisions             the SDK's ``needs_approval`` -> ``RunResult.interruptions``
                            -> ``RunState.approve``/``reject`` -> resume
Every model call, every     ``RunHooks.on_llm_start`` / ``on_agent_end`` passed to
agent (handoffs included)   ``Runner.run(hooks=...)`` (:func:`governance_run_hooks`)
Model input, centrally,     ``RunConfig.call_model_input_filter``
with redaction              (:func:`governance_model_input_filter`)
Run input / final answer    ``InputGuardrail`` / ``OutputGuardrail`` on the entry
                            agent (:func:`governance_guardrails`)
One agent's model calls     ``AgentHooks`` (:func:`governance_agent_hooks`)
Streamed output             :func:`govern_stream` over ``Runner.run_streamed``
==========================  ==================================================

**Guardrails do not cover a handoff target.** The SDK runs input guardrails for
the *starting* agent only -- ``run.py`` gates them on ``current_turn == 0``, and
``RunConfig.input_guardrails`` is first-turn-only as well -- so a specialist
reached by a handoff never runs its own. Verified against the installed SDK by
driving a real handoff::

    input guardrails that ran: ['triage']
    handoff happened: True (final agent: specialist)
    specialist's own input guardrail ran: False

:func:`governance_run_hooks` is the run-level answer: one object passed to
``Runner.run(hooks=...)`` fires for every agent the run reaches.

**Streaming.** ``Runner.run_streamed`` hands text deltas to the consumer as the
model produces them, and every post-model check -- output guardrails, hooks --
fires only after the response is complete: a blocked answer has already been
read by then. :func:`govern_stream` is the fix: it holds each model response's
text events back until the whole response has been screened, and releases them
only if it is clean. That trades first-token latency for the guarantee, per
model response; non-text events (tool-call progress, agent changes) still pass
straight through.

**What is not covered.** Tools the SDK executes on OpenAI's servers --
``WebSearchTool``, ``FileSearchTool``, ``CodeInterpreterTool``,
``ImageGenerationTool``, and a ``HostedMCPTool`` without an
``on_approval_request`` callback -- run with no client-side seam before or
after the call. ``ComputerTool`` and ``LocalShellTool`` have no per-call
approval or guardrail seam either. Their *results* still reach the next model
call through ``on_llm_start``, so the hooks screen them there, and the hooks'
``on_tool_start`` applies a :class:`~adapt_agent.core.ToolPolicy` to the local
ones by name; :func:`govern_tools` warns about each such tool it meets.
"""

from __future__ import annotations

import asyncio
import copy
import dataclasses
import inspect
import json
import threading
import warnings
import weakref
from collections import OrderedDict
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Iterator, Mapping
from typing import TYPE_CHECKING, Any, TypeVar

from adapt_agent.core.governance import (
    ALLOW,
    ASK,
    BLOCK,
    DEFAULT_MAX_SCAN_SECONDS,
    GovernanceGate,
    ToolDecision,
)
from adapt_agent.exceptions import SecurityBlockedError
from adapt_agent.integrations._common import (
    RunScoped,
    RunScreens,
    as_state,
    build_gate,
    context_state,
    optional_import,
    review_history,
    traced,
    with_rendering,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from adapt_agent.adversarial import AdversarialDefense
    from adapt_agent.core.governance import ToolPolicy
    from adapt_agent.core.policy import PolicyEnforcer
    from adapt_agent.observability import AgentObserver
    from adapt_agent.security.firewall import Firewall


#: Attribute set on every callable this module installs into the SDK, so a
#: second :func:`govern_tools` replaces rather than stacks, and the hooks can
#: tell a tool that is already governed at its own seam from one that is not.
_MARKER = "__adapt_agent_governance__"
#: On a marked callback: the :func:`_controls_key` of the gate behind it.
_CONTROLS = "__adapt_agent_controls__"
#: On a marked tool guardrail: the agents it was attached for (:class:`_Owners`).
_OWNERS = "__adapt_agent_owners__"

#: Name given to the guardrail objects, as the SDK reports them in results.
_GUARDRAIL_NAME = "adapt-agent"

#: ``on_tool_violation`` values.
REFUSE = "refuse"
RAISE = "raise"
_TOOL_VIOLATION_MODES = (REFUSE, RAISE)

#: ``governance_model_input_filter(on_violation=...)`` values.
REDACT = "redact"
_FILTER_VIOLATION_MODES = (RAISE, REDACT)

#: Observer operation labels.
_OP_TOOL_CALL = "openai_agents.tool_call"
_OP_TOOL_RESULT = "openai_agents.tool_result"
_OP_MODEL_INPUT = "openai_agents.model_input"
_OP_MODEL_OUTPUT = "openai_agents.model_output"
_OP_STREAM = "openai_agents.stream_response"
_OP_HANDOFF = "openai_agents.handoff"

#: Raw stream events that carry model text: held back until screened.
_TEXT_EVENT_TYPES = frozenset(
    {
        "response.content_part.added",
        "response.content_part.done",
        "response.output_text.delta",
        "response.output_text.done",
        "response.output_text.annotation.added",
        "response.refusal.delta",
        "response.refusal.done",
        "response.reasoning_summary_part.added",
        "response.reasoning_summary_part.done",
        "response.reasoning_summary_text.delta",
        "response.reasoning_summary_text.done",
        "response.reasoning_text.delta",
        "response.reasoning_text.done",
    }
)
#: Output items whose ``added``/``done`` events carry model text.
_TEXT_ITEM_TYPES = frozenset({"message", "reasoning"})
#: Raw stream events known to carry no model-authored text to a reader: run
#: lifecycle, tool-call progress, and a function or MCP call's argument
#: fragments (a call's arguments are judged at the tool seam, before it runs).
#: This is an **allow-list**: an event type that is not here -- including one a
#: later SDK release adds -- is held until its response has been screened.
#: Binary media (``response.audio.delta``, image partials) cannot be read as
#: text and passes through; its transcript is held.
_PASS_EVENT_TYPES = frozenset(
    {
        "error",
        "response.created",
        "response.in_progress",
        "response.queued",
        "response.compaction.compacting",
        "response.audio.delta",
        "response.audio.done",
        "response.function_call_arguments.delta",
        "response.function_call_arguments.done",
        "response.custom_tool_call_input.delta",
        "response.custom_tool_call_input.done",
        "response.shell_call_command.added",
        "response.shell_call_command.delta",
        "response.shell_call_command.done",
        "response.mcp_call_arguments.delta",
        "response.mcp_call_arguments.done",
        "response.code_interpreter_call.in_progress",
        "response.code_interpreter_call.interpreting",
        "response.code_interpreter_call.completed",
        "response.file_search_call.in_progress",
        "response.file_search_call.searching",
        "response.file_search_call.completed",
        "response.web_search_call.in_progress",
        "response.web_search_call.searching",
        "response.web_search_call.completed",
        "response.image_generation_call.in_progress",
        "response.image_generation_call.generating",
        "response.image_generation_call.completed",
        "response.image_generation_call.partial_image",
        "response.mcp_call.in_progress",
        "response.mcp_call.completed",
        "response.mcp_call.failed",
        "response.mcp_list_tools.in_progress",
        "response.mcp_list_tools.completed",
        "response.mcp_list_tools.failed",
    }
)
#: Output items that are a *request to run a client-side tool*: their
#: ``added``/``done`` events pass through, as the call is judged before it runs.
_PASS_ITEM_TYPES = frozenset(
    {
        "function_call",
        "custom_tool_call",
        "computer_call",
        "local_shell_call",
        "shell_call",
        "apply_patch_call",
        "mcp_approval_request",
        "mcp_list_tools",
        "tool_search_call",
    }
)
#: Input items that are the model's own request to run a tool. A call the model
#: made *in this run* is judged at the tool seam, which can refuse the one call
#: and let the run go on; screened again as model *input* on the next step, a
#: refused call aborted the run it had just been allowed to continue. Only
#: those are left out: an item of this type that the caller or a session put in
#: the input was judged by nobody, and is screened like any other input.
_TOOL_REQUEST_ITEM_TYPES = frozenset(
    {
        "function_call",
        "custom_tool_call",
        "computer_call",
        "local_shell_call",
        "shell_call",
        "apply_patch_call",
    }
)
#: Raw stream events that close one model response.
_RESPONSE_END_TYPES = frozenset({"response.completed", "response.failed", "response.incomplete"})
#: Run-item events that carry no model-authored text of their own: tool calls
#: (judged at the tool seam), tool outputs (screened there as results) and
#: handoff / approval bookkeeping. Any other run item -- a message, a reasoning
#: item, a kind a later SDK adds -- is model output.
_PASS_RUN_ITEM_NAMES = frozenset(
    {
        "handoff_requested",
        "handoff_occured",
        "tool_called",
        "tool_search_called",
        "tool_search_output_created",
        "tool_output",
        "mcp_approval_requested",
        "mcp_approval_response",
        "mcp_list_tools",
    }
)


# -- shared helpers -------------------------------------------------------------


_F = TypeVar("_F", bound=Callable[..., Any])


def _mark(fn: _F, controls: Any = None) -> _F:
    setattr(fn, _MARKER, True)
    setattr(fn, _CONTROLS, controls)
    return fn


def _is_ours(obj: Any, controls: Any = None) -> bool:
    """Whether ``obj`` is a callback of this module -- under ``controls``, if given."""
    fn = getattr(obj, "guardrail_function", obj)
    if not getattr(fn, _MARKER, False):
        return False
    return controls is None or getattr(fn, _CONTROLS, None) == controls


def _controls_key(gate: GovernanceGate) -> tuple[Any, ...]:
    """What decides a tool call under ``gate``: equal keys judge alike.

    The firewall, detector and policy enforcer by identity (a tapped detector
    by the instance dictionary it shares with the caller's), the tool policy by
    value -- it is usually written inline, so two calls with the same policy
    are the same controls.
    """

    def identity(control: Any) -> Any:
        return None if control is None else id(getattr(control, "__dict__", control))

    policy = gate.tool_policy
    return (
        identity(gate.firewall),
        identity(gate.defense),
        identity(gate.policy_enforcer),
        None if policy is None else (policy.allow, policy.deny, policy.require_approval),
        bool(gate.block_on_violation),
        tuple(sorted(gate.trusted_roles)),
    )


def _check_tool_mode(on_tool_violation: str) -> None:
    if on_tool_violation not in _TOOL_VIOLATION_MODES:
        raise ValueError(
            f"on_tool_violation must be one of {_TOOL_VIOLATION_MODES!r}, not {on_tool_violation!r}"
        )


async def _maybe_await(value: Any) -> Any:
    return await value if inspect.isawaitable(value) else value


def _parse_arguments(raw: Any) -> Any:
    """The SDK hands tool arguments over as a JSON string; scan the parsed form.

    Parsed, a rule can read ``tool['arguments']['amount']``. A string that is not
    JSON is scanned as-is rather than dropped: unparseable is not the same as
    harmless.
    """
    if isinstance(raw, str):
        if not raw.strip():
            return {}
        try:
            return json.loads(raw)
        except ValueError:
            return raw
    if dataclasses.is_dataclass(raw) and not isinstance(raw, type):
        return dataclasses.asdict(raw)
    return raw


def _tool_state(context: Any) -> dict[str, Any]:
    """Policy state at the tool seam: the run context's keys, and no messages.

    A tool hook sees one call, not the conversation, so ``state['messages']`` is
    empty here; ``state[<key>]`` is whatever the caller passed as
    ``Runner.run(..., context={...})``.
    """
    return as_state([], **context_state(context))


def _info(decision: ToolDecision) -> dict[str, Any]:
    """``output_info`` for a tool guardrail: what a caught tripwire reports."""
    return {
        "agent_id": decision.agent_id,
        "tool": decision.tool_name,
        "action": decision.action,
        "threats": list(decision.threats),
        "report_only": decision.report_only,
    }


def _traced_decision(
    observer: Any, agent_id: str, operation: str, check: Callable[[], ToolDecision]
) -> ToolDecision:
    """Run ``check`` inside an observer span that records a refusal as an error.

    The gate's ``check_*`` methods never raise, so the span would read
    "completed" for a call that was refused. Raising inside the span and
    catching it outside records the verdict without changing the control flow.
    """
    decision: ToolDecision | None = None
    try:
        with traced(observer, agent_id, operation):
            decision = check()
            if not decision.allowed:
                raise SecurityBlockedError(decision.reason, list(decision.threats))
    except SecurityBlockedError:
        if decision is None:  # pragma: no cover - check() never raises
            raise
    return decision


def _call_id(context: Any) -> str | None:
    value = getattr(context, "tool_call_id", None)
    return value if isinstance(value, str) else None


def _call_key(tool_name: str, call_id: str, arguments: Any) -> tuple[str, str, str]:
    """Identify one call by its tool, its id *and* its arguments.

    A call id is model-generated and one governor serves every tool on an
    agent, across runs. An id alone could pair one call's verdict with another
    call's arguments; an id and arguments alone could hand one *tool's* verdict
    to another -- a pending, allowed ``search`` call and a later ``nuke`` call
    with the same id and arguments shared an entry, and the deny rule for
    ``nuke`` was never evaluated.
    """
    try:
        rendered = json.dumps(_parse_arguments(arguments), sort_keys=True, default=repr)
    except (TypeError, ValueError):
        rendered = repr(arguments)
    return tool_name, call_id, rendered


def _same_state(left: Any, right: Any) -> bool:
    """Whether two policy states are equal, treating an uncomparable pair as not."""
    try:
        return bool(left == right)
    except Exception:
        return False


class _Bounded(OrderedDict[Any, Any]):
    """An insertion-ordered dict that forgets its oldest entries past ``limit``.

    Holds per-call bookkeeping for calls that may never come back (a rejected
    approval is not seen again), so it must not grow for the life of a process.
    """

    def __init__(self, limit: int = 1024) -> None:
        super().__init__()
        self.limit = limit

    def __setitem__(self, key: Any, value: Any) -> None:
        super().__setitem__(key, value)
        while len(self) > self.limit:
            self.popitem(last=False)


def _approved(context: Any, tool_name: str, call_id: str | None) -> bool:
    """Whether the SDK has a human (or app) approval on record for this call."""
    if call_id is None:
        return False
    is_tool_approved = getattr(context, "is_tool_approved", None)
    if not callable(is_tool_approved):
        return False
    try:
        return is_tool_approved(tool_name, call_id) is True
    except Exception:  # an unknown SDK shape is not an approval
        return False


def _tool_name(tool: Any) -> str:
    name = getattr(tool, "name", None)
    if isinstance(name, str):
        return name
    return tool if isinstance(tool, str) else type(tool).__name__


def _rule_can_ask(condition: str, tool_name: str) -> bool:
    """Whether a ``require_approval`` rule could fire for ``tool_name``.

    A rule that pins ``tool['name']`` to literals can only fire for the tools it
    names; any other rule might fire for any tool. Erring towards "could" only
    costs an approval prompt; erring the other way is safe too, because an ask
    on a tool without the approval callable fails closed to a block.
    """
    if "tool['name']" not in condition and 'tool["name"]' not in condition:
        return True
    return f"'{tool_name}'" in condition or f'"{tool_name}"' in condition


def _gate_can_ask(gate: GovernanceGate, tool_name: str) -> bool:
    """Whether this gate could ever answer "ask" for ``tool_name``.

    Installing a callable ``needs_approval`` is not free in this SDK. For a
    decorated Python tool whose arguments it cannot inspect without running
    user code, the SDK demands manual approval *before* the callable runs -- and
    it treats *every* tool that way when any Pydantic plugin is installed
    (``logfire``'s, pulled in by ``pydantic-ai``, is a common one), because a
    plugin wraps the validator. So the callable goes only on tools the gate can
    actually send for approval.
    """
    policy = gate.tool_policy
    if policy is not None and policy.verdict(tool_name)[0] == ASK:
        return True
    enforcer = gate.policy_enforcer
    if enforcer is None:
        return False
    try:
        rules = enforcer.list_rules()
    except Exception:  # pragma: no cover - a duck-typed enforcer
        return True
    return any(
        rule.get("action") == "require_approval"
        and _rule_can_ask(str(rule.get("condition", "")), tool_name)
        for rule in rules
    )


# -- tool governance ------------------------------------------------------------


class _ToolGovernor:
    """One gate's tool-call governance, expressed in the SDK's tool callbacks.

    Holds the per-call bookkeeping that ties ``needs_approval`` to the input
    guardrail: a call the gate *asked* about must pause for a human, and must
    not be refused by the guardrail while it is waiting to be asked (the SDK can
    run tool input guardrails before approval, via
    ``ToolExecutionConfig(pre_approval_tool_input_guardrails=True)``).
    """

    def __init__(
        self,
        gate: GovernanceGate,
        *,
        observer: Any,
        on_tool_violation: str,
        approvals: bool,
        screen_results: bool,
    ) -> None:
        _check_tool_mode(on_tool_violation)
        self.gate = gate
        self.controls = _controls_key(gate)
        self.observer = observer
        self.on_tool_violation = on_tool_violation
        self.approvals = approvals
        self.screen_results = screen_results
        # call -> (decision, the policy state it was reached under), set by
        # `needs_approval` and reused by the guardrail so one call is evaluated
        # (and its violations recorded) once. A verdict is a function of the
        # tool, its arguments and that state, so it is reused only when all
        # three match: an entry left behind by an abandoned run cannot answer
        # for a later one whose session state has changed.
        self._decisions: _Bounded = _Bounded()
        # calls `needs_approval` sent for approval and not yet seen approved.
        self._asked: _Bounded = _Bounded()

    # -- the gate, traced ------------------------------------------------------

    def call_decision(self, tool_name: str, arguments: Any, context: Any) -> ToolDecision:
        return _traced_decision(
            self.observer,
            self.gate.agent_id,
            _OP_TOOL_CALL,
            lambda: self.gate.check_tool_call(
                tool_name, _parse_arguments(arguments), state=_tool_state(context)
            ),
        )

    def result_decision(self, tool_name: str, result: Any, context: Any) -> ToolDecision:
        return _traced_decision(
            self.observer,
            self.gate.agent_id,
            _OP_TOOL_RESULT,
            lambda: self.gate.check_tool_result(
                tool_name, with_rendering(result), state=_tool_state(context)
            ),
        )

    # -- guardrails ------------------------------------------------------------

    def _refusal(self, agents: Any, decision: ToolDecision, message: str) -> Any:
        output = agents.ToolGuardrailFunctionOutput
        if self.on_tool_violation == RAISE:
            return output.raise_exception(_info(decision))
        return output.reject_content(message, _info(decision))

    def guardrails(self) -> dict[str, list[Any]]:
        agents = optional_import("agents", "openai-agents", "governance_tool_guardrails")

        async def adapt_tool_input(data: Any) -> Any:
            ctx = data.context
            name = ctx.tool_name
            call_id = _call_id(ctx)
            key = _call_key(name, call_id, ctx.tool_arguments) if call_id is not None else None
            entry = self._decisions.pop(key, None) if key is not None else None
            cached = entry[0] if entry and _same_state(entry[1], _tool_state(ctx)) else None
            if cached is not None:
                decision = _traced_decision(
                    self.observer, self.gate.agent_id, _OP_TOOL_CALL, lambda: cached
                )
            else:
                # In a worker: screening large arguments must not stall the loop.
                decision = await asyncio.to_thread(
                    self.call_decision, name, ctx.tool_arguments, ctx
                )
            action = decision.action
            if action == ASK:
                if _approved(ctx, name, call_id):
                    self._asked.pop(key, None)
                    action = ALLOW
                elif key is not None and key in self._asked:
                    # Pre-approval guardrail pass: `needs_approval` already sent
                    # this call for approval, and refusing it here would replace
                    # the human's decision with ours.
                    action = ALLOW
                else:
                    # An ask with no approval on record and none pending: the
                    # tool would run unseen. Fail closed.
                    action = decision.resolve(approvals_supported=False)
            if action == ALLOW:
                return agents.ToolGuardrailFunctionOutput.allow(_info(decision))
            return self._refusal(agents, decision, decision.reason)

        guardrails: dict[str, list[Any]] = {
            "tool_input_guardrails": [
                agents.ToolInputGuardrail(
                    _mark(adapt_tool_input, self.controls), name=_GUARDRAIL_NAME
                )
            ],
            "tool_output_guardrails": [],
        }
        if self.screen_results:

            async def adapt_tool_output(data: Any) -> Any:
                ctx = data.context
                decision = await asyncio.to_thread(
                    self.result_decision, ctx.tool_name, data.output, ctx
                )
                if decision.allowed:
                    return agents.ToolGuardrailFunctionOutput.allow(_info(decision))
                # The withheld result is replaced, not merely flagged: the model
                # is told a result was refused, never what it said.
                message = (
                    f"Tool result from {decision.tool_name!r} withheld by ADAPT-Agent: "
                    f"{', '.join(decision.threats)}."
                )
                return self._refusal(agents, decision, message)

            guardrails["tool_output_guardrails"].append(
                agents.ToolOutputGuardrail(
                    _mark(adapt_tool_output, self.controls), name=_GUARDRAIL_NAME
                )
            )
        return guardrails

    # -- approvals --------------------------------------------------------------

    def needs_approval(self, tool_name: str, original: Any) -> Callable[..., Awaitable[bool]]:
        """A ``FunctionTool.needs_approval`` that pauses on the gate's "ask".

        Composes with the tool's own setting: approval is needed if *either* the
        tool or the gate wants it. A call the gate blocks is not sent to a
        human -- the input guardrail refuses it -- because approving it would
        change nothing.
        """
        original = getattr(original, "__adapt_agent_original__", original)

        async def needs_approval(run_context: Any, params: Any, call_id: str) -> bool:
            if callable(original):
                own = bool(await _maybe_await(original(run_context, params, call_id)))
            else:
                own = bool(original)
            state = _tool_state(run_context)
            decision = await asyncio.to_thread(
                self.gate.check_tool_call, tool_name, params, state=state
            )
            key = _call_key(tool_name, call_id, params)
            self._decisions[key] = (decision, state)
            if decision.blocked:
                return False  # the guardrail refuses it; a human could change nothing
            if own or (decision.needs_approval and self.approvals):
                self._asked[key] = True
                return True
            return False

        needs_approval.__adapt_agent_original__ = original  # type: ignore[attr-defined]
        return _mark(needs_approval, self.controls)

    def approval_pair(
        self, tool_name: str, original_needs: Any, original_on_approval: Any
    ) -> tuple[Callable[..., Awaitable[bool]], Callable[..., Awaitable[Any]]]:
        """``needs_approval`` + ``on_approval`` for shell, apply_patch and custom tools.

        Those tools have no guardrail seam, only approvals, so a *block* is
        routed through the approval flow and rejected automatically by
        ``on_approval`` with the gate's reason: the call never runs and no human
        is asked. An "ask" is left for a human (or the app's own
        ``on_approval``). ``on_tool_violation="raise"`` raises from
        ``on_approval``, which aborts the run.
        """
        original_needs = getattr(original_needs, "__adapt_agent_original__", original_needs)
        original_on_approval = getattr(
            original_on_approval, "__adapt_agent_original__", original_on_approval
        )
        # This tool's own store, keyed by call id alone: the approval item
        # handed to `on_approval` does not carry the action `needs_approval`
        # judged, so there is nothing else to match on. The SDK always asks
        # `needs_approval` before `on_approval` for a call, which overwrites
        # whatever an earlier run left under the same id.
        decisions: _Bounded = _Bounded()

        async def needs_approval(run_context: Any, payload: Any, call_id: str) -> bool:
            if callable(original_needs):
                own = bool(await _maybe_await(original_needs(run_context, payload, call_id)))
            else:
                own = bool(original_needs)
            decision = self.call_decision(tool_name, payload, run_context)
            decisions[call_id] = decision
            return own or not decision.allowed

        async def on_approval(run_context: Any, approval_item: Any) -> Any:
            call_id = getattr(approval_item, "call_id", None)
            decision = decisions.pop(call_id, None) if isinstance(call_id, str) else None
            if decision is None:
                decision = self.call_decision(
                    tool_name, getattr(approval_item, "arguments", None), run_context
                )
            action = decision.action
            if action == ASK and not self.approvals:
                action = decision.resolve(approvals_supported=False)
            if action == BLOCK:
                if self.on_tool_violation == RAISE:
                    raise SecurityBlockedError(decision.reason, list(decision.threats))
                return {"approve": False, "reason": decision.reason}
            if original_on_approval is not None:
                return await _maybe_await(original_on_approval(run_context, approval_item))
            return {}  # no verdict: the SDK surfaces an interruption for a human

        needs_approval.__adapt_agent_original__ = original_needs  # type: ignore[attr-defined]
        on_approval.__adapt_agent_original__ = original_on_approval  # type: ignore[attr-defined]
        return _mark(needs_approval, self.controls), _mark(on_approval, self.controls)

    # -- handoffs ----------------------------------------------------------------

    def judges_handoffs(self) -> bool:
        """Whether this gate has any control that could decide a handoff.

        A handoff is a tool call with a name and (usually) no arguments, so only
        the name-based tool policy and tool-scoped policy rules can judge one.
        """
        return self.gate.tool_policy is not None or self.gate.policy_enforcer is not None

    def governed_handoff(self, handoff: Any) -> Any:
        """A copy of one ``Handoff`` that is under the gate; ``handoff`` is untouched.

        A copy, because a ``Handoff`` object -- like the ``handoffs`` list that
        holds it -- is routinely shared: ``agent.clone()`` copies neither, and
        one ``handoff(specialist)`` is often given to several agents. Governing
        the shared object would put every one of those agents under whichever
        gate was applied last.

        To the model a handoff is a tool (``transfer_to_<agent>``), so the tool
        policy applies to it by that name. The SDK gives a handoff two seams:

        * ``is_enabled`` -- a handoff the tool policy denies (or sends for an
          approval nobody can give: handoffs have no approval flow) is simply
          not offered to the model. That is the gentle refusal.
        * ``on_invoke_handoff`` -- runs when the model takes the handoff, with
          its input. The full ``check_tool_call`` runs here, tool-scoped policy
          rules included; a block raises
          :class:`~adapt_agent.exceptions.SecurityBlockedError`, which aborts
          the run, because a handoff has no refusal result to return.
        """
        original_enabled = getattr(
            handoff.is_enabled, "__adapt_agent_original__", handoff.is_enabled
        )
        original_invoke = getattr(
            handoff.on_invoke_handoff, "__adapt_agent_original__", handoff.on_invoke_handoff
        )
        gate = self.gate
        tool_name = handoff.tool_name

        async def is_enabled(ctx: Any, agent: Any) -> bool:
            policy = gate.tool_policy
            if policy is not None and gate.block_on_violation:
                if policy.verdict(tool_name)[0] != ALLOW:
                    return False
            if callable(original_enabled):
                return bool(await _maybe_await(original_enabled(ctx, agent)))
            return bool(original_enabled)

        async def on_invoke_handoff(ctx: Any, input_json: Any = None) -> Any:
            decision = _traced_decision(
                self.observer,
                gate.agent_id,
                _OP_HANDOFF,
                lambda: gate.check_tool_call(
                    tool_name, _parse_arguments(input_json or ""), state=_tool_state(ctx)
                ),
            )
            if decision.resolve(approvals_supported=False) == BLOCK:
                raise SecurityBlockedError(decision.reason, list(decision.threats))
            return await _maybe_await(original_invoke(ctx, input_json))

        is_enabled.__adapt_agent_original__ = original_enabled  # type: ignore[attr-defined]
        on_invoke_handoff.__adapt_agent_original__ = original_invoke  # type: ignore[attr-defined]
        governed = copy.copy(handoff)
        governed.is_enabled = _mark(is_enabled, self.controls)
        governed.on_invoke_handoff = _mark(on_invoke_handoff, self.controls)
        return governed

    def hosted_mcp_approval(self, original: Any) -> Callable[..., Awaitable[Any]]:
        """Wrap a ``HostedMCPTool.on_approval_request``: the gate decides first."""
        original = getattr(original, "__adapt_agent_original__", original)

        async def on_approval_request(request: Any) -> Any:
            data = getattr(request, "data", None)
            name = getattr(data, "name", None) or "hosted_mcp"
            decision = self.call_decision(
                name, getattr(data, "arguments", None), getattr(request, "ctx_wrapper", None)
            )
            if not decision.allowed and not (decision.needs_approval and self.approvals):
                if self.on_tool_violation == RAISE:
                    raise SecurityBlockedError(decision.reason, list(decision.threats))
                return {"approve": False, "reason": decision.reason}
            return await _maybe_await(original(request))

        on_approval_request.__adapt_agent_original__ = original  # type: ignore[attr-defined]
        return _mark(on_approval_request, self.controls)


def _tool_gate(
    *,
    gate: GovernanceGate | None,
    firewall: Firewall | None,
    defense: AdversarialDefense | None,
    policy_enforcer: PolicyEnforcer | None,
    block_on_violation: bool,
    agent_id: str,
    tool_policy: ToolPolicy | None,
    trusted_roles: Iterable[str] = (),
    max_scan_seconds: float | None = DEFAULT_MAX_SCAN_SECONDS,
    observer: Any = None,
) -> GovernanceGate:
    """`build_gate`, refusing a ``tool_policy`` it would silently drop."""
    if gate is not None and tool_policy is not None:
        # `build_gate` keeps a supplied gate's own controls; a tool_policy given
        # alongside it would be accepted and do nothing.
        raise ValueError(
            "Pass tool_policy on the GovernanceGate itself, not alongside gate=: "
            "a supplied gate carries its own controls."
        )
    return build_gate(
        gate=gate,
        firewall=firewall,
        defense=defense,
        policy_enforcer=policy_enforcer,
        block_on_violation=block_on_violation,
        agent_id=agent_id,
        tool_policy=tool_policy,
        trusted_roles=trusted_roles,
        max_scan_seconds=max_scan_seconds,
        observer=observer,
    )


class _Owners:
    """A set of agents, by identity, that does not keep them alive.

    Not a ``WeakSet``: an SDK ``Agent`` is a dataclass, which compares by value
    and so cannot be hashed.
    """

    def __init__(self) -> None:
        self._refs: dict[int, Any] = {}

    def add(self, agent: Any) -> None:
        try:
            self._refs[id(agent)] = weakref.ref(agent)
        except TypeError:  # cannot be weakly referenced: hold it
            self._refs[id(agent)] = lambda: agent

    def discard(self, agent: Any) -> None:
        ref = self._refs.get(id(agent))
        if ref is not None and ref() is agent:
            del self._refs[id(agent)]

    def update(self, agents: Iterable[Any]) -> None:
        for agent in agents:
            self.add(agent)

    def __iter__(self) -> Iterator[Any]:
        for key, ref in list(self._refs.items()):
            agent = ref()
            if agent is None:
                self._refs.pop(key, None)
            else:
                yield agent

    def __len__(self) -> int:
        return sum(1 for _ in self)


def _owners(guardrail: Any) -> _Owners:
    """The agents whose governance attached ``guardrail`` (kept on its function)."""
    fn = getattr(guardrail, "guardrail_function", guardrail)
    owners: _Owners | None = getattr(fn, _OWNERS, None)
    if owners is None:
        owners = _Owners()
        setattr(fn, _OWNERS, owners)
    return owners


def _merge(
    existing: Iterable[Any] | None, ours: list[Any], controls: Any, owner: Any = None
) -> list[Any]:
    """Add our guardrails to a tool's; the app's stay first.

    Guardrails this module attached earlier are replaced, so governing twice
    does not stack -- with one exception. A tool object can be shared by agents
    that are governed under different controls; replacing would put all of them
    under whichever gate was applied last. So a guardrail attached for
    *another* agent (``owner`` is the agent being governed now) under
    *different* controls is kept: the shared tool is then judged by both gates,
    and the stricter prevails for both agents.
    """
    kept: list[Any] = []
    relying: list[Any] = [] if owner is None else [owner]
    for guardrail in existing or []:
        if _is_ours(guardrail) and not _is_ours(guardrail, controls):
            others = _owners(guardrail)
            if owner is not None:
                others.discard(owner)
            if not len(others):
                continue
        elif _is_ours(guardrail):
            # Same controls: replaced, and whoever relied on it now relies on ours.
            relying.extend(_owners(guardrail))
            continue
        kept.append(guardrail)
    for guardrail in ours:
        _owners(guardrail).update(relying)
    return kept + ours


def _governor(
    *,
    gate: GovernanceGate | None,
    firewall: Firewall | None,
    defense: AdversarialDefense | None,
    policy_enforcer: PolicyEnforcer | None,
    block_on_violation: bool,
    agent_id: str,
    tool_policy: ToolPolicy | None,
    trusted_roles: Iterable[str] = (),
    max_scan_seconds: float | None = DEFAULT_MAX_SCAN_SECONDS,
    observer: Any,
    on_tool_violation: str,
    approvals: bool,
    screen_results: bool,
) -> _ToolGovernor:
    return _ToolGovernor(
        _tool_gate(
            gate=gate,
            firewall=firewall,
            defense=defense,
            policy_enforcer=policy_enforcer,
            block_on_violation=block_on_violation,
            agent_id=agent_id,
            tool_policy=tool_policy,
            trusted_roles=trusted_roles,
            max_scan_seconds=max_scan_seconds,
            observer=observer,
        ),
        observer=observer,
        on_tool_violation=on_tool_violation,
        approvals=approvals,
        screen_results=screen_results,
    )


def governance_tool_guardrails(
    *,
    gate: GovernanceGate | None = None,
    firewall: Firewall | None = None,
    defense: AdversarialDefense | None = None,
    policy_enforcer: PolicyEnforcer | None = None,
    block_on_violation: bool = True,
    agent_id: str = "agent",
    tool_policy: ToolPolicy | None = None,
    trusted_roles: Iterable[str] = (),
    max_scan_seconds: float | None = DEFAULT_MAX_SCAN_SECONDS,
    observer: AgentObserver | None = None,
    on_tool_violation: str = REFUSE,
    screen_results: bool = True,
) -> dict[str, list[Any]]:
    """Tool guardrails that put every tool call and result through the gate.

    Spread into anything that takes the SDK's tool guardrail lists::

        @function_tool(**governance_tool_guardrails(firewall=fw))
        def fetch(url: str) -> str: ...

        MCPServerStdio(params, **governance_tool_guardrails(firewall=fw))

    Before the tool runs, ``gate.check_tool_call(name, arguments)`` (tool
    policy, firewall and defense over the arguments, tool-scoped policy rules);
    after it returns, ``gate.check_tool_result(name, result)`` -- the
    indirect-injection seam, since whatever a tool fetched reaches the next
    model call as trusted-looking context.

    An "ask" is allowed only for a call the SDK has an approval on record for;
    otherwise it fails closed to a block. These guardrails alone therefore
    never *pause* a run -- use :func:`govern_tools`, which also installs a
    gate-driven ``needs_approval``, or the SDK's own ``needs_approval`` /
    ``require_approval`` so a human is asked first.

    Args:
        gate: A pre-built gate; otherwise built from the controls below.
        firewall: Screens tool arguments and tool results.
        defense: Adversarial analysis of the same.
        policy_enforcer: Its tool-scoped rules (conditions naming ``tool``) are
            evaluated against ``{"name", "arguments"}`` and a state holding the
            run context's keys (``Runner.run(..., context={...})``);
            ``state['messages']`` is empty at this seam.
        block_on_violation: ``False`` is report-only: every call runs and the
            threats are still in the guardrail's ``output_info``.
        agent_id: Named in the refusal and in ``output_info``.
        tool_policy: Name-based allow / deny / approval lists.
        observer: Records one span per tool call and per tool result; a refusal
            is recorded with status ``"error"``.
        on_tool_violation: ``"refuse"`` (default) returns the SDK's own
            ``reject_content`` -- the model is told the call was refused, the
            tool does not run (or its result is withheld) and the run goes on.
            ``"raise"`` returns ``raise_exception``, which aborts the run with
            ``ToolInputGuardrailTripwireTriggered`` /
            ``ToolOutputGuardrailTripwireTriggered``; the threats are on
            ``exc.output.output_info["threats"]``. Refusal is the default
            because it is what the SDK's tool guardrails are built for: the
            model can recover, and parallel tool calls in the same turn are not
            thrown away with the run.
        screen_results: Also attach the output guardrail.

    Returns:
        ``{"tool_input_guardrails": [...], "tool_output_guardrails": [...]}``.

    Raises:
        ImportError: If ``openai-agents`` is not installed.
        ValueError: On an unknown ``on_tool_violation``.
    """
    return _governor(
        gate=gate,
        firewall=firewall,
        defense=defense,
        policy_enforcer=policy_enforcer,
        block_on_violation=block_on_violation,
        agent_id=agent_id,
        tool_policy=tool_policy,
        trusted_roles=trusted_roles,
        max_scan_seconds=max_scan_seconds,
        observer=observer,
        on_tool_violation=on_tool_violation,
        approvals=False,
        screen_results=screen_results,
    ).guardrails()


def _is_mcp_server(obj: Any) -> bool:
    return (
        hasattr(obj, "tool_input_guardrails")
        and hasattr(obj, "list_tools")
        and hasattr(obj, "call_tool")
    )


def govern_tools(
    target: Any,
    *,
    gate: GovernanceGate | None = None,
    firewall: Firewall | None = None,
    defense: AdversarialDefense | None = None,
    policy_enforcer: PolicyEnforcer | None = None,
    block_on_violation: bool = True,
    agent_id: str = "agent",
    tool_policy: ToolPolicy | None = None,
    trusted_roles: Iterable[str] = (),
    max_scan_seconds: float | None = DEFAULT_MAX_SCAN_SECONDS,
    observer: AgentObserver | None = None,
    on_tool_violation: str = REFUSE,
    approvals: bool = True,
    screen_results: bool = True,
) -> Any:
    """Attach tool governance to every tool an agent can reach, in place.

    ``target`` may be an ``Agent``, an ``MCPServer``, a single tool, or a list
    of any of those. From an agent it follows **handoffs** (``Agent`` or
    ``Handoff``), **agents-as-tools** (``Agent.as_tool``) and **MCP servers**
    (``Agent.mcp_servers``), visiting each object once, so a shared tool or a
    cyclic handoff graph is governed exactly once. Calling it again under the
    same controls replaces the earlier ADAPT-Agent callbacks rather than
    stacking them.

    Tools and MCP servers are governed **in place**: the object you passed is
    the governed one, wherever else it is used. A function tool or MCP server
    shared by *agents* you govern under different controls keeps each agent's
    guardrails, so every call is judged by all of those gates and the strictest
    prevails (approvals follow the gate applied last; an "ask" from an earlier
    gate then fails closed). Give each agent its own tool object if they need
    independent policies. A shell, apply_patch, custom or hosted MCP tool
    carries one gate only; governing a shared one again under other controls
    replaces the first and says so in a ``RuntimeWarning``. An agent's **handoffs** are not edited in place: the
    agent gets a new ``handoffs`` list holding governed copies, because
    ``Agent.clone()`` shares that list and one ``Handoff`` is often given to
    several agents.

    **Later additions are governed when the agent runs.** Every agent reached
    gets an ``AgentHooks`` object on ``Agent.hooks`` (the app's own hooks, if
    any, are kept and called after it). Before the agent's first model call of
    a run, and again before every later one, it looks for a tool, MCP server
    or handoff that is not under this call's controls -- one appended to
    ``agent.tools`` or ``agent.handoffs`` afterwards, or a list that was
    reassigned -- and governs it exactly as this call would have (the agent
    behind a new handoff included). What it cannot wrap in time it refuses:

    * a handoff added *while the run is under way* was already offered to the
      model for the turn in progress; if the model takes it on that turn, the
      gate judges it in ``on_llm_end`` and a block raises
      :class:`~adapt_agent.exceptions.SecurityBlockedError`. From the next
      turn it is a governed copy like any other.
    * a function tool that reaches execution without this call's guardrail (an
      MCP server added mid-run, whose tools were listed before it was
      governed) is judged in ``on_tool_start`` / ``on_tool_end``; a block, or
      an ask nobody approved, raises.

    Replacing ``agent.hooks`` afterwards removes this; so does building a new
    agent with ``dataclasses.replace(agent, hooks=None)``.

    Per tool kind:

    * ``FunctionTool`` (``@function_tool``, MCP tools, agents-as-tools): the
      guardrails of :func:`governance_tool_guardrails`, plus -- when
      ``approvals`` and the gate can answer "ask" for that tool -- a
      gate-driven ``needs_approval``, so an "ask" interrupts the run
      (``result.interruptions``) for ``RunState.approve`` / ``reject`` and a
      resume with ``Runner.run(agent, state)``.
    * ``MCPServer``: the guardrails, on its ``tool_input_guardrails`` /
      ``tool_output_guardrails`` (the SDK copies them onto every MCP tool).
      A human approval for an MCP "ask" comes from the server's own
      ``require_approval=``; without one, an ask fails closed to a block.
    * ``ShellTool``, ``ApplyPatchTool``, ``CustomTool``: no guardrail seam, so
      ``needs_approval`` + ``on_approval`` -- a block is auto-rejected with the
      gate's reason (or raises, in ``"raise"`` mode); an ask waits for a human.
    * ``HostedMCPTool``: its ``on_approval_request`` is wrapped so the gate
      decides first. Without one, OpenAI runs the call server-side with no
      client seam.
    * Anything else (hosted search / code / image tools, ``ComputerTool``,
      ``LocalShellTool``) has no per-call seam; a ``RuntimeWarning`` names each
      one, and :func:`governance_run_hooks` covers what it can of them.

    Args:
        target: What to govern (see above).
        approvals: Map "ask" onto the SDK's approval flow. ``False`` turns
            every ask into a block (``ToolDecision.resolve``), for a deployment
            with nobody to approve.
        gate, firewall, defense, policy_enforcer, block_on_violation, agent_id,
        tool_policy, observer, on_tool_violation, screen_results: As for
            :func:`governance_tool_guardrails`.

    Returns:
        ``target``, governed.
    """
    agents = optional_import("agents", "openai-agents", "govern_tools")
    governor = _governor(
        gate=gate,
        firewall=firewall,
        defense=defense,
        policy_enforcer=policy_enforcer,
        block_on_violation=block_on_violation,
        agent_id=agent_id,
        tool_policy=tool_policy,
        trusted_roles=trusted_roles,
        max_scan_seconds=max_scan_seconds,
        observer=observer,
        on_tool_violation=on_tool_violation,
        approvals=approvals,
        screen_results=screen_results,
    )
    guardrails = governor.guardrails()
    seen: set[int] = set()
    uncovered: list[str] = []
    unreached: list[str] = []
    regoverned: list[str] = []
    # Tools with no per-call seam that a pass has already warned about, by
    # identity (held, so an id cannot be reused by another tool): the run-time
    # check below must not take them for new arrivals on every turn.
    seamless: dict[int, Any] = {}
    late = _LateAdditions(governor)

    def govern_tool(tool: Any, owner: Any = None) -> None:
        if isinstance(tool, agents.FunctionTool):
            tool.tool_input_guardrails = _merge(
                tool.tool_input_guardrails,
                guardrails["tool_input_guardrails"],
                governor.controls,
                owner,
            )
            tool.tool_output_guardrails = _merge(
                tool.tool_output_guardrails,
                guardrails["tool_output_guardrails"],
                governor.controls,
                owner,
            )
            original = getattr(tool.needs_approval, "__adapt_agent_original__", None)
            if original is None:
                original = tool.needs_approval
            if approvals and (original is not False or _gate_can_ask(governor.gate, tool.name)):
                tool.needs_approval = governor.needs_approval(tool.name, original)
            else:
                tool.needs_approval = original
            if getattr(tool, "_is_agent_tool", False) and not hasattr(tool, "_agent_instance"):
                # An agent behind `Agent.as_tool()`: its own tools are reached
                # through this attribute. If the SDK no longer has it they would
                # be skipped without a word, so say so instead.
                raise RuntimeError(
                    f"govern_tools cannot reach the agent behind the tool {tool.name!r}: this "
                    "openai-agents release has no FunctionTool._agent_instance. Call "
                    "govern_tools() on that agent directly, and report the SDK version."
                )
            inner_agent = getattr(tool, "_agent_instance", None)
            if inner_agent is not None:
                visit(inner_agent)
        elif isinstance(tool, (agents.ShellTool, agents.ApplyPatchTool, agents.CustomTool)):
            environment = getattr(tool, "environment", None)
            if (
                isinstance(tool, agents.ShellTool)
                and isinstance(environment, Mapping)
                and environment.get("type", "local") != "local"
            ):
                # A hosted shell runs server-side; the SDK refuses approvals on it.
                if id(tool) not in seamless:
                    uncovered.append(_tool_name(tool))
                seamless[id(tool)] = tool
                return
            if _is_ours(tool.on_approval) and not _is_ours(tool.on_approval, governor.controls):
                regoverned.append(_tool_name(tool))
            tool.needs_approval, tool.on_approval = governor.approval_pair(
                _tool_name(tool), tool.needs_approval, tool.on_approval
            )
        elif isinstance(tool, agents.HostedMCPTool) and tool.on_approval_request is not None:
            request = tool.on_approval_request
            if _is_ours(request) and not _is_ours(request, governor.controls):
                regoverned.append(_tool_name(tool))
            tool.on_approval_request = governor.hosted_mcp_approval(request)
        else:
            if id(tool) not in seamless:
                uncovered.append(_tool_name(tool))
            seamless[id(tool)] = tool

    def govern_server(server: Any, owner: Any = None) -> None:
        server.tool_input_guardrails = _merge(
            server.tool_input_guardrails,
            guardrails["tool_input_guardrails"],
            governor.controls,
            owner,
        )
        server.tool_output_guardrails = _merge(
            server.tool_output_guardrails,
            guardrails["tool_output_guardrails"],
            governor.controls,
            owner,
        )

    def adopt(obj: Any, owner: Any) -> None:
        # Seen already in this call (a tool two of these agents share): it
        # carries this call's guardrails; record that `owner` relies on them.
        # And `owner` no longer relies on what an earlier call attached for it.
        for attr in ("tool_input_guardrails", "tool_output_guardrails"):
            current = getattr(obj, attr, None)
            if current and any(g is ours for g in current for ours in guardrails[attr]):
                setattr(obj, attr, _merge(current, guardrails[attr], governor.controls, owner))

    def visit(obj: Any, owner: Any = None) -> None:
        if obj is None:
            return
        if id(obj) in seen:
            if owner is not None:
                adopt(obj, owner)
            return
        seen.add(id(obj))
        if isinstance(obj, (list, tuple)):
            for item in obj:
                visit(item, owner)
        elif isinstance(obj, agents.Agent):
            for tool in obj.tools:
                visit(tool, obj)
            for server in getattr(obj, "mcp_servers", None) or []:
                visit(server, obj)
            handoffs: list[Any] = []
            for handoff in list(obj.handoffs):
                if isinstance(handoff, agents.Handoff):
                    if not hasattr(handoff, "_agent_ref"):
                        raise RuntimeError(
                            f"govern_tools cannot reach the agent behind the handoff "
                            f"{handoff.tool_name!r}: this openai-agents release has no "
                            "Handoff._agent_ref. Call govern_tools() on the target agent "
                            "directly, and report the SDK version."
                        )
                    handoffs.append(governor.governed_handoff(handoff))
                    ref = handoff._agent_ref
                    target = ref() if callable(ref) else None
                    if target is None:
                        # Built by hand rather than by `handoff()`: the handoff
                        # itself is governed, the agent behind it is out of reach.
                        unreached.append(handoff.tool_name)
                    visit(target)
                    continue
                if governor.judges_handoffs() and isinstance(handoff, agents.Agent):
                    # A bare agent in `handoffs` has no seam of its own; the SDK
                    # turns it into a `Handoff` on every turn. Doing that once,
                    # here, gives the gate the handoff's two seams. Behaviour is
                    # otherwise identical: same tool name, same description.
                    handoffs.append(governor.governed_handoff(agents.handoff(handoff)))
                else:
                    handoffs.append(handoff)
                visit(handoff)
            # A new list, never the old one edited: `Agent.clone()` shares the
            # list with its source, and two agents may share one `Handoff`.
            obj.handoffs = handoffs
            # And whatever is added to this agent later is governed when it runs.
            obj.hooks = late.hooks(agents, resolve, getattr(obj, "hooks", None))
        elif _is_mcp_server(obj):
            govern_server(obj, owner)
        else:
            govern_tool(obj, owner)

    def report(stacklevel: int) -> None:
        if unreached:
            warnings.warn(
                "ADAPT-Agent governed these handoffs but cannot reach the agents behind "
                f"them (the Handoff was not built by agents.handoff()): "
                f"{sorted(set(unreached))}. Call govern_tools() on those agents directly.",
                RuntimeWarning,
                stacklevel=stacklevel,
            )
        if regoverned:
            warnings.warn(
                "These tools were already governed by ADAPT-Agent under different controls, "
                f"which this call replaced: {sorted(set(regoverned))}. A shell, apply_patch, "
                "custom or hosted MCP tool carries one gate (its approval callbacks); give "
                "each agent its own tool object to govern them differently.",
                RuntimeWarning,
                stacklevel=stacklevel,
            )
        if uncovered:
            warnings.warn(
                "ADAPT-Agent cannot govern these tools per call (no client-side tool "
                f"seam in the SDK): {sorted(set(uncovered))}. Pass governance_run_hooks() "
                "to Runner.run(hooks=...) to screen their results and apply the tool "
                "policy to them by name.",
                RuntimeWarning,
                stacklevel=stacklevel,
            )

    def resolve(agent: Any) -> list[str]:
        """Govern what was added to ``agent`` since; the handoffs that were new."""
        with late.lock:
            added = late.additions(agent, seamless)
            if added is None:
                return []
            # Exactly what calling govern_tools(agent) again would do.
            seen.clear()
            uncovered.clear()
            unreached.clear()
            regoverned.clear()
            visit(agent)
            report(stacklevel=3)
            return added

    with late.lock:
        visit(target)
        report(stacklevel=3)
    return target


class _LateAdditions:
    """Finds, at run time, what joined an agent after :func:`govern_tools` ran.

    ``Agent.tools`` and ``Agent.handoffs`` are plain lists the application may
    append to or replace at any time, and the SDK reads them afresh on every
    turn. The only seam that fires for an agent whatever its lists hold is its
    own ``AgentHooks``, so that is where the lists are read again.
    """

    def __init__(self, governor: _ToolGovernor) -> None:
        self.governor = governor
        self.controls = governor.controls
        # Passes mutate the tool objects; two runs on two threads must not interleave.
        self.lock = threading.RLock()
        # Per run: the handoffs governed too late for the turn in progress.
        self.pending: RunScoped[set[str]] = RunScoped(set)

    def additions(self, agent: Any, seamless: Mapping[int, Any]) -> list[str] | None:
        """``None`` if everything on ``agent`` is governed; else the new handoffs' names."""
        controls = self.controls
        changed = False
        for tool in getattr(agent, "tools", None) or []:
            if (
                _is_governed_tool(tool, result=False, controls=controls)
                or _is_ours(getattr(tool, "on_approval_request", None), controls)
                or seamless.get(id(tool)) is tool
            ):
                continue
            changed = True
        for server in getattr(agent, "mcp_servers", None) or []:
            if not any(
                _is_ours(g, controls) for g in getattr(server, "tool_input_guardrails", None) or []
            ):
                changed = True
        names: list[str] = []
        judged = self.governor.judges_handoffs()
        for entry in getattr(agent, "handoffs", None) or []:
            seam = getattr(entry, "on_invoke_handoff", None)
            if seam is not None:
                if not _is_ours(seam, controls):
                    names.append(str(getattr(entry, "tool_name", "")))
            elif judged or not _is_ours(getattr(entry, "hooks", None), controls):
                # A bare agent: needs a governed `Handoff` if the gate can judge
                # one, and in any case its own tools governed.
                names.append(_default_handoff_name(entry))
        if not changed and not names:
            return None
        return names

    def hooks(self, agents: Any, resolve: Callable[[Any], list[str]], inner: Any) -> Any:
        """``AgentHooks`` that re-resolve the agent's tools and handoffs as it runs."""
        if _is_ours(inner):
            inner = getattr(inner, "__adapt_agent_original__", None)
        governor = self.governor
        gate = governor.gate
        pending = self.pending
        controls = self.controls
        base: Any = agents.AgentHooks

        def judge_late_handoffs(context: Any, response: Any) -> None:
            names = pending.for_run(context)
            if not names:
                return
            taken = [
                item
                for item in getattr(response, "output", None) or []
                if _item_field(item, "name") in names
            ]
            names.clear()
            for item in taken:
                name = str(_item_field(item, "name"))
                arguments = _parse_arguments(_item_field(item, "arguments") or "")
                decision = _traced_decision(
                    governor.observer,
                    gate.agent_id,
                    _OP_HANDOFF,
                    lambda name=name, arguments=arguments: gate.check_tool_call(
                        name, arguments, state=_tool_state(context)
                    ),
                )
                if decision.resolve(approvals_supported=False) == BLOCK:
                    raise SecurityBlockedError(decision.reason, list(decision.threats))

        def unguarded(tool: Any, *, result: bool) -> bool:
            # A function tool about to run (or just run) without this gate's
            # guardrail: listed from an MCP server before the server was governed.
            return isinstance(tool, agents.FunctionTool) and not _is_governed_tool(
                tool, result=result, controls=controls
            )

        class AdaptLateGovernanceHooks(base):
            async def on_start(self, context: Any, agent: Any) -> None:
                # Before the SDK reads the agent's tools and handoffs for the turn.
                resolve(agent)
                if inner is not None and hasattr(inner, "on_start"):
                    await inner.on_start(context, agent)

            async def on_llm_start(
                self, context: Any, agent: Any, system_prompt: Any, input_items: Any
            ) -> None:
                # After the SDK read them: a tool governed here is governed for
                # this turn (the object is the same); a handoff is not.
                pending.for_run(context).update(resolve(agent))
                if inner is not None and hasattr(inner, "on_llm_start"):
                    await inner.on_llm_start(context, agent, system_prompt, input_items)

            async def on_llm_end(self, context: Any, agent: Any, response: Any) -> None:
                await asyncio.to_thread(judge_late_handoffs, context, response)
                if inner is not None and hasattr(inner, "on_llm_end"):
                    await inner.on_llm_end(context, agent, response)

            async def on_tool_start(self, context: Any, agent: Any, tool: Any) -> None:
                if unguarded(tool, result=False):
                    arguments = getattr(context, "tool_arguments", None)
                    decision = await asyncio.to_thread(
                        governor.call_decision, _tool_name(tool), arguments, context
                    )
                    action = decision.action
                    if action == ASK:
                        approved = _approved(context, _tool_name(tool), _call_id(context))
                        action = ALLOW if approved else decision.resolve(approvals_supported=False)
                    if action == BLOCK:
                        raise SecurityBlockedError(decision.reason, list(decision.threats))
                if inner is not None and hasattr(inner, "on_tool_start"):
                    await inner.on_tool_start(context, agent, tool)

            async def on_tool_end(self, context: Any, agent: Any, tool: Any, result: Any) -> None:
                if governor.screen_results and unguarded(tool, result=True):
                    decision = await asyncio.to_thread(
                        governor.result_decision, _tool_name(tool), result, context
                    )
                    if decision.blocked:
                        raise SecurityBlockedError(decision.reason, list(decision.threats))
                if inner is not None and hasattr(inner, "on_tool_end"):
                    await inner.on_tool_end(context, agent, tool, result)

        hooks = AdaptLateGovernanceHooks()
        if inner is not None:
            _forward_inner(
                hooks,
                base,
                inner,
                {"on_start", "on_llm_start", "on_llm_end", "on_tool_start", "on_tool_end"},
            )
        hooks.__adapt_agent_original__ = inner
        setattr(hooks, _MARKER, True)
        setattr(hooks, _CONTROLS, controls)
        return hooks


# -- model-call hooks -----------------------------------------------------------


def _is_governed_tool(tool: Any, *, result: bool, controls: Any = None) -> bool:
    """Whether ``tool`` is already governed at its own seam by this module.

    With ``controls``, only a seam under those same controls counts: a hook is
    excused from judging a tool by a gate that judges as its own does, not by
    any gate at all (one with a firewall only knows nothing of the hook's tool
    policy).
    """
    if _is_ours(getattr(tool, "on_approval", None), controls):
        # Shell / apply_patch / custom: the call is governed by the approval
        # pair; their result has no seam of its own, so the hook still screens it.
        return not result
    attr = "tool_output_guardrails" if result else "tool_input_guardrails"
    return any(_is_ours(g, controls) for g in getattr(tool, attr, None) or [])


class _HookGovernance:
    """The checks shared by :func:`governance_agent_hooks` and :func:`governance_run_hooks`."""

    def __init__(
        self,
        gate: GovernanceGate,
        *,
        observer: Any,
        screen_output: bool,
        govern_tool_calls: bool,
    ) -> None:
        self.gate = gate
        self.controls = _controls_key(gate)
        self.observer = observer
        self.screen_output = screen_output
        self.govern_tool_calls = govern_tool_calls
        # Every model call is handed the whole conversation so far: an item
        # screened clean on an earlier call of the same run is not read again.
        # The run is the SDK's `RunContextWrapper`, one per `Runner.run`.
        self.runs = RunScreens()
        # The ids of the tool calls the model made in a run and that a tool
        # seam of this module judges: the only tool requests `model_input`
        # may leave unread.
        self.judged: RunScoped[set[str]] = RunScoped(set)

    def model_response(self, context: Any, agent: Any, response: Any) -> None:
        """Note which tool calls of this model response a tool seam will judge."""
        judged = self.judged.for_run(context)
        for item in getattr(response, "output", None) or []:
            if _item_type(item) not in _TOOL_REQUEST_ITEM_TYPES:
                continue
            call_id = _item_call_id(item)
            if call_id is not None and (self.govern_tool_calls or _judged_at_its_seam(agent, item)):
                judged.add(call_id)

    def model_input(self, context: Any, input_items: Any) -> None:
        # Policy state: the items about to reach the model as `messages`, plus
        # the run context's keys -- never the raw SDK wrapper, which a
        # fail-closed enforcer would read as "every key missing".
        resolved = self.gate
        with traced(self.observer, resolved.agent_id, _OP_MODEL_INPUT):
            review_history(
                resolved,
                _screenable_items(input_items, self.judged.for_run(context)),
                self.runs.for_run(context),
                state=as_state(input_items, **context_state(context)),
            )

    def model_output(self, output: Any) -> None:
        resolved = self.gate
        if self.screen_output:
            with traced(self.observer, resolved.agent_id, _OP_MODEL_OUTPUT):
                resolved.review_output(output)

    def tool_start(self, context: Any, tool: Any) -> None:
        """Backstop for tools not governed at their own seam: abort on a block.

        A hook has no refusal channel, so a block here raises, which aborts the
        run before the tool executes (for a function tool the SDK wraps it in
        ``agents.UserError``; see :func:`find_security_block`).
        Function and custom tools arrive with a ``ToolContext`` carrying the
        arguments; computer and shell tools arrive with the run context only,
        so only the tool policy (by name) and tool rules that do not read
        arguments can decide them here.
        """
        if not self.govern_tool_calls or _is_governed_tool(
            tool, result=False, controls=self.controls
        ):
            return
        name = _tool_name(tool)
        arguments = getattr(context, "tool_arguments", None)
        decision = _traced_decision(
            self.observer,
            self.gate.agent_id,
            _OP_TOOL_CALL,
            lambda: self.gate.check_tool_call(
                name, _parse_arguments(arguments), state=_tool_state(context)
            ),
        )
        action = decision.action
        if action == ASK:
            approved = _approved(context, name, _call_id(context))
            action = ALLOW if approved else decision.resolve(approvals_supported=False)
        if action == BLOCK:
            raise SecurityBlockedError(decision.reason, list(decision.threats))

    def tool_end(self, context: Any, tool: Any, result: Any) -> None:
        """Abort before a poisoned result from an ungoverned tool reaches the model."""
        if not self.govern_tool_calls or _is_governed_tool(
            tool, result=True, controls=self.controls
        ):
            return
        name = _tool_name(tool)
        decision = _traced_decision(
            self.observer,
            self.gate.agent_id,
            _OP_TOOL_RESULT,
            lambda: self.gate.check_tool_result(
                name, with_rendering(result), state=_tool_state(context)
            ),
        )
        if decision.blocked:
            raise SecurityBlockedError(decision.reason, list(decision.threats))

    def handoff(self, context: Any, from_agent: Any, to_agent: Any) -> None:
        """Apply the tool policy to a handoff the model has just taken.

        A handoff is a tool call to the model (``transfer_to_<agent>``), and an
        allow-list reads as "nothing else may be called". A handoff
        :func:`govern_tools` reached *under these same controls* is judged at
        its own seam, before it is taken; this is the backstop for any other --
        one it did not reach, or one governed by a different gate -- and,
        having no refusal channel, it aborts the run.
        """
        if not self.govern_tool_calls:
            return
        name, seam = _handoff_tool_name(from_agent, to_agent)
        if _is_ours(seam, self.controls):
            return
        decision = _traced_decision(
            self.observer,
            self.gate.agent_id,
            _OP_HANDOFF,
            lambda: self.gate.check_tool_call(name, {}, state=_tool_state(context)),
        )
        if decision.resolve(approvals_supported=False) == BLOCK:
            raise SecurityBlockedError(decision.reason, list(decision.threats))


def _item_type(item: Any) -> Any:
    return item.get("type") if isinstance(item, Mapping) else getattr(item, "type", None)


def _item_field(item: Any, name: str) -> Any:
    return item.get(name) if isinstance(item, Mapping) else getattr(item, name, None)


def _item_call_id(item: Any) -> str | None:
    """The id that ties a tool request to its output: ``call_id``, else ``id``."""
    for name in ("call_id", "id"):
        value = _item_field(item, name)
        if isinstance(value, str) and value:
            return value
    return None


def _judged_at_its_seam(agent: Any, item: Any) -> bool:
    """Whether the tool (or handoff) ``item`` calls is governed at its own seam.

    Resolved by name against the tools and handoffs the agent declares. A tool
    that cannot be found there (an MCP server's, listed at run time) is not
    known to be governed, so its request is screened as input.
    """
    name = _item_field(item, "name")
    if not isinstance(name, str):
        # Shell, apply_patch, computer: one tool of the kind per agent.
        kind = str(_item_type(item)).removesuffix("_call")
        return any(
            _is_governed_tool(tool, result=False)
            for tool in getattr(agent, "tools", None) or []
            if kind in _tool_name(tool)
        )
    for tool in getattr(agent, "tools", None) or []:
        if _tool_name(tool) == name:
            return _is_governed_tool(tool, result=False)
    for entry in getattr(agent, "handoffs", None) or []:
        if getattr(entry, "tool_name", None) == name:
            return _is_ours(getattr(entry, "on_invoke_handoff", None))
    return False


def _screenable_items(input_items: Any, judged: Any = frozenset()) -> list[Any]:
    """The input items to screen as model input: all but tool requests already judged.

    ``judged`` holds the call ids of the tool requests the model made in this
    run and a tool seam decides (see :data:`_TOOL_REQUEST_ITEM_TYPES`).
    Everything else is screened -- messages, tool *outputs* (the
    indirect-injection carrier), reasoning, hosted-tool items that carry their
    own results, and any tool request this run did not produce: one supplied in
    the caller's input or replayed from a session is text an attacker may have
    written, not a call anything judged.
    """
    if isinstance(input_items, (str, bytes)) or not isinstance(input_items, (list, tuple)):
        return [input_items]
    return [
        item
        for item in input_items
        if _item_type(item) not in _TOOL_REQUEST_ITEM_TYPES or _item_call_id(item) not in judged
    ]


def _handoff_tool_name(from_agent: Any, to_agent: Any) -> tuple[str, Any]:
    """The tool name the model called to hand off, and the handoff's invoke seam.

    A handoff declared as a bare agent gets the SDK's default name; one declared
    with ``handoff(agent, tool_name_override=...)`` carries its own.
    """
    target = getattr(to_agent, "name", None)
    for entry in getattr(from_agent, "handoffs", None) or []:
        tool_name = getattr(entry, "tool_name", None)
        if isinstance(tool_name, str) and getattr(entry, "agent_name", None) == target:
            return tool_name, getattr(entry, "on_invoke_handoff", None)
    return _default_handoff_name(to_agent), None


def _default_handoff_name(agent: Any) -> str:
    """``Handoff.default_tool_name`` without importing the SDK: ``transfer_to_<name>``."""
    name = str(getattr(agent, "name", "") or "")
    cleaned = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in name.replace(" ", "_"))
    return f"transfer_to_{cleaned.lower()}"


def _forward_inner(hooks: Any, base: type, inner: Any, governed: set[str]) -> None:
    # Every *other* lifecycle hook belongs to the app. `__getattr__` cannot
    # forward them: the base class defines them, so lookup never misses and the
    # app's would be silently shadowed by the SDK's no-ops -- configured, and
    # doing nothing. Bind them on the instance, where they win.
    for name in dir(base):
        if name.startswith("on_") and name not in governed and hasattr(inner, name):
            setattr(hooks, name, getattr(inner, name))


def governance_agent_hooks(
    *,
    gate: GovernanceGate | None = None,
    firewall: Any = None,
    defense: Any = None,
    policy_enforcer: Any = None,
    agent_id: str = "agent",
    screen_output: bool = True,
    inner: Any = None,
    block_on_violation: bool = True,
    tool_policy: ToolPolicy | None = None,
    trusted_roles: Iterable[str] = (),
    max_scan_seconds: float | None = DEFAULT_MAX_SCAN_SECONDS,
    observer: AgentObserver | None = None,
    govern_tool_calls: bool = True,
) -> Any:
    """Governance on one agent's ``AgentHooks`` -- prefer :func:`governance_run_hooks`.

    The SDK gates input guardrails on ``current_turn == 0``, so a specialist
    reached by a handoff never runs its own; these hooks run per agent, per
    model call. They cover only the agent they are attached to, though:
    :func:`governance_run_hooks` covers every agent of a run with one object
    and is the better default.

    ``on_llm_start`` fires before every model call and receives the input items
    about to be sent; ``on_end`` fires when the agent finishes and receives its
    answer. Confirmed against the installed SDK, including through a handoff::

        hooks fired: ['triage:on_start', 'triage:on_llm_start(items=1)',
                      'SPECIALIST:on_start', 'SPECIALIST:on_llm_start(items=3)']

    Because it runs per model call, it also screens tool results on their way
    back to the model -- the path that carries whatever a tool fetched.
    ``on_tool_start`` / ``on_tool_end`` add a tool-call backstop for tools not
    governed at their own seam by :func:`govern_tools` (see
    ``govern_tool_calls``).

    A block raises :class:`~adapt_agent.exceptions.SecurityBlockedError`, which
    aborts the run: a hook has no gentler refusal channel.

    Policy state: ``state['messages']`` is the list of input items about to be
    sent, and every key of the run context (``Runner.run(..., context={...})``)
    is merged in. At the tool hooks ``state['messages']`` is empty.

    Args:
        gate: A pre-built gate to share across agents; otherwise built from the
            controls below.
        firewall: Screens the items about to reach the model.
        defense: Adversarial analysis of those items.
        policy_enforcer: Evaluated against the items plus the run context.
        agent_id: Named in the raised error.
        screen_output: Also screen the agent's final answer, on ``on_end``.
        inner: An existing ``AgentHooks`` to delegate to, so an app's own
            lifecycle hooks still run. Governance is applied first.
        block_on_violation: ``False`` records without raising (report-only).
        tool_policy: Applied by the tool backstop.
        observer: One span per governed model call and tool call.
        govern_tool_calls: Check ``on_tool_start`` / ``on_tool_end`` for tools
            that :func:`govern_tools` did not reach (a dynamically added tool,
            an ungoverned MCP server, a computer or shell tool).

    Returns:
        An ``AgentHooks`` instance for ``Agent(hooks=...)``.

    Raises:
        ImportError: If ``openai-agents`` is not installed.
    """
    agents = optional_import("agents", "openai-agents", "governance_agent_hooks")
    governance = _HookGovernance(
        _tool_gate(
            gate=gate,
            firewall=firewall,
            defense=defense,
            policy_enforcer=policy_enforcer,
            block_on_violation=block_on_violation,
            agent_id=agent_id,
            tool_policy=tool_policy,
            trusted_roles=trusted_roles,
            max_scan_seconds=max_scan_seconds,
            observer=observer,
        ),
        observer=observer,
        screen_output=screen_output,
        govern_tool_calls=govern_tool_calls,
    )

    base: Any = agents.AgentHooks  # resolved at call time; never imported at module load

    class AdaptGovernanceHooks(base):
        # Each check runs in a worker thread: a regex pass over a long
        # conversation would otherwise stall every other run on the loop.
        async def on_llm_start(
            self, context: Any, agent: Any, system_prompt: Any, input_items: Any
        ) -> None:
            await asyncio.to_thread(governance.model_input, context, input_items)
            if inner is not None:
                await inner.on_llm_start(context, agent, system_prompt, input_items)

        async def on_llm_end(self, context: Any, agent: Any, response: Any) -> None:
            governance.model_response(context, agent, response)
            if inner is not None and hasattr(inner, "on_llm_end"):
                await inner.on_llm_end(context, agent, response)

        async def on_end(self, context: Any, agent: Any, output: Any) -> None:
            # The other half of the seam. Guardrails give a handoff target
            # neither input *nor* output screening; covering only the input made
            # this factory the very thing it was added to replace -- a control
            # that looks complete and is half missing.
            await asyncio.to_thread(governance.model_output, output)
            if inner is not None:
                await inner.on_end(context, agent, output)

        async def on_tool_start(self, context: Any, agent: Any, tool: Any) -> None:
            await asyncio.to_thread(governance.tool_start, context, tool)
            if inner is not None and hasattr(inner, "on_tool_start"):
                await inner.on_tool_start(context, agent, tool)

        async def on_tool_end(self, context: Any, agent: Any, tool: Any, result: Any) -> None:
            await asyncio.to_thread(governance.tool_end, context, tool, result)
            if inner is not None and hasattr(inner, "on_tool_end"):
                await inner.on_tool_end(context, agent, tool, result)

        async def on_handoff(self, context: Any, agent: Any, source: Any) -> None:
            # AgentHooks.on_handoff fires on the agent being handed *to*.
            governance.handoff(context, source, agent)
            if inner is not None and hasattr(inner, "on_handoff"):
                await inner.on_handoff(context, agent, source)

    hooks = AdaptGovernanceHooks()
    if inner is not None:
        _forward_inner(
            hooks,
            base,
            inner,
            {"on_llm_start", "on_llm_end", "on_end", "on_tool_start", "on_tool_end", "on_handoff"},
        )
    return hooks


def governance_run_hooks(
    *,
    gate: GovernanceGate | None = None,
    firewall: Firewall | None = None,
    defense: AdversarialDefense | None = None,
    policy_enforcer: PolicyEnforcer | None = None,
    block_on_violation: bool = True,
    agent_id: str = "agent",
    tool_policy: ToolPolicy | None = None,
    trusted_roles: Iterable[str] = (),
    max_scan_seconds: float | None = DEFAULT_MAX_SCAN_SECONDS,
    observer: AgentObserver | None = None,
    screen_output: bool = True,
    govern_tool_calls: bool = True,
    inner: Any = None,
) -> Any:
    """Governance on ``RunHooks``: one object covers **every agent in a run**.

    Pass it to ``Runner.run(agent, input, hooks=governance_run_hooks(...))``.
    Unlike guardrails (entry agent, first turn only) and ``AgentHooks`` (one
    agent each), run hooks fire for whichever agent is running -- the entry
    agent and every handoff target. An agent behind ``Agent.as_tool`` runs a
    *nested* run that does not inherit them (verified: the outer hooks saw only
    the outer agent's model calls) -- pass the same object to
    ``as_tool(hooks=...)`` to cover it. A block inside that nested run stops
    the nested run; the SDK then reports the failed tool to the *outer* model
    as a tool error, and the outer run continues.

    * ``on_llm_start`` -- before every model call, the input items about to be
      sent (user input, earlier answers, *tool results*) go through
      ``gate.review_input`` with policy evaluated.
    * ``on_agent_end`` -- each agent's final answer goes through
      ``gate.review_output``.
    * ``on_tool_start`` / ``on_tool_end`` -- a backstop for tools
      :func:`govern_tools` did not reach: a block aborts before the tool runs,
      and a flagged result aborts before it reaches the model.

    A block raises :class:`~adapt_agent.exceptions.SecurityBlockedError` and
    aborts the run. From a *function tool's* hooks the SDK re-raises it wrapped
    in ``agents.UserError`` -- the run still aborts and the tool does not run;
    :func:`find_security_block` recovers ours, threats included. The hooks
    cannot stream-gate: in a streamed run the text has
    already been delivered by ``on_agent_end`` -- wrap the stream with
    :func:`govern_stream`.

    Policy state, per hook: ``state['messages']`` is the input items
    (``on_llm_start``) or empty (tool hooks); every key of the run context
    (``Runner.run(..., context={...})``) is merged in.

    Args:
        gate, firewall, defense, policy_enforcer, block_on_violation, agent_id,
        tool_policy, observer, screen_output, govern_tool_calls: As for
            :func:`governance_agent_hooks`.
        inner: An existing ``RunHooks`` to delegate to after governance.

    Returns:
        A ``RunHooks`` instance.

    Raises:
        ImportError: If ``openai-agents`` is not installed.
    """
    agents = optional_import("agents", "openai-agents", "governance_run_hooks")
    governance = _HookGovernance(
        _tool_gate(
            gate=gate,
            firewall=firewall,
            defense=defense,
            policy_enforcer=policy_enforcer,
            block_on_violation=block_on_violation,
            agent_id=agent_id,
            tool_policy=tool_policy,
            trusted_roles=trusted_roles,
            max_scan_seconds=max_scan_seconds,
            observer=observer,
        ),
        observer=observer,
        screen_output=screen_output,
        govern_tool_calls=govern_tool_calls,
    )

    base: Any = agents.RunHooks

    class AdaptGovernanceRunHooks(base):
        async def on_llm_start(
            self, context: Any, agent: Any, system_prompt: Any, input_items: Any
        ) -> None:
            await asyncio.to_thread(governance.model_input, context, input_items)
            if inner is not None:
                await inner.on_llm_start(context, agent, system_prompt, input_items)

        async def on_llm_end(self, context: Any, agent: Any, response: Any) -> None:
            governance.model_response(context, agent, response)
            if inner is not None:
                await inner.on_llm_end(context, agent, response)

        async def on_agent_end(self, context: Any, agent: Any, output: Any) -> None:
            await asyncio.to_thread(governance.model_output, output)
            if inner is not None:
                await inner.on_agent_end(context, agent, output)

        async def on_tool_start(self, context: Any, agent: Any, tool: Any) -> None:
            await asyncio.to_thread(governance.tool_start, context, tool)
            if inner is not None:
                await inner.on_tool_start(context, agent, tool)

        async def on_tool_end(self, context: Any, agent: Any, tool: Any, result: Any) -> None:
            await asyncio.to_thread(governance.tool_end, context, tool, result)
            if inner is not None:
                await inner.on_tool_end(context, agent, tool, result)

        async def on_handoff(self, context: Any, from_agent: Any, to_agent: Any) -> None:
            governance.handoff(context, from_agent, to_agent)
            if inner is not None:
                await inner.on_handoff(context, from_agent, to_agent)

    hooks = AdaptGovernanceRunHooks()
    if inner is not None:
        _forward_inner(
            hooks,
            base,
            inner,
            {
                "on_llm_start",
                "on_llm_end",
                "on_agent_end",
                "on_tool_start",
                "on_tool_end",
                "on_handoff",
            },
        )
    return hooks


# -- central model-input filter -----------------------------------------------


def _redacted(item: Any, placeholder: str) -> Any | None:
    """A copy of one input item with its flagged text replaced, or ``None``.

    Only the two shapes whose text is the whole point of the item are redacted:
    a tool result (``function_call_output.output``) and a message
    (``content``). Anything else that was flagged -- a tool call's arguments, a
    reasoning item -- cannot be rewritten without breaking the conversation the
    SDK replays, so the caller fails closed instead.
    """
    if not isinstance(item, Mapping):
        return None
    if item.get("type") == "function_call_output" and "output" in item:
        return {**item, "output": placeholder}
    if "role" in item and "content" in item and item.get("type") in (None, "message"):
        return {**item, "content": placeholder}
    return None


def governance_model_input_filter(
    *,
    gate: GovernanceGate | None = None,
    firewall: Firewall | None = None,
    defense: AdversarialDefense | None = None,
    policy_enforcer: PolicyEnforcer | None = None,
    block_on_violation: bool = True,
    agent_id: str = "agent",
    tool_policy: ToolPolicy | None = None,
    trusted_roles: Iterable[str] = (),
    max_scan_seconds: float | None = DEFAULT_MAX_SCAN_SECONDS,
    observer: AgentObserver | None = None,
    on_violation: str = RAISE,
    inner: Any = None,
) -> Callable[[Any], Awaitable[Any]]:
    """A ``RunConfig.call_model_input_filter`` that screens -- or redacts -- model input.

    The filter runs on every model call of the run, for every agent, with the
    exact input about to be sent, and may return a modified copy: the one
    central seam that can *withhold* a poisoned item rather than abort::

        Runner.run(agent, text, run_config=RunConfig(
            call_model_input_filter=governance_model_input_filter(firewall=fw,
                                                                  on_violation="redact")))

    Args:
        on_violation: ``"raise"`` (default) raises
            :class:`~adapt_agent.exceptions.SecurityBlockedError`, aborting the
            run. ``"redact"`` replaces each flagged tool result or message with a
            content-free placeholder naming the threats, and the run goes on; a
            flagged item of any other kind (a tool call, a reasoning item) and a
            policy violation cannot be redacted and still raise. The system
            prompt is the developer's and is not screened.
        inner: An existing ``call_model_input_filter`` to run first; its output
            is what gets screened.
        gate, firewall, defense, policy_enforcer, block_on_violation, agent_id,
        observer: As elsewhere. ``tool_policy`` is accepted for a uniform
            signature; this seam sees no tool call, so it never applies it.

    Policy state: ``state['messages']`` is the input items, plus every key of
    the run context.

    Raises:
        ValueError: On an unknown ``on_violation``.
    """
    if on_violation not in _FILTER_VIOLATION_MODES:
        raise ValueError(
            f"on_violation must be one of {_FILTER_VIOLATION_MODES!r}, not {on_violation!r}"
        )
    run_config = optional_import(
        "agents.run_config", "openai-agents", "governance_model_input_filter"
    )
    filter_gate = build_gate(
        gate=gate,
        firewall=firewall,
        defense=defense,
        policy_enforcer=policy_enforcer,
        block_on_violation=block_on_violation,
        agent_id=agent_id,
        tool_policy=tool_policy,
        trusted_roles=trusted_roles,
        max_scan_seconds=max_scan_seconds,
        observer=observer,
    )

    async def adapt_model_input_filter(data: Any) -> Any:
        model_data = data.model_data
        if inner is not None:
            model_data = await _maybe_await(inner(data))
        items = list(model_data.input)
        runtime = data.context if isinstance(data.context, Mapping) else {}
        with traced(observer, filter_gate.agent_id, _OP_MODEL_INPUT):
            threats = filter_gate.scan_input(items)
            state = as_state(items, **runtime)
            violations = [f"policy:{v}" for v in filter_gate.policy_violations(state)]
            if not (threats or violations) or not filter_gate.block_on_violation:
                return model_data
            if on_violation == RAISE or violations:
                raise SecurityBlockedError(
                    f"Model input blocked by security controls [{filter_gate.agent_id}]",
                    threats + violations,
                )
            redacted = []
            for item in items:
                found = filter_gate.scan_input(item)
                if not found:
                    redacted.append(item)
                    continue
                replacement = _redacted(
                    item, f"[withheld by ADAPT-Agent: {', '.join(dict.fromkeys(found))}]"
                )
                if replacement is None:
                    raise SecurityBlockedError(
                        f"Model input blocked by security controls [{filter_gate.agent_id}]",
                        found,
                    )
                redacted.append(replacement)
            return run_config.ModelInputData(input=redacted, instructions=model_data.instructions)

    return _mark(adapt_model_input_filter)


# -- streaming --------------------------------------------------------------------


def _raw_type(event: Any) -> str | None:
    if getattr(event, "type", None) != "raw_response_event":
        return None
    kind = getattr(getattr(event, "data", None), "type", None)
    return kind if isinstance(kind, str) else None


def _is_text_event(event: Any, kind: str) -> bool:
    """Whether a raw event must be held until its response has been screened.

    Everything is held unless it is known not to carry text (see
    :data:`_PASS_EVENT_TYPES`): a transcript, interpreter code, a hosted
    shell's output, or an event type this module has never heard of is held
    rather than delivered live on the assumption that it is harmless.
    """
    if kind in _TEXT_EVENT_TYPES:
        return True
    if kind in _PASS_EVENT_TYPES:
        return False
    if kind in ("response.output_item.added", "response.output_item.done"):
        item = getattr(event.data, "item", None)
        return getattr(item, "type", None) not in _PASS_ITEM_TYPES
    return True


def _event_text(event: Any, kind: str) -> list[Any]:
    data = event.data
    if kind not in _TEXT_EVENT_TYPES and kind not in (
        "response.output_item.added",
        "response.output_item.done",
    ):
        # An event held because it is not known to be safe: its text may be in
        # any field, so the whole event is screened.
        return [data]
    found: list[Any] = []
    for attr in ("delta", "text", "refusal"):
        value = getattr(data, attr, None)
        if isinstance(value, str) and value:
            found.append(value)
    for attr in ("item", "part"):
        value = getattr(data, attr, None)
        if value is not None:
            found.append(value)
    return found


def _response_output(event: Any) -> list[Any]:
    """The output items of a response-end event that are the model's own text.

    Only ``response.output``: the response object also echoes the request (the
    instructions, the tool definitions), which is not output. Requests to run a
    client-side tool are left to the tool seam, as their events are.
    """
    response = getattr(getattr(event, "data", None), "response", None)
    output = getattr(response, "output", None)
    if not isinstance(output, (list, tuple)):
        return []
    return [item for item in output if _item_type(item) not in _PASS_ITEM_TYPES]


def _run_item_text(event: Any) -> list[Any]:
    """What a run-item event says, if it is model output (see ``_PASS_RUN_ITEM_NAMES``)."""
    if getattr(event, "type", None) != "run_item_stream_event":
        return []
    if getattr(event, "name", None) in _PASS_RUN_ITEM_NAMES:
        return []
    item = getattr(event, "item", None)
    raw = getattr(item, "raw_item", item)
    return [] if raw is None else [raw]


class _HeldResponse:
    """The text events of one model response, held until it has been screened.

    Screening needs the response's text *assembled*: a provider's
    ``...done`` event carries the full text, but a response that fails or is
    cut short never sends one, and then all there is to judge are the deltas.
    Scanned one by one, ``"TOP"`` and ``"SECRET"`` both pass a rule against
    ``TOPSECRET``. So the deltas are joined here, per output item and content
    part, whatever else the stream goes on to say.
    """

    def __init__(self) -> None:
        self.events: list[Any] = []
        self._texts: list[Any] = []
        self._deltas: dict[tuple[Any, ...], list[str]] = {}

    def __bool__(self) -> bool:
        return bool(self.events)

    def add(self, event: Any, kind: str) -> None:
        self.events.append(event)
        self._texts.extend(_event_text(event, kind))
        delta = getattr(event.data, "delta", None)
        if isinstance(delta, str) and delta:
            data = event.data
            part = (
                kind,
                getattr(data, "item_id", None),
                getattr(data, "output_index", None),
                getattr(data, "content_index", None),
            )
            self._deltas.setdefault(part, []).append(delta)

    def screenable(self) -> list[Any]:
        """Everything to screen: each part's deltas joined, then the raw texts."""
        return ["".join(pieces) for pieces in self._deltas.values()] + self._texts


class GovernedStream:
    """A ``RunResultStreaming`` whose text events are released only once screened.

    Iterate it exactly like ``result.stream_events()``. Each model response's
    text-bearing raw events (``response.output_text.delta`` and friends, and the
    message / reasoning output items) are held until that response completes,
    then screened with ``gate.scan_output`` together with the output the
    completion event itself carries; clean, they are released in order,
    followed by the completion event. Flagged, the run is cancelled, nothing of
    that response is delivered, and :class:`SecurityBlockedError` is raised to
    the consumer. A message or reasoning run item with no screened completion
    event behind it (a model that streams no raw events) is screened on its own
    before it is delivered.

    What passes through as it arrives is an allow-list: run lifecycle events,
    tool-call progress, a function call's argument fragments, and the SDK's own
    run-item and agent-update events. Any other raw event -- an audio
    transcript, code-interpreter code, a hosted shell's output, or a type a
    newer SDK introduces -- is held and screened with the response. Binary
    media (audio and image deltas) is not text and is not screened.

    The latency cost is one model response: text arrives in a burst when the
    response is complete rather than token by token.

    Attributes:
        result: The underlying ``RunResultStreaming`` (``final_output``,
            ``interruptions``, ``to_state()`` once the stream has finished).
        threats: Everything flagged so far -- populated under a report-only gate
            too, where flagged text is still released.
    """

    def __init__(
        self,
        result: Any,
        gate: GovernanceGate,
        *,
        observer: Any = None,
        on_finish: Callable[[], Any] | None = None,
        on_error: Callable[[BaseException], Any] | None = None,
    ) -> None:
        self.result = result
        self.gate = gate
        self.observer = observer
        self.threats: list[str] = []
        self._on_finish = on_finish
        self._on_error = on_error

    def __aiter__(self) -> AsyncIterator[Any]:
        return self.stream_events()

    def _scan(self, texts: list[Any]) -> None:
        # Runs in a worker thread: it must touch no asyncio state.
        with traced(self.observer, self.gate.agent_id, _OP_STREAM):
            found = self.gate.scan_output(texts)
            if not found:
                return
            self.threats.extend(found)
            if self.gate.block_on_violation:
                raise SecurityBlockedError(
                    f"Streamed output blocked by security controls [{self.gate.agent_id}]",
                    found,
                )

    async def _screen(self, texts: list[Any]) -> None:
        """Screen one response's held text; cancel the run and raise if flagged."""
        try:
            await asyncio.to_thread(self._scan, texts)
        except SecurityBlockedError:
            cancel = getattr(self.result, "cancel", None)
            if callable(cancel):
                cancel()
            raise

    async def stream_events(self) -> AsyncIterator[Any]:
        """The governed event stream."""
        held = _HeldResponse()
        # Whether the run items now arriving belong to a response whose end
        # event -- which repeats the whole output -- has been screened.
        covered = False
        try:
            async for event in self.result.stream_events():
                kind = _raw_type(event)
                if kind in _RESPONSE_END_TYPES:
                    # The end event carries the complete output itself, and is
                    # all there is from a provider that streams nothing else:
                    # it is screened whether or not any text event was held.
                    await self._screen(held.screenable() + _response_output(event))
                    for released in held.events:
                        yield released
                    held = _HeldResponse()
                    covered = True
                    yield event
                    continue
                if kind is not None:
                    covered = False  # the next response has begun
                    if _is_text_event(event, kind):
                        held.add(event, kind)
                        continue
                    yield event
                    continue
                if held:
                    # A run item for a response whose end event never came: the
                    # response is over, so screen what it said before moving on.
                    await self._screen(held.screenable())
                    for released in held.events:
                        yield released
                    held = _HeldResponse()
                if not covered:
                    # No screened end event stands behind this item (a model
                    # that does not stream raw events at all): judge it here.
                    texts = _run_item_text(event)
                    if texts:
                        await self._screen(texts)
                yield event
            if held:
                await self._screen(held.screenable())
                for released in held.events:
                    yield released
        except BaseException as exc:
            if isinstance(exc, (GeneratorExit, asyncio.CancelledError)):
                # The consumer stopped reading: stop the run too, or it keeps
                # calling the model (and tools) for an answer nobody will see.
                cancel = getattr(self.result, "cancel", None)
                if callable(cancel):
                    cancel()
            if self._on_error is not None:
                self._on_error(exc)
            raise
        if self._on_finish is not None:
            self._on_finish()


def govern_stream(
    result: Any,
    *,
    gate: GovernanceGate | None = None,
    firewall: Firewall | None = None,
    defense: AdversarialDefense | None = None,
    policy_enforcer: PolicyEnforcer | None = None,
    block_on_violation: bool = True,
    agent_id: str = "agent",
    tool_policy: ToolPolicy | None = None,
    trusted_roles: Iterable[str] = (),
    max_scan_seconds: float | None = DEFAULT_MAX_SCAN_SECONDS,
    observer: AgentObserver | None = None,
) -> GovernedStream:
    """Gate a ``Runner.run_streamed`` result so blocked text is never delivered::

        stream = govern_stream(Runner.run_streamed(agent, text), firewall=fw)
        async for event in stream:
            ...                      # SecurityBlockedError if a response is flagged

    See :class:`GovernedStream`. Only the output firewall applies here --
    ``defense``, ``policy_enforcer`` and ``tool_policy`` are accepted for a
    uniform signature and govern nothing on this seam; pair it with
    :func:`governance_run_hooks` and :func:`govern_tools` for the rest.
    """
    resolved = build_gate(
        gate=gate,
        firewall=firewall,
        defense=defense,
        policy_enforcer=policy_enforcer,
        block_on_violation=block_on_violation,
        agent_id=agent_id,
        tool_policy=tool_policy,
        trusted_roles=trusted_roles,
        max_scan_seconds=max_scan_seconds,
        observer=observer,
    )
    return GovernedStream(result, resolved, observer=observer)


def find_security_block(exc: BaseException | None) -> SecurityBlockedError | None:
    """The :class:`SecurityBlockedError` behind an exception the SDK raised, if any.

    The SDK wraps an exception raised from a *function tool's* hooks in
    ``agents.UserError("Error running tool ...")``: the run still aborts, but
    the error the caller catches is the SDK's, with ours as its ``__cause__``.
    This walks the cause / context chain so the threats stay reachable::

        try:
            await Runner.run(agent, text, hooks=governance_run_hooks(...))
        except Exception as exc:
            if (blocked := find_security_block(exc)) is not None:
                print(blocked.threats)
    """
    seen: set[int] = set()
    while exc is not None and id(exc) not in seen:
        if isinstance(exc, SecurityBlockedError):
            return exc
        seen.add(id(exc))
        exc = exc.__cause__ or exc.__context__
    return None


# -- run-boundary guardrails ------------------------------------------------------


def governance_guardrails(
    *,
    gate: GovernanceGate | None = None,
    firewall: Firewall | None = None,
    defense: AdversarialDefense | None = None,
    policy_enforcer: PolicyEnforcer | None = None,
    agent_id: str = "agent",
    screen_output: bool = True,
    block_on_violation: bool | None = None,
    tool_policy: ToolPolicy | None = None,
    trusted_roles: Iterable[str] = (),
    max_scan_seconds: float | None = DEFAULT_MAX_SCAN_SECONDS,
    observer: AgentObserver | None = None,
) -> dict[str, Any]:
    """Build OpenAI Agents input/output guardrails applying ADAPT-Agent governance.

    A guardrail function returns ``GuardrailFunctionOutput(output_info,
    tripwire_triggered)``; a tripped input guardrail makes the SDK raise
    ``InputGuardrailTripwireTriggered`` (``OutputGuardrailTripwireTriggered`` on
    the way out) and abort the run. That is the framework's own refusal path.
    ``output_info`` carries the threat list, so a caught tripwire can report
    *what* matched: ``exc.guardrail_result.output.output_info["threats"]``.

    Args:
        gate: A pre-built gate to share across agents; otherwise built from the
            controls below.
        firewall: Screens the agent input and final output.
        defense: Adversarial analysis of the input.
        policy_enforcer: Evaluated against the input *and the run's runtime
            context* (``Runner.run(..., context=...)``): ``state['messages']``
            is the run input, and every context key is merged in.
        agent_id: Recorded in ``output_info`` so a tripwire names the agent.
        screen_output: Also register an output guardrail.
        block_on_violation: ``False`` is report-only -- the tripwire never
            trips and the threats are still in ``output_info``. Unset, every
            threat trips it, whatever a supplied gate's own setting.
        tool_policy: Accepted for a uniform signature; guardrails see no tool
            call (use :func:`govern_tools`).
        observer: One span per guardrail run.

    Note:
        Input guardrails run for the *starting* agent of a run only. An agent
        reachable by handoff needs :func:`governance_run_hooks`, or its input
        governance silently never runs.

    Returns:
        A dict of ``Agent(...)`` kwargs: ``input_guardrails`` and (when
        ``screen_output``) ``output_guardrails``.

    Raises:
        ImportError: If ``openai-agents`` is not installed -- unlike the other
            integrations this one must build real ``InputGuardrail`` objects.
    """
    agents = optional_import("agents", "openai-agents", "governance_guardrails")

    # Scanning must not raise here: the SDK's tripwire is the refusal mechanism,
    # so the gate reports threats and the guardrail converts them.
    resolved = build_gate(
        gate=gate,
        firewall=firewall,
        defense=defense,
        policy_enforcer=policy_enforcer,
        block_on_violation=False,
        agent_id=agent_id,
        tool_policy=tool_policy,
        trusted_roles=trusted_roles,
        max_scan_seconds=max_scan_seconds,
        observer=observer,
    )
    trips = block_on_violation is not False

    async def adapt_input_guardrail(context: Any, agent: Any, agent_input: Any) -> Any:
        with traced(observer, resolved.agent_id, _OP_MODEL_INPUT):
            threats = resolved.scan_input(agent_input)
            # The runtime context must be merged in: a rule gating on
            # `state['trust_score']` reads what the caller passed to
            # `Runner.run(..., context=...)`, not the agent input.
            state = as_state(agent_input, **context_state(context))
            threats.extend(f"policy:{n}" for n in resolved.policy_violations(state))
        return agents.GuardrailFunctionOutput(
            output_info={"agent_id": resolved.agent_id, "threats": threats},
            tripwire_triggered=bool(threats) and trips,
        )

    guardrails: dict[str, Any] = {
        "input_guardrails": [agents.InputGuardrail(adapt_input_guardrail, name=_GUARDRAIL_NAME)]
    }

    if screen_output:

        async def adapt_output_guardrail(context: Any, agent: Any, agent_output: Any) -> Any:
            with traced(observer, resolved.agent_id, _OP_MODEL_OUTPUT):
                threats = resolved.scan_output(agent_output)
            return agents.GuardrailFunctionOutput(
                output_info={"agent_id": resolved.agent_id, "threats": threats},
                tripwire_triggered=bool(threats) and trips,
            )

        guardrails["output_guardrails"] = [
            agents.OutputGuardrail(adapt_output_guardrail, name=_GUARDRAIL_NAME)
        ]

    return guardrails


__all__ = [
    "GovernedStream",
    "find_security_block",
    "govern_stream",
    "govern_tools",
    "governance_agent_hooks",
    "governance_guardrails",
    "governance_model_input_filter",
    "governance_run_hooks",
    "governance_tool_guardrails",
]
