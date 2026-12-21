"""The turn loop: model call, tool calls, the gate at every crossing.

One run, in order::

    start an invoke_agent trace
    the history's taint: a session's (or a sub-agent's parent's), carried; else
                                                judged from what it holds
    before_run hooks                            may replace the input
    gate.review_input(history + input)          blocked -> SecurityBlockedError; nothing runs
    messages = few_shot + history + [user(input)]
    the agent's instructions(run context)       their text: gate.review_input; blocked ->
                                                SecurityBlockedError; passed -> added to the
                                                end of this run's system prompt
    each context provider's before_run(context) the same, in order; an untrusted
                                                provider's text, passed -> the run is tainted
    (MCP servers: connect, list each server's tools once, and
     gate.review_input(each tool's name, description and schema); blocked -> left out;
     passed -> offered, with the agent's own description for it if it has one)
    each turn:
        (before each model call, a summary's included: budget spent -> stop)
        (Summarize policy, once the conversation is long enough: the model
         summarises it; gate.review_input(summary, state), and when streamed
         or logged gate.review_output(summary); passed -> the conversation
         becomes one user message holding the summary)
        before_model hooks                       may answer in place of the model
        around_model hooks, wrapping:            may time, retry, cache or cut it short
            response = model.respond(messages, tools, system, **settings)
                                                 transient error -> retried (retry=), then
                                                 each of the fallbacks= in turn
        after_model hooks                        may replace the response
        add its tokens and cost to the run's spend
        append the response verbatim
        act on its stop reason
        (streamed or logged: screen the turn's text with gate.review_output, then emit it)
        (typed output, a final_result call: gate.review_output(its JSON text), and
         only then is it read into the output type and validated (validators may
         take the run context); the turn's other calls are answered without
         running; rejected -> an error result answering the call, and the model
         tries again, up to output_retries times)
        (budget spent -> answer every call as not run; stop)
        run each tool call (below); append one user message holding every result, in order
        (a call waits, for approval under approve=DEFER or for a deferred tool's
         result -> the turn's other calls are answered; the run pauses, its
         state kept apart from the history, with stop_reason "awaiting_approval")
        (checkpoints=: before each model call after the first, put the run's
         state in the store; every call in the history has its answer there)
    (MCP connections close, however the turns ended)
    gate.review_output(final text)               blocked -> SecurityBlockedError
                                                 (a typed answer was screened already)
    (streamed: emit the final text only now)
    each context provider's after_run, then      given copies of the public result; one
    the after_run hooks                          that raises ends the run with its error
                                                 (not for a paused run: once, when a
                                                 resume finishes it)
    (logged: append the public record, or an error record if the run raised)

and for each tool call, inside an ``execute_tool`` span::

    unknown tool                                    -> error result; not run
    before_tool hooks                               may replace the arguments
    arguments that fail the schema                  -> error result; not run
    gate.check_tool_call                            ask -> the approver, or block
                                                    (approve=DEFER: the call waits)
    a deferred tool                                 -> the call waits for its result
    blocked                                         -> error result carrying decision.reason
    a composition's control tool                    (transfer_to_<agent>, exit_loop: see
                                                    adapt_agent.harness.control) handled
                                                    here, never run; a transfer ends the
                                                    run, its turn's later calls answered
                                                    as not run
    around_tool hooks, wrapping:                    may time, retry, cache or cut it short
        run the tool with its timeout               (a RunContext parameter gets the run's
                                                    context); exception -> error result
                                                    (an agent tool: a nested run of its agent,
                                                    starting from this run's taint and
                                                    spending against this run's budget; its
                                                    output is the value; not finished ->
                                                    error result; paused -> the call
                                                    waits, the child's paused run
                                                    held with it, and on resume the
                                                    child carries on and its output
                                                    goes on from here)
    after_tool hooks                                may replace the value
    gate.check_tool_result                          blocked -> "[withheld by ADAPT-Agent: ...]"
    an untrusted tool's result, passed              -> the run is tainted (before any
                                                    later call is checked); an agent
                                                    tool's answer, passed -> the run takes
                                                    on what its agent's run read

Calls to ``parallel_safe`` tools that come one after another run as a group:
their tools overlap, but everything up to and including the approval still
runs one call at a time, in call order. A call to an untrusted tool ends its
group, so the calls after it are checked with its taint (see
:mod:`~adapt_agent.harness.taint`).

The order is fixed. The gate is not a hook: user code cannot reorder or skip
it, and every hook runs before the check it sits beside, so the gate always
sees what will run and what the model will see. The around-hooks' ``call_next``
takes no arguments, so a wrapper cannot change what is sent or what runs. A
:class:`~adapt_agent.exceptions.SecurityBlockedError` raised inside a tool is
never turned into a tool result; it ends the run.

A resumed run (see :mod:`~adapt_agent.harness.resume`) takes up the state it
was paused or checkpointed with, screens the restored history with
``gate.review_input``, and answers the calls it was waiting on, in call order,
before its next model call: an approved call through ``gate.check_tool_call``
again, a deferred call's result through the ``after_tool`` hooks and
``gate.check_tool_result``. It sends no new input, so the ``before_run`` hooks
do not run again; the instructions and the context providers' text are
fetched, and screened, again, as the system prompt is not kept in a
checkpoint. Where the agent keeps checkpoints, the resume first takes the
checkpoint up in its store, once, before anything runs (see
:func:`~adapt_agent.harness.resume.claim`). A streamed resume yields the same
screened events as a streamed run.
"""

from __future__ import annotations

import asyncio
import contextlib
import copy
import dataclasses
import inspect
import logging
import time
import uuid
from collections.abc import AsyncGenerator, Awaitable, Callable, Coroutine, Mapping, Sequence
from typing import TYPE_CHECKING, Any, TypeVar

from adapt_agent.core.governance import ALLOW, ASK, BLOCK, GovernanceGate, ToolDecision
from adapt_agent.core.messages import (
    TRUNCATED_STOP_REASONS,
    Block,
    Message,
    ModelResponse,
    TextBlock,
    ToolResultBlock,
    ToolUseBlock,
)
from adapt_agent.exceptions import SecurityBlockedError
from adapt_agent.harness._redaction import hide_call, hide_text, public_messages
from adapt_agent.harness.budget import Budget, Spend, require_price
from adapt_agent.harness.context import (
    CONTINUE,
    SUMMARY_FRAME,
    estimate_tokens,
    summarizer,
    summary_request,
    summary_text,
)
from adapt_agent.harness.context_providers import overrides
from adapt_agent.harness.control import EXIT_ACCEPTED, TRANSFERRED, ControlTool
from adapt_agent.harness.events import (
    Event,
    RunFinished,
    Summarized,
    TextEvent,
    TextWithheld,
    ToolFinished,
    ToolStarted,
)
from adapt_agent.harness.hooks import (
    POINTS,
    HookContext,
    ModelRequest,
    for_tool,
    hooks_at,
    run_after_model,
    run_after_run,
    run_after_tool,
    run_around_model,
    run_around_tool,
    run_before_model,
    run_before_run,
    run_before_tool,
)
from adapt_agent.harness.mcp import PREFIX as MCP_PREFIX
from adapt_agent.harness.mcp import connections as mcp_connections
from adapt_agent.harness.mcp import open_toolsets
from adapt_agent.harness.output import (
    ACCEPTED,
    FINAL_RESULT,
    NUDGE,
    REJECTED,
    RetryOutput,
    answer_text,
    output_schema,
    run_validators,
)
from adapt_agent.harness.result import APPROVAL, DEFERRED, GateVerdict, RunResult, Summary
from adapt_agent.harness.resume import (
    AWAITING_APPROVAL,
    CLAIMED,
    DEFER,
    NESTED,
    Checkpoint,
    Origin,
    Paused,
    State,
    Waiting,
    check_agent,
    check_answers,
    checkpoint_key,
    claim,
    to_record,
    with_spend,
)
from adapt_agent.harness.run_context import RunContext
from adapt_agent.harness.runlog import error_record
from adapt_agent.harness.stores import json_copy
from adapt_agent.harness.subagents import (
    MAX_DEPTH,
    AgentTool,
    ParentRun,
    SubAgentStopped,
    models_below,
    reads_untrusted,
)
from adapt_agent.harness.subagents import answer as sub_answer
from adapt_agent.harness.taint import Carried, Taint, from_history
from adapt_agent.harness.tools import Tool, render_result
from adapt_agent.integrations._common import end_trace_error, error_summary, gate_view
from adapt_agent.optimization.extractors import ToolCall, Trajectory
from adapt_agent.optimization.pricing import usage_cost
from adapt_agent.optimization.providers import ModelProvider, TokenUsage, TruncatedResponseError
from adapt_agent.optimization.retry import RetryPolicy

if TYPE_CHECKING:
    from adapt_agent.harness.agent import Agent

logger = logging.getLogger(__name__)

_T = TypeVar("_T")

#: What the model is shown in place of a result the gate withheld. ``{tool}``
#: is the tool's name and ``{threats}`` the gate's threat labels -- never any of
#: the result itself.
WITHHELD = "[withheld by ADAPT-Agent: the result of {tool!r} was flagged: {threats}]"

#: The trace operation for one run.
OPERATION = "harness.run"

_TIMEOUTS = (asyncio.TimeoutError, TimeoutError)


class _DeadlineReached(Exception):
    """The run's time limit cut off what was running (see ``_Run._by_deadline``)."""


class _BudgetReached(Exception):
    """The run's budget was spent before a model call (see ``_Run._call_model``)."""


class _SubAgentPaused(Exception):
    """A sub-agent's run paused: its call waits in this run (see
    ``_Run._sub_answer``). The paused run is kept by the call, so the call
    waits whatever an ``around_tool`` hook makes of this."""


class _WrapperFailed(Exception):
    """An ``around_tool`` hook raised an error of its own, not the tool's: it
    ends the run, rather than reaching the model as the tool's failure."""

    def __init__(self, error: Exception):
        super().__init__(str(error))
        self.error = error


#: Without ``retry=``: one try per provider. Its classifier still says which
#: errors move on to a fallback.
_ONE_TRY = RetryPolicy(attempts=1)


@dataclasses.dataclass(frozen=True)
class _Link:
    """One provider in the chain a model call goes down: the agent's own,
    then each fallback."""

    provider: ModelProvider
    settings: dict[str, Any]
    #: The model it is asked for.
    model: str


#: ``gen_ai.provider.name`` for each built-in provider the GenAI semantic
#: conventions name; a chat span for any other leaves it out.
_GENAI_PROVIDERS = {
    "anthropic": "anthropic",
    "openai": "openai",
    "openai_responses": "openai",
    "azure_openai": "azure.ai.openai",
    "gemini": "gcp.gemini",
    "bedrock": "aws.bedrock",
    "groq": "groq",
    "mistral": "mistral_ai",
    "cohere": "cohere",
}

_LIMIT_REASONS = {
    "max_tool_calls": "the run's tool-call limit was reached",
    "timeout": "the run's time limit was reached",
    "budget": "the run's budget was spent",
    "handoff": "the conversation was handed to another agent",
}

#: Why a call made beside a typed answer (in the same turn) is not run.
_BESIDE_THE_ANSWER = f"it was made in the same turn as the answer given through {FINAL_RESULT}"
#: The answer to a further ``final_result`` call in the same turn as the first.
_UNUSED_ANSWER = f"Only the first {FINAL_RESULT} call in a turn is read; this one was not."
#: The answer to a call that would wait, but has no id of its own to be answered by.
_NO_ID = (
    "Tool call {tool!r} was not run: it has no id of its own, so no decision or "
    "result could name it."
)
#: The answer to a deferred tool's call in a nested run that cannot pause,
#: because the run above cannot pause for it (see _Run._can_pause).
_NOT_DEFERRED = (
    "Tool call {tool!r} was not run: it is a deferred tool, and a sub-agent's run "
    "cannot wait for its result."
)
#: The answer to an agent tool's call whose sub-agent's run paused, when the
#: call has no id of its own to name the sub-agent's waiting calls under.
_NO_ID_BELOW = (
    "Tool {tool!r} (a sub-agent) stopped before finishing: its call has no id of its own, "
    "so no decision or result could name the calls it waits on."
)
#: The answer to a ``final_result`` call whose validators ran out the run's time.
_UNCHECKED_ANSWER = (
    f"The answer was not accepted: {_LIMIT_REASONS['timeout']} before it was checked."
)

#: A handled call: the result block, the value for the trajectory, the call as
#: it ran, and whether it ran (the gate passed its arguments and the tool was
#: called) or was answered without running.
_Outcome = tuple[ToolResultBlock, Any, ToolUseBlock, bool]


class _NoSpan:
    """Stands in for an observer's tool span when there is no observer."""

    def record(self, decision: Any, phase: str = "call") -> None:
        pass


#: Stop reasons whose final turn's text has not been emitted yet when the
#: turns end: the run ends on that turn. Every other way of ending (a limit, a
#: pause) returns text an earlier turn already emitted.
_ENDS_ON_ITS_TEXT = frozenset({"end_turn", "stop_sequence", "refusal", "invalid_output"})

_DONE = object()


async def run(
    agent: Agent,
    input_data: Any,
    history: Sequence[Message],
    *,
    sync_model: bool,
    deps: Any = None,
    taint: Carried | None = None,
    state: dict[str, Any] | None = None,
    origin: Origin | None = None,
) -> RunResult:
    """Run ``agent`` once. ``sync_model`` calls ``respond`` on a worker thread
    instead of ``arespond`` (see :meth:`Agent.run <adapt_agent.harness.Agent.run>`).
    ``deps`` are the caller's dependencies (see :mod:`~adapt_agent.harness.run_context`).
    ``taint`` is the taint ``history`` carries, when that is known (a session's);
    ``None`` judges it from what the history holds (see :mod:`~adapt_agent.harness.taint`).
    ``state`` is the run's state, by reference (a session's working copy of its
    own); ``None`` starts from an empty one. ``origin``, for a session's run,
    is the session as it stood (see :class:`~adapt_agent.harness.resume.Origin`):
    every checkpoint the run writes carries it."""
    return await _Run(
        agent, sync_model, deps=deps, taint=taint, state=state, origin=origin
    ).execute(input_data, history)


async def stream(
    agent: Agent,
    input_data: Any,
    history: Sequence[Message],
    *,
    keep: Callable[[RunResult], object] | None = None,
    deps: Any = None,
    taint: Carried | None = None,
    state: dict[str, Any] | None = None,
    origin: Origin | None = None,
) -> AsyncGenerator[Event, None]:
    """Run ``agent`` once, yielding events as it goes (see
    :mod:`adapt_agent.harness.events`). Leaving the loop early cancels the run.

    :class:`RunFinished` carries the result without what the gate kept from
    view (see :meth:`_Run.public`). ``keep``, if given, is called with the full
    result, the replay record, just before it is yielded: a session keeps that.
    ``taint``, ``state`` and ``origin`` are as for :func:`run`.
    """
    queue: asyncio.Queue[Any] = asyncio.Queue()
    run = _Run(
        agent,
        sync_model=False,
        emit=queue.put_nowait,
        deps=deps,
        taint=taint,
        state=state,
        origin=origin,
    )
    # Closed here: left to the garbage collector, the run would carry on.
    async with contextlib.aclosing(
        stream_events(run, queue, run.execute(input_data, history), keep)
    ) as events:
        async for event in events:
            yield event


async def stream_events(
    run: _Run,
    queue: asyncio.Queue[Any],
    work: Coroutine[Any, Any, RunResult],
    keep: Callable[[RunResult], object] | None,
) -> AsyncGenerator[Event, None]:
    """Run ``work`` (``run``'s execute, emitting to ``queue``) and yield its
    events as they come, then :class:`RunFinished` with the result as a stream
    shows it (see :meth:`_Run.public`). ``keep`` is as for :func:`stream`.
    Leaving early cancels the run."""
    task = asyncio.ensure_future(work)
    task.add_done_callback(lambda _: queue.put_nowait(_DONE))
    try:
        while (item := await queue.get()) is not _DONE:
            yield item
        result = task.result()  # raises the run's own error, if it failed
        if keep is not None:
            keep(result)
        yield RunFinished(run.public(result))
    finally:
        if not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task


async def resume(
    agent: Agent,
    state: Any,
    *,
    decisions: Mapping[str, Any] | None,
    results: Mapping[str, Any] | None,
    sync_model: bool,
    deps: Any = None,
    run_state: dict[str, Any] | None = None,
    origin: Origin | None = None,
    parent: ParentRun | None = None,
) -> RunResult:
    """Carry on the run ``state`` holds: a paused :class:`RunResult`, a
    :class:`~adapt_agent.harness.resume.Checkpoint` or a checkpoint record
    (see :mod:`adapt_agent.harness.resume`).

    ``parent`` is given to carry on a nested run (a sub-agent's) under the run
    above it, as it was started: what it takes from that run (see
    :class:`~adapt_agent.harness.subagents.ParentRun`), now. A nested run's
    state is held in the checkpoint of the run above, which was taken up
    when that run was resumed, so it is not taken up again.

    Everything is checked before anything runs: the agent must be the one that
    ran it, and ``decisions`` and ``results`` must answer exactly the calls it
    is waiting on (``ValueError`` otherwise). Where the agent keeps
    checkpoints, the resume then takes the state up in its store, once (see
    :func:`take_up`).

    The run carries on with the state (``RunContext.state``) it was paused or
    checkpointed with, or with ``run_state``, by reference, when given: a
    session's working copy of its own state, which it took on when the run
    paused (see :meth:`Session.resume <adapt_agent.harness.session.Session.resume>`).
    ``origin`` is as for :func:`run`.

    A paused result a stream yielded is resumed from the agent's checkpoint
    store, and its run's result is returned as a stream yields one: without
    what the gate kept from view (see :meth:`_Run.public`).
    """
    resuming = await take_up(agent, state, decisions, results, run_state, origin, parent)
    run = resumed(agent, resuming, sync_model, None, deps, run_state, origin, parent)
    result = await run.execute(None, ())
    if isinstance(state, RunResult) and state.checkpoint is None:
        # A stream's copy, without what the gate kept from view: its run goes
        # on as the stream would have shown it.
        return run.public(result)
    return result


async def stream_resume(
    agent: Agent,
    state: Any,
    *,
    decisions: Mapping[str, Any] | None,
    results: Mapping[str, Any] | None,
    keep: Callable[[RunResult], object] | None = None,
    deps: Any = None,
    run_state: dict[str, Any] | None = None,
    origin: Origin | None = None,
) -> AsyncGenerator[Event, None]:
    """Carry on the run ``state`` holds, as :func:`resume` does, yielding its
    events as :func:`stream` does: the calls it waited on as they are
    answered, then its turns, then :class:`RunFinished` with the result as a
    stream shows it, whatever ``state`` was (see :meth:`_Run.public`).

    Everything :func:`resume` checks is checked, and the state taken up,
    before the first event; a refusal raises from the loop with nothing run.
    ``keep`` is as for :func:`stream`; the rest as for :func:`resume`.
    """
    resuming = await take_up(agent, state, decisions, results, run_state, origin)
    queue: asyncio.Queue[Any] = asyncio.Queue()
    run = resumed(agent, resuming, False, queue.put_nowait, deps, run_state, origin)
    async with contextlib.aclosing(
        stream_events(run, queue, run.execute(None, ()), keep)
    ) as events:
        async for event in events:
            yield event


async def take_up(
    agent: Agent,
    state: Any,
    decisions: Mapping[str, Any] | None,
    results: Mapping[str, Any] | None,
    run_state: dict[str, Any] | None,
    origin: Origin | None,
    parent: ParentRun | None = None,
) -> _Resuming:
    """What a resume starts from, once everything is checked: the checkpoint
    ``state`` names, run by this agent, with ``decisions`` and ``results``
    answering exactly the calls it waits on.

    Where the agent keeps checkpoints, the checkpoint is then taken up in its
    store before any call is answered (see
    :func:`~adapt_agent.harness.resume.claim`): the store must still keep it,
    and keeps it marked as taken up from then on, so the same state is never
    resumed twice. A state resumed without a store is the caller's to resume
    once. A nested run (``parent`` given) is never taken up: it keeps no
    checkpoints, and the run above, whose checkpoint holds its state, was
    taken up when it was resumed.
    """
    checkpoint = await checkpoint_of(agent, state)
    restored = checkpoint.state()
    check_agent(agent, restored)
    decided, given, below = check_answers(restored, decisions, results)
    record = checkpoint.to_record()
    store = agent.checkpoints if parent is None else None
    if store is not None:
        digest = None if origin is None else origin.digest
        record = await asyncio.to_thread(claim, store, record, origin=digest, state=run_state)
    return _Resuming(restored, record, decided, given, below)


def resumed(
    agent: Agent,
    resuming: _Resuming,
    sync_model: bool,
    emit: Callable[[Event], None] | None,
    deps: Any,
    run_state: dict[str, Any] | None,
    origin: Origin | None,
    parent: ParentRun | None = None,
) -> _Run:
    """The run that carries on from ``resuming``, with its taint and its state
    (``run_state`` when given, by reference; else the checkpoint's), under
    ``parent`` for a nested run."""
    restored = resuming.state
    return _Run(
        agent,
        sync_model,
        emit=emit,
        deps=deps,
        parent=parent,
        taint=restored.taint,
        state=restored.state if run_state is None else run_state,
        resume=resuming,
        origin=origin,
    )


async def checkpoint_of(agent: Agent, state: Any) -> Checkpoint:
    """The checkpoint to resume from, for what was given to resume.

    A paused result carries its own. A copy without one (a stream's) is found
    in the agent's checkpoint store by its run id, and must still be the state
    the run paused with there: the same turn and the same waiting calls, not
    yet taken up by a resume.
    """
    if isinstance(state, Checkpoint):
        return state
    if isinstance(state, RunResult):
        if state.checkpoint is not None:
            if not isinstance(state.checkpoint, Checkpoint):
                raise ValueError(
                    f"run {state.run_id} is a composition's; resume it with the composition, "
                    "not an agent"
                )
            return state.checkpoint
        if state.stop_reason != AWAITING_APPROVAL:
            raise ValueError(
                f"run {state.run_id} ended with stop_reason={state.stop_reason!r}; only a "
                "paused run, or a checkpoint, can be resumed"
            )
        store = agent.checkpoints
        if store is None:
            raise ValueError(
                f"this copy of paused run {state.run_id} carries no checkpoint (a stream's copy "
                f"leaves it out), and agent {agent.name!r} has no checkpoint store to find it in"
            )
        record = await asyncio.to_thread(store.get, checkpoint_key(state.run_id))
        if record is None:
            raise ValueError(
                f"no checkpoint is kept for run {state.run_id}: it has finished, or has been "
                "resumed already"
            )
        found = Checkpoint(record)
        waiting = [(call.key, call.kind) for call in found.pending]
        if (
            found.run_id != state.run_id
            or found.turns != state.trajectory.steps
            or record.get(CLAIMED)
            or waiting != [(c.key, c.kind) for c in state.pending]
        ):
            raise ValueError(
                f"the checkpoint kept for run {state.run_id} is not the state it paused with: "
                "the run has been resumed, or has moved on, since"
            )
        return found
    if isinstance(state, Mapping):
        return Checkpoint(state)
    raise TypeError(
        "resume takes a paused RunResult, a Checkpoint or a checkpoint record, not "
        f"{type(state).__name__}"
    )


@dataclasses.dataclass
class _Resuming:
    """What a resumed run starts from: the state read back, the record it was
    read from, and the decisions and results given, by call id; and for each
    call that holds a sub-agent's paused run, by its id, the decisions and
    results for that run's calls, by key."""

    state: State
    record: dict[str, Any]
    decided: dict[str, bool]
    given: dict[str, Any]
    below: dict[str, tuple[dict[str, bool], dict[str, Any]]] = dataclasses.field(
        default_factory=dict
    )


class _Run:
    def __init__(
        self,
        agent: Agent,
        sync_model: bool,
        emit: Callable[[Event], None] | None = None,
        deps: Any = None,
        parent: ParentRun | None = None,
        taint: Carried | None = None,
        state: dict[str, Any] | None = None,
        resume: _Resuming | None = None,
        controls: Sequence[ControlTool] = (),
        origin: Origin | None = None,
    ):
        self.agent = agent
        #: The caller's dependencies: held by reference, given to tools, hooks
        #: and the instructions, and never recorded.
        self.deps = deps
        if state is None:
            state = {} if parent is None else parent.state
        #: The run's state (see RunContext.state): a session's working copy of
        #: its state, or for a sub-agent's run, its parent's; else an empty
        #: one. Held by reference, as the deps are, and never recorded; every
        #: check's state holds a copy of it (see _state).
        self.state = state
        self.provider = agent.provider
        self.sync_model = sync_model
        #: Where events go when the run is streamed; ``None`` otherwise.
        self.emit = emit
        #: For a sub-agent's run, what it takes from the run whose tool it is
        #: (see :mod:`adapt_agent.harness.subagents`); ``None`` at the top.
        self.parent = parent
        #: How deep the run is: 0 at the top, 1 for a sub-agent's run, and so on.
        self.depth = 0 if parent is None else parent.depth + 1
        #: The run log this run writes to, fixed when it starts.
        self.log = agent.run_log
        #: Whether the run's text is shown as it goes: to a stream's consumer,
        #: or to whoever reads the run log. Either way the output screen
        #: passes it first (see _show and _maybe_summarize).
        self.shown = emit is not None or self.log is not None
        self.observer = agent.observer
        if self.observer is None and parent is not None:
            self.observer = parent.observer  # one trace for the whole run
        # The hooks at each point: a point with none skips building what a
        # hook would be given.
        self.hooks = {point: hooks_at(agent.hooks, point) for point in POINTS}
        gate = agent.gate
        if parent is not None and gate is agent._default_gate:
            # A sub-agent given no gate runs under its parent's, never under none.
            gate = parent.gate
        #: The gate as given, before it is relabelled: a sub-agent of this run
        #: given no gate of its own uses it.
        self.base_gate = gate
        # A view relabels the verdicts with this agent's name. It is built as a
        # plain GovernanceGate, so a subclass (with its own checks) is used as is.
        self.gate = (
            gate_view(gate, agent_id=agent.name, observer=self.observer)
            if type(gate) is GovernanceGate
            else gate
        )
        #: The approver in force: the agent's own, or for a sub-agent left at
        #: ``approve=None``, its parent's (``approve=False`` keeps refusing).
        self.approver = agent.approver
        if self.approver is None and parent is not None and agent.approve is None:
            self.approver = parent.approver
        # The state a resumed run carries on from (see _restore); None for a new run.
        self._resuming = resume
        self.run_id = uuid.uuid4().hex if resume is None else resume.state.run_id
        #: Which stretch of the run this is: 0 for a new run, one more for each resume.
        self.stretch = 0 if resume is None else resume.state.stretch + 1
        #: The id of this stretch's trace: the run id, then for a resumed
        #: stretch the run id and the stretch's number.
        self.trace_id = self.run_id if not self.stretch else f"{self.run_id}-{self.stretch}"
        #: For a session's run, the session as it stood when this stretch
        #: started: each checkpoint carries it (see Origin), and the session
        #: is told the run's id, to find its checkpoint if the run raises.
        self.origin = origin
        if origin is not None:
            origin.run_id = self.run_id
        #: Whether a call the gate says needs approval waits for a person's
        #: decision, pausing the run: under ``approve=DEFER``, or for a child
        #: left at ``approve=None`` with no approver above it when the run
        #: above defers and can pause for it. Only a run that can pause waits
        #: (see _can_pause).
        self.defer = self._can_pause() and (
            agent.approve is DEFER
            or (
                parent is not None
                and parent.defer
                and agent.approve is None
                and self.approver is None
            )
        )
        #: Where the run keeps its checkpoints (``checkpoints=``): only a
        #: top-level run keeps any, since only it can be resumed; a child that
        #: pauses is kept in its parent's checkpoint.
        self.store = agent.checkpoints if parent is None else None
        offered = agent.run_tools()
        # Only what is offered: a call to any other name (a pooled tool not
        # switched on, say) is answered as a call to an unknown tool.
        self.tools: dict[str, Tool] = {t.name: t for t in offered}
        # The tools a composition offers its step (see adapt_agent.harness.control):
        # checked by the gate like any call, then handled here, never run.
        for control in controls:
            if control.name in self.tools:
                raise ValueError(
                    f"agent {agent.name!r} has a tool named {control.name!r}, the name of a "
                    "tool its composition offers it"
                )
            self.tools[control.name] = control
        self.specs = tuple(t.spec() for t in [*offered, *controls])
        #: The agent a transfer that passed the gate handed the conversation
        #: to; the run then ends with ``stop_reason="handoff"``.
        self.handed_to: str | None = None
        #: Whether an ``exit_loop`` call passed the gate: the loop the run is
        #: a round of runs no further round.
        self.exit_requested = False
        # The MCP servers this run connects to, and the descriptions it offers
        # in place of theirs, fixed when it starts.
        self.servers = agent.run_servers()
        self.mcp_descriptions = dict(agent.mcp_descriptions)
        # The tools the run may offer, as known before any server is reached.
        self.declared_tools = [*agent.run_tool_names(), *(c.name for c in controls)]
        self.system = agent.system_text()
        #: The context providers, fixed when the run starts.
        self.context_providers = agent.context_providers
        self.settings = agent.request_settings()
        self.messages: list[Message] = []
        self.calls: list[ToolCall] = []
        # The places in ``calls`` of the calls that did not run.
        self._unran: set[int] = set()
        self.decisions: list[GateVerdict] = []
        self.turns = 0
        self.processed = 0
        # A model in the settings is what each call asks for (request_settings
        # puts a tuned model_id there).
        self.model = self.settings.get("model") or agent.model_id or self.provider.model
        #: The model asked for; ``model`` becomes the one that answered.
        self.requested_model = self.model
        self.budget = agent.budget
        # Checked again here, not only when the agent was built: its model may
        # have been tuned to one with no known price since.
        require_price(self.budget, self.requested_model, agent=agent.name)
        for fallback in agent.fallbacks:
            require_price(self.budget, fallback.model, agent=agent.name)
        # The run's spend, kept in this one place. Every model call is added
        # (see _count) and the budget is checked against it before each model
        # call and before a reply's tools run. A sub-agent's run adds to its
        # parent's spend as it goes (its Spend's parent), so the budgets above
        # it count its calls too, however it ends.
        self.spend = Spend(parent=None if parent is None else parent.spend)
        #: The budgets of the runs above a sub-agent's run, each with the spend
        #: it is checked against: they bound this run as its own budget does.
        self.above: tuple[tuple[Spend, Budget], ...] = () if parent is None else parent.limits
        for _, limit in self.above:
            require_price(limit, self.requested_model, agent=agent.name)
            for fallback in agent.fallbacks:
                require_price(limit, fallback.model, agent=agent.name)
        # A sub-agent's calls are priced for this run's budget and those above
        # it, so a cost budget fails closed on a sub-agent's model as well.
        for each in (self.budget, *(above for _, above in self.above)):
            for model in models_below(offered):
                require_price(each, model, agent=agent.name)
        # The run's taint, kept in this one place, as its spend is: each
        # untrusted result the result check passes is recorded (see _run), and
        # every check's state reads it (see _state). A sub-agent's run starts
        # from this run's taint, and what it read is added here once the result
        # check passes its answer (see _sub_run and _absorb).
        self.taint = Taint()
        #: The taint the history carries, when known (a session's, or for a
        #: sub-agent's run, its parent's); see _carry.
        self.carried = taint
        # What each sub-agent call's runs have read, by the call (its id), until
        # the result check has passed or withheld the call's answer (see _run).
        self._read_below: dict[int, Taint] = {}
        #: The providers a model call tries, in order.
        self.chain = (
            _Link(self.provider, self.settings, self.requested_model),
            *(_Link(fb, agent.request_settings(fb), fb.model) for fb in agent.fallbacks),
        )
        #: The name of the provider that answered the last turn.
        self.answered_by = self.provider.name
        # The provider that answered the model call in progress, once one has.
        self._answered: ModelProvider | None = None
        #: Model calls a fallback answered.
        self.fallback_calls = 0
        # The provider calls made for the model call in progress, each with the
        # model that answered it, for pricing (see _count).
        self._made: list[tuple[str, TokenUsage | None]] = []
        self.deadline: float | None = None
        # Calls in the running group whose checks are done; policy rules count
        # them (see _state). Empty outside a group.
        self._pending: list[ToolCall] = []
        self._batch_failed = False
        # In a concurrent group: each verdict's call, by its place in the group
        # (ids can repeat, or be empty), to put the verdicts back in call order.
        self._places: dict[int, int] = {}
        self.summarize = summarizer(agent.context)
        self.summaries: list[Summary] = []
        self._summary_failed = False
        # Leading messages a summary never replaces: the agent's examples.
        self._kept = 0
        # The last turn's reported size (input plus output tokens).
        self._reported = 0
        #: How a typed answer is asked for and read, for an agent with an
        #: output type (see :mod:`adapt_agent.harness.output`); else ``None``.
        self.typed = output_schema(agent.output_type) if agent.output_type is not None else None
        if self.typed is not None:
            self.specs += (self.typed.spec(),)  # offered, but never run as a user tool
        self.validators = agent.output_validators
        self.retries = agent.output_retries
        #: The accepted typed answer.
        self.data: Any = None
        self._output_failures = 0
        self._nudged = False
        # The run's output went through the output check in the loop: a typed
        # answer is screened before it is read, so it is not screened twice.
        self._output_screened = False
        # The last text the model wrote, and the paused turns resumed so far.
        self._last_text = ""
        self._pauses = 0
        # This turn's calls that wait (see _wait), and their ids.
        self._waiting: list[Waiting] = []
        self._waiting_ids: set[str] = set()
        # The turn the run paused in, or, resumed, is answering first.
        self._paused: Paused | None = None
        # On resume, the decisions and results given, by call id; and for a
        # call that holds a sub-agent's paused run, those for its calls.
        self._decided: dict[str, bool] = {}
        self._given: dict[str, Any] = {}
        self._answers_below: dict[str, tuple[dict[str, bool], dict[str, Any]]] = {}
        # The paused run of each sub-agent call whose run paused, by the call
        # (its id), until the call is held as waiting (see _sub_answer and _ran).
        self._paused_below: dict[int, Checkpoint] = {}
        # The last checkpoint record put in the store (or carried on from): a
        # run that raises puts it again, with its spend brought up to date.
        self._kept_record: dict[str, Any] | None = None
        # When this stretch started, and the seconds earlier stretches took.
        self._started = time.monotonic()
        self._earlier = 0.0
        # The run's time when it paused: its result and checkpoint both say so.
        self._paused_after = 0.0
        if resume is not None:
            self._restore(resume)

    # -- the run ------------------------------------------------------------------

    async def execute(self, input_data: Any, history: Sequence[Message]) -> RunResult:
        started = self._started = time.monotonic()
        if self.agent.max_seconds is not None:
            self.deadline = started + self.agent.max_seconds
        parent = self.parent
        if parent is not None and parent.deadline is not None:
            # A sub-agent's run ends when its parent's time is up, if not before.
            self.deadline = (
                parent.deadline if self.deadline is None else min(self.deadline, parent.deadline)
            )
        observer = self.observer
        if observer is not None:
            metadata: dict[str, Any] = {"model": self.model, "tools": list(self.declared_tools)}
            if self.servers:
                metadata["mcp_servers"] = [server.name for server in self.servers]
            if self.stretch:
                # A resumed stretch has a trace of its own, which names the run.
                metadata["run_id"] = self.run_id
                metadata["resumed"] = self.stretch
            # A sub-agent's trace sits under its parent's execute_tool span.
            nested = (
                {} if parent is None or parent.span_id is None else {"parent_id": parent.span_id}
            )
            observer.start_trace(self.trace_id, self.agent.name, OPERATION, metadata, **nested)
        checkpoint: Checkpoint | None = None
        try:
            async with mcp_connections(self.agent.name) as connections:
                # The MCP connections the run opens close as its turns end, however they end.
                output, stop = await self._turns(input_data, history, connections)
            if stop == AWAITING_APPROVAL:
                # Paused: its state is kept apart from the history, which ends
                # at its last finished turn. There is no answer yet to screen.
                checkpoint = await self._keep_paused()
                self._output_screened = True
            if not self._output_screened:
                await self.gate.areview_output(output)
            if self.emit is not None and output and stop in _ENDS_ON_ITS_TEXT:
                # Only now: the final answer is emitted after the output screen.
                self.emit(TextEvent(self.turns, output, final=True))
            taint_level, taint_sources = self.taint.carried()
            result = RunResult(
                output=output,
                messages=list(self.messages if checkpoint is None else self.messages[:-1]),
                trajectory=Trajectory(list(self.calls), self.turns),
                decisions=list(self.decisions),
                usage=self.spend.usage,
                cost_usd=self.spend.cost,
                stop_reason=stop,
                model=self.model,
                run_id=self.run_id,
                duration_s=self._elapsed() if checkpoint is None else self._paused_after,
                agent=self.agent.name,
                summaries=list(self.summaries),
                data=self.data,
                provider=self.answered_by,
                fallback_calls=self.fallback_calls,
                taint_level=taint_level,
                taint_sources=taint_sources,
                pending=() if checkpoint is None else checkpoint.pending,
                checkpoint=checkpoint,
            )
            if checkpoint is None:
                # Once the output screen has passed the answer, and only for
                # the result the run ends with: a paused run has not finished,
                # so after_run sees a run that pauses once, when a resume
                # finishes it. One that raises ends the run with its error, as
                # any hook that raises does.
                await self._after_run(result)
        except BaseException as exc:  # CancelledError derives from BaseException
            if observer is not None:
                end_trace_error(observer, self.trace_id, exc)
            await self._keep_on_failure()
            self._log_failure(exc, time.monotonic() - started)
            raise
        if observer is not None:
            observer.end_trace(self.trace_id, status="completed")
        if checkpoint is None:
            await self._forget()  # finished: there is nothing left to carry on
        self._log(lambda: self.public(result).to_record())
        return result

    async def _turns(
        self,
        input_data: Any,
        history: Sequence[Message],
        connections: contextlib.AsyncExitStack,
    ) -> tuple[str, str]:
        agent = self.agent
        if self._resuming is None:
            before = await self._begin(input_data, history)
            if before is not None:
                return before
        else:
            history = await self._begin_resumed()
        try:
            await self._by_deadline(self._instruct(history))
            if self.context_providers:
                await self._by_deadline(self._provide(history))
            if self.servers:
                await self._by_deadline(self._open_mcp(connections))
        except _DeadlineReached:
            self._close_paused(_LIMIT_REASONS["timeout"])
            return self._last_text, "timeout"
        if self._paused is not None:
            # Resumed in the turn it paused in: answer its calls first.
            ended = await self._answer_paused()
            if ended is not None:
                return ("" if ended == AWAITING_APPROVAL else self._last_text), ended
        while True:
            if self.turns >= agent.max_turns:
                return self._last_text, "max_turns"
            if self._expired():
                return self._last_text, "timeout"
            # A turn boundary: every tool call in the history has its answer.
            await self._save()
            try:
                if self.summarize is not None:
                    await self._maybe_summarize()
                response = await self._call_model()
            except _DeadlineReached:
                return self._last_text, "timeout"
            except _BudgetReached:
                return self._last_text, "budget"
            except _TIMEOUTS:
                if self._expired():
                    return self._last_text, "timeout"
                raise
            self.turns += 1
            self._count(response)
            if response.usage is not None:
                self._reported = response.usage.input_tokens + response.usage.output_tokens
            if response.model:
                self.model = response.model
            if self._answered is not None:
                self.answered_by = self._answered.name
            message = response.to_message()
            self.messages.append(message)
            calls = message.tool_calls
            if response.text:
                self._last_text = response.text
            reason = response.stop_reason
            if reason in TRUNCATED_STOP_REASONS:
                raise TruncatedResponseError(
                    f"{self.answered_by} model {self.model!r} stopped at its token limit "
                    f"(stop_reason={reason}) before finishing; its tool calls were not run. "
                    "Raise max_tokens.",
                    provider=self.answered_by,
                    model=self.model,
                    stop_reason=reason,
                    partial_text=response.text,
                )
            if reason == "refusal":
                if calls:
                    self._answer_unrun(message, "the model's turn ended in a refusal")
                return response.text, "refusal"
            if self.typed is not None and any(call.name == FINAL_RESULT for call in calls):
                try:
                    answered = await self._final_result(message)
                except _DeadlineReached:
                    return self._last_text, "timeout"
                if answered is not None:
                    return answered
                continue  # the answer was rejected; the model tries again
            if not calls:
                if reason == "pause_turn":
                    await self._show(message)
                    self._pauses += 1
                    if self._pauses > agent.max_pause_turns:
                        return self._last_text, "pause_turn"
                    continue  # send the history back unchanged; the model resumes
                if self.typed is not None:
                    answered = await self._plain_answer(message)
                    if answered is not None:
                        return answered
                    continue  # nudged to answer through the tool
                return response.text, "stop_sequence" if reason == "stop_sequence" else "end_turn"
            await self._show(message)
            # Once the budget is spent no call runs, and each is answered so
            # the history stays valid (see _limit_reached).
            results, limit = await self._run_calls(message)
            if self._waiting:
                # A call waits for a person: the turn stays open, kept apart
                # from the history, until a resume answers it.
                self._paused = Paused(message, results, list(self._waiting))
                return "", AWAITING_APPROVAL
            self.messages.append(Message("user", every_answer(results)))
            if limit is not None:
                return self._last_text, limit

    async def _begin(self, input_data: Any, history: Sequence[Message]) -> tuple[str, str] | None:
        """Start a new run: run the before_run hooks, screen the history and
        the input, and set up its conversation. Returns how the run ended if
        it ended before it began (a before_run hook ran out its time), else
        ``None``.

        A resumed run does not come here: it sends no new input, so the
        before_run hooks, which may replace the input, run once, when the
        run starts (see :meth:`_begin_resumed`)."""
        agent = self.agent
        # Before any check, so that each one's state has what the history read
        # (and before anything can end the run, so its result never carries
        # less taint than its history).
        self._carry(history)
        if self.hooks["before_run"]:
            # Before the input check, so the gate screens the input that is sent.
            try:
                input_data = await self._by_deadline(
                    run_before_run(
                        self.hooks["before_run"], self._run_hook_ctx(history), input_data
                    )
                )
            except _DeadlineReached:
                # Nothing new has passed the gate, so nothing is added.
                self.messages = list(history)
                return "", "timeout"
        await self.gate.areview_input(
            screened_input(history, input_data), state=self._state(0, history)
        )
        user = Message.user(as_text(input_data))
        examples = agent.example_messages()
        if history:
            # A session's history already starts with the examples, if it has them.
            self._kept = len(examples) if list(history[: len(examples)]) == examples else 0
            examples = []
        else:
            self._kept = len(examples)
        # Set before the instructions and the MCP tools, so a run the time
        # limit cuts short while they load still returns its conversation (a
        # session keeps it).
        self.messages = [*examples, *history, user]
        return None

    async def _begin_resumed(self) -> tuple[Message, ...]:
        """Start a resumed run, whose state :meth:`_restore` took up, and
        return its history.

        The state came from outside the process, so its history, with the
        answers its paused turn already has, is screened by the gate's input
        check again, as a session's is on every run. Its taint is carried, not
        judged (see :meth:`_carry`).
        """
        self._carry(())
        await self.gate.areview_input(
            [screened(message) for message in self._restored()],
            state=self._state(self.turns, self.messages),
        )
        return tuple(self.messages)

    def _carry(self, history: Sequence[Message]) -> None:
        """Start the run's taint from what ``history`` has already shown the model.

        A session says what its history read, and that is carried as it is; a
        sub-agent's run carries its parent's taint, as the parent's model wrote
        its task. Any other history has no record of it, so it is judged from what it
        holds, failing closed (see :func:`~adapt_agent.harness.taint.from_history`);
        the agent's example turns at its start are the agent's own, and are
        not judged.
        """
        if self.carried is not None:
            self.taint.add(*self.carried)
            return
        examples = self.agent.example_messages()
        start = len(examples) if examples and list(history[: len(examples)]) == examples else 0
        for source in from_history(history[start:], self._trusted):
            self.taint.read(source)

    def _trusted(self, name: str) -> bool:
        """Whether a result of the tool ``name``, in a history whose
        provenance is unknown, can be taken as trusted: only one from a tool
        this agent has and does not mark untrusted (an MCP tool by its
        server's mark; an agent tool by whether its agent can read untrusted
        content), or the answer to the harness's own ``final_result``."""
        tool = self.tools.get(name) or self.agent.toolbox.get(name)
        if tool is not None:
            return not taints(tool)
        if name == FINAL_RESULT:
            return self.typed is not None
        for server in self.agent.mcp_servers:
            if name.startswith(f"{MCP_PREFIX}{server.name}__"):
                return not server.untrusted
        return False

    async def _instruct(self, history: Sequence[Message]) -> None:
        """Add the agent's instructions for this run to the end of the system prompt.

        The function is called with the run's context, after the input has
        passed (so a blocked input runs none of it). Its text is new to the
        model, and may come from the dependencies, so the gate's input check
        screens it first; a block raises whatever ``on_block`` says, since
        carrying on without the instructions would be a different agent.
        """
        instructions = self.agent.instructions
        if instructions is None:
            return
        text = instructions(self._run_context())
        if inspect.isawaitable(text):
            text = await text
        if text is None:
            return
        if not isinstance(text, str):
            raise TypeError(
                f"{self.agent.name!r}: instructions must return text or None, "
                f"not {type(text).__name__}"
            )
        if not text.strip():
            return
        await self.gate.areview_input(text, state=self._state(0, history))
        self.system = f"{self.system}\n\n{text}" if self.system else text

    async def _provide(self, history: Sequence[Message]) -> None:
        """Add each context provider's text for this run to the end of the
        system prompt, in order, after the instructions' text.

        As with the instructions, the gate's input check screens each text
        first, and a block raises whatever ``on_block`` says. The text of a
        provider marked ``untrusted`` then taints the run, before the first
        model call and before any tool call is checked: the model reads it from
        the start (see :mod:`~adapt_agent.harness.context_providers`).
        """
        for provider in self.context_providers:
            if not overrides(provider, "before_run"):
                continue
            provided = provider.before_run(self._run_context())
            if inspect.isawaitable(provided):
                provided = await provided
            if provided is None:
                continue
            if not isinstance(provided, str):
                raise TypeError(
                    f"{self.agent.name!r}: context provider {provider.name!r} must return text "
                    f"or None from before_run, not {type(provided).__name__}"
                )
            if not provided.strip():
                continue
            await self.gate.areview_input(provided, state=self._state(0, history))
            if provider.untrusted:
                self.taint.read(provider.name)
            self.system = f"{self.system}\n\n{provided}" if self.system else provided

    async def _after_run(self, result: RunResult) -> None:
        """Hand the run's result to each context provider's ``after_run``, in
        order, then to the ``after_run`` hooks.

        Each is given its own copy of the public result: what a stream's
        :class:`~adapt_agent.harness.events.RunFinished` carries, without what
        the gate kept from view (see :meth:`public`). Each must return
        ``None``, as the result has been screened and cannot be replaced.
        """
        providers = [p for p in self.context_providers if overrides(p, "after_run")]
        hooks = self.hooks["after_run"]
        if not providers and not hooks:
            return
        shown = self.public(result)
        for provider in providers:
            answer: Any = provider.after_run(self._run_context(), copy.deepcopy(shown))
            if inspect.isawaitable(answer):
                answer = await answer
            if answer is not None:
                raise TypeError(
                    f"{self.agent.name!r}: context provider {provider.name!r} must return None "
                    f"from after_run, not {type(answer).__name__}: the gate has screened the "
                    "result, so it cannot be replaced"
                )
        if hooks:
            await run_after_run(hooks, self._run_hook_ctx(shown.messages), shown)

    async def _open_mcp(self, connections: contextlib.AsyncExitStack) -> None:
        """Load the agent's MCP tools (see :mod:`adapt_agent.harness.mcp`).

        The servers' connections join ``connections``. Each tool is screened
        by the gate's input check, on what the server sent, before it is
        offered; the verdicts that found something open the run's decisions.
        A tool that passes is then offered with the agent's own description
        for it, if it has one (your text, as your own tools' descriptions are).
        The tool set is fixed from here on, and the trace notes it.
        """
        tools, verdicts = await open_toolsets(
            self.servers,
            connections,
            self.gate,
            taken=self.tools,
            on_block=self.agent.on_block,
        )
        self.decisions.extend(verdicts)
        for item in tools:
            text = self.mcp_descriptions.get(item.name)
            if text:
                item.description = text
            self.tools[item.name] = item
        self.specs = (*self.specs, *(item.spec() for item in tools))
        if self.observer is not None:
            names = [item.name for item in tools]
            self.observer.log_event(
                self.trace_id,
                "mcp_tools",
                f"{len(names)} MCP tool(s) loaded",
                metadata={"tools": names},
            )

    async def _call_model(
        self, messages: Sequence[Message] | None = None, purpose: str = "turn"
    ) -> ModelResponse:
        """One model call, within the run's time limit. Every model call goes
        through here, so none is made once the budget is spent: that raises
        :class:`_BudgetReached` instead.

        The provider calls made for it are held on the run's spend, and every
        spend above it, while it is in progress (see
        :meth:`~adapt_agent.harness.budget.Spend.hold`): they are added only
        once it ends, by :meth:`_count`, but a budget check counts them as
        they return, in this run and in a sub-agent running beside it. The
        caller counts the response as soon as this returns, with nothing
        awaited in between, so no check misses them.
        """
        if self._budget_reached():
            raise _BudgetReached
        self._made = []
        self.spend.hold(self._made)
        try:
            return await self._by_deadline(self._ask_model(messages, purpose))
        except BaseException:
            # What the provider calls made for it spent before it failed, was
            # cut off or stopped at the budget was spent all the same.
            add_made(self.spend, self._made)
            raise
        finally:
            self.spend.release(self._made)

    def _count(self, response: ModelResponse) -> None:
        """Add a model call's tokens, and their cost, to the run's spend.

        The cost is priced for the model that answered: the one the run asks
        for, or a fallback's own. When an ``around_model`` hook's calls were
        answered by different providers, each call is priced for its own
        model.

        A provider call that reported no usage leaves the spend unknown
        (:meth:`~adapt_agent.harness.budget.Spend.add_unmetered`), so the
        budget stops the run: an unreported cost is never taken for a cost of
        zero. A response a hook gave without calling the model (a cached
        answer) costs nothing.
        """
        if any(usage is None for _, usage in self._made):
            self.spend.add_unmetered()
        if response.usage is None:
            return
        reported = [(model, usage) for model, usage in self._made if usage is not None]
        models = {model for model, _ in reported}
        if len(models) > 1:
            costs = [usage_cost(model, usage) for model, usage in reported]
            cost = None if any(c is None for c in costs) else sum(c or 0.0 for c in costs)
        else:
            model = models.pop() if models else self.requested_model
            cost = usage_cost(model, response.usage)
        self.spend.add(response.usage, cost)

    def _budget_reached(self) -> bool:
        """Whether the run's spend has reached its budget, or (for a
        sub-agent's run) the spend of a run above it has reached that run's.

        Each spend counts the calls it holds (see :func:`with_held`): those of
        model calls still in progress, this run's and those of the runs below,
        a sibling sub-agent's among them. So a reply's tool calls do not run,
        nor does a further try start, once a call whose hooks are still running
        has spent the budget.
        """
        reached = with_held(self.spend).reached(self.budget)
        for spend, budget in self.above:
            reached = reached or with_held(spend).reached(budget)
        if reached is not None:
            logger.info("%s: the run's budget is spent (%s)", self.agent.name, reached)
        return reached is not None

    async def _by_deadline(self, work: Coroutine[Any, Any, _T]) -> _T:
        """``work``'s result, within the run's time limit.

        Raises :class:`_DeadlineReached` if the limit cut it off. The limit's
        own timeout says so: reading the clock afterwards would not do, as
        asyncio runs a timer up to one clock tick early (about 16 ms on
        Windows) and the clock can still read just short of the limit.
        """
        remaining = self._remaining()
        if remaining is None:
            return await work
        scope = asyncio.timeout(remaining)
        try:
            async with scope:
                return await work
        except TimeoutError as exc:
            if scope.expired():
                raise _DeadlineReached from exc
            raise

    async def _ask_model(
        self, messages: Sequence[Message] | None = None, purpose: str = "turn"
    ) -> ModelResponse:
        """One model call (the conversation, unless ``messages`` is given),
        with the model hooks around it."""
        snapshot = tuple(self.messages if messages is None else messages)
        self._answered = None
        response: ModelResponse | None = None
        if self.hooks["before_model"]:
            request = ModelRequest(snapshot, self.specs, self.system, self.settings, purpose)
            response = await run_before_model(self.hooks["before_model"], self._ctx(), request)
        if response is None:
            if self.hooks["around_model"]:
                request = ModelRequest(snapshot, self.specs, self.system, self.settings, purpose)
                response = await run_around_model(
                    self.hooks["around_model"],
                    self._ctx(),
                    request,
                    lambda: self._next_model_call(snapshot, purpose),
                )
            else:
                response = await self._model_call(snapshot, purpose)
        if self.hooks["after_model"]:
            response = await run_after_model(self.hooks["after_model"], self._ctx(), response)
        return response

    async def _next_model_call(self, snapshot: tuple[Message, ...], purpose: str) -> ModelResponse:
        """A model call an ``around_model`` hook asks for with ``call_next``.

        Its calls count against the budget as they are made: once what the run
        had spent, with what this hook's earlier calls spent, reaches the
        budget, no further call is made (:meth:`_model_call` raises
        :class:`_BudgetReached` to the hook instead). A hook that catches a
        reply the provider rejected, and calls again, is stopped the same way
        once that reply's usage reaches the budget.
        """
        return await self._model_call(snapshot, purpose)

    def _made_reaches_budget(self) -> bool:
        """Whether what the run has spent, with the calls made so far for the
        model call in progress, has reached its budget, or what a run above it
        has spent has reached that run's: no further call may be made then.
        The calls in progress are held on each spend, so this is
        :meth:`_budget_reached`."""
        return self._budget_reached()

    def _count_rejected(self, link: _Link, exc: Exception) -> None:
        """Count a try whose answer the provider rejected after reporting the
        call's usage: it was billed all the same (see
        :attr:`~adapt_agent.optimization.providers.ProviderResponseError.usage`).
        It is added to the run's spend, and every spend above it, at once, as
        the try is not otherwise recorded, so the check before the next try
        sees it.
        """
        usage = getattr(exc, "usage", None)
        if not isinstance(usage, TokenUsage):
            return
        self.spend.add(usage, usage_cost(link.model, usage))

    async def _model_call(self, snapshot: tuple[Message, ...], purpose: str) -> ModelResponse:
        """The call to the model: the agent's provider, retried while the
        retry policy allows, then each fallback the same way.

        Only an error the policy calls transient moves on to the next
        provider; any other is raised at once, since sending the same request
        elsewhere would hide it. Each try is its own chat span.

        The budget is checked before every try, retries and fallbacks
        included: once what the run has spent, with the calls made so far for
        this model call, reaches its budget, or what a run above it has spent
        reaches that run's, no further try is made and :class:`_BudgetReached`
        is raised instead. A sub-agent running beside another sees what the
        other has spent, even while it waits out a retry's backoff. A try
        whose answer the provider rejected after reporting its usage is
        counted at once (:meth:`_count_rejected`), so the check sees it too.
        """
        policy = self.agent.retry or _ONE_TRY
        failure: Exception | None = None
        last: Exception | None = None
        for index, link in enumerate(self.chain):
            began = time.monotonic()
            attempt = 1
            while True:
                if self._made_reaches_budget():
                    raise _BudgetReached from last
                try:
                    response = await self._attempt(link, snapshot, purpose)
                except Exception as exc:
                    last = exc
                    self._count_rejected(link, exc)
                    elapsed = time.monotonic() - began
                    if policy.should_retry(exc, attempt, elapsed=elapsed):
                        delay = policy.delay_for(exc, attempt, elapsed=elapsed)
                        logger.info(
                            "%s: %s failed with %s; retrying in %.2fs",
                            self.agent.name,
                            link.provider.name,
                            type(exc).__name__,
                            delay,
                        )
                        await asyncio.sleep(delay)
                        attempt += 1
                        continue
                    if index + 1 < len(self.chain) and policy.should_retry(exc, 0):
                        failure = exc
                        break  # on to the next provider
                    raise
                if index:
                    self._fell_back(link, self.chain[index - 1], failure)
                self._answered = link.provider
                # Usage or not, it was a call the provider may bill for.
                self._made.append((link.model, response.usage))
                return response
        raise AssertionError("unreachable: the last provider's error is raised")  # pragma: no cover

    async def _attempt(
        self, link: _Link, snapshot: tuple[Message, ...], purpose: str
    ) -> ModelResponse:
        """One try at one provider, inside a chat span when there is an observer."""
        if self.observer is None:
            return await self._provider_call(link, snapshot)
        name = link.provider.name
        with self.observer.chat_span(
            self.agent.name,
            link.model,
            provider=_GENAI_PROVIDERS.get(name),
            operation="generate_content" if name == "gemini" else "chat",
            parent_id=self.trace_id,
            purpose=purpose,
        ) as span:
            response = await self._provider_call(link, snapshot)
            span.record(response)
        return response

    async def _provider_call(self, link: _Link, snapshot: tuple[Message, ...]) -> ModelResponse:
        kwargs: dict[str, Any] = {"tools": self.specs, "system": self.system, **link.settings}
        if self.sync_model:
            return await asyncio.to_thread(link.provider.respond, snapshot, **kwargs)
        return await link.provider.arespond(snapshot, **kwargs)

    def _fell_back(self, link: _Link, before: _Link, failure: Exception | None) -> None:
        """Note that ``link``, a fallback, answered once ``before`` failed with
        ``failure``: counted in the result and logged on the trace (the error's
        type only, never its message)."""
        self.fallback_calls += 1
        error = type(failure).__name__ if failure is not None else "an error"
        after = before.provider.name
        logger.warning(
            "%s: fallback %s answered after %s failed with %s",
            self.agent.name,
            link.provider.name,
            after,
            error,
        )
        if self.observer is not None:
            self.observer.log_event(
                self.trace_id,
                "model_fallback",
                f"{link.provider.name} ({link.model}) answered after {after} failed with {error}",
                metadata={
                    "provider": link.provider.name,
                    "model": link.model,
                    "after": after,
                    "error_type": error,
                },
            )

    async def _maybe_summarize(self) -> None:
        """Replace the conversation with a summary once it has grown past the
        policy's size (see :class:`~adapt_agent.harness.context.Summarize`).

        Only between turns, never part-way through one: the last message is
        the user's, so every tool call so far has its result. The summary is
        screened by the gate's input check, with the run's state, before it is
        used, and in a streamed or logged run, which shows it, by the output
        check too; a failed or blocked summary leaves the conversation as it
        was.
        """
        policy = self.summarize
        if policy is None or self._summary_failed:
            return
        last = self.messages[-1]
        if last.role != "user":
            return  # a paused turn: it carries on as it is
        size = max(self._reported, estimate_tokens(self.messages, self.system, self.specs))
        if size < policy.trigger_tokens:
            return
        tail: tuple[Block, ...]
        if last.tool_results:
            source, tail = list(self.messages), (TextBlock(CONTINUE),)
        else:
            # A new user turn: summarise what came before it and keep it verbatim.
            source, tail = self.messages[:-1], last.content
        if not any(message.role == "assistant" for message in source[self._kept :]):
            return  # nothing has happened yet for a summary to stand in for
        response = await self._call_model(
            summary_request(source, policy.instructions), purpose="summary"
        )
        self._count(response)  # spent whether or not the summary is used
        text = summary_text(response.text)
        failure: str | None = None
        if response.stop_reason not in _SUMMARY_FINISHED:
            # Cut off, refused, or paused part-way: not a finished summary.
            failure = f"the summary call stopped with {response.stop_reason}"
        elif response.tool_calls:
            # Its text is a preamble to the calls, not a summary; the calls are not run.
            failure = "the model called a tool instead of writing a summary"
        elif not text:
            failure = "the summary was empty"
        else:
            try:
                await self.gate.areview_input(text, state=self._state(self.turns, self.messages))
                if self.shown:
                    # A streamed or logged run shows the summary, so the output
                    # screen sees it too.
                    await self.gate.areview_output(text)
            except SecurityBlockedError as exc:
                if self.agent.on_block == "raise":
                    raise
                failure = f"the gate blocked the summary ({', '.join(exc.threats) or 'blocked'})"
        if failure is not None:
            self._summary_failed = True
            logger.warning("%s: %s; carrying on without one", self.agent.name, failure)
            return
        summary = Summary(self.turns, text, tuple(self.messages))
        opening = Message("user", (TextBlock(SUMMARY_FRAME.format(summary=text)), *tail))
        self.messages = [*self.messages[: self._kept], opening]
        self.summaries.append(summary)
        self._reported = 0
        if self.emit is not None:
            self.emit(Summarized(self.turns, public_summary(summary)))

    # -- typed output ---------------------------------------------------------------

    async def _final_result(self, message: Message) -> tuple[str, str] | None:
        """A turn that gives a typed answer through ``final_result``.

        The first such call's JSON text goes through the gate's output check
        before anything reads it, exactly as a plain final answer does; then
        it is read into the output type and each output validator has its say.
        Every call in the turn is answered, in one user message and in order:
        ``final_result`` with whether its answer was accepted, any further
        ``final_result`` call as unused, and any other call as not run.
        ``final_result`` is not a tool call: no hook, tool-call check, event or
        trajectory entry.

        Returns ``(output, stop reason)`` when the run ends, or ``None`` when
        the answer was rejected and the model may try again. The validators
        run within the run's time limit: raises :class:`_DeadlineReached`,
        once every call is answered, if they run past it.
        """
        typed = self.typed
        assert typed is not None
        # Any text beside the answer is shown (when streamed or logged) as a
        # tool-call turn's is: screened first.
        await self._show(message)
        final = next(call for call in message.tool_calls if call.name == FINAL_RESULT)
        answer = answer_text(final)
        await self.gate.areview_output(answer)  # before it is read or shown
        timed_out = False
        try:
            data = await self._by_deadline(
                run_validators(self.validators, typed.parse(answer), self._run_context())
            )
        except RetryOutput as exc:
            why = str(exc) or "a validator asked for another answer"
            verdict = ToolResultBlock(final.id, REJECTED.format(why=why), is_error=True)
            accepted = False
        except _DeadlineReached:
            verdict = ToolResultBlock(final.id, _UNCHECKED_ANSWER, is_error=True)
            accepted, timed_out = False, True
        else:
            verdict = ToolResultBlock(final.id, ACCEPTED)
            accepted = True
        answers: list[ToolResultBlock] = []
        for call in message.tool_calls:
            if call is final:
                answers.append(verdict)
            elif call.name == FINAL_RESULT:
                hide_call(message, call)  # never screened
                answers.append(ToolResultBlock(call.id, _UNUSED_ANSWER, is_error=True))
            else:
                answers.append(self._unrun(message, call, _BESIDE_THE_ANSWER))
        self.messages.append(Message("user", tuple(answers)))
        if timed_out:
            raise _DeadlineReached
        if accepted:
            self.data = data
        elif self._output_failures < self.retries:
            self._output_failures += 1
            return None
        self._output_screened = True
        return answer, "end_turn" if accepted else "invalid_output"

    async def _plain_answer(self, message: Message) -> tuple[str, str] | None:
        """A plain-text answer from an agent with an output type.

        It gets one nudge to answer through ``final_result``, which counts
        against ``output_retries``; returns ``None`` then. Otherwise the run
        ends with ``invalid_output`` and this text, which the output check
        screens like any final text.
        """
        if self._nudged or self._output_failures >= self.retries:
            return message.text, "invalid_output"
        self._nudged = True
        self._output_failures += 1
        await self._show(message)
        self.messages.append(Message.user(NUDGE))
        return None

    # -- tool calls -----------------------------------------------------------------

    async def _run_calls(self, message: Message) -> tuple[list[ToolResultBlock | None], str | None]:
        """Answer every call in ``message``, in order. Returns the results and
        the limit hit, if any.

        Consecutive calls to ``parallel_safe`` tools run together (see
        :meth:`_run_group`); every other call runs on its own, in order.

        A call that waits (see :meth:`_wait`) has ``None`` for its result, and
        joins :attr:`_waiting`, holding its place in the trajectory; the turn's
        other calls are answered as usual, groups included. If a limit stops
        the turn, the run ends there, so the calls that wait are answered as
        not run for it instead.
        """
        calls = message.tool_calls
        results: list[ToolResultBlock | None] = []
        limit: str | None = None
        self._waiting, self._waiting_ids = [], set()
        index = 0
        while index < len(calls):
            if limit is None:
                limit = self._limit_reached()
            if limit is not None:
                results.append(self._unrun(message, calls[index], _LIMIT_REASONS[limit]))
                index += 1
                continue
            group = self._group(calls, index)
            index += len(group)
            self.processed += len(group)
            for call, outcome in zip(group, await self._run_group(group), strict=True):
                if outcome is None:
                    limit = "timeout"
                    results.append(
                        self._unrun(message, call, "it did not finish within the run's time limit")
                    )
                    continue
                if isinstance(outcome, Waiting):
                    # Its answer, and its place in the trajectory, are held for it.
                    outcome.place, outcome.slot = len(results), len(self.calls)
                    held = outcome.call
                    self.calls.append(ToolCall(held.name, dict(held.arguments), None, held.id))
                    self._waiting.append(outcome)
                    results.append(None)
                    continue
                block, value, ran, did_run = outcome
                if not did_run:
                    self._unran.add(len(self.calls))
                self.calls.append(ToolCall(ran.name, dict(ran.arguments), value, ran.id))
                if not did_run or ran.arguments != call.arguments:
                    hide_call(message, call)  # the gate never passed what the model wrote
                results.append(block)
        if limit is None and self.handed_to is not None:
            limit = "handoff"  # the transfer was the turn's last call: the run ends here
        if limit is not None and self._waiting:
            # The run ends at the limit, so nothing will answer the calls that wait.
            for each in self._waiting:
                results[each.place] = self._close_waiting(message, each, _LIMIT_REASONS[limit])
            self._waiting = []
        return results, limit

    def _limit_reached(self) -> str | None:
        """The limit that stops the reply's next call from running, if any.

        Checked before each group of calls, the first included. The budget is
        checked every time, as a group can spend: a sub-agent's calls count
        against this run's budget. Once a transfer has passed the gate, no
        further call runs: the conversation is another agent's.
        """
        if self.handed_to is not None:
            return "handoff"
        if self._budget_reached():
            return "budget"
        limit = self.agent.max_tool_calls
        if limit is not None and self.processed >= limit:
            return "max_tool_calls"
        return "timeout" if self._expired() else None

    def _group(self, calls: Sequence[ToolUseBlock], start: int) -> list[ToolUseBlock]:
        """The calls from ``start`` that run together: a run of ``parallel_safe``
        calls (as many as the tool-call limit leaves room for), or one call.

        A call to an untrusted tool ends the group: the calls after it wait
        for its result, so their checks see the taint it raises, as if the
        calls had run one after another.
        """
        group = [calls[start]]
        if not self._parallel_safe(calls[start]):
            return group
        limit = self.agent.max_tool_calls
        room = limit - self.processed if limit is not None else len(calls)
        for call in calls[start + 1 :]:
            if len(group) >= room or not self._parallel_safe(call):
                break
            if self._untrusted(group[-1]):
                break  # its taint reaches every check after it
            group.append(call)
        return group

    def _untrusted(self, call: ToolUseBlock) -> bool:
        tool = self.tools.get(call.name)
        return tool is not None and taints(tool)

    def _parallel_safe(self, call: ToolUseBlock) -> bool:
        tool = self.tools.get(call.name)
        return tool is not None and tool.parallel_safe

    async def _run_group(self, group: Sequence[ToolUseBlock]) -> list[_Outcome | Waiting | None]:
        """Run the calls; ``None`` for one the run's deadline cut off.

        Several calls run concurrently, but their checks do not: each call's
        ``before_tool`` hooks, validation, gate check and approval wait for the
        call before it, so decisions are made in call order and a policy rule
        counting calls counts every one. Only the tools themselves overlap.
        The verdicts are then put back in call order, so the record reads as
        if the calls had run one after another.

        If one call raises (a :class:`SecurityBlockedError` under
        ``on_block="raise"``, a hook's own error), no later call in the group
        starts, those still running are cancelled, and the error is raised.
        """
        if len(group) == 1:
            return [await self._bounded(self._handle(group[0]))]
        first_verdict = len(self.decisions)
        self._batch_failed = False
        self._places.clear()
        turns = [asyncio.Event() for _ in group]
        tasks = [
            asyncio.ensure_future(
                self._bounded(
                    self._handle(call, order=(turns[k - 1] if k else None, turns[k]), place=k)
                )
            )
            for k, call in enumerate(group)
        ]
        try:
            await asyncio.wait(tasks, return_when=asyncio.FIRST_EXCEPTION)
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            self._pending.clear()
        for task in tasks:
            if not task.cancelled() and task.exception() is not None:
                raise task.exception()  # type: ignore[misc]
        self.decisions[first_verdict:] = sorted(
            self.decisions[first_verdict:], key=lambda v: self._places.get(id(v), 0)
        )
        self._places.clear()
        return [task.result() for task in tasks]

    async def _bounded(
        self, handled: Coroutine[Any, Any, _Outcome | Waiting]
    ) -> _Outcome | Waiting | None:
        """``handled`` within the run's deadline; ``None`` if the deadline cut it off.

        A call that waits is not answered yet, so it gets no ``ToolFinished``."""
        try:
            outcome = await self._by_deadline(handled)
        except _DeadlineReached:
            return None
        except _TIMEOUTS:
            if not self._expired():
                raise
            return None
        if self.emit is not None and not isinstance(outcome, Waiting):
            block, _, ran, did_run = outcome
            shown = copy.deepcopy(ran) if did_run else name_only(ran)  # not the live call
            self.emit(ToolFinished(self.turns, shown, block))
        return outcome

    async def _handle(
        self,
        call: ToolUseBlock,
        order: tuple[asyncio.Event | None, asyncio.Event] | None = None,
        place: int | None = None,
    ) -> _Outcome | Waiting:
        """One tool call through every check. Returns the result block, the
        value recorded in the trajectory (the tool's return value after the
        ``after_tool`` hooks, or the error the model was shown) and the call as
        it ran (with the arguments the ``before_tool`` hooks settled on).

        ``order`` is ``(previous, mine)`` when the call runs alongside others:
        its checks wait for ``previous`` and set ``mine`` when done, and
        ``place`` is its place in the group, recorded with its verdicts.
        """
        if self.observer is not None:
            spans: Any = self.observer.tool_span(
                self.agent.name, call.name, parent_id=self.trace_id, tool_call_id=call.id
            )
        else:
            spans = contextlib.nullcontext(_NoSpan())
        with spans as span:
            pending: ToolCall | None = None
            if order is None:
                decided = await self._decide(call, span, place)
            else:
                previous, mine = order
                try:
                    if previous is not None:
                        await previous.wait()
                    if self._batch_failed:
                        raise asyncio.CancelledError
                    decided = await self._decide(call, span, place)
                except Exception:
                    self._batch_failed = True
                    raise
                finally:
                    mine.set()
                ran = checked(decided)
                pending = ToolCall(ran.name, dict(ran.arguments), None, ran.id)
                self._pending.append(pending)
            if isinstance(decided, Waiting) or isinstance(decided[0], ToolResultBlock):
                return decided  # not run: unknown, invalid, refused or waiting
            call, tool, kwargs = decided
            try:
                return await self._run(call, tool, kwargs, span, pending, place)
            except Exception:
                if order is not None:
                    self._batch_failed = True  # no later call in the group starts
                raise

    async def _run(
        self,
        call: ToolUseBlock,
        tool: Tool,
        kwargs: dict[str, Any],
        span: Any,
        pending: ToolCall | None,
        place: int | None = None,
    ) -> _Outcome | Waiting:
        """Run a call that passed its checks: the tool, the ``after_tool`` hooks
        and the result check.

        ``pending`` is the call's entry among the group's calls when it runs
        alongside others. If another call in the group has already failed, it
        does not start: its checks can finish after that failure, before the
        group is cancelled.

        An agent tool's call whose sub-agent's run paused waits (see :meth:`_ran`).
        """
        if pending is not None and self._batch_failed:
            raise asyncio.CancelledError
        if self.emit is not None:
            self.emit(ToolStarted(self.turns, copy.deepcopy(call)))  # not the live call
        if isinstance(tool, ControlTool):
            return self._control(call, tool)
        return await self._ran(
            call, tool, self._invoke(call, tool, kwargs, span), span, pending, place
        )

    async def _ran(
        self,
        call: ToolUseBlock,
        tool: Tool,
        running: Coroutine[Any, Any, Any],
        span: Any,
        current: ToolCall | None,
        place: int | None = None,
    ) -> _Outcome | Waiting:
        """The outcome of a call's tool, ``running``: its value through
        :meth:`_finish`, or its failure as an error result.

        For an agent tool, ``running`` is its sub-agent's run, or on resume
        that run carried on (see :meth:`_sub_resume`). If that run paused, the
        call waits for it (see :meth:`_hold`), whatever an ``around_tool``
        hook made of the pause: the sub-agent's waiting calls come first, and
        what it has read reaches this run only with its answer.
        """
        outcome: _Outcome | None = None
        value: Any = None
        try:
            value = await running
        except SecurityBlockedError:
            raise
        except _WrapperFailed as failed:
            raise failed.error  # noqa: B904 - the wrapper's own error, as it raised it
        except _SubAgentPaused:
            pass  # the call waits: see below
        except SubAgentStopped as stopped:  # the harness's own words, none of the child's
            outcome = self._error(call, str(stopped), ran=True)
        except _TIMEOUTS as exc:
            if tool.timeout is None:
                outcome = self._error(
                    call, f"Tool {call.name!r} failed: {error_summary(exc)}", ran=True
                )
            else:
                outcome = self._error(
                    call, f"Tool {call.name!r} timed out after {tool.timeout:g}s.", ran=True
                )
        except Exception as exc:  # noqa: BLE001 - reported to the model, which can recover
            outcome = self._error(
                call, f"Tool {call.name!r} failed: {error_summary(exc)}", ran=True
            )
        finally:
            # What the sub-agent runs of this call read, if it is an agent tool:
            # it taints this run only if the result check below passes the answer.
            read_below = self._read_below.pop(id(call), None)
            paused_below = self._paused_below.pop(id(call), None)
        if paused_below is not None:
            return self._hold(call, paused_below)
        if outcome is not None:
            return outcome
        return await self._finish(call, tool, value, span, current, place, read_below)

    async def _finish(
        self,
        call: ToolUseBlock,
        tool: Tool,
        value: Any,
        span: Any,
        current: ToolCall | None,
        place: int | None = None,
        read_below: Taint | None = None,
    ) -> _Outcome:
        """A call's value on its way to the model: the ``after_tool`` hooks,
        the result check, the taint it raises once passed, and the cap.

        The value of a tool that ran, or a deferred call's result given on
        resume. ``current`` is the call's own entry among the calls handled,
        left out of the state the check is given; ``read_below`` is what the
        sub-agent runs of an agent tool's call read.
        """
        if self.hooks["after_tool"]:
            # Before the result check, so the gate screens what the model sees.
            value = await run_after_tool(self.hooks["after_tool"], self._ctx(), call, value)
        text, screened = render_result(value)
        verdict = await self.gate.acheck_tool_result(
            call.name, screened, state=self._state(self.turns, self.messages, current)
        )
        self._record(GateVerdict("result", call.id, verdict), place)
        span.record(verdict, "result")
        if verdict.blocked:
            if self.agent.on_block == "raise":
                raise SecurityBlockedError(verdict.reason, list(verdict.threats))
            withheld = WITHHELD.format(
                tool=call.name, threats=", ".join(verdict.threats) or "blocked"
            )
            return ToolResultBlock(call.id, withheld, is_error=True), withheld, call, True
        if tool.untrusted:
            # Only now that the check has passed it, and before any later call
            # is checked: the model will read this result.
            self.taint.read(call.name)
        if read_below is not None:
            # A sub-agent's answer may carry what it read: at least its level.
            self.taint.add(*read_below.carried())
        return ToolResultBlock(call.id, self._capped(text)), value, call, True

    async def _invoke(
        self, call: ToolUseBlock, tool: Tool, kwargs: dict[str, Any], span: Any
    ) -> Any:
        """Run the tool, inside the ``around_tool`` hooks whose matchers take it.

        Each run a wrapper asks for gets its own copy of the arguments the gate
        passed. An error the tool raised and a wrapper let through comes out
        as it is, to be reported as the tool's failure; any other error from
        a wrapper comes out as :class:`_WrapperFailed`, to end the run. A
        :class:`SecurityBlockedError` from the tool ends the run even if a
        wrapper caught it.
        """
        wrappers = for_tool(self.hooks["around_tool"], call.name)
        if not wrappers:
            return await self._start(call, tool, kwargs, span)
        raised: list[Exception] = []

        async def run_tool() -> Any:
            try:
                return await self._start(call, tool, copy.deepcopy(kwargs), span)
            except Exception as exc:
                raised.append(exc)
                raise

        try:
            value = await run_around_tool(wrappers, self._ctx(), call, run_tool)
        except Exception as exc:
            raise_any_block(raised)
            if any(exc is error for error in raised):
                raise
            raise _WrapperFailed(exc) from exc
        raise_any_block(raised)
        return value

    def _start(
        self, call: ToolUseBlock, tool: Tool, kwargs: dict[str, Any], span: Any
    ) -> Coroutine[Any, Any, Any]:
        """The tool's run: an agent tool's agent runs as a sub-agent of this
        run (see :meth:`_sub_run`); any other tool is called with the run's
        context."""
        if isinstance(tool, AgentTool):
            return self._sub_run(call, tool, kwargs, span)
        return tool.ainvoke(kwargs, self._run_context())

    async def _sub_run(
        self, call: ToolUseBlock, tool: AgentTool, kwargs: dict[str, Any], span: Any
    ) -> str:
        """Run an agent tool's agent as a sub-agent of this run, on the
        ``input`` the gate passed, and return its final output: the tool's
        value, which goes through the ``after_tool`` hooks and the result check
        like any other.

        The child's run is given this run's deps, its remaining budget and
        time, its observer and approver when the child has none of its own,
        and its gate when the child was given none (see
        :class:`~adapt_agent.harness.subagents.ParentRun`). It starts from this
        run's taint, since this run's model wrote its task. Its spend is added
        to this run's as it goes; what it read is kept for :meth:`_run`, which
        adds it to this run's taint if the result check passes the child's
        answer. A child that did not finish raises
        :class:`~adapt_agent.harness.subagents.SubAgentStopped`, answered as an
        error result, and so does one whose gate blocked it, unless this run
        raises on a block; any other error is the tool's failure. A child that
        paused makes the call wait (see :meth:`_sub_answer`).
        """
        if self.depth >= MAX_DEPTH:
            raise SubAgentStopped(
                f"Tool call {call.name!r} was not run: sub-agents nest at most {MAX_DEPTH} deep."
            )
        child = _Run(
            tool.agent,
            self.sync_model,
            deps=self.deps,
            parent=self._as_parent(span, tool.timeout),
            taint=self.taint.carried(),  # its task was written by a model that read this
        )
        try:
            result = await self._unblocked(call, child.execute(kwargs["input"], ()))
        finally:
            self._absorb(child, call)
        return self._sub_answer(call, result)

    async def _sub_resume(self, waiting: Waiting, tool: AgentTool, span: Any) -> str:
        """Carry on the sub-agent's paused run that ``waiting`` holds, with
        the decisions and results given for its calls, and return its final
        output, as :meth:`_sub_run` returns a child's.

        It carries on as the same child run, under this run as it is now: its
        spend adds to this run's, and this run's remaining budget, the budgets
        above it, its time (or sooner the agent tool's ``timeout``), approver,
        gate, observer and state bound and serve it, as they serve a child
        started now (see :meth:`_as_parent`). Its own gate checks its approved
        calls again. What it has read is kept for :meth:`_ran`, as a child's
        is; if it pauses again, so does the call.
        """
        call = waiting.call
        assert waiting.below is not None
        decided, given = self._answers_below.get(call.id, ({}, {}))
        above = self._as_parent(span, tool.timeout)
        running = resume(
            tool.agent,
            waiting.below,
            decisions=decided,
            results=given,
            sync_model=self.sync_model,
            deps=self.deps,
            run_state=self.state,
            parent=above,
        )
        result = await self._unblocked(call, running)
        self._read_below.setdefault(id(call), Taint()).add(result.taint_level, result.taint_sources)
        return self._sub_answer(call, result)

    def _sub_answer(self, call: ToolUseBlock, result: RunResult) -> str:
        """A child's final output, as the tool's value.

        A child that paused is kept by ``call``, which waits for it (see
        :meth:`_ran`); one that did not finish raises
        :class:`~adapt_agent.harness.subagents.SubAgentStopped`.
        """
        if result.stop_reason == AWAITING_APPROVAL and result.checkpoint is not None:
            self._paused_below[id(call)] = result.checkpoint
            raise _SubAgentPaused
        return sub_answer(call.name, result)

    async def _unblocked(self, call: ToolUseBlock, running: Awaitable[RunResult]) -> RunResult:
        """Await a sub-agent's run, started or carried on. If its gate
        blocked it, this run raises the block when it raises on a block, and
        otherwise the call is answered with an error result naming the
        threats."""
        try:
            return await running
        except SecurityBlockedError as exc:
            if self.agent.on_block == "raise":
                raise
            found = ", ".join(exc.threats) or "blocked"
            raise SubAgentStopped(
                f"Tool {call.name!r} (a sub-agent) was stopped by its gate: {found}."
            ) from None

    def _as_parent(self, span: Any, timeout: float | None = None) -> ParentRun:
        """This run as a sub-agent's run sees it, for the call ``span`` times.

        The child's time is up when this run's is, or sooner once the agent
        tool's own ``timeout`` has passed: the child then stops as timed out,
        cleanly, and this run carries on with that as the tool's error.
        """
        deadline = self.deadline
        if timeout:
            ends = time.monotonic() + timeout
            deadline = ends if deadline is None else min(deadline, ends)
        own = ((self.spend, self.budget),) if self.budget is not None else ()
        return ParentRun(
            agent=self.agent.name,
            run_id=self.run_id,
            depth=self.depth,
            spend=self.spend,
            limits=(*own, *self.above),
            deadline=deadline,
            approver=self.approver,
            gate=self.base_gate,
            observer=self.observer,
            span_id=getattr(span, "span_id", None),
            state=self.state,
            # The child pauses where this run would, and this run with it.
            pausable=self._can_pause(),
            defer=self.defer,
        )

    def _absorb(self, child: _Run, call: ToolUseBlock) -> None:
        """Take in what a sub-agent's run for ``call`` leaves behind, however
        it ended.

        Its spend needs nothing here: the child's :class:`Spend` has added to
        this run's as it went. Its taint is kept by the call, not added yet:
        the child's answer (``call``'s result) may carry what it read, but it
        reaches this run's model, and so taints this run, only once the result
        check has passed it (see :meth:`_run`). An ``around_tool`` hook that
        runs the child twice keeps what both runs read.
        """
        self._read_below.setdefault(id(call), Taint()).add(*child.taint.carried())

    def _control(self, call: ToolUseBlock, tool: ControlTool) -> _Outcome:
        """A call to a tool a composition offers (see
        :mod:`~adapt_agent.harness.control`), once the gate has passed it.

        It is not run: a transfer notes the agent the conversation goes to,
        which ends the run once the turn's calls are answered (see
        :meth:`_limit_reached`); ``exit_loop`` notes that the loop ends after
        this round, and the run carries on. The answer is the harness's own
        text, so no ``after_tool`` hook or result check sees it.
        """
        if tool.target is None:
            self.exit_requested = True
            text = EXIT_ACCEPTED
        else:
            self.handed_to = tool.target
            text = TRANSFERRED.format(agent=tool.target)
        return ToolResultBlock(call.id, text), text, call, True

    def _record(self, verdict: GateVerdict, place: int | None) -> None:
        """Add ``verdict`` to the run's decisions, with its call's place in a group."""
        self.decisions.append(verdict)
        if place is not None:
            self._places[id(verdict)] = place

    async def _decide(
        self, call: ToolUseBlock, span: Any, place: int | None = None
    ) -> _Outcome | Waiting | tuple[ToolUseBlock, Tool, dict[str, Any]]:
        """Everything before a tool runs: the hooks, validation, the gate and
        approval. Returns ``(call, tool, kwargs)`` to run, the outcome of a
        call that will not run, or a :class:`Waiting` call: one the gate says
        needs approval under ``approve=DEFER`` (no verdict is recorded yet: the
        person's decision makes it), or a call to a deferred tool once it has
        passed."""
        tool = self.tools.get(call.name)
        if tool is None:
            known = ", ".join(sorted(self.tools)) or "none"
            return self._error(
                call, f"Unknown tool {call.name!r}. Available tools: {known}.", ran=False
            )
        if self.hooks["before_tool"]:
            # Before validation and the gate, so both see what will run.
            call = await run_before_tool(self.hooks["before_tool"], self._ctx(), call)
        kwargs, problems = tool.prepare(call.arguments)
        if kwargs is None:
            return self._error(
                call,
                f"Invalid arguments for {call.name!r}; the call was not run. "
                + "; ".join(problems),
                ran=False,
            )

        decision = await self.gate.acheck_tool_call(
            # This call is not pending yet, so every pending call counts.
            call.name,
            dict(call.arguments),
            state=self._state(self.turns, self.messages),
        )
        span.record(decision, "call")
        action = decision.resolve(approvals_supported=self.approver is not None or self.defer)
        refusal = decision.reason
        approved: bool | None = None
        if decision.needs_approval:
            if action == ASK and self.defer:
                return self._wait(call, APPROVAL, decision, place)
            approved = action == ASK and await self._approved(decision, call)
            action = ALLOW if approved else BLOCK
            if not approved:
                found = ", ".join(decision.threats) or "approval required"
                refusal = f"Tool call {call.name!r} was not approved: {found}."
        self._record(GateVerdict("call", call.id, decision, approved), place)
        if action == BLOCK:
            if self.agent.on_block == "raise":
                raise SecurityBlockedError(refusal, list(decision.threats))
            return self._error(call, refusal, ran=False)
        if tool.deferred:
            return self._defer(call, decision, place)
        return call, tool, kwargs

    async def _approved(self, decision: ToolDecision, call: ToolUseBlock) -> bool:
        """Ask the approver. Anything but ``True`` -- an exception included -- is a no.

        It is given a copy of the call: the gate has checked the arguments, so
        changing them in place must not change what runs or what is recorded.
        """
        approver = self.approver
        if approver is None:
            return False
        call = copy.deepcopy(call)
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

    def _error(self, call: ToolUseBlock, text: str, *, ran: bool) -> _Outcome:
        return ToolResultBlock(call.id, text, is_error=True), text, call, ran

    def _unrun(
        self, message: Message, call: ToolUseBlock, why: str, *, slot: int | None = None
    ) -> ToolResultBlock:
        """Answer ``call``, one of ``message``'s, without running it: a new
        entry in the trajectory, or for a call that waited, the entry at
        ``slot`` held for it."""
        text = f"Tool call {call.name!r} was not run: {why}."
        entry = ToolCall(call.name, dict(call.arguments), text, call.id)
        if slot is None:
            self._unran.add(len(self.calls))
            self.calls.append(entry)
        else:
            self._unran.add(slot)
            self.calls[slot] = entry
        hide_call(message, call)
        block = ToolResultBlock(call.id, text, is_error=True)
        if self.emit is not None:
            self.emit(ToolFinished(self.turns, name_only(call), block))
        return block

    async def _show(self, message: Message) -> None:
        """Emit a turn's text, once the gate's output screen has passed it.

        Only a streamed run, or one with a run log, shows text between tool
        calls, so only those screen it. A blocked text is replaced by
        :class:`TextWithheld` and the run carries on, unless
        ``on_block="raise"``; the turn keeps its text, which the model reads
        again, but no copy a stream yields or a log records shows it.
        """
        text = message.text
        if not self.shown or not text:
            return
        try:
            await self.gate.areview_output(text)
        except SecurityBlockedError as exc:
            if self.agent.on_block == "raise":
                raise
            hide_text(message)
            if self.emit is not None:
                self.emit(TextWithheld(self.turns, tuple(exc.threats)))
            return
        if self.emit is not None:
            self.emit(TextEvent(self.turns, text))

    def _answer_unrun(self, message: Message, why: str) -> None:
        """Answer ``message``'s calls without running them, so the transcript
        stays valid as history."""
        self.messages.append(
            Message("user", tuple(self._unrun(message, call, why) for call in message.tool_calls))
        )

    def _capped(self, text: str) -> str:
        limit = self.agent.max_tool_result_chars
        if not text:
            return "(no output)"
        if limit is None or len(text) <= limit:
            return text
        return f"{text[:limit]}\n[truncated: {limit} of {len(text)} characters shown]"

    # -- pausing, checkpoints and resuming ------------------------------------------

    def _can_pause(self) -> bool:
        """Whether this run can pause for a call that waits: a top-level run,
        which is given back to the caller to resume, or a run whose
        :class:`~adapt_agent.harness.subagents.ParentRun` says the run above
        can pause for it (``pausable``).

        A sub-agent's run started by a run that can pause, and a composition
        step's run, are given ``pausable``. A nested run whose run above
        cannot pause for it never pauses: a call its gate asks about is
        refused as it would be with no approver, and a call to a deferred tool
        is answered as not run (see :meth:`_defer`). This is the one place
        that decides it.
        """
        return self.parent is None or self.parent.pausable

    def _restore(self, resuming: _Resuming) -> None:
        """Take up the state a resumed run carries on from: its history,
        trajectory, verdicts, counters and spend. The taint comes in through
        ``taint=`` and :meth:`_carry`, as a session's does. A paused turn is
        put back at the end of the history, to be answered first."""
        state = resuming.state
        self.messages = list(state.messages)
        self._kept = state.kept
        self.calls = list(state.calls)
        self._unran = set(state.unran)
        self.decisions = list(state.decisions)
        self.turns = state.turns
        self.processed = state.processed
        self._pauses = state.pauses
        self._output_failures = state.output_failures
        self._nudged = state.nudged
        self._last_text = state.last_text
        self.summaries = list(state.summaries)
        self._summary_failed = state.summary_failed
        self._reported = state.reported
        self.spend.usage = state.usage
        self.spend.unpriced = state.unpriced
        self.spend.unmetered = state.unmetered
        self.model = state.model
        self.answered_by = state.provider
        self.fallback_calls = state.fallback_calls
        self._earlier = state.duration_s
        self._paused = state.paused
        if state.paused is not None:
            self.messages.append(state.paused.message)
        self._decided = resuming.decided
        self._given = resuming.given
        self._answers_below = resuming.below
        self._kept_record = resuming.record

    def _restored(self) -> list[Message]:
        """The history a resumed run starts from, as the gate's input check
        screens it: with the answers its paused turn already has."""
        paused = self._paused
        if paused is None:
            return list(self.messages)
        given = tuple(block for block in paused.answers if block is not None)
        return [*self.messages, *((Message("user", given),) if given else ())]

    def _elapsed(self) -> float:
        """Seconds the run has taken: this stretch's and every earlier one's."""
        return self._earlier + (time.monotonic() - self._started)

    def _snapshot(
        self, paused: Paused | None = None, duration_s: float | None = None
    ) -> dict[str, Any]:
        """The run's state as a checkpoint record (see
        :func:`~adapt_agent.harness.resume.to_record`). A paused turn is kept
        apart from the history, which ends at the last finished turn.
        ``duration_s`` defaults to the run's time so far."""
        spend = self.spend
        return to_record(
            State(
                run_id=self.run_id,
                agent=self.agent.name,
                requested_model=self.requested_model,
                model=self.model,
                provider=self.answered_by,
                fallback_calls=self.fallback_calls,
                messages=list(self.messages if paused is None else self.messages[:-1]),
                kept=self._kept,
                calls=list(self.calls),
                unran=set(self._unran),
                decisions=list(self.decisions),
                turns=self.turns,
                processed=self.processed,
                pauses=self._pauses,
                output_failures=self._output_failures,
                nudged=self._nudged,
                last_text=self._last_text,
                summaries=list(self.summaries),
                summary_failed=self._summary_failed,
                reported=self._reported,
                usage=spend.usage,
                unpriced=spend.unpriced,
                unmetered=spend.unmetered,
                taint=self.taint.carried(),
                duration_s=self._elapsed() if duration_s is None else duration_s,
                stretch=self.stretch,
                state=self.state,
                paused=paused,
                origin=None if self.origin is None else self.origin.digest,
            )
        )

    async def _save(self) -> None:
        """Put the run's state in its checkpoint store, if it has one: called
        only at a turn boundary, where every tool call in the history has its
        answer, before the model call that starts the next turn.

        The store is called on a worker thread. If it fails, so does the run: a
        run asked to keep checkpoints does not carry on without them.
        """
        if self.store is None or not self.turns:
            return
        record = self._snapshot()
        await asyncio.to_thread(self.store.put, checkpoint_key(self.run_id), record)
        self._kept_record = record

    async def _keep_paused(self) -> Checkpoint:
        """The paused run's state, as a checkpoint: put in the checkpoint
        store, if the agent has one (a failure there fails the run), and
        returned for :attr:`RunResult.checkpoint`."""
        self._paused_after = self._elapsed()
        record = self._snapshot(self._paused, self._paused_after)
        if self.store is not None:
            await asyncio.to_thread(self.store.put, checkpoint_key(self.run_id), record)
        self._kept_record = record
        return Checkpoint(record)

    async def _keep_on_failure(self) -> None:
        """Keep the last checkpoint of a run that raised, with its spend,
        duration and taint brought up to date: a resume starts again from it,
        and its budget counts what was spent since. Never raises: the run's
        own error is what the caller sees."""
        if self.store is None or self._kept_record is None:
            return
        try:
            record = with_spend(
                self._kept_record,
                usage=self.spend.usage,
                unpriced=self.spend.unpriced,
                unmetered=self.spend.unmetered,
                fallback_calls=self.fallback_calls,
                duration_s=self._elapsed(),
                taint=self.taint.carried(),
                stretch=self.stretch,
            )
            await asyncio.to_thread(self.store.put, checkpoint_key(self.run_id), record)
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException as exc:  # noqa: BLE001 - the run's own error is raised
            logger.warning(
                "%s: run %s's checkpoint was not brought up to date: %s",
                self.agent.name,
                self.run_id,
                type(exc).__name__,
            )

    async def _forget(self) -> None:
        """Delete the checkpoint of a run that has finished, if one was kept.
        A store that fails here is reported, and the result returned: the run
        is over either way."""
        if self.store is None or self._kept_record is None:
            return
        try:
            await asyncio.to_thread(self.store.delete, checkpoint_key(self.run_id))
        except Exception as exc:  # noqa: BLE001 - the run has finished
            logger.warning(
                "%s: run %s's checkpoint was not deleted: %s",
                self.agent.name,
                self.run_id,
                type(exc).__name__,
            )

    def _wait(
        self, call: ToolUseBlock, kind: str, decision: ToolDecision, place: int | None
    ) -> _Outcome | Waiting:
        """``call`` waits: for a person's decision (``kind`` approval) or a
        deferred tool's result. Its answer, and its verdict for an approval,
        come on resume.

        Resuming names each call by its id, so a call with none of its own
        (empty, or one a call already waiting in the turn has) cannot wait: it
        is answered as not run, and an approval's ask is recorded as not
        approved.
        """
        if not call.id or call.id in self._waiting_ids:
            if kind == APPROVAL:
                self._record(GateVerdict("call", call.id, decision, False), place)
            return self._error(call, _NO_ID.format(tool=call.name), ran=False)
        self._waiting_ids.add(call.id)
        return Waiting(copy.deepcopy(call), kind, decision)

    def _hold(self, call: ToolUseBlock, below: Checkpoint) -> _Outcome | Waiting:
        """``call``, an agent tool's, waits for its sub-agent's paused run,
        ``below``: this run pauses with it, and reports each of that run's
        waiting calls under ``call``'s id (see :meth:`Waiting.reported
        <adapt_agent.harness.resume.Waiting.reported>`).

        As for :meth:`_wait`, a call with no id of its own cannot be named in
        a key, so it cannot wait: the sub-agent's run is not carried on, and
        the call is answered as a sub-agent that stopped.
        """
        if not call.id or call.id in self._waiting_ids:
            return self._error(call, _NO_ID_BELOW.format(tool=call.name), ran=True)
        self._waiting_ids.add(call.id)
        return Waiting(copy.deepcopy(call), NESTED, None, below=below)

    def _defer(
        self, call: ToolUseBlock, decision: ToolDecision, place: int | None
    ) -> _Outcome | Waiting:
        """A call to a deferred tool, which the gate has passed: it waits for
        its result. In a nested run that cannot pause (see :meth:`_can_pause`),
        it is answered as not run."""
        if not self._can_pause():
            return self._error(call, _NOT_DEFERRED.format(tool=call.name), ran=False)
        return self._wait(call, DEFERRED, decision, place)

    def _waiting_limit(self) -> str | None:
        """The limit that stops a call the run waited on from being answered.

        The budget and the time limit, as before any call; not the tool-call
        limit, which counted the call when it was first handled. Once a
        transfer that waited has been approved, no later call is answered: the
        conversation is another agent's.
        """
        if self.handed_to is not None:  # a transfer approved on resume
            return "handoff"
        reached = "budget" if self._budget_reached() else None
        return reached or ("timeout" if self._expired() else None)

    def _close_waiting(
        self, message: Message, waiting: Waiting, why: str, *, decided: bool = False
    ) -> ToolResultBlock:
        """Answer a call that waited as not run, in its held place: the run
        ends before it could be answered. An approval's ask is recorded as not
        approved, unless its verdict is recorded already (``decided``: the
        time limit cut it off after the gate's check on resume). A sub-agent's
        call, which ran, is answered as a sub-agent that stopped: its paused
        run is not carried on."""
        if waiting.kind == APPROVAL and not decided:
            assert waiting.decision is not None
            self._record(GateVerdict("call", waiting.call.id, waiting.decision, False), None)
        if waiting.below is not None:
            return self._stop_below(message, waiting, why)
        return self._unrun(message, message.tool_calls[waiting.place], why, slot=waiting.slot)

    def _stop_below(self, message: Message, waiting: Waiting, why: str) -> ToolResultBlock:
        """Answer a sub-agent's call that waited, in its held place, as a
        sub-agent that stopped before finishing, in the harness's own words."""
        call = waiting.call  # as the gate passed it, and as it ran
        text = f"Tool {call.name!r} (a sub-agent) stopped before finishing: {why}."
        self.calls[waiting.slot] = ToolCall(call.name, dict(call.arguments), text, call.id)
        made = message.tool_calls[waiting.place]
        if made.arguments != call.arguments:
            hide_call(message, made)  # the gate never passed what the model wrote
        block = ToolResultBlock(call.id, text, is_error=True)
        if self.emit is not None:
            self.emit(ToolFinished(self.turns, copy.deepcopy(call), block))
        return block

    def _close_paused(self, why: str) -> None:
        """End a resumed run before it could answer its paused turn: each call
        it waited on is answered as not run, so the history stays valid."""
        paused = self._paused
        if paused is None:
            return
        self._paused = None
        answers = list(paused.answers)
        for each in paused.waiting:
            answers[each.place] = self._close_waiting(paused.message, each, why)
        self.messages.append(Message("user", every_answer(answers)))

    async def _answer_paused(self) -> str | None:
        """Answer the calls a resumed run waited on, in call order, and close
        their turn with every answer in it.

        Each is answered by :meth:`_answer_waiting`, within the run's time
        limit and once the budget has been checked. Returns the stop reason if
        the run ends here: a limit, or a pause again (a deferred call that was
        waiting for approval, now approved, waits for its result).
        """
        paused = self._paused
        assert paused is not None
        message = paused.message
        made = message.tool_calls
        answers = list(paused.answers)
        self._waiting, self._waiting_ids = [], set()
        limit: str | None = None
        for each in paused.waiting:
            if limit is None:
                limit = self._waiting_limit()
            if limit is not None:
                answers[each.place] = self._close_waiting(message, each, _LIMIT_REASONS[limit])
                continue
            recorded = len(self.decisions)
            outcome = await self._bounded(self._answer_waiting(each))
            if outcome is None:
                limit = "timeout"
                # A call the gate checked again before the time ran out has its
                # one verdict; it is answered as a call cut off by the limit is.
                decided = any(
                    verdict.phase == "call" and verdict.tool_use_id == each.call.id
                    for verdict in self.decisions[recorded:]
                )
                answers[each.place] = self._close_waiting(
                    message, each, "it did not finish within the run's time limit", decided=decided
                )
                continue
            if isinstance(outcome, Waiting):
                outcome.place, outcome.slot = each.place, each.slot
                self._waiting.append(outcome)
                continue
            block, value, ran, did_run = outcome
            if not did_run:
                self._unran.add(each.slot)
            self.calls[each.slot] = ToolCall(ran.name, dict(ran.arguments), value, ran.id)
            if not did_run or ran.arguments != made[each.place].arguments:
                hide_call(message, made[each.place])  # the gate never passed what the model wrote
            answers[each.place] = block
        if limit is None and self.handed_to is not None:
            limit = "handoff"  # an approved transfer: the run ends here, as it would have
        if limit is not None:
            for each in self._waiting:
                answers[each.place] = self._close_waiting(message, each, _LIMIT_REASONS[limit])
            self._waiting = []
        if self._waiting:
            self._paused = Paused(message, answers, list(self._waiting))
            return AWAITING_APPROVAL
        self._paused = None
        self.messages.append(Message("user", every_answer(answers)))
        return limit

    async def _answer_waiting(self, waiting: Waiting) -> _Outcome | Waiting:
        """Answer one call the run waited on, inside its own ``execute_tool``
        span: a deferred call with the result given, through the
        ``after_tool`` hooks and the result check (see :meth:`_finish`); an
        approval with the person's decision (see :meth:`_recheck`); a
        sub-agent's call by carrying its paused run on (see
        :meth:`_sub_resume`), whose answer then goes through :meth:`_ran` as a
        child's does when it first runs. The ``around_tool`` hooks wrapped
        that run when it started; they do not wrap it again."""
        call = waiting.call
        if self.observer is not None:
            spans: Any = self.observer.tool_span(
                self.agent.name, call.name, parent_id=self.trace_id, tool_call_id=call.id
            )
        else:
            spans = contextlib.nullcontext(_NoSpan())
        with spans as span:
            tool = self.tools.get(call.name)
            if tool is None:  # an MCP tool its server no longer offers
                if waiting.kind == APPROVAL:
                    assert waiting.decision is not None
                    self._record(GateVerdict("call", call.id, waiting.decision, False), None)
                known = ", ".join(sorted(self.tools)) or "none"
                return self._error(
                    call, f"Unknown tool {call.name!r}. Available tools: {known}.", ran=False
                )
            # Its held entry in the trajectory: not a call handled before it.
            held = self.calls[waiting.slot]
            if waiting.kind == DEFERRED:
                return await self._finish(call, tool, self._given[call.id], span, held)
            if waiting.kind == NESTED:
                assert isinstance(tool, AgentTool)  # check_agent made sure
                return await self._ran(
                    call, tool, self._sub_resume(waiting, tool, span), span, held
                )
            return await self._recheck(waiting, tool, span, held)

    async def _recheck(
        self, waiting: Waiting, tool: Tool, span: Any, held: ToolCall
    ) -> _Outcome | Waiting:
        """A call that waited for approval, with the person's decision.

        Denied, it is answered as not approved, as a refused call is, and the
        gate's ask is recorded with ``approved=False``. Approved, it goes
        through the gate's call check again, with the arguments it was paused
        with and the run's state now: a call the gate now blocks stays
        blocked, and the decision stands in for the approver only where the
        gate still asks (``approved=True``). Then it runs as any call does; a
        deferred tool's call waits for its result instead.
        """
        call = waiting.call
        if not self._decided[call.id]:
            asked = waiting.decision
            assert asked is not None
            self._record(GateVerdict("call", call.id, asked, False), None)
            found = ", ".join(asked.threats) or "approval required"
            refusal = f"Tool call {call.name!r} was not approved: {found}."
            if self.agent.on_block == "raise":
                raise SecurityBlockedError(refusal, list(asked.threats))
            return self._error(call, refusal, ran=False)
        kwargs, problems = tool.prepare(call.arguments)
        if kwargs is None:
            return self._error(
                call,
                f"Invalid arguments for {call.name!r}; the call was not run. "
                + "; ".join(problems),
                ran=False,
            )
        checked = await self.gate.acheck_tool_call(
            call.name, dict(call.arguments), state=self._state(self.turns, self.messages, held)
        )
        span.record(checked, "call")
        action = checked.resolve(approvals_supported=True)
        approved: bool | None = None
        if checked.needs_approval:
            # The gate still asks: the person's decision is the approval.
            approved, action = True, ALLOW
        self._record(GateVerdict("call", call.id, checked, approved), None)
        if action == BLOCK:
            if self.agent.on_block == "raise":
                raise SecurityBlockedError(checked.reason, list(checked.threats))
            return self._error(call, checked.reason, ran=False)
        if tool.deferred:
            return self._defer(call, checked, None)
        return await self._run(call, tool, kwargs, span, held)

    # -- the run log ----------------------------------------------------------------

    def _log(self, record: Callable[[], dict[str, Any]]) -> None:
        """Append the record ``record()`` builds to the run log, if there is one.

        The log is given its own copy, so it cannot change the run's record (a
        provider's payloads are shared otherwise). A record that cannot be
        built or written is reported, and the run carries on as if it had no
        log.
        """
        log = self.log
        if log is None:
            return
        try:
            log.write(copy.deepcopy(record()))
        except Exception as exc:  # noqa: BLE001 - a log never changes the run's outcome
            logger.warning(
                "%s: run %s was not written to %r: %s",
                self.agent.name,
                self.run_id,
                log,
                type(exc).__name__,
            )

    def _log_failure(self, exc: BaseException, duration_s: float) -> None:
        """Record a run that raised: who, when and what, but nothing it said.
        ``duration_s`` is this stretch's; a resumed run's earlier stretches
        are added, as its result's duration adds them."""
        level, sources = self.taint.carried()
        self._log(
            lambda: error_record(
                run_id=self.run_id,
                agent=self.agent.name,
                model=self.model,
                error=exc,
                duration_s=self._earlier + duration_s,
                usage=self.usage,
                taint_level=level.name,
                taint_sources=sources,
            )
        )

    # -- what a stream shows -------------------------------------------------------

    def public(self, result: RunResult) -> RunResult:
        """``result`` as a stream yields it, without what the gate kept from view.

        The text of a turn the output screen withheld, and the arguments of the
        calls the gate never passed as the model wrote them, are left out of
        the messages, the summaries and the trajectory (see
        :mod:`~adapt_agent.harness._redaction`), and so is a paused run's
        checkpoint, which holds them. ``result`` itself, the replay record,
        keeps them, and is returned as it is if nothing is left out.
        """
        messages = public_messages(result.messages)
        summaries = [public_summary(summary) for summary in result.summaries]
        changed_summaries = any(
            a is not b for a, b in zip(summaries, result.summaries, strict=True)
        )
        if (
            messages is None
            and not changed_summaries
            and not self._unran
            and result.checkpoint is None
        ):
            return result
        calls = [
            ToolCall(c.name, {}, c.result, c.id) if place in self._unran else c
            for place, c in enumerate(result.trajectory.tool_calls)
        ]
        return dataclasses.replace(
            result,
            messages=result.messages if messages is None else messages,
            trajectory=Trajectory(calls, result.trajectory.steps),
            summaries=summaries,
            checkpoint=None,
        )

    # -- helpers ------------------------------------------------------------------

    @property
    def usage(self) -> TokenUsage:
        """Tokens and cost spent so far (kept in :attr:`spend`)."""
        return self.spend.usage

    def _ctx(self) -> HookContext:
        # A copy: a hook that changes it in place must change nothing in the run.
        context = HookContext(
            self.agent.name, self.run_id, self.turns, copy.deepcopy(tuple(self.messages))
        )
        # The spend so far, sub-agents' included: a copy, as the rest is.
        context = dataclasses.replace(
            context, usage=copy.copy(self.usage), cost_usd=self.spend.cost
        )
        # The deps are the exception: the caller's own objects, by reference.
        return dataclasses.replace(context, deps=self.deps)

    def _run_hook_ctx(self, messages: Sequence[Message]) -> HookContext:
        """A run hook's context, showing ``messages`` (a copy) as the
        conversation: the history for ``before_run``, the public result's
        messages for ``after_run``."""
        return dataclasses.replace(self._ctx(), messages=copy.deepcopy(tuple(messages)))

    def _run_context(self) -> RunContext[Any]:
        """Where the run is, for a tool or the instructions: the deps and the
        run's state by reference, and a copy of the usage, so changing it
        changes nothing."""
        return RunContext(
            deps=self.deps,
            run_id=self.run_id,
            agent=self.agent.name,
            turn=self.turns,
            usage=copy.copy(self.usage),
            cost_usd=self.spend.cost,
            state=self.state,
        )

    def _state(
        self, turn: int, messages: Sequence[Message], current: ToolCall | None = None
    ) -> dict[str, Any]:
        """What policy rules see as ``state``.

        ``tool_calls`` are the calls handled so far in this run, other than
        ``current`` (the pending entry of the call being checked, matched by
        identity: ids can repeat, or be missing), and ``tool_call_count``
        their number (policy conditions cannot call ``len()``), so a rule can
        read ``state['tool_call_count'] > 10`` as easily as
        ``tool['arguments']['amount'] > 500``. Calls running alongside each
        other count as soon as their own checks are done.

        ``tainted``, ``taint_level`` and ``taint_sources`` say what untrusted
        content the run has read so far (see :mod:`~adapt_agent.harness.taint`).

        ``session_state`` is a copy of the run's state as it stands: a
        session's (see :attr:`Session.state
        <adapt_agent.harness.session.Session.state>`), with what the run's
        tools have written to it so far, or an empty dict outside a session.
        Copying it checks it holds only what JSON can, so no object (a
        dependency, say) reaches a check: a ``TypeError`` ends the run.
        """
        handled = [*self.calls, *(c for c in self._pending if c is not current)]
        if current is not None and self._paused is not None:
            # A call a resumed run waited on is checked without its own entry,
            # held for it in the trajectory, as it was checked the first time.
            handled = [c for c in handled if c is not current]
        return {
            "agent_id": self.agent.name,
            "turn": turn,
            "messages": [plain_message(message) for message in messages],
            "tool_calls": [{"name": c.name, "arguments": c.arguments} for c in handled],
            "tool_call_count": len(handled),
            **self.taint.state(),
            "session_state": json_copy(self.state, "the run's state"),
        }

    def _remaining(self) -> float | None:
        if self.deadline is None:
            return None
        return max(self.deadline - time.monotonic(), 0.0)

    def _expired(self) -> bool:
        return self.deadline is not None and time.monotonic() >= self.deadline


def every_answer(results: Sequence[ToolResultBlock | None]) -> tuple[ToolResultBlock, ...]:
    """Every call's answer, in call order. A call left without one would make
    the history invalid, so that is an error in the harness itself."""
    answered = tuple(block for block in results if block is not None)
    if len(answered) != len(results):
        raise RuntimeError("a tool call was left without an answer")
    return answered


def checked(decided: Any) -> ToolUseBlock:
    """The call as :meth:`_Run._decide` left it, whatever came of it."""
    if isinstance(decided, Waiting):
        return decided.call
    call: ToolUseBlock = decided[2] if isinstance(decided[0], ToolResultBlock) else decided[0]
    return call


def with_held(spend: Spend) -> Spend:
    """A copy of ``spend`` with the calls it holds added (see
    :meth:`~adapt_agent.harness.budget.Spend.hold`): those of every model call
    still in progress, this run's and those of the runs below, each priced for
    the model that answered it."""
    spent = spend.copy()
    add_made(spent, spend.held())
    return spent


def add_made(spend: Spend, made: Sequence[tuple[str, TokenUsage | None]]) -> None:
    """Add provider calls (each with the model that answered it) to
    ``spend``, each priced for its own model; one that reported no usage
    leaves the spend unknown."""
    for model, usage in made:
        if usage is None:
            spend.add_unmetered()
        else:
            spend.add(usage, usage_cost(model, usage))


def taints(tool: Tool) -> bool:
    """Whether a result of ``tool`` can carry untrusted content: a tool marked
    ``untrusted``, or an agent tool whose agent can read some (see
    :func:`~adapt_agent.harness.subagents.reads_untrusted`)."""
    return tool.untrusted or (isinstance(tool, AgentTool) and reads_untrusted(tool.agent))


def raise_any_block(errors: Sequence[Exception]) -> None:
    """Raise the first :class:`SecurityBlockedError` in ``errors``, if any."""
    for error in errors:
        if isinstance(error, SecurityBlockedError):
            raise error


def name_only(call: ToolUseBlock) -> ToolUseBlock:
    """``call`` by its name and id only, for a call the gate never passed."""
    return ToolUseBlock(call.id, call.name)


def public_summary(summary: Summary) -> Summary:
    """``summary`` with the messages it replaced as a stream shows them."""
    shown = public_messages(summary.replaced)
    return summary if shown is None else dataclasses.replace(summary, replaced=tuple(shown))


def as_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    text, _ = render_result(value)
    return text


def plain_message(message: Message) -> dict[str, Any]:
    """A message as ``{"role", "content"}`` text, the shape the gate and policies read."""
    if message.role == "user" and message.tool_results and not message.text:
        return {
            "role": "tool",
            "content": "\n".join(result.content for result in message.tool_results),
        }
    return {"role": message.role, "content": message.text}


#: The stop reasons a summary call may end with: it finished (a tool call is
#: refused separately). ``pause_turn`` means it has not.
_SUMMARY_FINISHED = frozenset({"end_turn", "stop_sequence", "tool_use"})


def screened_input(history: Sequence[Message], input_data: Any) -> Any:
    """What ``review_input`` screens: the history, if any, and the new input as given.

    The history's tool calls are screened with their arguments, since the model
    reads them back. Provider payloads (``raw``, thinking) are sent as they
    came: a history is the caller's, and a saved session is trusted input.
    """
    if not history:
        return input_data
    return [*(screened(message) for message in history), {"role": "user", "content": input_data}]


def screened(message: Message) -> dict[str, Any]:
    """:func:`plain_message`, with the message's tool calls."""
    plain = plain_message(message)
    if message.tool_calls:
        plain["tool_calls"] = [
            {"name": call.name, "arguments": dict(call.arguments)} for call in message.tool_calls
        ]
    return plain


__all__ = ["OPERATION", "WITHHELD", "run", "stream"]
