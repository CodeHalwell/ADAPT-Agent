"""Carrying a run on: waiting for approval, deferred tools, checkpoints and resume.

A run can stop part-way and carry on later, in this process or in another one,
as the same run: the same run id, its counters, spend and taint carried on. One
mechanism serves three uses.

**Waiting for approval** is opt-in, with ``Agent(approve=DEFER)``. A call the
gate says needs a person's approval is then not run: it waits. The turn's other
calls are handled as usual, and the run ends with
``stop_reason="awaiting_approval"`` and :attr:`RunResult.pending
<adapt_agent.harness.result.RunResult.pending>`. Without ``DEFER``, a gate
``ask`` with no approver is still refused::

    paused = agent.run("Refund order 1042")
    paused.pending  # (PendingCall(id=..., name='refund', kind='approval', ...),)
    done = agent.resume(paused, decisions={paused.pending[0].id: True})

**Deferred tools** (``Tool(deferred=True)``, ``@tool(deferred=True)``) are
answered by a person, or a job elsewhere. The gate checks the call as usual;
once it passes, the call waits with ``kind="deferred"``, and the run ends the
same way. It resumes with ``results={call_id: value}``, and the value goes
through the ``after_tool`` hooks and the gate's result check like any tool's
result.

**Checkpoints.** ``Agent(checkpoints=store)`` takes any
:class:`~adapt_agent.harness.stores.Store`. Before each model call after the
first, where every tool call in the history has its answer, the run puts its
state under ``"checkpoints/<run_id>"``. A run that raises keeps it, so
``agent.resume(agent.load_checkpoint(run_id))`` carries the run on from its
last finished turn.

What resuming does:

* ``decisions=`` must name exactly the calls waiting for approval, each with
  ``True`` or ``False``, and ``results=`` exactly the deferred calls. Anything
  else raises ``ValueError`` before anything runs.
* The restored history goes through the gate's input check again, as a
  session's history does on every run, since the state came from outside the
  process.
* Each approved call is checked by the gate again, with the arguments it was
  paused with: a call the gate now blocks stays blocked, and the person's
  decision stands in for the approver only where the gate still asks. A
  denied call is answered as not approved, as a refused call is.
* A deferred call's value is capped by ``max_tool_result_chars`` and raises
  the run's taint if its tool is untrusted, once the result check has passed
  it.
* ``max_turns``, ``max_tool_calls`` and the budget cover the whole run, across
  every resume. ``max_seconds`` bounds each stretch of it on its own: time
  spent waiting for a person is not counted.
* The run has already started, so its ``before_run`` hooks are not called
  again; the instructions and the context providers' ``before_run`` are, for
  each stretch, and the gate screens their text again. ``after_run`` (the
  hooks' and the providers') never sees a paused result, only the final one,
  once.

**Resuming once.** Where the agent keeps checkpoints, a resume takes up the
checkpoint before any call the run waits on is answered: the store must still
keep the state given for the run, and the resume replaces it, in one step
where the store can (see :func:`~adapt_agent.harness.stores.swap`), with the
same state marked as taken up. A second resume of the same state is refused
with ``ValueError``, and so is a state the store does not keep (resumed
already, finished, moved on, or kept elsewhere). What the store keeps after a
resume that raised (taken up, or a later turn) can be loaded and resumed
again: that is at least once, since a call that was running when the process
died is in no checkpoint. There is no lease: nothing stops a run that is still
going elsewhere. A state resumed with an agent that keeps no checkpoints is
the caller's to resume once.

**Who can pause.** A top-level run, and a sub-agent's run under a run that
can pause, at any depth. A sub-agent's run pauses where a top-level run would
(an ask under ``DEFER``, its own or the run's above it, and a deferred tool's
call); the call that started it then waits in its parent's run, which pauses
with it and re-reports each of the sub-agent's waiting calls under that call's
id (:meth:`PendingCall.within <adapt_agent.harness.result.PendingCall.within>`),
so ``decisions=`` and ``results=`` name them by :attr:`PendingCall.key
<adapt_agent.harness.result.PendingCall.key>`. The parent's checkpoint holds the
sub-agent's paused state, and a sub-agent's run keeps no checkpoints of its
own, since it cannot be carried on alone. A composition's step pauses in the
same way, keeping no checkpoint of its own, and the composition pauses with
it, re-reporting each waiting call under the step agent's name (see
:mod:`adapt_agent.harness.composition_resume`); so a call of a sub-agent in a
step is named ``<step>/<call id>/<the sub-agent's call id>``. A session holds
a run of its own that pauses, and takes no new input until :meth:`Session.resume
<adapt_agent.harness.session.Session.resume>` carries it on.

**A checkpoint is trusted input.** It holds the conversation as the model
wrote it (the replay record a saved session keeps, text the gate withheld
included), so keep a store where only your application can write to it. It
holds the run's state (:attr:`RunContext.state
<adapt_agent.harness.run_context.RunContext.state>`, a session's working copy
of :attr:`Session.state <adapt_agent.harness.session.Session.state>`), which
JSON can hold, so a resumed run's tools and policy rules carry on with it. It
never holds the run's ``deps``.
"""

from __future__ import annotations

import copy
import dataclasses
import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from adapt_agent.core.governance import ToolDecision
from adapt_agent.core.messages import Message, ToolResultBlock, ToolUseBlock, block_from_dict
from adapt_agent.harness._redaction import restore, to_marks
from adapt_agent.harness.result import (
    APPROVAL,
    DEFERRED,
    GateVerdict,
    Offered,
    PendingCall,
    Retrieval,
    RoutingDecision,
    Summary,
    pending_key,
    split_key,
)
from adapt_agent.harness.stores import Store, check_key, decode, encode, json_copy, swap
from adapt_agent.harness.subagents import MAX_DEPTH, AgentTool
from adapt_agent.harness.taint import Carried, from_data, to_data
from adapt_agent.harness.tools import Tool, to_jsonable
from adapt_agent.optimization.extractors import ToolCall
from adapt_agent.optimization.providers import TokenUsage

if TYPE_CHECKING:
    from adapt_agent.harness.agent import Agent
    from adapt_agent.harness.sources import Source

#: The ``format`` field of a checkpoint record.
CHECKPOINT_FORMAT = "adapt-agent.checkpoint"
#: The version of the checkpoint record this release writes and reads.
CHECKPOINT_VERSION = 1
#: The start of the key a run's checkpoint is kept under in a store.
CHECKPOINT_PREFIX = "checkpoints/"

#: The stop reason of a run that paused for the calls in ``RunResult.pending``.
AWAITING_APPROVAL = "awaiting_approval"

#: The kind of a waiting call that started a sub-agent whose run paused (see :class:`Waiting`).
NESTED = "nested"


class _Defer:
    """The type of :data:`DEFER`."""

    _instance: _Defer | None = None

    def __new__(cls) -> _Defer:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self) -> str:
        return "DEFER"

    def __reduce__(self) -> str:
        return "DEFER"


#: ``Agent(approve=DEFER)``: a call that needs approval waits, and the run pauses for a decision.
DEFER = _Defer()


def checkpoint_key(run_id: str) -> str:
    """The store key a run's checkpoint is kept under: ``"checkpoints/<run_id>"``."""
    return check_key(f"{CHECKPOINT_PREFIX}{run_id}")


# -- the record ----------------------------------------------------------------------


@dataclasses.dataclass
class Waiting:
    """A call a run is waiting on. Internal.

    Attributes:
        call: The call as the gate checked it (the id and name the model
            gave, the arguments the ``before_tool`` hooks settled on).
        kind: :data:`~adapt_agent.harness.result.APPROVAL`,
            :data:`~adapt_agent.harness.result.DEFERRED`, or :data:`NESTED`
            for an agent tool's call whose sub-agent's run paused. A nested
            call is answered once that run, carried on, finishes, and is never
            a :class:`PendingCall`'s kind: the sub-agent's own waiting calls
            are reported in its place.
        decision: The gate's verdict on the call: the ``ask`` for an
            approval. ``None`` for a nested call, which the gate passed and
            which ran.
        place: Its place among the paused turn's tool calls.
        slot: Its place in the run's trajectory, held for it.
        below: For a nested call, the sub-agent's paused run.
        shown: Its arguments as a person is shown them, as JSON data: with
            the defaults of those the call leaves out. ``None`` for a nested
            call, and in a checkpoint from a release that showed no defaults.
    """

    call: ToolUseBlock
    kind: str
    decision: ToolDecision | None
    place: int = -1
    slot: int = -1
    below: Checkpoint | None = None
    shown: Mapping[str, Any] | None = None

    @property
    def arguments(self) -> Mapping[str, Any]:
        """The arguments the person was shown."""
        return self.call.arguments if self.shown is None else self.shown

    def pending(self) -> PendingCall:
        """The call as :attr:`RunResult.pending <adapt_agent.harness.result.RunResult.pending>`
        shows it: a call of this run, approval or deferred."""
        approval = self.kind == APPROVAL
        decision = self.decision
        return PendingCall(
            id=self.call.id,
            name=self.call.name,
            arguments=copy.deepcopy(dict(self.arguments)),
            kind=self.kind,
            reason=decision.reason if approval and decision is not None else None,
            threats=tuple(decision.threats) if approval and decision is not None else (),
        )

    def reported(self) -> tuple[PendingCall, ...]:
        """The calls this one stands for, as :attr:`RunResult.pending
        <adapt_agent.harness.result.RunResult.pending>` shows them: itself, or
        for a nested call, each call the sub-agent's run waits on, with this
        call's id added at the front of its path."""
        if self.below is None:
            return (self.pending(),)
        return tuple(call.within(self.call.id) for call in self.below.pending)


@dataclasses.dataclass
class Paused:
    """The turn a run paused in. Internal.

    Attributes:
        message: The model's turn, whose calls are being answered.
        answers: One entry per call in it, in order: the answer given, or
            ``None`` for a call that is waiting.
        waiting: The calls waiting, in call order.
    """

    message: Message
    answers: list[ToolResultBlock | None]
    waiting: list[Waiting]


@dataclasses.dataclass
class State:
    """A run's state, read back from a checkpoint record. Internal: see
    :func:`read` and :func:`to_record` for what each field holds."""

    run_id: str
    agent: str
    requested_model: str
    model: str
    provider: str
    fallback_calls: int
    messages: list[Message]
    kept: int
    calls: list[ToolCall]
    unran: set[int]
    decisions: list[GateVerdict]
    turns: int
    processed: int
    pauses: int
    output_failures: int
    nudged: bool
    last_text: str
    summaries: list[Summary]
    summary_failed: bool
    reported: int
    usage: TokenUsage
    unpriced: bool
    unmetered: bool
    taint: Carried
    duration_s: float
    stretch: int
    #: The run's state (RunContext.state), as JSON data.
    state: dict[str, Any] = dataclasses.field(default_factory=dict)
    paused: Paused | None = None
    #: For a stretch a session started, the session as it stood then (see Origin).
    origin: str | None = None
    #: What each source that chooses for each run chose when the run started.
    retrieval: tuple[Retrieval, ...] = ()
    #: What the run's decision models settled so far, its route included, and what it was asked.
    routing: list[RoutingDecision] = dataclasses.field(default_factory=list)
    request: str = ""
    #: The arguments the gate saw of each call, by its place in ``calls`` (see call_to_dict).
    shown: dict[int, Mapping[str, Any]] = dataclasses.field(default_factory=dict)


def to_record(state: State) -> dict[str, Any]:
    """``state`` as a JSON-safe checkpoint record (see :func:`read`).

    The messages are written with their hidden marks, as a saved session's
    are, so that whatever the gate kept from view stays out of every copy a
    resumed run shows. Tool results in the trajectory are written as JSON data.
    The run's state is checked to hold only what JSON can: a run whose state
    holds anything else (a dependency, say) fails rather than keep it.
    """
    record: dict[str, Any] = {
        "format": CHECKPOINT_FORMAT,
        "version": CHECKPOINT_VERSION,
        "run_id": state.run_id,
        "agent": state.agent,
        "requested_model": state.requested_model,
        "model": state.model,
        "provider": state.provider,
        "fallback_calls": state.fallback_calls,
        "messages": [message.to_dict() for message in state.messages],
        "hidden": to_marks(state.messages),
        "kept": state.kept,
        "trajectory": {
            "steps": state.turns,
            "tool_calls": [
                call_to_dict(call, state.shown.get(place)) for place, call in enumerate(state.calls)
            ],
            "unran": sorted(state.unran),
        },
        "decisions": [verdict_to_dict(verdict) for verdict in state.decisions],
        "tool_calls_processed": state.processed,
        "pause_turns": state.pauses,
        "output_failures": state.output_failures,
        "nudged": state.nudged,
        "last_text": state.last_text,
        "summaries": [
            {
                "turn": summary.turn,
                "text": summary.text,
                "replaced": [message.to_dict() for message in summary.replaced],
                "hidden": to_marks(summary.replaced),
            }
            for summary in state.summaries
        ],
        "summary_failed": state.summary_failed,
        "reported_tokens": state.reported,
        "spend": {
            "input_tokens": state.usage.input_tokens,
            "output_tokens": state.usage.output_tokens,
            "calls": state.usage.calls,
            "cost_usd": state.usage.cost_usd,
            "unpriced": state.unpriced,
            "unmetered": state.unmetered,
        },
        "taint": to_data(state.taint),
        "duration_s": state.duration_s,
        "stretch": state.stretch,
        "state": json_copy(state.state, "the run's state"),
    }
    if state.origin is not None:
        record["origin"] = state.origin
    if state.retrieval:
        record["retrieval"] = [each.to_dict() for each in state.retrieval]
    if state.routing:
        record["routing"] = [decision.to_dict() for decision in state.routing]
        record["request"] = state.request
    paused = state.paused
    if paused is not None:
        record["paused"] = {
            "message": paused.message.to_dict(),
            "hidden": to_marks([paused.message]),
            "answers": [None if block is None else block.to_dict() for block in paused.answers],
            "waiting": [waiting_to_dict(each) for each in paused.waiting],
        }
    return record


def waiting_to_dict(each: Waiting) -> dict[str, Any]:
    """A waiting call as a checkpoint record holds it. A nested call holds
    its sub-agent's paused run, as that run's own checkpoint record, under
    ``"below"``, and no ``"decision"``."""
    item: dict[str, Any] = {
        "call": {
            "id": each.call.id,
            "name": each.call.name,
            "arguments": to_jsonable(dict(each.call.arguments)),
        },
        "kind": each.kind,
        "place": each.place,
        "slot": each.slot,
    }
    if each.shown is not None:
        item["shown"] = each.shown
    if each.decision is not None:
        item["decision"] = decision_to_dict(each.decision)
    if each.below is not None:
        item["below"] = each.below.to_record()
    return item


def with_spend(
    record: Mapping[str, Any],
    *,
    usage: TokenUsage,
    unpriced: bool,
    unmetered: bool,
    fallback_calls: int,
    duration_s: float,
    taint: Carried,
    stretch: int,
) -> dict[str, Any]:
    """A copy of checkpoint ``record`` with what the run has spent, its
    duration and its taint brought up to date, for a run that raised after
    the record was written: a resume starts again from the record, and its
    budget counts every call made since. The taint never goes down."""
    updated = decode(encode(record))
    updated["spend"] = {
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "calls": usage.calls,
        "cost_usd": usage.cost_usd,
        "unpriced": unpriced,
        "unmetered": unmetered,
    }
    updated["fallback_calls"] = fallback_calls
    updated["duration_s"] = duration_s
    updated["taint"] = to_data(taint)
    updated["stretch"] = stretch
    return updated


def read(record: Mapping[str, Any], *, depth: int = 0) -> State:
    """Read a checkpoint record :func:`to_record` wrote, into fresh objects.

    ``depth`` is how deep the record's run is among the paused runs it is
    nested in (0 for the outermost): a sub-agent's paused run nests no deeper
    than sub-agents can run.

    Raises:
        ValueError: ``record`` is not a checkpoint this release reads, or is
            malformed.
    """
    if not isinstance(record, Mapping) or record.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"not a checkpoint: expected format {CHECKPOINT_FORMAT!r}")
    version = record.get("version")
    if version != CHECKPOINT_VERSION:
        raise ValueError(
            f"checkpoint version {version!r} is not supported; this release reads version "
            f"{CHECKPOINT_VERSION}"
        )
    try:
        return read_state(record, depth)
    except ValueError:
        raise
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"the checkpoint is malformed: {type(exc).__name__}: {exc}") from None


def read_state(record: Mapping[str, Any], depth: int) -> State:
    messages = read_messages(record["messages"], record.get("hidden", []))
    trajectory = mapping(record["trajectory"], "trajectory")
    made = checked_list(trajectory["tool_calls"], "tool calls")
    calls = [call_from_dict(item) for item in made]
    unran = set(checked_list(trajectory["unran"], "unran"))
    if not all(type(k) is int and 0 <= k < len(calls) for k in unran):
        raise ValueError("the checkpoint's unran calls name no call in its trajectory")
    spend = mapping(record["spend"], "spend")
    cost = spend["cost_usd"]
    if cost is not None and (not number(cost) or not math.isfinite(cost)):
        raise ValueError("the checkpoint's spent cost is not a number")
    usage = TokenUsage(
        count(spend["input_tokens"], "input tokens"),
        count(spend["output_tokens"], "output tokens"),
        count(spend["calls"], "calls"),
        None if cost is None else float(cost),
    )
    duration = record["duration_s"]
    if not number(duration) or not math.isfinite(duration) or duration < 0:
        raise ValueError("the checkpoint's duration is not a number of seconds")
    state = State(
        run_id=text(record["run_id"], "run id", empty=False),
        agent=text(record["agent"], "agent", empty=False),
        requested_model=text(record["requested_model"], "requested model"),
        model=text(record["model"], "model"),
        provider=text(record["provider"], "provider"),
        fallback_calls=count(record["fallback_calls"], "fallback calls"),
        messages=messages,
        kept=count(record["kept"], "kept"),
        calls=calls,
        unran=unran,
        decisions=[
            verdict_from_dict(item) for item in checked_list(record["decisions"], "decisions")
        ],
        turns=count(trajectory["steps"], "steps"),
        processed=count(record["tool_calls_processed"], "tool calls processed"),
        pauses=count(record["pause_turns"], "pause turns"),
        output_failures=count(record["output_failures"], "output failures"),
        nudged=flag(record["nudged"], "nudged"),
        last_text=text(record["last_text"], "last text"),
        summaries=[
            summary_from_dict(item) for item in checked_list(record["summaries"], "summaries")
        ],
        summary_failed=flag(record["summary_failed"], "summary failed"),
        reported=count(record["reported_tokens"], "reported tokens"),
        usage=usage,
        unpriced=flag(spend["unpriced"], "unpriced"),
        unmetered=flag(spend["unmetered"], "unmetered"),
        taint=from_data(record["taint"]),
        duration_s=float(duration),
        stretch=count(record["stretch"], "stretch"),
        state=run_state(record["state"]),
        origin=origin(record.get("origin")),
        retrieval=retrieval_from_list(record.get("retrieval", [])),
        routing=read_routing(record.get("routing", [])),
        request=text(record.get("request", ""), "request"),
        shown={
            place: mapping(item["shown"], "tool call's shown arguments")
            for place, item in enumerate(made)
            if "shown" in item
        },
    )
    if state.kept > len(messages):
        raise ValueError("the checkpoint keeps more example turns than it has messages")
    if "paused" in record:
        state.paused = paused_from_dict(record["paused"], calls, depth)
    return state


def read_routing(data: Any) -> list[RoutingDecision]:
    """The routing decisions a checkpoint holds; one written by 0.9 holds none."""
    return [routing_from_dict(item) for item in checked_list(data, "routing decisions")]


def routing_from_dict(data: Any) -> RoutingDecision:
    data = mapping(data, "routing decision")
    confidence, probabilities = data["confidence"], mapping(data["probabilities"], "probabilities")
    known = [*probabilities.values(), *([] if confidence is None else [confidence])]
    if not all(number(value) for value in known):
        raise ValueError("a routing decision's confidence is not a number")
    return RoutingDecision(
        point=text(data["point"], "routing point", empty=False),
        route=text(data["route"], "route", empty=False),
        reason=text(data["reason"], "routing reason"),
        fell_back=flag(data["fell_back"], "fell back"),
        confidence=confidence,
        probabilities=dict(probabilities),
        model=text(data["model"], "decision model"),
        tool=text(data["tool"], "routed tool"),
    )


def paused_from_dict(data: Any, calls: Sequence[ToolCall], depth: int) -> Paused:
    data = mapping(data, "paused turn")
    message = Message.from_dict(mapping(data["message"], "paused message"))
    restore([message], data.get("hidden", []))
    made = message.tool_calls
    if message.role != "assistant" or not made:
        raise ValueError("the checkpoint's paused turn is not a turn of tool calls")
    answers = answers_from_list(data["answers"], len(made))
    waiting = [
        waiting_from_dict(item, made, calls, depth)
        for item in checked_list(data["waiting"], "waiting calls")
    ]
    check_waiting(waiting, answers)
    waiting.sort(key=lambda each: each.place)
    return Paused(message, answers, waiting)


def answers_from_list(data: Any, calls: int) -> list[ToolResultBlock | None]:
    """The paused turn's answers, one per call: a tool result, or ``None`` for a call waiting."""
    answers: list[ToolResultBlock | None] = []
    for item in checked_list(data, "answers"):
        block = None if item is None else block_from_dict(mapping(item, "answer"))
        if block is not None and not isinstance(block, ToolResultBlock):
            raise ValueError("an answer in the checkpoint's paused turn is not a tool result")
        answers.append(block)
    if len(answers) != calls:
        raise ValueError("the checkpoint's paused turn does not answer each of its calls once")
    return answers


def waiting_from_dict(
    data: Any, made: Sequence[ToolUseBlock], calls: Sequence[ToolCall], depth: int
) -> Waiting:
    """A waiting call :func:`waiting_to_dict` wrote, checked against the paused
    turn's calls ``made`` and the trajectory's ``calls``."""
    item = mapping(data, "waiting call")
    call = mapping(item["call"], "waiting call")
    arguments = call["arguments"]
    if not isinstance(arguments, Mapping):
        raise ValueError("a waiting call's arguments must be a mapping")
    kind = item["kind"]
    if kind not in (APPROVAL, DEFERRED, NESTED):
        raise ValueError(f"a waiting call's kind must be {APPROVAL!r}, {DEFERRED!r} or {NESTED!r}")
    place, slot = item["place"], item["slot"]
    if type(place) is not int or not 0 <= place < len(made):
        raise ValueError("a waiting call names no call in the checkpoint's paused turn")
    if type(slot) is not int or not 0 <= slot < len(calls):
        raise ValueError("a waiting call names no place in the checkpoint's trajectory")
    ran = ToolUseBlock(
        text(call["id"], "call id", empty=False),
        text(call["name"], "tool name", empty=False),
        dict(arguments),
    )
    if (ran.id, ran.name) != (made[place].id, made[place].name):
        raise ValueError("a waiting call is not the call the paused turn holds at its place")
    if kind == NESTED:
        return Waiting(ran, kind, None, place, slot, below(item, depth))
    if "below" in item:
        raise ValueError("only a sub-agent's call holds a paused run")
    shown = item.get("shown")
    if shown is not None and not isinstance(shown, Mapping):
        raise ValueError("a waiting call's arguments must be a mapping")
    return Waiting(ran, kind, decision_from_dict(item["decision"]), place, slot, shown=shown)


def check_waiting(waiting: Sequence[Waiting], answers: Sequence[ToolResultBlock | None]) -> None:
    """Refuse waiting calls that are not distinct, and a paused turn that
    leaves a call neither answered nor waiting."""
    places = [each.place for each in waiting]
    ids = [each.call.id for each in waiting]
    if not waiting or len(set(places)) != len(places) or len(set(ids)) != len(ids):
        raise ValueError("the checkpoint's waiting calls must be distinct calls with distinct ids")
    if len({each.slot for each in waiting}) != len(waiting):
        raise ValueError("the checkpoint's waiting calls must hold distinct places")
    if any((block is None) != (k in places) for k, block in enumerate(answers)):
        raise ValueError("the checkpoint's paused turn must answer every call that is not waiting")


def below(item: Mapping[str, Any], depth: int) -> Checkpoint:
    """The sub-agent's paused run a nested waiting call holds."""
    if depth >= MAX_DEPTH:
        raise ValueError(
            f"the checkpoint nests paused sub-agents more than {MAX_DEPTH} deep, deeper than "
            "sub-agents run"
        )
    below = Checkpoint._nested(mapping(item["below"], "sub-agent's paused run"), depth + 1)
    if not below.pending:
        raise ValueError("a sub-agent's call in the checkpoint holds a run that is not paused")
    return below


# -- taking a checkpoint up once -----------------------------------------------------------

#: The field of a checkpoint record a resume sets when it takes the record up.
CLAIMED = "claimed"


@dataclasses.dataclass
class Origin:
    """Where a stretch of a session's run starts. Internal.

    Attributes:
        digest: The session as it stood when the stretch started: its
            identity, conversation, taint and state, hashed (see
            :mod:`adapt_agent.harness.session`). Every checkpoint the stretch
            writes carries it, so the session can tell a checkpoint that
            starts from it, as it stands, from any other.
        run_id: The run's id, set by the run once it has one, so the session
            can look for its checkpoint if the run raises.
    """

    digest: str
    run_id: str | None = None


def origin_of(checkpoint: Checkpoint) -> str | None:
    """The :attr:`Origin.digest` of the stretch that wrote ``checkpoint``, or
    ``None`` if a session did not start it."""
    origin = checkpoint._record.get("origin")
    return origin if isinstance(origin, str) else None


def claimed(
    record: Mapping[str, Any], *, origin: str | None, state: Mapping[str, Any] | None
) -> dict[str, Any]:
    """A copy of checkpoint ``record`` as a resume takes it up: written by the
    stretch the resume starts (one after the record's), marked :data:`CLAIMED`,
    starting from ``origin`` (left out for a resume no session started), and
    holding ``state`` when the resumed run works on a state of its own (a
    session's), else the record's.

    A copy of a paused result that a stream yielded is never resumed from a
    record marked :data:`CLAIMED`: the state it paused with has been taken up
    already."""
    taken = decode(encode(record))
    taken["stretch"] = count(record["stretch"], "stretch") + 1
    taken[CLAIMED] = True
    if origin is None:
        taken.pop("origin", None)
    else:
        taken["origin"] = origin
    if state is not None:
        taken["state"] = json_copy(dict(state), "the run's state")
    return taken


def claim(
    store: Store,
    record: Mapping[str, Any],
    *,
    origin: str | None = None,
    state: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Take up checkpoint ``record`` for a resume, once: replace the record
    ``store`` keeps for its run with :func:`claimed`, only if what it keeps is
    still ``record`` (see :func:`~adapt_agent.harness.stores.swap`). Returns
    the record put. Called before any call the run waits on is answered.

    Raises:
        ValueError: The store no longer keeps ``record`` for the run: it has
            been resumed already, has finished, has moved on, or was never
            kept there. Nothing has run.
    """
    run_id = record["run_id"]
    taken = claimed(record, origin=origin, state=state)
    if not swap(store, checkpoint_key(run_id), record, taken):
        raise ValueError(
            f"run {run_id} cannot be resumed from this state: the checkpoint store "
            "no longer keeps it (the run has been resumed already, has finished or has moved "
            f"on since, or was kept elsewhere); load what it keeps with load_checkpoint({run_id!r})"
        )
    return taken


# -- what a checkpoint is, to its user ---------------------------------------------------


class Checkpoint:
    """A run's state, to carry it on from with :meth:`Agent.resume
    <adapt_agent.harness.Agent.resume>`.

    A paused run's :attr:`RunResult.checkpoint
    <adapt_agent.harness.result.RunResult.checkpoint>` is one, and so is what
    :meth:`Agent.load_checkpoint <adapt_agent.harness.Agent.load_checkpoint>`
    reads from a store. :meth:`to_record` gives the JSON-safe record, to keep
    in a :class:`~adapt_agent.harness.stores.Store` and resume in another
    process, with a new :class:`~adapt_agent.harness.Agent` built the same way.

    **It is trusted input** (see the module docs): it holds the conversation as
    the model wrote it. Its ``repr`` names the run, never its content.

    Args:
        record: A checkpoint record, as :meth:`to_record` gives it. The
            checkpoint keeps its own copy.

    Raises:
        ValueError: ``record`` is not a checkpoint this release reads.
    """

    __slots__ = ("_record", "_state")

    def __init__(self, record: Mapping[str, Any]):
        self._take(record, 0)

    @classmethod
    def _nested(cls, record: Mapping[str, Any], depth: int) -> Checkpoint:
        """A sub-agent's paused run, as the run above it holds it, ``depth``
        deep. Internal."""
        checkpoint = cls.__new__(cls)
        checkpoint._take(record, depth)
        return checkpoint

    def _take(self, record: Mapping[str, Any], depth: int) -> None:
        if not isinstance(record, Mapping):
            raise ValueError(f"a checkpoint record must be a mapping, not {type(record).__name__}")
        try:
            copied = decode(encode(record))  # its own copy, and JSON-safe
        except (TypeError, ValueError) as exc:
            raise ValueError(f"a checkpoint record must be JSON data: {exc}") from None
        self._state = read(copied, depth=depth)
        self._record = copied

    def __repr__(self) -> str:
        return (
            f"Checkpoint(run_id={self.run_id!r}, agent={self.agent!r}, turns={self.turns}, "
            f"pending={len(self.pending)})"
        )

    @property
    def run_id(self) -> str:
        """The run's id."""
        return self._state.run_id

    @property
    def agent(self) -> str:
        """The name of the agent that ran it."""
        return self._state.agent

    @property
    def turns(self) -> int:
        """Model calls the run had made."""
        return self._state.turns

    @property
    def pending(self) -> tuple[PendingCall, ...]:
        """The calls the run is waiting on, in call order (empty for a
        checkpoint written after a turn): those of a sub-agent's paused run in
        the place of the call that started it, each with that call's id at
        the front of its path."""
        return reported(self._state)

    def to_record(self) -> dict[str, Any]:
        """The checkpoint as JSON-safe data (a fresh copy)."""
        return decode(encode(self._record))

    def state(self) -> State:
        """The run's state, read into fresh objects. Internal."""
        return read(self._record)


def reported(state: State) -> tuple[PendingCall, ...]:
    """Every call ``state`` waits on, as :attr:`RunResult.pending
    <adapt_agent.harness.result.RunResult.pending>` shows them, in call order
    (see :meth:`Waiting.reported`)."""
    paused = state.paused
    if paused is None:
        return ()
    return tuple(call for each in paused.waiting for call in each.reported())


def check_agent(agent: Agent, state: State) -> None:
    """Refuse to carry ``state`` on with an agent that did not run it.

    Raises:
        ValueError: The agent's name is not the one in the checkpoint, or a
            call the run is waiting on names a tool the agent does not offer
            (one from a source of the agent's, such as an MCP server, counts
            as offered if the source could offer it), or a deferred call's
            tool is not deferred, or a sub-agent's call names a tool that is
            not an agent tool whose agent could carry on the sub-agent's
            paused run (checked the same way, at every depth).
    """
    if state.agent != agent.name:
        raise ValueError(
            f"run {state.run_id} was run by agent {state.agent!r}, not {agent.name!r}; resume it "
            "with the agent that ran it"
        )
    if state.paused is None:
        return
    tools = {item.name: item for item in agent.run_tools()}
    sources = [*agent.run_servers(), *agent.tool_sources, *agent.skill_sources]
    for each in state.paused.waiting:
        tool = tools.get(each.call.name)
        check_offered(agent, state.run_id, each, tool, sources)
        if each.below is not None:
            if not isinstance(tool, AgentTool):
                raise ValueError(
                    f"run {state.run_id} is waiting on a sub-agent's run started by a call to "
                    f"{each.call.name!r}, which is not an agent tool of agent {agent.name!r}"
                )
            check_agent(tool.agent, each.below.state())


def check_offered(
    agent: Agent, run_id: str, each: Waiting, tool: Tool | None, sources: Sequence[Source]
) -> None:
    """Refuse a waiting call to a tool ``agent`` does not offer (one that a
    source of ``sources`` could give counts as offered), and a deferred call
    to a tool that is not deferred."""
    name = each.call.name
    if tool is None and not any(source.offers(name) for source in sources):
        raise ValueError(
            f"run {run_id} is waiting on a call to {name!r}, which agent "
            f"{agent.name!r} does not offer"
        )
    if each.kind == DEFERRED and (tool is None or not tool.deferred):
        raise ValueError(
            f"run {run_id} is waiting on a result for {name!r}, which is not a "
            f"deferred tool of agent {agent.name!r}"
        )


def check_answers(
    state: State, decisions: Mapping[str, Any] | None, results: Mapping[str, Any] | None
) -> tuple[dict[str, bool], dict[str, Any], dict[str, tuple[dict[str, bool], dict[str, Any]]]]:
    """The decisions and results for the calls ``state`` is waiting on.

    ``decisions`` must name exactly the calls waiting for approval, each with
    ``True`` or ``False``, and ``results`` exactly the deferred calls, each by
    its :attr:`PendingCall.key <adapt_agent.harness.result.PendingCall.key>`:
    a call of a sub-agent's paused run by its path and id, at any depth.

    Returns the answers for the run's own calls, by call id (decisions, then
    results), and for each call that holds a sub-agent's paused run, by that
    call's id, the decisions and results for the sub-agent's calls, keyed as
    the sub-agent's run names them (its call's id taken off the front).

    Raises:
        ValueError: Anything else: a call left out, a key that names no call
            waiting for that answer (one under another sub-agent's call, or
            with a wrong path, included), a decision that is not a bool, or
            any answer for a run that is waiting on nothing.
    """
    decisions = {} if decisions is None else decisions
    results = {} if results is None else results
    for label, given in (("decisions", decisions), ("results", results)):
        if not isinstance(given, Mapping):
            raise ValueError(f"{label} must be a mapping of call keys, not {type(given).__name__}")
    waiting = {call.key: call.kind for call in reported(state)}
    if not waiting and (decisions or results):
        raise ValueError(
            f"run {state.run_id} is not waiting on any call, so it takes no decisions or results"
        )
    check_named(waiting, decisions, results)
    for key, value in decisions.items():
        if type(value) is not bool:
            raise ValueError(f"the decision for call {key!r} must be True or False, not {value!r}")
    decided, decisions_below = route(decisions)
    given, results_below = route(results)
    return decided, given, answers_below(state, decisions_below, results_below)


def check_named(
    waiting: Mapping[str, str], decisions: Mapping[str, Any], results: Mapping[str, Any]
) -> None:
    """Refuse ``decisions`` and ``results`` unless they name exactly the calls
    in ``waiting`` (each key's kind) that wait for a decision and a result."""
    approvals = {key for key, kind in waiting.items() if kind == APPROVAL}
    deferred = {key for key, kind in waiting.items() if kind == DEFERRED}
    for key in decisions:
        if key in deferred:
            raise ValueError(
                f"call {key!r} is waiting for a result, not a decision; pass it in results="
            )
    unknown = [key for key in decisions if key not in approvals]
    if unknown:
        raise ValueError(
            f"decisions name calls that are not waiting for approval: {names(unknown)}"
        )
    for key in results:
        if key in approvals:
            raise ValueError(
                f"call {key!r} is waiting for a decision, not a result; pass it in decisions="
            )
    extra = [key for key in results if key not in deferred]
    if extra:
        raise ValueError(f"results name calls that are not waiting for a result: {names(extra)}")
    missing = sorted(approvals - set(decisions))
    if missing:
        raise ValueError(f"decisions must name every call waiting for approval: {names(missing)}")
    missing = sorted(deferred - set(results))
    if missing:
        raise ValueError(f"results must name every deferred call: {names(missing)}")


def answers_below(
    state: State,
    decisions: Mapping[str, dict[str, bool]],
    results: Mapping[str, dict[str, Any]],
) -> dict[str, tuple[dict[str, bool], dict[str, Any]]]:
    """For each waiting call that holds a sub-agent's paused run, by its id,
    the decisions and results :func:`route` sent that run."""
    below: dict[str, tuple[dict[str, bool], dict[str, Any]]] = {}
    for each in [] if state.paused is None else state.paused.waiting:
        if each.below is not None:
            held = each.call.id
            below[held] = (decisions.get(held, {}), results.get(held, {}))
    return below


def route(given: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """``given``, checked already, split into the answers for the run's own
    calls, by id, and those for each sub-agent's paused run, by the id of the
    call that holds it, keyed as that run names its calls."""
    own: dict[str, Any] = {}
    below: dict[str, dict[str, Any]] = {}
    for key, value in given.items():
        first, *path = split_key(key)
        if path:
            below.setdefault(first, {})[pending_key(path[:-1], path[-1])] = value
        else:
            own[first] = value
    return own, below


def names(keys: Sequence[Any]) -> str:
    return ", ".join(repr(key) for key in keys)


# -- encoding the parts --------------------------------------------------------------


def decision_to_dict(decision: ToolDecision) -> dict[str, Any]:
    return {
        "action": decision.action,
        "tool_name": decision.tool_name,
        "threats": list(decision.threats),
        "report_only": decision.report_only,
        "agent_id": decision.agent_id,
    }


def decision_from_dict(data: Any) -> ToolDecision:
    data = mapping(data, "gate decision")
    threats = checked_list(data["threats"], "threats")
    if not all(isinstance(threat, str) for threat in threats):
        raise ValueError("a gate decision's threats must be text")
    action = data["action"]
    if action not in ("allow", "block", "ask"):
        raise ValueError(f"a gate decision's action must be allow, block or ask, not {action!r}")
    return ToolDecision(
        action,
        text(data["tool_name"], "tool name"),
        tuple(threats),
        flag(data["report_only"], "report only"),
        text(data["agent_id"], "agent id"),
    )


def verdict_to_dict(verdict: GateVerdict) -> dict[str, Any]:
    out: dict[str, Any] = {
        "phase": verdict.phase,
        "tool_use_id": verdict.tool_use_id,
        "decision": decision_to_dict(verdict.decision),
    }
    if verdict.approved is not None:
        out["approved"] = verdict.approved
    return out


def verdict_from_dict(data: Any) -> GateVerdict:
    data = mapping(data, "gate verdict")
    approved = data.get("approved")
    if approved is not None and type(approved) is not bool:
        raise ValueError("a gate verdict's approval must be True, False or absent")
    phase = data["phase"]
    if phase not in ("call", "result", "description"):
        raise ValueError(
            f"a gate verdict's phase must be call, result or description, not {phase!r}"
        )
    return GateVerdict(
        phase,
        text(data["tool_use_id"], "tool use id"),
        decision_from_dict(data["decision"]),
        approved,
    )


def retrieval_from_list(data: Any) -> tuple[Retrieval, ...]:
    """What a run's sources chose for it, as :meth:`Retrieval.to_dict
    <adapt_agent.harness.result.Retrieval.to_dict>` wrote each."""
    return tuple(retrieval_from_dict(item) for item in checked_list(data, "retrieval"))


def retrieval_from_dict(data: Any) -> Retrieval:
    data = mapping(data, "retrieval")
    backend, reason = data["backend"], data["fallback_reason"]
    return Retrieval(
        text(data["source"], "retrieval's source", empty=False),
        tuple(
            offered_from_dict(item) for item in checked_list(data["offered"], "retrieval's offers")
        ),
        None if backend is None else text(backend, "retrieval's backend"),
        flag(data["fallback"], "retrieval's fallback"),
        None if reason is None else text(reason, "retrieval's fallback reason"),
    )


def offered_from_dict(data: Any) -> Offered:
    data = mapping(data, "retrieval's offer")
    score = data["score"]
    if not number(score):
        raise ValueError("the checkpoint's retrieval scores must be numbers")
    return Offered(
        text(data["name"], "offered name", empty=False),
        float(score),
        text(data["id"], "offered id", empty=False),
    )


def call_to_dict(call: ToolCall, shown: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """``call`` as a checkpoint record holds it, with the arguments the gate saw
    (``shown``) where they are not just its own. A checkpoint from 0.13.1 or
    before has none: its rules did not see the defaults either."""
    data = {
        "name": call.name,
        "arguments": to_jsonable(call.arguments),
        "result": to_jsonable(call.result),
        "id": call.id,
    }
    if shown is not None and shown != call.arguments:
        data["shown"] = to_jsonable(shown)
    return data if call.type is None else {**data, "type": call.type}


def call_from_dict(data: Any) -> ToolCall:
    data = mapping(data, "tool call")
    arguments = data["arguments"]
    if not isinstance(arguments, Mapping):
        raise ValueError("a tool call's arguments must be a mapping")
    call_id = data["id"]
    if call_id is not None and not isinstance(call_id, str):
        raise ValueError("a tool call's id must be text")
    kind = data.get("type")
    if kind is not None and not isinstance(kind, str):
        raise ValueError("a tool call's type must be text")
    return ToolCall(text(data["name"], "tool name"), dict(arguments), data["result"], call_id, kind)


def summary_from_dict(data: Any) -> Summary:
    data = mapping(data, "summary")
    replaced = read_messages(data["replaced"], data.get("hidden", []))
    return Summary(
        count(data["turn"], "summary turn"), text(data["text"], "summary"), tuple(replaced)
    )


def read_messages(data: Any, hidden: Any) -> list[Message]:
    messages = [
        Message.from_dict(mapping(item, "message")) for item in checked_list(data, "messages")
    ]
    restore(messages, hidden)
    return messages


def mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"the checkpoint's {label} must be a mapping")
    return value


def checked_list(value: Any, label: str) -> list[Any]:
    if not isinstance(value, list):
        raise ValueError(f"the checkpoint's {label} must be a list")
    return value


def text(value: Any, label: str, *, empty: bool = True) -> str:
    if not isinstance(value, str) or (not empty and not value):
        raise ValueError(f"the checkpoint's {label} must be text")
    return value


def count(value: Any, label: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"the checkpoint's {label} must be a whole number")
    return value


def flag(value: Any, label: str) -> bool:
    if type(value) is not bool:
        raise ValueError(f"the checkpoint's {label} must be true or false")
    return value


def run_state(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError("the checkpoint's state must be a mapping")
    state: dict[str, Any] = json_copy(dict(value), "the checkpoint's state")
    return state


def number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def origin(value: Any) -> str | None:
    if value is not None and (not isinstance(value, str) or not value):
        raise ValueError("the checkpoint's origin must be text")
    return value


__all__ = [
    "AWAITING_APPROVAL",
    "CHECKPOINT_FORMAT",
    "CHECKPOINT_PREFIX",
    "CHECKPOINT_VERSION",
    "DEFER",
    "Checkpoint",
    "checkpoint_key",
]
