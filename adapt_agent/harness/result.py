"""What one harness run returns: :class:`RunResult`."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, ClassVar

from adapt_agent.core.governance import ToolDecision
from adapt_agent.core.messages import Message, messages_to_dicts
from adapt_agent.harness.tools import to_jsonable
from adapt_agent.optimization.extractors import Trajectory
from adapt_agent.optimization.providers import TokenUsage
from adapt_agent.security.taint_tracker import TaintLevel

if TYPE_CHECKING:
    from adapt_agent.harness.resume import Checkpoint
    from adapt_agent.harness.rollout import Rollout

#: Every value :attr:`RunResult.stop_reason` can take.
RUN_STOP_REASONS = frozenset(
    {
        "end_turn",
        "stop_sequence",
        "refusal",
        "pause_turn",
        "max_turns",
        "max_tool_calls",
        "max_repeat_tool_calls",
        "timeout",
        "budget",
        "invalid_output",
        "max_tokens",
        "awaiting_approval",
        "handoff",
    }
)

#: The kinds of :attr:`PendingCall.kind`: waiting for approval, or for a deferred tool's result.
APPROVAL = "approval"
DEFERRED = "deferred"
#: The kind of a dry run's call that would simply have run.
ALLOWED = "allowed"


@dataclasses.dataclass(frozen=True)
class GateVerdict:
    """One gate verdict in a run, with where it was given and what came of it.

    Attributes:
        phase: ``"call"`` (before the tool ran), ``"result"`` (before its
            result reached the model) or ``"description"`` (as the run loaded
            the tool or skill, before it was offered: see
            :mod:`adapt_agent.harness.sources`).
        tool_use_id: The call it concerns.
        decision: The gate's :class:`~adapt_agent.core.governance.ToolDecision`.
        approved: For a call the gate said needs approval: whether it was
            approved. ``None`` otherwise.
    """

    phase: str
    tool_use_id: str
    decision: ToolDecision
    approved: bool | None = None

    @property
    def tool_name(self) -> str:
        return self.decision.tool_name

    @property
    def action(self) -> str:
        """The gate's own verdict: ``"allow"``, ``"block"`` or ``"ask"``."""
        return self.decision.action

    @property
    def threats(self) -> tuple[str, ...]:
        return self.decision.threats

    @property
    def outcome(self) -> str:
        """What happened: ``"allow"`` or ``"block"`` (an ask resolves to one of them)."""
        if self.decision.needs_approval:
            return "allow" if self.approved else "block"
        return "block" if self.decision.blocked else "allow"

    @property
    def blocked(self) -> bool:
        return self.outcome == "block"

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "phase": self.phase,
            "tool_use_id": self.tool_use_id,
            "tool_name": self.tool_name,
            "action": self.action,
            "outcome": self.outcome,
            "threats": list(self.threats),
            "report_only": self.decision.report_only,
        }
        if self.approved is not None:
            out["approved"] = self.approved
        return out


@dataclasses.dataclass(frozen=True)
class RoutingDecision:
    """One thing a decision model settled in a run, or an escalation (see
    :mod:`adapt_agent.harness.routing`).

    Attributes:
        point: ``"route"`` (the route picked at the start), ``"effort"`` (the
            one picked again for a later turn), ``"draft"`` (whether a lighter
            route's answer stands), ``"escalate"`` (the move to the agent's own
            model, which asks nothing) or ``"ask"`` (an
            :class:`~adapt_agent.harness.routing.Ask` about a tool call).
        route: The route the run is on afterwards; ``"default"`` is the
            agent's own model and settings, and an agent with no router is
            always on it.
        reason: Why the agent's own model was used although it was not chosen,
            why the run escalated, or for an ask, the threat label it added.
            Empty when there is nothing to explain.
        fell_back: Whether the decision could not be used (an error, a timeout,
            low confidence, an unknown route), so the careful side was taken.
        confidence: How sure the model was of its choice of route, if it answered.
        probabilities: The probability of each route, or of ``"yes"``.
        model: The decision model asked; empty for an escalation.
        tool: For an ask, the tool's name.
    """

    point: str
    route: str
    reason: str = ""
    fell_back: bool = False
    confidence: float | None = None
    probabilities: Mapping[str, float] = dataclasses.field(default_factory=dict)
    model: str = ""
    tool: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {**dataclasses.asdict(self), "probabilities": dict(self.probabilities)}


@dataclasses.dataclass(frozen=True)
class Summary:
    """A summary that replaced the conversation part-way through a run
    (see :class:`~adapt_agent.harness.context.Summarize`).

    Attributes:
        turn: Model calls made before it.
        text: The summary the model wrote.
        replaced: The messages it replaced, oldest first.
    """

    turn: int
    text: str
    replaced: tuple[Message, ...]

    def to_dict(self) -> dict[str, Any]:
        return {"turn": self.turn, "text": self.text, "replaced": messages_to_dicts(self.replaced)}


@dataclasses.dataclass(frozen=True)
class PendingCall:
    """A tool call that has not run: one a paused run is waiting on (see
    :mod:`adapt_agent.harness.resume`), or one a dry run would have made (see
    :attr:`RunResult.planned`).

    Attributes:
        id: The call's own id, as the model wrote it. ``decisions=`` and
            ``results=`` name the call by :attr:`key`, which for a call of the
            paused run itself is this id (escaped, see :func:`pending_key`).
        name: The tool's name.
        arguments: The arguments the gate checked (after any ``before_tool``
            hooks), as JSON data. A call approved on resume is checked again
            with these, and runs with them.
        kind: ``"approval"``: the gate says the call needs a person's
            approval (``Agent(approve=DEFER)``). ``"deferred"``: a call to a
            tool made with ``deferred=True``, which the gate has passed and a
            person, or a job elsewhere, answers. ``"allowed"``, in a dry run
            only: the gate has passed the call and nothing else stops it.
        reason: For an approval, the gate's reason, as the model would be
            told it (the tool's name and the threat labels, never the
            arguments); ``None`` for a deferred call.
        threats: For an approval, the gate's threat labels.
        path: Where the call waits, outermost first. Empty for a call of the
            paused run itself. A run that holds another run re-reports that
            run's waiting calls with one part added at the front: a parent
            adds the id of the call that started the sub-agent, and a
            composition adds the name of the step's agent.
    """

    id: str
    name: str
    arguments: Mapping[str, Any]
    kind: str
    reason: str | None = None
    threats: tuple[str, ...] = ()
    path: tuple[str, ...] = ()

    @property
    def key(self) -> str:
        """What ``decisions=`` or ``results=`` names the call by: see :func:`pending_key`."""
        return pending_key(self.path, self.id)

    def within(self, part: str) -> PendingCall:
        """The same call, re-reported by the run that holds the paused one."""
        return dataclasses.replace(self, path=(part, *self.path))

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.id,
            "name": self.name,
            "arguments": to_jsonable(dict(self.arguments)),
            "kind": self.kind,
        }
        if self.reason is not None:
            out["reason"] = self.reason
        if self.threats:
            out["threats"] = list(self.threats)
        if self.path:
            out["path"] = list(self.path)
        return out


@dataclasses.dataclass(frozen=True)
class Offered:
    """A tool or skill a source chose for a run (see :class:`Retrieval`).

    Attributes:
        name: What the run offered it as (``"dotfetch__shop__lookup_order"``).
        score: How well it fitted the run's input, on the scale of the backend
            that chose it.
        id: What its source calls it (``"shop.lookup_order"``).
    """

    name: str
    score: float
    id: str


@dataclasses.dataclass(frozen=True)
class Retrieval:
    """What a source that chooses for each run chose for this one (see
    :mod:`adapt_agent.harness.dotfetch`).

    Attributes:
        source: The source's name: ``"dotfetch"`` for tools,
            ``"dotfetch_skills"`` for skills.
        offered: What the run was offered, best first. One the gate blocked,
            or whose name was taken, is not here.
        backend: What chose them: ``"selector"`` (a decision model) or
            ``"semantic"`` (a vector search). ``None`` where the source does
            not say, as for skills.
        fallback: Whether another backend had to stand in for the selector.
        fallback_reason: Why it did, in the source's own words.
    """

    source: str
    offered: tuple[Offered, ...] = ()
    backend: str | None = None
    fallback: bool = False
    fallback_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "offered": [dataclasses.asdict(each) for each in self.offered],
            "backend": self.backend,
            "fallback": self.fallback,
            "fallback_reason": self.fallback_reason,
        }


def pending_key(path: Sequence[str], call_id: str) -> str:
    """The key that names a waiting call in ``decisions=`` and ``results=``.

    The parts (``path``, then the call's own id) are joined with ``/``, each
    with ``%`` written as ``%25`` and ``/`` as ``%2F`` first, so two different
    calls never share a key. A call of the paused run itself, whose id holds
    neither character, is named by its id alone.
    """
    return "/".join(escaped(part) for part in (*path, call_id))


def split_key(key: str) -> tuple[str, ...]:
    """The parts of a key :func:`pending_key` made, unescaped.

    Raises:
        ValueError: ``key`` is not a string, has an empty part, or is not
            one :func:`pending_key` could have made.
    """
    if not isinstance(key, str) or not key:
        raise ValueError(f"a pending call's key must be a non-empty string, got {key!r}")
    parts = tuple(unescaped(part) for part in key.split("/"))
    if not all(parts) or pending_key(parts[:-1], parts[-1]) != key:
        raise ValueError(f"{key!r} is not a pending call's key")
    return parts


def escaped(part: str) -> str:
    return part.replace("%", "%25").replace("/", "%2F")


def unescaped(part: str) -> str:
    return part.replace("%2F", "/").replace("%25", "%")


@dataclasses.dataclass
class RunResult:
    """The outcome of :meth:`Agent.run <adapt_agent.harness.Agent.run>`.

    The existing extractors read it directly: ``extract_output_text`` takes
    :attr:`output`, ``extract_usage`` takes :attr:`usage` priced for
    :attr:`model`, and ``extract_trajectory`` takes :attr:`trajectory`. So a
    harness agent can be scored by every trajectory and budget metric with no
    adapter.

    Attributes:
        output: The final assistant text. ``""`` for a run that a limit stopped
            (``"max_turns"``, ``"max_tool_calls"``, ``"max_repeat_tool_calls"``,
            ``"timeout"``, ``"budget"`` or ``"pause_turn"``): the model gave no
            answer, and what it wrote on the way, its reasoning perhaps, is only
            in :attr:`messages`. For an agent with an ``output_type``, the JSON
            text of its typed answer, as the gate's output check passed it.
        messages: The conversation as it stands at the end, reusable as
            ``history=`` for the next run. After a summary it starts from the
            summary, and the messages it replaced are in :attr:`summaries`.
        trajectory: Every tool call the model asked for, in order, with its
            result -- blocked and failed calls included, with the refusal or
            error as their result. ``steps`` is the number of model calls.
        decisions: Every gate verdict on a tool call or result, in order
            (:class:`GateVerdict`).
        usage: Token usage summed over the run's model calls.
        cost_usd: What those calls cost, or ``None`` when no price is known
            for the model -- never ``0.0`` for an unknown cost, so it cannot
            look free to a budget.
        stop_reason: ``"end_turn"``, ``"stop_sequence"``, ``"refusal"``, or a
            limit: ``"max_turns"``, ``"max_tool_calls"``,
            ``"max_repeat_tool_calls"`` (the model kept making the same calls,
            under ``on_repeat="stop"``), ``"timeout"``, ``"budget"`` (the agent's :class:`~adapt_agent.harness.budget.Budget`
            was spent) or ``"pause_turn"`` (too many paused turns);
            ``"invalid_output"`` when no typed answer was accepted within the
            agent's ``output_retries``; ``"max_tokens"`` when a reply was cut
            off in a run recorded to train on (any other run raises);
            ``"awaiting_approval"`` when the run
            paused for the calls in :attr:`pending` (see
            :mod:`adapt_agent.harness.resume`); ``"handoff"`` for a step of a
            :func:`~adapt_agent.harness.composition.handoff` that handed the
            conversation to another agent.
        model: The model that answered (the last turn).
        run_id: A unique id for the run (also the trace id).
        duration_s: Wall-clock seconds.
        agent: The agent's name.
        summaries: Each summary that replaced the conversation, in order
            (:class:`Summary`); empty unless the agent has a
            :class:`~adapt_agent.harness.context.Summarize` policy.
        data: For an agent with an ``output_type``, the accepted answer read
            into that type, after its output validators; ``None`` otherwise,
            and whenever no answer was accepted.
        provider: The name of the provider that answered the last turn: the
            agent's own, or one of its fallbacks.
        fallback_calls: Model calls a fallback answered, summaries included
            (``0`` when the agent's own provider answered every one).
        taint_level: How tainted the conversation is by untrusted content
            (see :mod:`~adapt_agent.harness.taint`): ``UNTAINTED`` unless the
            model has read a result from an untrusted tool, in this run or one
            its history came from.
        taint_sources: The names of the tools whose results tainted it (and
            of any untrusted context provider whose text did), in the order
            they first did; never any of the content.
        pending: For a paused run (``stop_reason="awaiting_approval"``), the
            calls it is waiting on (:class:`PendingCall`), in call order;
            empty otherwise. :attr:`output` is then ``""`` and :attr:`messages`
            end at the last turn every call of which was answered.
        checkpoint: For a paused run, its state, to carry it on with
            :meth:`Agent.resume <adapt_agent.harness.Agent.resume>` (a
            :class:`~adapt_agent.harness.resume.Checkpoint`); ``None``
            otherwise, and in a copy a stream or a run log is given. It is the
            replay record, so it holds what the gate kept from view.
        dry_run: Whether this was a dry run (``agent.run(..., dry_run=True)``).
        planned: For a dry run, the calls it would have made, sub-agents'
            included, in the order the gate checked them: each a
            :class:`PendingCall` whose ``kind`` says whether it would have run
            (``"allowed"``), asked a person (``"approval"``) or waited for a
            result (``"deferred"``). Calls the gate refused are not among
            them: see :attr:`blocked`.
        tools_offered: The names of the tools the model was offered, in order:
            the agent's own, then those its sources loaded for the run.
        retrieval: What each source that chooses for each run chose for this
            one (:class:`Retrieval`); empty for an agent with none.
        routing: What the agent's decision models settled, in order: the
            route, any escalation and each ask (:class:`RoutingDecision`).
            Empty without a ``router`` or ``ask``. A sub-agent's are not among
            them.
        rollout: The exact tokens of the run, to train on (a
            :class:`~adapt_agent.harness.rollout.Rollout`), for an agent whose
            provider records them; ``None`` otherwise, and in a copy a stream
            or a run log is given. It holds what the gate kept from view.
    """

    output: str
    messages: list[Message]
    trajectory: Trajectory
    decisions: list[GateVerdict]
    usage: TokenUsage
    cost_usd: float | None
    stop_reason: str
    model: str
    run_id: str
    duration_s: float
    agent: str = "agent"
    summaries: list[Summary] = dataclasses.field(default_factory=list)
    data: Any = None
    provider: str = ""
    fallback_calls: int = 0
    taint_level: TaintLevel = TaintLevel.UNTAINTED
    taint_sources: tuple[str, ...] = ()
    pending: tuple[PendingCall, ...] = ()
    checkpoint: Checkpoint | None = dataclasses.field(default=None, repr=False, compare=False)
    dry_run: bool = False
    planned: tuple[PendingCall, ...] = ()
    tools_offered: tuple[str, ...] = ()
    retrieval: tuple[Retrieval, ...] = ()
    routing: list[RoutingDecision] = dataclasses.field(default_factory=list)
    rollout: Rollout | None = dataclasses.field(default=None, repr=False, compare=False)

    #: Marks a run result for the extractors, which read a plain dataclass as structured output.
    _adapt_harness_result: ClassVar[bool] = True

    def __str__(self) -> str:
        return self.output

    @property
    def blocked(self) -> list[GateVerdict]:
        """The verdicts that refused a call or withheld a result."""
        return [verdict for verdict in self.decisions if verdict.blocked]

    @property
    def tainted(self) -> bool:
        """Whether the model has read untrusted content (see :attr:`taint_level`)."""
        return self.taint_level is not TaintLevel.UNTAINTED

    def to_record(self) -> dict[str, Any]:
        """The run as JSON-safe data, for a JSONL log. A paused run's record
        adds ``"pending"``, a dry run's ``"dry_run"`` and ``"planned"``, one
        whose sources chose for it ``"retrieval"``, and one with routing
        decisions ``"routing"``; the checkpoint and the rollout are never part
        of it."""
        record: dict[str, Any] = {
            "run_id": self.run_id,
            "agent": self.agent,
            "model": self.model,
            "provider": self.provider,
            "fallback_calls": self.fallback_calls,
            "output": self.output,
            "stop_reason": self.stop_reason,
            "duration_s": round(self.duration_s, 6),
            "usage": {
                "input_tokens": self.usage.input_tokens,
                "output_tokens": self.usage.output_tokens,
                "calls": self.usage.calls,
            },
            "cost_usd": self.cost_usd,
            "taint_level": self.taint_level.name,
            "taint_sources": list(self.taint_sources),
            "trajectory": {
                "steps": self.trajectory.steps,
                "tool_calls": [to_jsonable(call.to_dict()) for call in self.trajectory.tool_calls],
            },
            "decisions": [verdict.to_dict() for verdict in self.decisions],
            "tools_offered": list(self.tools_offered),
            "messages": messages_to_dicts(self.messages),
            "summaries": [summary.to_dict() for summary in self.summaries],
            "data": to_jsonable(self.data),
        }
        if self.pending:
            record["pending"] = [call.to_dict() for call in self.pending]
        if self.dry_run:
            record["dry_run"] = True
            record["planned"] = [call.to_dict() for call in self.planned]
        if self.retrieval:
            record["retrieval"] = [each.to_dict() for each in self.retrieval]
        if self.routing:
            record["routing"] = [decision.to_dict() for decision in self.routing]
        return record


__all__ = [
    "ALLOWED",
    "APPROVAL",
    "DEFERRED",
    "RUN_STOP_REASONS",
    "GateVerdict",
    "Offered",
    "PendingCall",
    "Retrieval",
    "RoutingDecision",
    "RunResult",
    "Summary",
    "pending_key",
    "split_key",
]
