"""Pausing a composition, and carrying it on: its checkpoint and resume.

A :mod:`composition <adapt_agent.harness.composition>` pauses when one of its
steps pauses (see :mod:`adapt_agent.harness.resume`): an ``ask`` under
``approve=DEFER`` in a step whose agent has no approver of its own, or a call
to a deferred tool. Each step's run is given a
:class:`~adapt_agent.harness.subagents.ParentRun` that lets it pause, so it
pauses exactly as a top-level run would, and hands its paused result, with its
own :class:`~adapt_agent.harness.resume.Checkpoint`, back to the composition.
The composition then stops too, with ``stop_reason="awaiting_approval"``. Its
:attr:`~adapt_agent.harness.result.RunResult.pending` re-reports each waiting
call with the step's agent name in front of its path (see
:meth:`PendingCall.within <adapt_agent.harness.result.PendingCall.within>`),
so ``decisions=`` and ``results=`` name a step's call as ``"<agent>/<call
id>"``.

**The checkpoint.** A :class:`CompositionCheckpoint` is JSON data, with its own
``format`` (:data:`COMPOSITION_CHECKPOINT_FORMAT`) and ``version``. It holds
the composition's name, kind and agents, where the run stands (its position:
the step, the loop's round, the handoff's agent in charge and count, or the
parallel's phase), each finished step's result (enough to rebuild the
composition's result), each paused step's own checkpoint, the run's shared
state, its spend, taint, duration and stretch. It never holds the deps. Like
an agent's checkpoint, **it is trusted input**: the paused steps' conversations
are kept as their models wrote them, text the gate withheld included (marked,
so no copy a resumed run shows holds it).

With ``checkpoints=store``, a composition puts its checkpoint under
``"checkpoints/<run_id>"`` once a step has finished and before the next one
starts (a parallel's branches count as one step: every branch has ended
first), and when it pauses. It deletes it once the run finishes, and keeps it
when the run raises, with its spend, time and taint brought up to date, so a
composition built the same way can carry the run on after a crash: the step
the failure cut off runs again from its start.

**Resuming** (:meth:`Composition.resume
<adapt_agent.harness.composition.Composition.resume>`) checks everything
before anything runs: the composition must be the one that ran it (its name,
kind and agents), each paused step's agent must offer the tools its run waits
on, and ``decisions=`` and ``results=`` must answer exactly the waiting calls,
by key (``ValueError`` otherwise). Each paused step is then carried on as the
same run through the agents' own resume machinery, under the composition as
before, and the composition carries on from where it was.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from adapt_agent.harness._redaction import to_marks
from adapt_agent.harness.loop import _Resuming
from adapt_agent.harness.result import (
    APPROVAL,
    PendingCall,
    RunResult,
    Summary,
    pending_key,
)
from adapt_agent.harness.resume import (
    Checkpoint,
    State,
    call_from_dict,
    call_to_dict,
    check_agent,
    check_answers,
    checked_list,
    count,
    flag,
    mapping,
    number,
    read_messages,
    read_routing,
    retrieval_from_list,
    run_state,
    summary_from_dict,
    text,
    verdict_from_dict,
    verdict_to_dict,
    with_spend,
)
from adapt_agent.harness.stores import decode, encode, json_copy
from adapt_agent.harness.taint import Carried, from_data, to_data
from adapt_agent.harness.tools import coerce, to_jsonable
from adapt_agent.optimization.extractors import Trajectory
from adapt_agent.optimization.providers import TokenUsage

if TYPE_CHECKING:
    from adapt_agent.harness.agent import Agent
    from adapt_agent.harness.composition import Composition

#: The ``format`` field of a composition's checkpoint record.
COMPOSITION_CHECKPOINT_FORMAT = "adapt-agent.composition-checkpoint"
#: The version of the composition checkpoint record this release writes and reads.
COMPOSITION_CHECKPOINT_VERSION = 1


@dataclasses.dataclass
class PausedStep:
    """A step that paused, as a composition's checkpoint keeps it. Internal.

    Attributes:
        agent: The step's agent's name.
        checkpoint: The step's own paused state.
        exit_requested: For a loop's round, whether an ``exit_loop`` call had
            passed the gate before the round paused.
    """

    agent: str
    checkpoint: Checkpoint
    exit_requested: bool = False

    @property
    def pending(self) -> tuple[PendingCall, ...]:
        """The calls the step waits on, as the composition reports them."""
        return tuple(call.within(self.agent) for call in self.checkpoint.pending)


@dataclasses.dataclass
class CompositionState:
    """A composition run's state, read back from its checkpoint. Internal.

    ``done`` holds each finished step's result, in the order they ran (a
    typed answer's ``data`` as JSON until it is read back into its type);
    ``position`` says where the run carries on from (see the runners'
    ``_compose``).
    """

    run_id: str
    composition: str
    kind: str
    agents: list[str]
    position: dict[str, Any]
    done: list[RunResult]
    paused: list[PausedStep]
    state: dict[str, Any]
    usage: TokenUsage
    unpriced: bool
    unmetered: bool
    taint: Carried
    duration_s: float
    stretch: int

    @property
    def pending(self) -> tuple[PendingCall, ...]:
        return tuple(call for step in self.paused for call in step.pending)


# -- the record ------------------------------------------------------------------------


def to_record(state: CompositionState) -> dict[str, Any]:
    """``state`` as a JSON-safe composition checkpoint record (see :func:`read`)."""
    return {
        "format": COMPOSITION_CHECKPOINT_FORMAT,
        "version": COMPOSITION_CHECKPOINT_VERSION,
        "run_id": state.run_id,
        "composition": state.composition,
        "kind": state.kind,
        "agents": list(state.agents),
        "position": json_copy(state.position, "the composition's position"),
        "results": [result_to_dict(result) for result in state.done],
        "paused": [
            {
                "agent": step.agent,
                "checkpoint": step.checkpoint.to_record(),
                "exit_requested": step.exit_requested,
            }
            for step in state.paused
        ],
        # Checked to hold only what JSON can, as an agent's checkpoint is.
        "state": json_copy(state.state, "the run's state"),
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
    }


def brought_up_to_date(
    record: Mapping[str, Any],
    *,
    usage: TokenUsage,
    unpriced: bool,
    unmetered: bool,
    duration_s: float,
    taint: Carried,
    stretch: int,
    steps: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """A copy of ``record`` with the run's spend, duration and taint brought
    up to date, for a composition that raised after ``record`` was written:
    a resume starts again from the record (its position, results and state),
    and its budget counts everything spent since. The taint never goes down.

    ``steps`` holds, by agent name, what each paused step's run has spent
    since it was resumed (:func:`~adapt_agent.harness.resume.with_spend`'s
    arguments): its own checkpoint is brought up to date too, so its agent's
    own budget counts it when it is resumed again."""
    updated = decode(encode(record))
    for paused in updated["paused"]:
        spent = (steps or {}).get(paused["agent"])
        if spent is not None:
            paused["checkpoint"] = with_spend(paused["checkpoint"], **spent)
    updated["spend"] = {
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "calls": usage.calls,
        "cost_usd": usage.cost_usd,
        "unpriced": unpriced,
        "unmetered": unmetered,
    }
    updated["duration_s"] = duration_s
    updated["taint"] = to_data(taint)
    updated["stretch"] = stretch
    return updated


def read(record: Mapping[str, Any]) -> CompositionState:
    """Read a record :func:`to_record` wrote, into fresh objects.

    Raises:
        ValueError: ``record`` is not a composition checkpoint this release
            reads, or is malformed.
    """
    if not isinstance(record, Mapping) or record.get("format") != COMPOSITION_CHECKPOINT_FORMAT:
        raise ValueError(
            f"not a composition's checkpoint: expected format {COMPOSITION_CHECKPOINT_FORMAT!r}"
        )
    version = record.get("version")
    if version != COMPOSITION_CHECKPOINT_VERSION:
        raise ValueError(
            f"composition checkpoint version {version!r} is not supported; this release reads "
            f"version {COMPOSITION_CHECKPOINT_VERSION}"
        )
    try:
        return read_state(record)
    except ValueError:
        raise
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError(
            f"the composition's checkpoint is malformed: {type(exc).__name__}: {exc}"
        ) from None


def read_state(record: Mapping[str, Any]) -> CompositionState:
    agents = [
        text(name, "agent name", empty=False) for name in checked_list(record["agents"], "agents")
    ]
    if len(set(agents)) != len(agents):
        raise ValueError("the composition's checkpoint names an agent twice")
    position = mapping(record["position"], "position")
    done = [result_from_dict(item) for item in checked_list(record["results"], "results")]
    paused = [paused_from_dict(item) for item in checked_list(record["paused"], "paused steps")]
    names = [step.agent for step in paused]
    if len(set(names)) != len(names):
        raise ValueError("the composition's checkpoint holds two paused runs of one agent")
    if any(name not in agents for name in [*names, *(result.agent for result in done)]):
        raise ValueError("the composition's checkpoint names a step that is not one of its agents")
    spend = mapping(record["spend"], "spend")
    return CompositionState(
        run_id=text(record["run_id"], "run id", empty=False),
        composition=text(record["composition"], "composition", empty=False),
        kind=text(record["kind"], "kind", empty=False),
        agents=agents,
        position=json_copy(dict(position), "the composition's position"),
        done=done,
        paused=paused,
        state=run_state(record["state"]),
        usage=usage(spend),
        unpriced=flag(spend["unpriced"], "unpriced"),
        unmetered=flag(spend["unmetered"], "unmetered"),
        taint=from_data(record["taint"]),
        duration_s=seconds(record["duration_s"]),
        stretch=count(record["stretch"], "stretch"),
    )


def paused_from_dict(data: Any) -> PausedStep:
    data = mapping(data, "paused step")
    agent = text(data["agent"], "paused step's agent", empty=False)
    checkpoint = Checkpoint(mapping(data["checkpoint"], "paused step's checkpoint"))
    if checkpoint.agent != agent:
        raise ValueError(f"the paused step {agent!r} holds a run of agent {checkpoint.agent!r}")
    if not checkpoint.pending:
        raise ValueError(f"the paused step {agent!r} is waiting on no call")
    return PausedStep(agent, checkpoint, flag(data["exit_requested"], "exit requested"))


def result_to_dict(result: RunResult) -> dict[str, Any]:
    """A finished step's result, as the composition's checkpoint keeps it: its
    conversation with its hidden marks, as an agent's checkpoint keeps one."""
    routing = {"routing": [each.to_dict() for each in result.routing]} if result.routing else {}
    return {
        **routing,
        "agent": result.agent,
        "run_id": result.run_id,
        "output": result.output,
        "stop_reason": result.stop_reason,
        "model": result.model,
        "provider": result.provider,
        "fallback_calls": result.fallback_calls,
        "duration_s": result.duration_s,
        "usage": {
            "input_tokens": result.usage.input_tokens,
            "output_tokens": result.usage.output_tokens,
            "calls": result.usage.calls,
            "cost_usd": result.usage.cost_usd,
        },
        "cost_usd": result.cost_usd,
        "messages": [message.to_dict() for message in result.messages],
        "hidden": to_marks(result.messages),
        "trajectory": {
            "steps": result.trajectory.steps or 0,
            "tool_calls": [call_to_dict(call) for call in result.trajectory.tool_calls],
        },
        "decisions": [verdict_to_dict(verdict) for verdict in result.decisions],
        "summaries": [summary_to_dict(summary) for summary in result.summaries],
        "data": to_jsonable(result.data),
        "taint": to_data((result.taint_level, result.taint_sources)),
        "tools_offered": list(result.tools_offered),
        "retrieval": [each.to_dict() for each in result.retrieval],
    }


def result_from_dict(data: Any) -> RunResult:
    data = mapping(data, "step result")
    trajectory = mapping(data["trajectory"], "step trajectory")
    cost = data["cost_usd"]
    if cost is not None and (not number(cost) or not math.isfinite(cost)):
        raise ValueError("a step's cost is not a number")
    level, sources = from_data(data["taint"])
    return RunResult(
        output=text(data["output"], "step output"),
        messages=read_messages(data["messages"], data.get("hidden", [])),
        trajectory=Trajectory(
            [call_from_dict(item) for item in checked_list(trajectory["tool_calls"], "tool calls")],
            count(trajectory["steps"], "steps"),
        ),
        decisions=[
            verdict_from_dict(item) for item in checked_list(data["decisions"], "decisions")
        ],
        usage=usage(mapping(data["usage"], "step usage")),
        cost_usd=None if cost is None else float(cost),
        stop_reason=text(data["stop_reason"], "step stop reason", empty=False),
        model=text(data["model"], "step model"),
        run_id=text(data["run_id"], "step run id", empty=False),
        duration_s=seconds(data["duration_s"]),
        agent=text(data["agent"], "step agent", empty=False),
        summaries=[
            summary_from_dict(item) for item in checked_list(data["summaries"], "summaries")
        ],
        data=data["data"],
        provider=text(data["provider"], "step provider"),
        fallback_calls=count(data["fallback_calls"], "fallback calls"),
        taint_level=level,
        taint_sources=sources,
        # Left out by releases before 0.10.
        tools_offered=tuple(
            text(name, "step tools offered")
            for name in checked_list(data.get("tools_offered", []), "step tools offered")
        ),
        retrieval=retrieval_from_list(data.get("retrieval", [])),
        routing=read_routing(data.get("routing", [])),
    )


def summary_to_dict(summary: Summary) -> dict[str, Any]:
    return {
        "turn": summary.turn,
        "text": summary.text,
        "replaced": [message.to_dict() for message in summary.replaced],
        "hidden": to_marks(summary.replaced),
    }


def usage(spend: Mapping[str, Any]) -> TokenUsage:
    cost = spend["cost_usd"]
    if cost is not None and (not number(cost) or not math.isfinite(cost)):
        raise ValueError("the checkpoint's spent cost is not a number")
    return TokenUsage(
        count(spend["input_tokens"], "input tokens"),
        count(spend["output_tokens"], "output tokens"),
        count(spend["calls"], "calls"),
        None if cost is None else float(cost),
    )


def seconds(value: Any) -> float:
    if not number(value) or not math.isfinite(value) or value < 0:
        raise ValueError("the checkpoint's duration is not a number of seconds")
    return float(value)


# -- what a composition's checkpoint is, to its user -----------------------------------------


class CompositionCheckpoint:
    """A composition run's state, to carry it on from with
    :meth:`Composition.resume <adapt_agent.harness.composition.Composition.resume>`.

    A paused composition's :attr:`CompositionResult.checkpoint
    <adapt_agent.harness.composition.CompositionResult.checkpoint>` is one, and
    so is what :meth:`Composition.load_checkpoint
    <adapt_agent.harness.composition.Composition.load_checkpoint>` reads from a
    store. :meth:`to_record` gives the JSON-safe record, to keep in a
    :class:`~adapt_agent.harness.stores.Store` and resume in another process,
    with a composition built the same way.

    **It is trusted input** (see the module docs). Its ``repr`` names the run,
    never its content.

    Args:
        record: A composition checkpoint record, as :meth:`to_record` gives
            it. The checkpoint keeps its own copy.

    Raises:
        ValueError: ``record`` is not a composition checkpoint this release reads.
    """

    __slots__ = ("_record", "_state")

    def __init__(self, record: Mapping[str, Any]):
        if not isinstance(record, Mapping):
            raise ValueError(
                f"a composition checkpoint record must be a mapping, not {type(record).__name__}"
            )
        try:
            copied = decode(encode(record))  # its own copy, and JSON-safe
        except (TypeError, ValueError) as exc:
            raise ValueError(f"a composition checkpoint record must be JSON data: {exc}") from None
        self._state = read(copied)
        self._record = copied

    def __repr__(self) -> str:
        return (
            f"CompositionCheckpoint(run_id={self.run_id!r}, composition={self.composition!r}, "
            f"kind={self.kind!r}, pending={len(self.pending)})"
        )

    @property
    def run_id(self) -> str:
        """The composition run's id."""
        return self._state.run_id

    @property
    def composition(self) -> str:
        """The name of the composition that ran it."""
        return self._state.composition

    @property
    def kind(self) -> str:
        """``"sequence"``, ``"parallel"``, ``"loop"`` or ``"handoff"``."""
        return self._state.kind

    @property
    def pending(self) -> tuple[PendingCall, ...]:
        """The calls the run is waiting on, each under its step's name (empty
        for a checkpoint written after a step finished)."""
        return self._state.pending

    def to_record(self) -> dict[str, Any]:
        """The checkpoint as JSON-safe data (a fresh copy)."""
        return decode(encode(self._record))

    def state(self) -> CompositionState:
        """The run's state, read into fresh objects. Internal."""
        return read(self._record)


def checkpoint_of(given: Any) -> CompositionCheckpoint:
    """The composition checkpoint to resume from, for what was given to resume.

    Raises:
        ValueError: ``given`` is a result of a run that is not paused, or a
            record that is not a composition's checkpoint.
        TypeError: ``given`` is none of the things resume takes.
    """
    if isinstance(given, CompositionCheckpoint):
        return given
    if isinstance(given, RunResult):
        found = given.checkpoint
        if isinstance(found, CompositionCheckpoint):
            return found
        raise ValueError(
            f"run {given.run_id} ended with stop_reason={given.stop_reason!r} and carries no "
            "composition checkpoint; only a paused composition run, or a composition's "
            "checkpoint, can be resumed"
        )
    if isinstance(given, Mapping):
        return CompositionCheckpoint(given)
    raise TypeError(
        "a composition resumes from its paused CompositionResult, a CompositionCheckpoint or "
        f"a checkpoint record, not {type(given).__name__}"
    )


# -- checking it all before anything runs --------------------------------------------------


@dataclasses.dataclass
class Resumed:
    """What a resumed composition run starts from. Internal.

    Attributes:
        state: The state read back.
        record: The record it was read from (kept again if the run raises
            before it writes another).
        done: The finished steps' results, a typed answer read back into
            its agent's output type.
        steps: For each paused step, by agent name: what its run resumes from
            (as :func:`adapt_agent.harness.loop.resume` builds it), and
            whether an ``exit_loop`` call had passed before it paused.
    """

    state: CompositionState
    record: dict[str, Any]
    done: list[RunResult]
    steps: dict[str, tuple[_Resuming, bool]]


def prepare(
    composition: Composition,
    given: Any,
    decisions: Mapping[str, Any] | None,
    results: Mapping[str, Any] | None,
) -> Resumed:
    """Check everything a resume needs, before anything runs, and return what
    the resumed run starts from.

    Raises:
        ValueError: The composition is not the one that ran it, a paused
            step's agent does not offer a tool its run waits on, or
            ``decisions`` and ``results`` do not answer exactly the calls the
            run is waiting on.
    """
    checkpoint = checkpoint_of(given)
    state = checkpoint.state()
    check_composition(composition, state)
    members = {agent.name: agent for agent in composition.agents}
    controls = set(composition._control_tools())
    routed = route(state.paused, decisions, results)
    steps: dict[str, tuple[_Resuming, bool]] = {}
    for paused in state.paused:
        agent = members[paused.agent]
        restored = paused.checkpoint.state()
        check_step(agent, restored, controls)
        decided, answered = routed[paused.agent]
        try:
            decided, answered, below = check_answers(restored, decided, answered)
        except ValueError as exc:
            raise ValueError(f"step {paused.agent!r}: {exc}") from None
        steps[paused.agent] = (
            _Resuming(restored, paused.checkpoint.to_record(), decided, answered, below),
            paused.exit_requested,
        )
    done = [typed(result, members[result.agent]) for result in state.done]
    return Resumed(state, checkpoint.to_record(), done, steps)


def check_composition(composition: Composition, state: CompositionState) -> None:
    """Refuse to carry ``state`` on with a composition that did not run it.

    Raises:
        ValueError: The name, kind or agents differ from the checkpoint's, or
            the checkpoint's position does not fit its steps.
    """
    names = [agent.name for agent in composition.agents]
    if (state.composition, state.kind, state.agents) != (composition.name, composition.kind, names):
        raise ValueError(
            f"run {state.run_id} was run by {state.kind} {state.composition!r} over "
            f"{state.agents!r}, not by {composition.kind} {composition.name!r} over {names!r}; "
            "resume it with the composition that ran it"
        )
    if not fits(composition, state):
        raise ValueError(
            f"the checkpoint of run {state.run_id} does not say where the run stands: its "
            "position does not fit its finished and paused steps"
        )


def fits(composition: Composition, state: CompositionState) -> bool:
    """Whether the checkpoint's position fits its finished and paused steps,
    so the resumed run carries each paused step on first."""
    at = state.position
    done = [result.agent for result in state.done]
    paused = [step.agent for step in state.paused]
    kind = state.kind
    if kind == "parallel":
        branches = [agent.name for agent in composition.branches]  # type: ignore[attr-defined]
        join = composition.join  # type: ignore[attr-defined]
        if at.get("phase") == "branches":
            return bool(paused) and sorted([*done, *paused]) == sorted(branches)
        joiner = [join.name] if getattr(type(join), "_adapt_harness_agent", False) else []
        return at.get("phase") == "join" and done == branches and paused in ([], joiner)
    if not isinstance(at.get("given"), str):
        return False
    from_data(at.get("taint"))  # raises ValueError if malformed
    if kind == "sequence":
        step = at.get("step")
        names = state.agents
        return (
            type(step) is int
            and 0 <= step < len(names)
            and done == names[:step]
            and paused in ([], [names[step]])
        )
    if kind == "loop":
        rounds, looped = at.get("round"), state.agents[0]
        return type(rounds) is int and done == [looped] * rounds and paused in ([], [looped])
    if kind == "handoff":
        agent, handoffs, transcript = at.get("agent"), at.get("handoffs"), at.get("transcript")
        return (
            agent in state.agents
            and type(handoffs) is int
            and len(done) == handoffs
            and isinstance(transcript, list)
            and all(isinstance(line, str) for line in transcript)
            and paused in ([], [agent])
        )
    return False


def check_step(agent: Agent, restored: State, controls: set[str]) -> None:
    """As :func:`~adapt_agent.harness.resume.check_agent`, for a step that may
    also wait on a tool its composition offers it (a transfer, ``exit_loop``):
    such a call can only have waited for approval, and the composition must
    still offer a tool by that name."""
    paused = restored.paused
    if paused is not None and any(each.call.name in controls for each in paused.waiting):
        if any(each.call.name in controls and each.kind != APPROVAL for each in paused.waiting):
            raise ValueError(
                f"run {restored.run_id} is waiting on a result for a tool its composition "
                "offers; such a call only ever waits for approval"
            )
        own = [each for each in paused.waiting if each.call.name not in controls]
        restored = dataclasses.replace(restored, paused=dataclasses.replace(paused, waiting=own))
    check_agent(agent, restored)


def route(
    paused: Sequence[PausedStep],
    decisions: Mapping[str, Any] | None,
    results: Mapping[str, Any] | None,
) -> dict[str, tuple[dict[str, Any], dict[str, Any]]]:
    """``decisions`` and ``results``, split by the step whose call each names.

    A key is a :attr:`PendingCall.key <adapt_agent.harness.result.PendingCall.key>`
    the composition reported: the step's agent name, then the call's key in
    that step's run (see :func:`~adapt_agent.harness.result.pending_key`).
    Each goes to its step under the key the step's run knows the call by: the
    rest of its key, which for a call of the step's own run is its own id
    (escaped) and for a call of a sub-agent of the step's starts with the id
    of the step's call that started it.

    Raises:
        ValueError: A key that is not the key of a call the run is waiting
            on. Whether each step's calls are answered exactly, and with the
            right kind of answer, is checked against the step's own run next
            (see :func:`~adapt_agent.harness.resume.check_answers`).
    """
    answers = labelled_answers(decisions, results)
    waiting = {call.key: (step, call) for step in paused for call in step.pending}
    routed: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {
        step.agent: ({}, {}) for step in paused
    }
    for slot, (label, given) in enumerate(answers):
        for key, value in given.items():
            found = waiting.get(key) if isinstance(key, str) else None
            if found is None:
                raise ValueError(
                    f"{label} name a call no step of this composition is waiting on: {key!r} "
                    f"(the calls waiting: {', '.join(repr(k) for k in waiting) or 'none'})"
                )
            step, call = found
            inner = pending_key(call.path[1:], call.id)
            routed[step.agent][slot][inner] = value
    return routed


def labelled_answers(
    decisions: Mapping[str, Any] | None, results: Mapping[str, Any] | None
) -> tuple[tuple[str, Mapping[str, Any]], tuple[str, Mapping[str, Any]]]:
    """``decisions`` and ``results``, each with its label, ``None`` read as
    none; anything but a mapping is refused."""
    answers = (
        ("decisions", {} if decisions is None else decisions),
        ("results", {} if results is None else results),
    )
    for label, given in answers:
        if not isinstance(given, Mapping):
            raise ValueError(f"{label} must be a mapping of call keys, not {type(given).__name__}")
    return answers


def typed(result: RunResult, agent: Agent) -> RunResult:
    """``result`` with its typed answer read back into its agent's output type."""
    if agent.output_type is None or result.data is None:
        return result
    try:
        data = coerce(agent.output_type, result.data)
    except Exception as exc:  # noqa: BLE001 - reported as a malformed checkpoint
        raise ValueError(
            f"the checkpoint's answer of step {agent.name!r} cannot be read as its output "
            f"type: {type(exc).__name__}"
        ) from None
    return dataclasses.replace(result, data=data)


__all__ = [
    "COMPOSITION_CHECKPOINT_FORMAT",
    "COMPOSITION_CHECKPOINT_VERSION",
    "CompositionCheckpoint",
]
