"""Pausing a composition, its checkpoint, and carrying it on.

Every model here is a :class:`ScriptedProvider`, so the tests run offline. A
step's run pauses as a top-level run would (an ``ask`` under ``approve=DEFER``,
a deferred tool), the composition pauses with it, and ``Composition.resume``
carries the same run on: each paused step through the agents' own resume
machinery, then the composition from where it was. They cover the keys
``decisions=`` and ``results=`` take, checked before anything runs; each
runner carrying on (sequence, parallel, loop, handoff); spend, budget and
taint across the pause; the checkpoint record and its store; a crash resumed
by a new composition over the same store; and the run hooks.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
from typing import Any

import pytest

from adapt_agent.core import GovernanceGate, ToolPolicy
from adapt_agent.harness import (
    DEFER,
    Agent,
    Budget,
    Checkpoint,
    Composition,
    CompositionResult,
    Hooks,
    MemoryStore,
    RunContext,
    ScriptedProvider,
    handoff,
    parallel,
    sequence,
    tool,
)
from adapt_agent.harness.composition import loop
from adapt_agent.harness.composition_resume import (
    COMPOSITION_CHECKPOINT_FORMAT,
    COMPOSITION_CHECKPOINT_VERSION,
    CompositionCheckpoint,
)
from adapt_agent.harness.control import EXIT_LOOP
from adapt_agent.harness.testing import call_tool, reply, tool_calls
from adapt_agent.observability import AgentObserver
from adapt_agent.security.taint_tracker import TaintLevel

# -- shared pieces ----------------------------------------------------------------


class Ran:
    """A tool that records the targets it ran on."""

    def __init__(self, name: str = "act") -> None:
        self.ran: list[str] = []

        def act(target: str) -> str:
            """Do something to a target."""
            self.ran.append(target)
            return f"did {target}"

        self.tool = tool(name=name)(act)


@tool(deferred=True)
def ask_manager(question: str) -> str:
    """Ask the duty manager; they answer later."""
    raise AssertionError("a deferred tool's function is never called")


@tool(untrusted=True)
def fetch(url: str) -> str:
    """Read a web page."""
    return "Prices went up."


def asking_gate(*names: str) -> GovernanceGate:
    """A gate that asks a person before each of ``names`` runs."""
    return GovernanceGate(tool_policy=ToolPolicy(require_approval=list(names)))


def agent(name: str, script: Any, **kw: Any) -> tuple[Agent, ScriptedProvider]:
    model = ScriptedProvider(script)
    return Agent(name=name, model=model, **kw), model


def act(target: str, id: str) -> Any:
    return tool_calls(call_tool("act", {"target": target}, id=id))


class RecordingStore(MemoryStore):
    """A store that notes each record put, and each key deleted."""

    def __init__(self) -> None:
        super().__init__()
        self.puts: list[tuple[str, dict[str, Any]]] = []
        self.deleted: list[str] = []

    def put(self, key: str, record: Any) -> None:
        self.puts.append((key, json.loads(json.dumps(record))))
        super().put(key, record)

    def delete(self, key: str) -> None:
        self.deleted.append(key)
        super().delete(key)


def every_call_answered(messages: list[Any]) -> bool:
    for k, message in enumerate(messages):
        if message.role == "assistant" and message.tool_calls:
            if k + 1 >= len(messages):
                return False
            answered = [result.tool_use_id for result in messages[k + 1].tool_results]
            if answered != [call.id for call in message.tool_calls]:
                return False
    return True


# -- options --------------------------------------------------------------------------


def test_a_composition_takes_defer_and_a_checkpoint_store() -> None:
    mover, _ = agent("mover", [reply("done")])
    store = MemoryStore()
    pipeline = sequence(mover, approve=DEFER, checkpoints=store)
    assert pipeline.approve is DEFER and pipeline.approver is None
    assert pipeline.checkpoints is store
    with pytest.raises(TypeError, match="checkpoints must be a Store"):
        sequence(mover, checkpoints={})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="no checkpoint store"):
        sequence(mover).load_checkpoint("abc")
    assert pipeline.load_checkpoint("abc") is None


# -- a step pauses as its agent would -----------------------------------------------


def test_a_steps_ask_waits_when_the_composition_defers_and_resume_carries_it_on() -> None:
    acts, own = Ran(), MemoryStore()
    mover, mover_model = agent(
        "mover",
        [act("x", "c1"), reply("moved x")],
        tools=[acts.tool],
        gate=asking_gate("act"),
        checkpoints=own,
    )
    writer, writer_model = agent("writer", [reply("wrote it up")])
    pipeline = sequence(mover, writer, approve=DEFER)
    paused = pipeline.run("move x")
    assert isinstance(paused, CompositionResult)
    assert paused.stop_reason == "awaiting_approval" and paused.output == ""
    [call] = paused.pending
    assert (call.key, call.path, call.id, call.kind) == ("mover/c1", ("mover",), "c1", "approval")
    assert isinstance(paused.checkpoint, CompositionCheckpoint)
    assert paused.checkpoint.pending == paused.pending
    # The step's own result carries no checkpoint, and its agent's store keeps
    # nothing: the composition's checkpoint holds the step's.
    [step] = paused.steps
    assert step.stop_reason == "awaiting_approval" and step.checkpoint is None
    assert own.keys() == [] and acts.ran == [] and writer_model.requests == []

    done = pipeline.resume(paused, decisions={"mover/c1": True})
    assert done.output == "wrote it up" and done.stop_reason == "end_turn"
    assert done.run_id == paused.run_id and done.pending == () and done.checkpoint is None
    assert acts.ran == ["x"] and len(mover_model.requests) == 2
    # The next step reads the resumed step's answer.
    assert writer_model.requests[0].messages[-1].text == "moved x"
    first, second = done.steps
    assert (first.run_id, first.output) == (step.run_id, "moved x")
    assert every_call_answered(first.messages)
    [verdict] = [v for v in first.decisions if v.phase == "call"]
    assert verdict.approved is True and own.keys() == []


def test_an_agent_refuses_to_resume_a_paused_composition() -> None:
    acts = Ran()
    mover, _ = agent("mover", [act("x", "c1")], tools=[acts.tool], gate=asking_gate("act"))
    paused = sequence(mover, approve=DEFER).run("move x")
    with pytest.raises(ValueError, match="resume it with the composition"):
        mover.resume(paused, decisions={"c1": True})
    assert acts.ran == []


def test_a_steps_ask_is_refused_when_the_composition_does_not_defer() -> None:
    acts = Ran()
    mover, _ = agent(
        "mover", [act("x", "c1"), reply("could not")], tools=[acts.tool], gate=asking_gate("act")
    )
    result = sequence(mover).run("move x")
    # No approver and no DEFER: the ask is refused, and nothing waits.
    assert result.stop_reason == "end_turn" and result.pending == () and result.checkpoint is None
    assert acts.ran == []
    [verdict] = [v for v in result.decisions if v.phase == "call"]
    assert verdict.decision.needs_approval and verdict.approved is False

    # Under a composition that defers, an agent with approve=False keeps refusing.
    acts = Ran()
    stubborn, _ = agent(
        "stubborn",
        [act("x", "c1"), reply("could not")],
        tools=[acts.tool],
        gate=asking_gate("act"),
        approve=False,
    )
    result = sequence(stubborn, approve=DEFER).run("move x")
    assert result.stop_reason == "end_turn" and acts.ran == []


def test_a_steps_call_to_a_deferred_tool_pauses_the_composition() -> None:
    clerk, clerk_model = agent(
        "clerk",
        [tool_calls(call_tool("ask_manager", {"question": "Waive?"}, id="q")), reply("waived")],
        tools=[ask_manager],
    )
    pipeline = sequence(clerk)
    paused = pipeline.run("ask about the fee")
    assert [(c.key, c.kind) for c in paused.pending] == [("clerk/q", "deferred")]
    done = pipeline.resume(paused, results={"clerk/q": "Yes, waive it."})
    assert done.output == "waived"
    assert clerk_model.requests[-1].messages[-1].tool_results[0].content == "Yes, waive it."


def test_a_call_id_with_a_slash_is_escaped_in_its_key() -> None:
    acts = Ran()
    mover, _ = agent(
        "mover", [act("x", "a/b"), reply("moved")], tools=[acts.tool], gate=asking_gate("act")
    )
    pipeline = sequence(mover, approve=DEFER)
    paused = pipeline.run("move x")
    assert [call.key for call in paused.pending] == ["mover/a%2Fb"]
    with pytest.raises(ValueError, match="no step"):
        pipeline.resume(paused, decisions={"mover/a/b": True})
    assert pipeline.resume(paused, decisions={"mover/a%2Fb": True}).output == "moved"
    assert acts.ran == ["x"]


# -- what resume takes, checked before anything runs ------------------------------------


def test_resume_takes_exactly_the_waiting_calls_keys_before_anything_runs() -> None:
    acts = Ran()
    mover, mover_model = agent(
        "mover", [act("x", "c1"), reply("moved")], tools=[acts.tool], gate=asking_gate("act")
    )
    writer, writer_model = agent("writer", [reply("wrote")])
    pipeline = sequence(mover, writer, approve=DEFER)
    paused = pipeline.run("move x")
    for decisions, results, found in [
        ({}, {}, "must name every call"),
        ({"c1": True}, {}, "no step"),  # a key without its step's name
        ({"writer/c1": True}, {}, "no step"),  # a step that is not waiting
        ({"mover/c1": True, "mover/c2": True}, {}, "no step"),
        ({"mover/c1": True}, {"mover/c1": "x"}, "waiting for a decision, not a result"),
        ({"mover/c1": "yes"}, {}, "must be True or False"),
        ({"": True}, {}, "no step"),
        ({}, {"mover/c1": "x"}, "waiting for a decision, not a result"),
    ]:
        with pytest.raises(ValueError, match=found):
            pipeline.resume(paused, decisions=decisions, results=results)
    assert len(mover_model.requests) == 1 and writer_model.requests == [] and acts.ran == []
    with pytest.raises(ValueError, match="only a paused composition run"):
        pipeline.resume(dataclasses.replace(paused, checkpoint=None, stop_reason="end_turn"))
    with pytest.raises(TypeError, match="composition resumes from"):
        pipeline.resume("not a checkpoint")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="composition's checkpoint"):
        pipeline.resume({"format": "adapt-agent.checkpoint"})
    assert pipeline.resume(paused, decisions={"mover/c1": True}).output == "wrote"


def test_only_the_composition_that_ran_it_can_resume_it() -> None:
    def build(name: str = "pipeline", writer_name: str = "writer", start: int = 0) -> Composition:
        script = [act("x", "c1"), reply("moved")][start:]
        mover, _ = agent("mover", script, tools=[Ran().tool], gate=asking_gate("act"))
        writer, _ = agent(writer_name, [reply("wrote")])
        return sequence(mover, writer, name=name, approve=DEFER)

    paused = build().run("move x")
    record = json.loads(json.dumps(paused.checkpoint.to_record()))  # type: ignore[union-attr]
    for other in (build(name="other"), build(writer_name="editor")):
        with pytest.raises(ValueError, match="resume it with the composition that ran it"):
            other.resume(record, decisions={"mover/c1": True})
    mover, _ = agent("mover", [reply("never")])
    writer, _ = agent("writer", [reply("never")])
    with pytest.raises(ValueError, match="resume it with the composition that ran it"):
        parallel(mover, writer, name="pipeline").resume(record, decisions={"mover/c1": True})
    # A new composition built the same way carries it on, from the JSON record.
    assert build(start=1).resume(record, decisions={"mover/c1": True}).output == "wrote"


# -- each runner carries on --------------------------------------------------------------


def test_parallel_branches_that_pause_are_resumed_in_order_then_joined() -> None:
    acts = Ran()
    pros, _ = agent(
        "pros", [act("p", "c1"), reply("pro")], tools=[acts.tool], gate=asking_gate("act")
    )
    cons, _ = agent(
        "cons", [act("c", "c1"), reply("con")], tools=[acts.tool], gate=asking_gate("act")
    )
    quick, quick_model = agent("quick", [reply("fast")])
    store = RecordingStore()
    panel = parallel(pros, cons, quick, approve=DEFER, checkpoints=store)
    paused = panel.run("weigh it")
    # Both branches wait on a call with the same id: each key names its step.
    assert [call.key for call in paused.pending] == ["pros/c1", "cons/c1"]
    assert [step.stop_reason for step in paused.steps] == [
        "awaiting_approval",
        "awaiting_approval",
        "end_turn",
    ]
    [(key, record)] = store.puts
    assert key == f"checkpoints/{paused.run_id}" and record["position"] == {"phase": "branches"}
    assert [r["agent"] for r in record["results"]] == ["quick"]
    assert [p["agent"] for p in record["paused"]] == ["pros", "cons"]

    done = panel.resume(paused, decisions={"pros/c1": True, "cons/c1": False})
    # Each decision went to its own branch: pros' call ran, cons' was refused.
    assert acts.ran == ["p"]
    assert json.loads(done.output) == {"pros": "pro", "cons": "con", "quick": "fast"}
    assert [step.agent for step in done.steps] == ["pros", "cons", "quick"]
    assert len(quick_model.requests) == 1  # the finished branch did not run again
    [cons_verdict] = [v for v in done.steps[1].decisions if v.phase == "call"]
    assert cons_verdict.approved is False
    # Once every branch had finished, and only then, the join's position was kept.
    assert [r["position"] for _, r in store.puts[1:]] == [{"phase": "join"}]
    assert store.deleted == [f"checkpoints/{paused.run_id}"] and store.keys() == []


def test_a_parallel_with_a_stopped_branch_does_not_pause() -> None:
    pros, _ = agent(
        "pros", [act("p", "c1"), reply("pro")], tools=[Ran().tool], gate=asking_gate("act")
    )
    cons, _ = agent("cons", [act("c", "c2")], tools=[Ran().tool], max_turns=1)
    result = parallel(pros, cons, approve=DEFER).run("weigh it")
    # A branch that stopped ends the run: there is nothing to carry on.
    assert result.stop_reason == "max_turns" and result.checkpoint is None
    assert result.pending == ()


def test_a_paused_join_agent_is_carried_on() -> None:
    acts = Ran()
    pros, pros_model = agent("pros", [reply("pro")])
    judge, _ = agent(
        "judge", [act("j", "c1"), reply("judged")], tools=[acts.tool], gate=asking_gate("act")
    )
    panel = parallel(pros, join=judge, approve=DEFER)
    paused = panel.run("weigh it")
    assert [call.key for call in paused.pending] == ["judge/c1"]
    assert paused.checkpoint.to_record()["position"] == {"phase": "join"}  # type: ignore[union-attr]
    done = panel.resume(paused, decisions={"judge/c1": True})
    assert done.output == "judged" and acts.ran == ["j"] and len(pros_model.requests) == 1


def test_a_loop_round_that_pauses_carries_on_with_its_checks() -> None:
    acts = Ran()
    worker, model = agent(
        "worker",
        [act("x", "c1"), reply("again"), reply("stop now"), reply("never")],
        tools=[acts.tool],
        gate=asking_gate("act"),
    )
    rounds = loop(worker, max_iterations=5, until=lambda answer: "stop" in answer, approve=DEFER)
    paused = rounds.run("work")
    assert [call.key for call in paused.pending] == ["worker/c1"]
    done = rounds.resume(paused, decisions={"worker/c1": True})
    # The paused round finishes, then until() is checked as for any round.
    assert [step.output for step in done.steps] == ["again", "stop now"]
    assert done.output == "stop now" and len(model.requests) == 3 and acts.ran == ["x"]
    # The second round read the first round's answer.
    assert model.requests[2].messages[-1].text == "again"


def test_an_exit_loop_that_passed_before_a_pause_still_ends_the_loop() -> None:
    acts = Ran()
    worker, model = agent(
        "worker",
        [
            tool_calls(
                call_tool(EXIT_LOOP, {}, id="e"),
                call_tool("act", {"target": "x"}, id="c1"),
            ),
            reply("done"),
            reply("never"),
        ],
        tools=[acts.tool],
        gate=asking_gate("act"),
    )
    rounds = loop(worker, max_iterations=3, approve=DEFER)
    paused = rounds.run("work")
    assert [call.key for call in paused.pending] == ["worker/c1"]
    assert paused.checkpoint.to_record()["paused"][0]["exit_requested"] is True  # type: ignore[union-attr]
    done = rounds.resume(paused, decisions={"worker/c1": True})
    assert done.output == "done" and len(done.steps) == 1 and len(model.requests) == 2


def test_an_exit_loop_waiting_for_approval_ends_the_loop_once_approved() -> None:
    worker, model = agent(
        "worker",
        [tool_calls(call_tool(EXIT_LOOP, {}, id="e")), reply("done"), reply("never")],
        gate=asking_gate(EXIT_LOOP),
    )
    rounds = loop(worker, max_iterations=3, approve=DEFER)
    paused = rounds.run("work")
    assert [(call.key, call.name) for call in paused.pending] == [("worker/e", EXIT_LOOP)]
    done = rounds.resume(paused, decisions={"worker/e": True})
    assert done.output == "done" and len(done.steps) == 1 and len(model.requests) == 2


@pytest.mark.parametrize("transfer_first", [True, False])
def test_a_transfer_approved_on_resume_hands_the_conversation_over(transfer_first: bool) -> None:
    acts = Ran()
    transfer = call_tool("transfer_to_billing", {}, id="t")
    act = call_tool("act", {"target": "x"}, id="a")
    triage, triage_model = agent(
        "triage",
        [tool_calls(*((transfer, act) if transfer_first else (act, transfer))), reply("never")],
        tools=[acts.tool],
        gate=asking_gate("transfer_to_billing", "act"),
    )
    billing, billing_model = agent("billing", [reply("Billing here: refunded.")])
    desk = handoff(triage, to=[billing], approve=DEFER)
    paused = desk.run("I was charged twice.")
    assert [call.key for call in paused.pending] == (
        ["triage/t", "triage/a"] if transfer_first else ["triage/a", "triage/t"]
    )
    done = desk.resume(paused, decisions={"triage/t": True, "triage/a": True})
    first, second = done.steps
    # Once the transfer passes, triage's run ends there, as it would have.
    assert first.stop_reason == "handoff" and len(triage_model.requests) == 1
    # A call after the transfer is answered as not run; one before it runs.
    assert acts.ran == ([] if transfer_first else ["x"])
    assert every_call_answered(first.messages)
    assert done.output == "Billing here: refunded." and second.agent == "billing"
    assert "I was charged twice." in billing_model.requests[0].messages[-1].text


def test_a_handoffs_target_that_pauses_is_carried_on() -> None:
    acts = Ran()
    triage, _ = agent("triage", [tool_calls(call_tool("transfer_to_billing", {}, id="t"))])
    billing, _ = agent(
        "billing", [act("x", "c1"), reply("refunded")], tools=[acts.tool], gate=asking_gate("act")
    )
    store = RecordingStore()
    desk = handoff(triage, to=[billing], approve=DEFER, checkpoints=store)
    paused = desk.run("I was charged twice.")
    assert [call.key for call in paused.pending] == ["billing/c1"]
    position = paused.checkpoint.to_record()["position"]  # type: ignore[union-attr]
    assert (position["agent"], position["handoffs"]) == ("billing", 1)
    # The checkpoint kept once triage had handed over is the same position.
    assert store.puts[0][1]["position"] == position
    done = desk.resume(paused, decisions={"billing/c1": True})
    assert done.output == "refunded" and acts.ran == ["x"]
    assert [step.agent for step in done.steps] == ["triage", "billing"]


# -- spend, taint and time across the pause --------------------------------------------


def test_a_resumed_composition_counts_what_it_spent_before_the_pause() -> None:
    mover, _ = agent(
        "mover",
        [
            tool_calls(call_tool("act", {"target": "x"}, id="c1"), usage=(40, 0)),
            reply("moved", usage=(40, 0)),
        ],
        tools=[Ran().tool],
        gate=asking_gate("act"),
    )
    editor, editor_model = agent(
        "editor",
        lambda request: tool_calls(("act", {"target": "y"}), usage=(30, 0)),
        tools=[Ran().tool],
        max_turns=10,
    )
    pipeline = sequence(mover, editor, budget=Budget(tokens=100), approve=DEFER)
    paused = pipeline.run("go")
    assert paused.usage.total_tokens == 40
    done = pipeline.resume(paused, decisions={"mover/c1": True})
    # 40 before the pause, 40 + 30 since: the budget is spent at 110.
    assert done.stop_reason == "budget" and len(editor_model.requests) == 1
    assert done.usage.total_tokens == 110 and done.usage.calls == 3


def test_a_paused_steps_taint_is_carried_on_and_never_goes_down() -> None:
    reader, _ = agent(
        "reader",
        [
            tool_calls(call_tool("fetch", {"url": "https://example.com"}, id="f")),
            act("x", "c1"),
            reply("prices went up"),
        ],
        tools=[fetch, Ran().tool],
        gate=asking_gate("act"),
    )
    writer, _ = agent("writer", [reply("noted")])
    pipeline = sequence(reader, writer, approve=DEFER)
    paused = pipeline.run("read the page")
    assert paused.taint_level is TaintLevel.HIGH and paused.taint_sources == ("fetch",)
    record = paused.checkpoint.to_record()  # type: ignore[union-attr]
    done = pipeline.resume(record, decisions={"reader/c1": True})
    first, second = done.steps
    assert first.taint_sources == ("fetch",)
    # The next step read an answer written by a model that had read the page.
    assert second.taint_level is TaintLevel.HIGH and second.taint_sources == ("fetch",)
    assert done.taint_sources == ("fetch",)


# -- the checkpoint and its store ------------------------------------------------------


def test_the_checkpoint_is_json_with_its_own_format_and_never_the_deps() -> None:
    secret = "sk-live-do-not-keep"

    @tool
    def note(text: str, ctx: RunContext[Any]) -> str:
        """Note something in the run's state."""
        ctx.state["noted"] = text
        assert ctx.deps["key"] == secret
        return "noted"

    mover, _ = agent(
        "mover",
        [
            tool_calls(call_tool("note", {"text": "hello"}, id="n")),
            act("x", "c1"),
            reply("moved"),
        ],
        tools=[note, Ran().tool],
        gate=asking_gate("act"),
    )
    pipeline = sequence(mover, name="pipeline", approve=DEFER)
    paused = pipeline.run("move x", deps={"key": secret})
    checkpoint = paused.checkpoint
    assert checkpoint is not None and secret not in repr(checkpoint)
    record = checkpoint.to_record()
    text = json.dumps(record)
    assert secret not in text
    assert (record["format"], record["version"]) == (
        COMPOSITION_CHECKPOINT_FORMAT,
        COMPOSITION_CHECKPOINT_VERSION,
    )
    assert (record["run_id"], record["composition"], record["kind"], record["agents"]) == (
        paused.run_id,
        "pipeline",
        "sequence",
        ["mover"],
    )
    assert record["position"]["step"] == 0 and record["results"] == []
    assert record["state"] == {"noted": "hello"}
    [step] = record["paused"]
    assert Checkpoint(step["checkpoint"]).pending == paused.steps[0].pending
    assert step["checkpoint"]["format"] == "adapt-agent.checkpoint"
    # Each waiting call's turn is kept apart from the step's history, which
    # ends where every call has its answer.
    assert every_call_answered(Checkpoint(step["checkpoint"]).state().messages)
    assert pipeline.resume(json.loads(text), decisions={"mover/c1": True}, deps={"key": secret})
    with pytest.raises(ValueError, match="version 2 is not supported"):
        CompositionCheckpoint({**record, "version": 2})


def test_checkpoints_are_kept_after_each_step_and_forgotten_once_finished() -> None:
    a, _ = agent("a", [reply("one")])
    b, _ = agent("b", [reply("two")])
    c, _ = agent("c", [reply("three")])
    store = RecordingStore()
    result = sequence(a, b, c, checkpoints=store).run("go")
    key = f"checkpoints/{result.run_id}"
    assert [k for k, _ in store.puts] == [key, key]
    first, second = (record for _, record in store.puts)
    assert first["position"]["step"] == 1 and first["position"]["given"] == "one"
    assert [r["agent"] for r in first["results"]] == ["a"] and first["paused"] == []
    assert second["position"]["step"] == 2 and [r["agent"] for r in second["results"]] == ["a", "b"]
    assert store.deleted == [key] and store.keys() == []
    # A run with no store keeps nothing anywhere.
    assert sequence(agent("d", [reply("x")])[0]).run("go").checkpoint is None


def test_a_crash_in_a_later_step_is_resumed_by_a_new_composition_over_the_same_store() -> None:
    seen: list[list[str]] = []

    @tool
    def mark(ctx: RunContext[Any]) -> str:
        """Mark that the first step ran."""
        ctx.state["seen"] = ["a"]
        return "marked"

    @tool
    def scribble(ctx: RunContext[Any]) -> str:
        """Note that the second step ran."""
        ctx.state["seen"] = [*ctx.state["seen"], "b"]
        return "a page"

    @tool
    def look(ctx: RunContext[Any]) -> str:
        """Look at the run's state."""
        seen.append(list(ctx.state["seen"]))
        return "looked"

    def crash(ctx: Any, call: Any, value: Any) -> Any:
        raise RuntimeError("the desk's printer caught fire")

    def build(script_b: list[Any], **kw: Any) -> tuple[Composition, ScriptedProvider]:
        a, a_model = agent(
            "a", [tool_calls(call_tool("mark", {}, id="m")), reply("one")], tools=[mark]
        )
        b, _ = agent("b", script_b, tools=[fetch, scribble, look], **kw)
        return sequence(a, b, name="pipeline", checkpoints=store), a_model

    store = MemoryStore()
    crashing, _ = build(
        [
            tool_calls(call_tool("fetch", {"url": "https://example.com"}, id="f")),
            tool_calls(
                call_tool("scribble", {}, id="s"), call_tool("look", {}, id="l"), usage=(5, 0)
            ),
        ],
        hooks=[Hooks(after_tool=crash, tools="scribble")],
    )
    with pytest.raises(RuntimeError, match="printer"):
        crashing.run("go")  # the second step fails part-way through a turn
    [key] = store.keys()
    run_id = key.split("/", 1)[1]
    assert seen == []

    fresh, a_model = build([tool_calls(call_tool("look", {}, id="l")), reply("two")])
    checkpoint = fresh.load_checkpoint(run_id)
    assert checkpoint is not None and checkpoint.pending == ()
    result = fresh.resume(checkpoint)
    assert (result.output, result.run_id) == ("two", run_id)
    # The first step did not run again, and the second started over from the
    # state as it was once the first had finished, not part-way through.
    assert a_model.requests == [] and seen == [["a"]]
    assert [step.agent for step in result.steps] == ["a", "b"]
    # The spend before the crash counts, and so does what was read then.
    assert result.usage.total_tokens == 5 and result.usage.calls == 6
    assert result.taint_level is TaintLevel.HIGH and result.taint_sources == ("fetch",)
    assert store.keys() == []


def test_a_step_that_fails_after_its_resume_keeps_what_it_spent_for_its_own_budget() -> None:
    def crash(ctx: Any, call: Any, value: Any) -> Any:
        raise RuntimeError("the desk's printer caught fire")

    def build(script: list[Any], **kw: Any) -> tuple[Composition, ScriptedProvider]:
        mover, model = agent(
            "mover",
            script,
            tools=[Ran().tool, Ran("boom").tool],
            gate=asking_gate("act"),
            budget=Budget(tokens=25),
            **kw,
        )
        return sequence(mover, name="pipeline", approve=DEFER, checkpoints=store), model

    store = MemoryStore()
    asking = tool_calls(call_tool("act", {"target": "x"}, id="c1"), usage=(10, 0))
    booming = tool_calls(call_tool("boom", {"target": "y"}, id="b"), usage=(10, 0))
    pipeline, _ = build([asking, booming], hooks=[Hooks(after_tool=crash, tools="boom")])
    paused = pipeline.run("go")
    with pytest.raises(RuntimeError, match="printer"):
        pipeline.resume(paused, decisions={"mover/c1": True})
    kept = pipeline.load_checkpoint(paused.run_id)
    assert kept is not None and [call.key for call in kept.pending] == ["mover/c1"]
    # The paused step's own checkpoint counts what its run spent after the resume.
    step = Checkpoint(kept.to_record()["paused"][0]["checkpoint"]).state()
    assert step.usage.total_tokens == 20

    again, model = build([booming, reply("never")])
    result = again.resume(kept, decisions={"mover/c1": True})
    # 20 spent before, 10 now: the agent's own budget of 25 is spent.
    assert result.stop_reason == "budget" and len(model.requests) == 1
    assert result.usage.total_tokens == 30


def test_a_resumed_steps_run_hooks_follow_the_agents_rules() -> None:
    calls: list[str] = []
    hooks = Hooks(
        before_run=lambda ctx, given: calls.append("before") or given,
        after_run=lambda ctx, result: calls.append(f"after {result.stop_reason}"),
    )
    mover, _ = agent(
        "mover",
        [act("x", "c1"), reply("moved")],
        tools=[Ran().tool],
        gate=asking_gate("act"),
        hooks=[hooks],
    )
    pipeline = sequence(mover, approve=DEFER)
    paused = pipeline.run("move x")
    assert calls == ["before"]
    pipeline.resume(paused, decisions={"mover/c1": True})
    # before_run is not called again; after_run sees the finished run once.
    assert calls == ["before", "after end_turn"]


def test_a_resumed_stretch_has_a_trace_of_its_own_with_its_steps_under_it() -> None:
    observer = AgentObserver()
    mover, _ = agent(
        "mover", [act("x", "c1"), reply("moved")], tools=[Ran().tool], gate=asking_gate("act")
    )
    writer, _ = agent("writer", [reply("wrote")])
    pipeline = sequence(mover, writer, name="pipeline", approve=DEFER, observer=observer)
    paused = pipeline.run("move x")
    pipeline.resume(paused, decisions={"mover/c1": True})
    resumed = f"{paused.run_id}-1"
    tops = [t for t in observer.get_traces() if t["agent_id"] == "pipeline"]
    assert [t["trace_id"] for t in tops] == [paused.run_id, resumed]
    assert tops[1]["metadata"]["run_id"] == paused.run_id
    assert tops[1]["metadata"]["resumed"] == 1
    later = [t for t in observer.get_traces() if t["agent_id"] in {"mover", "writer"}]
    assert [(t["agent_id"], t["parent_id"]) for t in later] == [
        ("mover", paused.run_id),
        ("mover", resumed),
        ("writer", resumed),
    ]


def test_aresume_carries_a_paused_composition_on() -> None:
    mover, _ = agent(
        "mover", [act("x", "c1"), reply("moved")], tools=[Ran().tool], gate=asking_gate("act")
    )
    pipeline = sequence(mover, approve=DEFER)

    async def go() -> CompositionResult:
        paused = await pipeline.arun("move x")
        return await pipeline.aresume(paused, decisions={"mover/c1": True})

    assert asyncio.run(go()).output == "moved"
