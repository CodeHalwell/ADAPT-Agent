"""Pausing through sub-agents: a sub-agent's run that pauses pauses its parent's.

A sub-agent's ask under ``DEFER`` (its own or its parent's) and its deferred
tool's call wait as a top-level run's would; the parent's call that started it
waits in the parent's run, which re-reports the sub-agent's waiting calls under
that call's id, and its checkpoint alone carries the sub-agent on. Offline:
every model is a ScriptedProvider.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
from pathlib import Path
from typing import Any

import pytest

from adapt_agent.core import PolicyEnforcer
from adapt_agent.core.governance import GovernanceGate, ToolDecision, ToolPolicy
from adapt_agent.core.messages import Message, ToolUseBlock
from adapt_agent.harness import (
    DEFER,
    WITHHELD,
    Agent,
    Budget,
    Checkpoint,
    Hooks,
    MemoryStore,
    RunFinished,
    RunLog,
    ScriptedProvider,
    Session,
    ToolFinished,
    ToolStarted,
    loop,
    tool,
)
from adapt_agent.harness.budget import Spend
from adapt_agent.harness.resume import CHECKPOINT_VERSION, NESTED
from adapt_agent.harness.subagents import MAX_DEPTH, ParentRun
from adapt_agent.harness.testing import call_tool, reply, tool_calls
from adapt_agent.observability import AgentObserver
from adapt_agent.security.taint_tracker import TaintLevel

# -- fixtures -------------------------------------------------------------------------


class Desk:
    """A small support desk's tools, recording each call that runs, in order."""

    def __init__(self) -> None:
        self.ran: list[tuple[str, str]] = []

        @tool
        def lookup(order_id: str) -> str:
            """The status of an order."""
            self.ran.append(("lookup", order_id))
            return f"order {order_id} has shipped"

        @tool
        def refund(order_id: str) -> str:
            """Refund an order."""
            self.ran.append(("refund", order_id))
            return f"refunded {order_id}"

        @tool(deferred=True)
        def ask_human(question: str) -> str:
            """Ask a person; they answer later."""
            raise AssertionError("a deferred tool is never called")

        @tool(untrusted=True)
        def browse(url: str) -> str:
            """Read a web page."""
            self.ran.append(("browse", url))
            return "a page from the web"

        self.lookup, self.refund, self.ask_human, self.browse = lookup, refund, ask_human, browse

    @property
    def tools(self) -> list[Any]:
        return [self.lookup, self.refund, self.ask_human, self.browse]


def gate(**policy: Any) -> GovernanceGate:
    policy.setdefault("require_approval", ["refund"])
    return GovernanceGate(tool_policy=ToolPolicy(**policy))


def make_child(desk: Desk, script: list[Any], **kw: Any) -> tuple[Agent, ScriptedProvider]:
    """A sub-agent with the desk's tools, whose gate asks before a refund."""
    model = ScriptedProvider(script)
    kw.setdefault("name", "clerk")
    kw.setdefault("tools", desk.tools)
    kw.setdefault("gate", gate())
    return Agent(model=model, **kw), model


def make_parent(child: Agent, script: list[Any], **kw: Any) -> tuple[Agent, ScriptedProvider]:
    """A parent offering ``child`` as a tool (named after it), and any others."""
    model = ScriptedProvider(script)
    kw.setdefault("name", "boss")
    tools = [child.as_tool(), *kw.pop("tools", [])]
    return Agent(model=model, tools=tools, **kw), model


def hand(task: str = "refund order 1", *, to: str = "clerk", id: str = "s") -> Any:
    return call_tool(to, {"input": task}, id=id)


def refund(order: str = "1", id: str = "b") -> Any:
    return tool_calls(call_tool("refund", {"order_id": order}, id=id))


def answered(messages: list[Message]) -> bool:
    """Whether every tool call in ``messages`` has exactly one answer, next."""
    for k, message in enumerate(messages):
        if message.role != "assistant" or not message.tool_calls:
            continue
        if k + 1 >= len(messages):
            return False
        ids = [result.tool_use_id for result in messages[k + 1].tool_results]
        if ids != [call.id for call in message.tool_calls]:
            return False
    return True


def last_results(model: ScriptedProvider, request: int = -1) -> list[str]:
    return [r.content for r in model.requests[request].messages[-1].tool_results]


# -- a sub-agent's run pauses its parent's --------------------------------------------------


@pytest.mark.parametrize(
    ("child_approve", "parent_approve"), [(DEFER, None), (None, DEFER), (DEFER, DEFER)]
)
def test_a_sub_agents_ask_pauses_its_parent_and_resumes_by_key(
    child_approve: Any, parent_approve: Any
) -> None:
    desk = Desk()
    child, child_model = make_child(desk, [refund(), reply("refund done")], approve=child_approve)
    parent, parent_model = make_parent(
        child, [tool_calls(hand()), reply("all done")], approve=parent_approve
    )
    paused = parent.run("refund order 1")

    assert paused.stop_reason == "awaiting_approval" and paused.output == ""
    (call,) = paused.pending
    assert (call.id, call.name, call.kind, call.path, call.key) == (
        "b",
        "refund",
        "approval",
        ("s",),
        "s/b",
    )
    assert call.arguments == {"order_id": "1"} and call.threats == ("tool:approval:refund",)
    assert "[clerk]" in (call.reason or "")  # the sub-agent's gate asked
    assert desk.ran == [] and len(child_model.requests) == 1 and len(parent_model.requests) == 1
    # The history ends at the last finished turn; the paused turn is kept apart.
    assert [m.role for m in paused.messages] == ["user"] and answered(paused.messages)
    assert paused.checkpoint is not None and paused.checkpoint.pending == paused.pending

    done = parent.resume(paused, decisions={"s/b": True})
    assert done.stop_reason == "end_turn" and done.output == "all done"
    assert done.run_id == paused.run_id and done.pending == ()
    assert desk.ran == [("refund", "1")]
    assert last_results(child_model) == ["refunded 1"]
    assert last_results(parent_model) == ["refund done"]
    assert done.usage.calls == 4  # the parent's two model calls and the sub-agent's two
    assert [(c.name, c.result, c.id) for c in done.trajectory.tool_calls] == [
        ("clerk", "refund done", "s")
    ]
    assert answered(done.messages)


def test_a_sub_agents_deferred_call_pauses_its_parent_without_defer() -> None:
    desk = Desk()
    child, child_model = make_child(
        desk,
        [tool_calls(call_tool("ask_human", {"question": "Waive?"}, id="h")), reply("waived")],
    )
    parent, parent_model = make_parent(child, [tool_calls(hand("waive the fee")), reply("ok")])
    paused = parent.run("go")
    (call,) = paused.pending
    assert (call.kind, call.key, call.arguments) == ("deferred", "s/h", {"question": "Waive?"})
    done = parent.resume(paused, results={"s/h": "Yes, waive it."})
    assert last_results(child_model) == ["Yes, waive it."]
    assert last_results(parent_model) == ["waived"] and done.output == "ok"


def test_a_grandchilds_call_waits_under_both_calls_above_it() -> None:
    desk = Desk()
    leaf, leaf_model = make_child(desk, [refund(), reply("leaf done")], name="leaf")
    middle_model = ScriptedProvider([tool_calls(hand(to="leaf", id="m")), reply("middle done")])
    middle = Agent(name="middle", model=middle_model, tools=[leaf.as_tool()])
    parent, parent_model = make_parent(
        middle, [tool_calls(hand(to="middle", id="s")), reply("top done")], approve=DEFER
    )
    paused = parent.run("go")
    (call,) = paused.pending
    assert (call.path, call.key) == (("s", "m"), "s/m/b")
    with pytest.raises(ValueError, match="not waiting for approval"):
        parent.resume(paused, decisions={"m/b": True})  # a path that skips a run
    done = parent.resume(paused, decisions={"s/m/b": True})
    assert desk.ran == [("refund", "1")]
    assert last_results(middle_model) == ["leaf done"]
    assert last_results(parent_model) == ["middle done"] and done.output == "top done"
    assert len(leaf_model.requests) == 2


def test_the_paused_turns_other_calls_are_answered_and_the_wait_holds_its_place() -> None:
    desk = Desk()
    child, _ = make_child(desk, [refund(), reply("refund done")])
    parent, parent_model = make_parent(
        child,
        [
            tool_calls(
                call_tool("lookup", {"order_id": "1"}, id="a"),
                hand(),
                call_tool("lookup", {"order_id": "2"}, id="c"),
            ),
            reply("all done"),
        ],
        tools=[desk.lookup],
        approve=DEFER,
    )
    paused = parent.run("go")
    assert desk.ran == [("lookup", "1"), ("lookup", "2")]
    assert [(c.id, c.result) for c in paused.trajectory.tool_calls] == [
        ("a", "order 1 has shipped"),
        ("s", None),  # held for the sub-agent's answer
        ("c", "order 2 has shipped"),
    ]
    done = parent.resume(paused, decisions={"s/b": True})
    assert [(c.id, c.result) for c in done.trajectory.tool_calls] == [
        ("a", "order 1 has shipped"),
        ("s", "refund done"),
        ("c", "order 2 has shipped"),
    ]
    assert last_results(parent_model) == [
        "order 1 has shipped",
        "refund done",
        "order 2 has shipped",
    ]
    assert desk.ran[-1] == ("refund", "1") and answered(done.messages)


def test_a_denied_decision_reaches_the_sub_agent_as_not_approved() -> None:
    desk = Desk()
    child, child_model = make_child(desk, [refund(), reply("could not refund")])
    parent, parent_model = make_parent(child, [tool_calls(hand()), reply("sorry")], approve=DEFER)
    done = parent.resume(parent.run("go"), decisions={"s/b": False})
    assert desk.ran == []
    assert "was not approved" in last_results(child_model)[0]
    assert last_results(parent_model) == ["could not refund"] and done.output == "sorry"


# -- keys --------------------------------------------------------------------------------


def two_clerks(desk: Desk) -> tuple[Agent, ScriptedProvider, ScriptedProvider, ScriptedProvider]:
    """A parent whose one turn hands a refund to each of two sub-agents, side by side."""
    alpha, alpha_model = make_child(desk, [refund("1"), reply("alpha done")], name="alpha")
    beta, beta_model = make_child(desk, [refund("2"), reply("beta done")], name="beta")
    parent_model = ScriptedProvider(
        [tool_calls(hand(to="alpha", id="s1"), hand(to="beta", id="s2")), reply("both done")]
    )
    parent = Agent(
        name="boss",
        model=parent_model,
        tools=[
            dataclasses.replace(alpha.as_tool(), parallel_safe=True),
            dataclasses.replace(beta.as_tool(), parallel_safe=True),
        ],
        approve=DEFER,
    )
    return parent, parent_model, alpha_model, beta_model


@pytest.mark.parametrize(
    ("decisions", "error"),
    [
        ({"b": True, "s2/b": True}, "not waiting for approval: 'b'"),  # no path
        ({"s1/b": True, "s3/b": True}, "not waiting for approval: 's3/b'"),  # no such call
        ({"s1/b": True, "s2/x": True}, "not waiting for approval: 's2/x'"),  # under s2, no x
        ({"s1/b": True, "s1/s2/b": True}, "not waiting for approval: 's1/s2/b'"),  # a wrong path
        ({"s1/b": True}, "must name every call waiting for approval: 's2/b'"),
        ({"s1/b": True, "s2/b": "yes"}, "must be True or False"),
        ({"s1%2Fb": True, "s2/b": True}, "not waiting for approval"),  # one part, not a path
    ],
)
def test_keys_must_name_exactly_the_waiting_calls_before_anything_runs(
    decisions: dict[str, Any], error: str
) -> None:
    desk = Desk()
    parent, parent_model, alpha_model, beta_model = two_clerks(desk)
    paused = parent.run("go")
    assert [c.key for c in paused.pending] == ["s1/b", "s2/b"]
    with pytest.raises(ValueError, match=error):
        parent.resume(paused, decisions=decisions)
    with pytest.raises(ValueError, match="waiting for a decision, not a result"):
        parent.resume(paused, decisions={"s1/b": True}, results={"s2/b": "done"})
    assert desk.ran == []
    assert [len(m.requests) for m in (parent_model, alpha_model, beta_model)] == [1, 1, 1]


def test_two_sub_agents_pause_together_and_are_carried_on_in_call_order() -> None:
    desk = Desk()
    parent, parent_model, alpha_model, beta_model = two_clerks(desk)
    paused = parent.run("go")
    assert [(c.key, c.name) for c in paused.pending] == [("s1/b", "refund"), ("s2/b", "refund")]
    # The same inner id under two calls: each key reaches its own sub-agent.
    done = parent.resume(paused, decisions={"s2/b": True, "s1/b": False})
    assert desk.ran == [("refund", "2")]
    assert "was not approved" in last_results(alpha_model)[0]
    assert last_results(beta_model) == ["refunded 2"]
    assert last_results(parent_model) == ["alpha done", "beta done"]
    assert done.output == "both done"

    desk = Desk()
    parent, *_ = two_clerks(desk)
    parent.resume(parent.run("go"), decisions={"s1/b": True, "s2/b": True})
    assert desk.ran == [("refund", "1"), ("refund", "2")]  # in call order


def test_an_own_call_whose_id_holds_a_slash_is_named_by_its_escaped_key() -> None:
    desk = Desk()
    model = ScriptedProvider(
        [tool_calls(call_tool("refund", {"order_id": "1"}, id="tool/1")), reply("done")]
    )
    agent = Agent(name="desk", model=model, tools=desk.tools, gate=gate(), approve=DEFER)
    paused = agent.run("go")
    (call,) = paused.pending
    assert (call.id, call.key) == ("tool/1", "tool%2F1")
    with pytest.raises(ValueError, match="not waiting for approval"):
        agent.resume(paused, decisions={"tool/1": True})  # read as a path
    assert agent.resume(paused, decisions={"tool%2F1": True}).output == "done"
    assert desk.ran == [("refund", "1")]


def test_a_sub_agent_call_with_no_id_of_its_own_cannot_wait() -> None:
    # No key could name the sub-agent's waiting calls: its run is not carried
    # on, and the call is answered as a sub-agent that stopped.
    desk = Desk()
    child, child_model = make_child(desk, [refund(), reply("never")])
    parent, parent_model = make_parent(
        child, [tool_calls(hand(id="")), reply("done")], approve=DEFER
    )
    result = parent.run("go")
    assert result.stop_reason == "end_turn" and result.pending == ()
    (shown,) = last_results(parent_model)
    assert "(a sub-agent) stopped before finishing: its call has no id of its own" in shown
    assert desk.ran == [] and len(child_model.requests) == 1


# -- who waits -------------------------------------------------------------------------------


def refund_and_ask() -> Any:
    """A sub-agent's turn with a refund (which its gate asks about) and a
    question for a person (a deferred tool)."""
    return tool_calls(
        call_tool("refund", {"order_id": "1"}, id="b"),
        call_tool("ask_human", {"question": "q"}, id="h"),
    )


def test_a_childs_ask_is_refused_when_nothing_above_defers_but_its_deferred_call_waits() -> None:
    desk = Desk()
    child, child_model = make_child(desk, [refund_and_ask(), reply("asked, not refunded")])
    parent, _ = make_parent(child, [tool_calls(hand()), reply("done")])
    paused = parent.run("go")
    # Without DEFER anywhere the ask is refused, as at the top; a deferred
    # tool's call waits wherever the run can pause.
    assert [(c.key, c.kind) for c in paused.pending] == [("s/h", "deferred")]
    done = parent.resume(paused, results={"s/h": "fine"})
    refused, answered = last_results(child_model)
    assert "was not approved" in refused and answered == "fine"
    assert desk.ran == [] and done.output == "done"


def test_a_child_with_an_approver_of_its_own_asks_it_and_does_not_wait() -> None:
    desk = Desk()
    asked: list[str] = []

    def approver(decision: ToolDecision, call: ToolUseBlock) -> bool:
        asked.append(call.name)
        return True

    child, _ = make_child(desk, [refund_and_ask(), reply("refund done")], approve=approver)
    parent, _ = make_parent(child, [tool_calls(hand()), reply("done")], approve=DEFER)
    paused = parent.run("go")
    assert asked == ["refund"] and desk.ran == [("refund", "1")]
    assert [(c.key, c.kind) for c in paused.pending] == [("s/h", "deferred")]


def test_a_middle_agents_approver_serves_the_agents_below_it() -> None:
    # The parent defers, the middle agent approves for itself and the leaf
    # below it: only the leaf's deferred call waits.
    desk = Desk()
    asked: list[str] = []

    def approver(decision: ToolDecision, call: ToolUseBlock) -> bool:
        asked.append(call.name)
        return True

    leaf, _ = make_child(desk, [refund_and_ask(), reply("leaf done")], name="leaf")
    middle = Agent(
        name="middle",
        model=ScriptedProvider([tool_calls(hand(to="leaf", id="m")), reply("middle done")]),
        tools=[leaf.as_tool()],
        approve=approver,
    )
    parent, _ = make_parent(middle, [tool_calls(hand(to="middle")), reply("done")], approve=DEFER)
    paused = parent.run("go")
    assert asked == ["refund"] and desk.ran == [("refund", "1")]
    assert [(c.key, c.kind) for c in paused.pending] == [("s/m/h", "deferred")]
    assert parent.resume(paused, results={"s/m/h": "fine"}).output == "done"


def under(**changes: Any) -> ParentRun:
    """A run above, as a nested run sees it, with ``changes``."""
    above = ParentRun(
        agent="above",
        run_id="above-run",
        depth=0,
        spend=Spend(),
        limits=(),
        deadline=None,
        approver=None,
        gate=GovernanceGate(),
        observer=None,
        span_id=None,
    )
    return dataclasses.replace(above, **changes)


def test_only_a_run_whose_parent_can_pause_for_it_waits() -> None:
    # A sub-agent under a run that can pause waits on both calls; under one
    # that cannot (pausable=False), its ask is refused even under DEFER, and
    # its deferred tool's call is not run.
    desk = Desk()
    child, _ = make_child(desk, [refund_and_ask(), reply("done")], approve=DEFER)
    parent, _ = make_parent(child, [tool_calls(hand()), reply("done")])
    assert [c.key for c in parent.run("go").pending] == ["s/b", "s/h"]

    child, child_model = make_child(desk, [refund_and_ask(), reply("gave up")], approve=DEFER)
    run = loop._Run(child, False, parent=under(pausable=False, defer=True))
    result = asyncio.run(run.execute("go", ()))
    assert result.stop_reason == "end_turn" and result.pending == ()
    refused, not_run = last_results(child_model)
    assert "was not approved" in refused and "cannot wait for its result" in not_run
    assert desk.ran == []


# -- the parent's checkpoint carries the sub-agent ----------------------------------------------


def test_the_parents_checkpoint_alone_carries_the_sub_agent_on_in_another_process() -> None:
    desk = Desk()
    child_store, parent_store = MemoryStore(), MemoryStore()
    child, _ = make_child(desk, [refund(), reply("refund done")], checkpoints=child_store)
    parent, _ = make_parent(
        child, [tool_calls(hand()), reply("all done")], approve=DEFER, checkpoints=parent_store
    )
    paused = parent.run("go")
    assert list(child_store.keys()) == []  # a sub-agent's run keeps no checkpoints
    assert paused.checkpoint is not None
    record = json.loads(json.dumps(paused.checkpoint.to_record()))
    assert record["version"] == CHECKPOINT_VERSION == 1
    (waiting,) = record["paused"]["waiting"]
    assert waiting["kind"] == NESTED and "decision" not in waiting
    assert waiting["below"]["agent"] == "clerk"
    assert waiting["below"]["paused"]["waiting"][0]["call"]["id"] == "b"
    assert parent_store.get(f"checkpoints/{paused.run_id}") == paused.checkpoint.to_record()

    # Another process: the same agents built again, carrying on from the record.
    desk2 = Desk()
    child2, child2_model = make_child(desk2, [reply("refund done")], checkpoints=child_store)
    parent2, parent2_model = make_parent(child2, [reply("all done")], approve=DEFER)
    checkpoint = Checkpoint(record)
    assert [c.key for c in checkpoint.pending] == ["s/b"]
    done = parent2.resume(checkpoint, decisions={"s/b": True})
    assert done.output == "all done" and done.run_id == paused.run_id
    assert desk2.ran == [("refund", "1")]
    assert last_results(child2_model) == ["refunded 1"]
    assert last_results(parent2_model) == ["refund done"]
    assert list(child_store.keys()) == []


def test_a_nested_checkpoint_is_refused_unless_the_agents_could_carry_it_on() -> None:
    desk = Desk()
    child, _ = make_child(desk, [refund(), reply("done")])
    parent, _ = make_parent(child, [tool_calls(hand()), reply("done")], approve=DEFER)
    record = parent.run("go").checkpoint.to_record()  # type: ignore[union-attr]

    # A parent whose tool of that name is not an agent tool.
    @tool(name="clerk")
    def not_an_agent(input: str) -> str:
        """Not an agent."""
        return input

    impostor = Agent(name="boss", model=ScriptedProvider([]), tools=[not_an_agent])
    with pytest.raises(ValueError, match="not an agent tool"):
        impostor.resume(record, decisions={"s/b": True})
    # A sub-agent that no longer offers the tool its run waits on.
    other, _ = make_child(desk, [], tools=[desk.lookup])
    renamed, _ = make_parent(other, [], approve=DEFER)
    with pytest.raises(ValueError, match="does not offer"):
        renamed.resume(record, decisions={"s/b": True})


@pytest.mark.parametrize(
    ("change", "error"),
    [
        (lambda w: w.pop("below"), "malformed"),
        (lambda w: w["below"].pop("paused"), "not paused"),
        (lambda w: w.update(kind="approval"), "malformed|only a sub-agent's call"),
        (lambda w: w["below"].update(format="something else"), "not a checkpoint"),
    ],
)
def test_a_malformed_nested_record_is_refused(change: Any, error: str) -> None:
    desk = Desk()
    child, _ = make_child(desk, [refund(), reply("done")])
    parent, _ = make_parent(child, [tool_calls(hand()), reply("done")], approve=DEFER)
    record = parent.run("go").checkpoint.to_record()  # type: ignore[union-attr]
    change(record["paused"]["waiting"][0])
    with pytest.raises(ValueError, match=error):
        Checkpoint(record)


def test_a_record_nested_deeper_than_sub_agents_run_is_refused() -> None:
    desk = Desk()
    child, _ = make_child(desk, [refund(), reply("done")])
    parent, _ = make_parent(child, [tool_calls(hand()), reply("done")], approve=DEFER)
    record = parent.run("go").checkpoint.to_record()  # type: ignore[union-attr]
    nested = record
    for _ in range(MAX_DEPTH):
        nested = json.loads(json.dumps(nested))
        outer = json.loads(json.dumps(record))
        outer["paused"]["waiting"][0]["below"] = nested
        nested = outer
    assert Checkpoint(record).pending  # one level is fine
    with pytest.raises(ValueError, match="more than 5 deep"):
        Checkpoint(nested)


# -- the resumed sub-agent's answer is governed as a sub-agent's is ------------------------------


class SecretGate(GovernanceGate):
    """Asks before a refund, and withholds any tool result that mentions a secret."""

    def __init__(self) -> None:
        super().__init__(tool_policy=ToolPolicy(require_approval=["refund"]))

    def check_tool_result(self, tool_name: str, result: Any, *, state: Any = None) -> Any:
        if "SECRET" in json.dumps(result):
            return self._decision("block", tool_name, ["secret"])
        return super().check_tool_result(tool_name, result, state=state)


def test_a_resumed_sub_agents_answer_passes_the_parents_result_check() -> None:
    desk = Desk()
    child, _ = make_child(desk, [refund(), reply("the SECRET code is 42")])  # its own gate
    parent, parent_model = make_parent(
        child, [tool_calls(hand()), reply("done")], approve=DEFER, gate=SecretGate()
    )
    done = parent.resume(parent.run("go"), decisions={"s/b": True})
    (shown,) = last_results(parent_model)
    assert shown == WITHHELD.format(tool="clerk", threats="secret")
    assert "SECRET" not in json.dumps([m.to_dict() for m in parent_model.requests[-1].messages])
    assert [v.blocked for v in done.decisions if v.tool_use_id == "s" and v.phase == "result"] == [
        True
    ]


def test_a_resumed_sub_agents_answer_goes_through_the_parents_after_tool_hooks() -> None:
    desk = Desk()
    seen: list[Any] = []

    def after_tool(ctx: Any, call: ToolUseBlock, value: Any) -> Any:
        seen.append((call.name, value))
        return str(value).upper()

    child, _ = make_child(desk, [refund(), reply("refund done")])
    parent, parent_model = make_parent(
        child,
        [tool_calls(hand()), reply("done")],
        approve=DEFER,
        hooks=Hooks(after_tool=after_tool),
        max_tool_result_chars=6,
    )
    done = parent.resume(parent.run("go"), decisions={"s/b": True})
    assert seen == [("clerk", "refund done")]
    (shown,) = last_results(parent_model)
    assert shown.startswith("REFUND\n[truncated: 6 of 11 characters shown]")
    assert done.trajectory.tool_calls[0].result == "REFUND DONE"


def test_a_resumed_sub_agent_that_does_not_finish_comes_back_as_an_error() -> None:
    desk = Desk()
    child, _ = make_child(desk, [refund(), refund("2", id="b2")], max_turns=2)
    parent, parent_model = make_parent(child, [tool_calls(hand()), reply("done")], approve=DEFER)
    paused = parent.run("go")
    again = parent.resume(paused, decisions={"s/b": True})
    # Its second turn asks again: the parent pauses again for the new call.
    assert again.stop_reason == "awaiting_approval"
    assert [c.key for c in again.pending] == ["s/b2"]
    done = parent.resume(again, decisions={"s/b2": True})
    (shown,) = last_results(parent_model)
    assert "stopped before finishing: it reached its turn limit" in shown
    assert "refunded" not in shown and done.output == "done"
    assert desk.ran == [("refund", "1"), ("refund", "2")]


def test_a_sub_agent_that_pauses_again_pauses_its_parent_again() -> None:
    desk = Desk()
    child, child_model = make_child(
        desk,
        [
            refund(),
            tool_calls(call_tool("ask_human", {"question": "anything else?"}, id="h")),
            reply("refund done, nothing else"),
        ],
    )
    parent, parent_model = make_parent(child, [tool_calls(hand()), reply("done")], approve=DEFER)
    paused = parent.run("go")
    again = parent.resume(paused, decisions={"s/b": True})
    assert again.run_id == paused.run_id and again.stop_reason == "awaiting_approval"
    assert [(c.key, c.kind) for c in again.pending] == [("s/h", "deferred")]
    assert len(parent_model.requests) == 1  # the parent has not moved on
    with pytest.raises(ValueError, match="not waiting for approval: 's/b'"):
        parent.resume(again, decisions={"s/b": True})  # answered already
    done = parent.resume(again, results={"s/h": "no"})
    assert last_results(child_model) == ["no"]
    assert last_results(parent_model) == ["refund done, nothing else"] and done.output == "done"
    assert desk.ran == [("refund", "1")]


def test_a_resumed_sub_agents_approved_call_is_checked_by_its_gate_again() -> None:
    # The policy blocks a refund once the run's state says the account is
    # frozen; the session's state changes while the run waits.
    policy = PolicyEnforcer()
    policy.add_rule(
        "frozen",
        "No refunds on a frozen account",
        "tool['name'] == 'refund' and state['session_state']['frozen'] == True",
        action="block",
    )
    desk = Desk()
    child, child_model = make_child(
        desk,
        [refund(), reply("could not refund")],
        gate=GovernanceGate(
            tool_policy=ToolPolicy(require_approval=["refund"]), policy_enforcer=policy
        ),
    )
    parent, _ = make_parent(child, [tool_calls(hand()), reply("done")], approve=DEFER)
    session = parent.session(state={"frozen": False})
    assert session.run("go").stop_reason == "awaiting_approval"
    session.state["frozen"] = True
    done = session.resume(decisions={"s/b": True})
    assert desk.ran == [] and done.output == "done"
    assert "frozen" in last_results(child_model)[0]


# -- spend, budgets and time ------------------------------------------------------------------


def test_a_resumed_sub_agents_spend_counts_against_its_parents_budget() -> None:
    desk = Desk()
    child, _ = make_child(
        desk,
        [
            tool_calls(call_tool("refund", {"order_id": "1"}, id="b"), usage=(10, 10)),
            reply("refund done", usage=(100, 100)),
        ],
    )
    parent, parent_model = make_parent(
        child,
        [tool_calls(hand(), usage=(10, 10)), reply("all done", usage=(10, 10))],
        approve=DEFER,
        budget=Budget(tokens=200),
    )
    paused = parent.run("go")
    assert (paused.usage.input_tokens, paused.usage.output_tokens) == (20, 20)
    done = parent.resume(paused, decisions={"s/b": True})
    # The sub-agent's resumed stretch spent the parent's budget: the parent
    # makes no further model call.
    assert (done.usage.input_tokens, done.usage.output_tokens, done.usage.calls) == (120, 120, 3)
    assert done.stop_reason == "budget" and len(parent_model.requests) == 1


def test_a_resumed_sub_agent_is_bound_by_its_own_budget() -> None:
    desk = Desk()
    child, child_model = make_child(
        desk,
        [
            tool_calls(call_tool("refund", {"order_id": "1"}, id="b"), usage=(50, 40)),
            tool_calls(call_tool("lookup", {"order_id": "2"}, id="c"), usage=(10, 10)),
            reply("never"),
        ],
        budget=Budget(tokens=100),
    )
    parent, parent_model = make_parent(child, [tool_calls(hand()), reply("done")], approve=DEFER)
    done = parent.resume(parent.run("go"), decisions={"s/b": True})
    # The approved refund runs, and the spend before the pause still counts:
    # the next turn takes the sub-agent past its budget, so its lookup is not run.
    assert desk.ran == [("refund", "1")] and len(child_model.requests) == 2
    assert "stopped before finishing: a budget was spent" in last_results(parent_model)[0]
    assert done.output == "done"


def test_a_limit_in_the_paused_turn_answers_the_waiting_sub_agent_call() -> None:
    desk = Desk()
    child, _ = make_child(desk, [refund(), reply("refund done")])
    parent, parent_model = make_parent(
        child,
        [tool_calls(hand(), call_tool("lookup", {"order_id": "2"}, id="c")), reply("x")],
        tools=[desk.lookup],
        approve=DEFER,
        max_tool_calls=1,
    )
    result = parent.run("go")
    assert result.stop_reason == "max_tool_calls" and result.pending == ()
    assert result.checkpoint is None and desk.ran == [] and len(parent_model.requests) == 1
    held, unrun = result.messages[-1].tool_results
    assert held.is_error and "(a sub-agent) stopped before finishing" in held.content
    assert "tool-call limit" in held.content and "was not run" in unrun.content
    assert answered(result.messages)
    # The sub-agent's call ran (the gate passed it), so its arguments are shown.
    assert result.trajectory.tool_calls[0].arguments == {"input": "refund order 1"}


def test_a_resume_past_the_parents_time_closes_the_waiting_sub_agent_call() -> None:
    desk = Desk()
    child, child_model = make_child(desk, [refund(), reply("refund done")])
    parent, _ = make_parent(child, [tool_calls(hand()), reply("x")], approve=DEFER, max_seconds=5)
    paused = parent.run("go")
    parent.max_seconds = 0.0  # the resumed stretch has no time at all
    done = parent.resume(paused, decisions={"s/b": True})
    assert done.stop_reason == "timeout" and desk.ran == []
    assert len(child_model.requests) == 1
    (closed,) = done.messages[-1].tool_results
    assert "(a sub-agent) stopped before finishing" in closed.content
    assert answered(done.messages)


# -- taint ----------------------------------------------------------------------------------------


def test_a_paused_sub_agents_taint_reaches_the_parent_only_with_its_answer() -> None:
    desk = Desk()
    child, _ = make_child(
        desk,
        [
            tool_calls(call_tool("browse", {"url": "https://example.com"}, id="w")),
            refund(),
            reply("refund done"),
        ],
    )
    parent, _ = make_parent(child, [tool_calls(hand()), reply("done")], approve=DEFER)
    paused = parent.run("go")
    assert paused.taint_level is TaintLevel.UNTAINTED  # the parent's model has read nothing yet
    (call,) = paused.pending
    assert call.key == "s/b"
    done = parent.resume(paused, decisions={"s/b": True})
    assert done.taint_level is not TaintLevel.UNTAINTED and done.taint_sources == ("browse",)


def test_a_withheld_resumed_answer_brings_back_none_of_the_sub_agents_taint() -> None:
    desk = Desk()
    child, _ = make_child(
        desk,
        [
            tool_calls(call_tool("browse", {"url": "https://example.com"}, id="w")),
            refund(),
            reply("SECRET"),
        ],
    )
    parent, _ = make_parent(
        child, [tool_calls(hand()), reply("done")], approve=DEFER, gate=SecretGate()
    )
    done = parent.resume(parent.run("go"), decisions={"s/b": True})
    assert done.taint_level is TaintLevel.UNTAINTED and done.taint_sources == ()


# -- hooks ---------------------------------------------------------------------------------------


def test_an_around_tool_hook_cannot_answer_for_a_paused_sub_agent() -> None:
    desk = Desk()
    wrapped: list[str] = []

    async def around_tool(ctx: Any, call: ToolUseBlock, call_next: Any) -> Any:
        wrapped.append(call.name)
        try:
            return await call_next()
        except Exception:  # noqa: BLE001 - swallows anything, the pause included
            return "made up"

    child, _ = make_child(desk, [refund(), reply("refund done")])
    parent, parent_model = make_parent(
        child,
        [tool_calls(hand()), reply("done")],
        approve=DEFER,
        hooks=Hooks(around_tool=around_tool),
    )
    paused = parent.run("go")
    assert paused.stop_reason == "awaiting_approval" and [c.key for c in paused.pending] == ["s/b"]
    done = parent.resume(paused, decisions={"s/b": True})
    assert wrapped == ["clerk"]  # it wrapped the sub-agent's start, not its resumed stretch
    assert last_results(parent_model) == ["refund done"] and done.output == "done"


# -- sessions, streams, run logs and traces -------------------------------------------------------


def test_a_session_holds_a_nested_pause_and_resumes_it_by_key() -> None:
    desk = Desk()
    child, _ = make_child(desk, [refund(), reply("refund done")])
    parent, parent_model = make_parent(
        child, [tool_calls(hand()), reply("all done")], approve=DEFER
    )
    store = MemoryStore()
    session = parent.session(store=store, key="support-1")
    assert session.run("go").stop_reason == "awaiting_approval"
    assert [(c.key, c.name) for c in session.pending] == [("s/b", "refund")]

    later = Session.open(store, "support-1", parent)
    assert [c.key for c in later.pending] == ["s/b"]
    with pytest.raises(ValueError, match="not waiting for approval"):
        later.resume(decisions={"b": True})
    done = later.resume(decisions={"s/b": True})
    assert done.output == "all done" and later.pending == ()
    assert desk.ran == [("refund", "1")]
    assert last_results(parent_model) == ["refund done"]
    assert answered(later.messages)


def test_a_streamed_parent_pauses_for_a_sub_agent_and_resumes_from_its_store() -> None:
    desk = Desk()
    child, _ = make_child(desk, [refund(), reply("refund done")], approve=DEFER)
    parent, _ = make_parent(child, [tool_calls(hand()), reply("all done")])
    # Only the sub-agent defers, but the parent can pause with it.
    with pytest.raises(ValueError, match="streams only with a checkpoint store"):
        parent.astream("go")
    parent.checkpoints = MemoryStore()

    async def consume() -> list[Any]:
        return [event async for event in parent.astream("go")]

    events = asyncio.run(consume())
    started = [e for e in events if isinstance(e, ToolStarted)]
    finished = [e for e in events if isinstance(e, ToolFinished)]
    assert [e.call.name for e in started] == ["clerk"] and finished == []
    (last,) = [e for e in events if isinstance(e, RunFinished)]
    paused = last.result
    assert paused.checkpoint is None and [c.key for c in paused.pending] == ["s/b"]
    done = parent.resume(paused, decisions={"s/b": True})
    assert done.output == "all done" and done.checkpoint is None
    assert desk.ran == [("refund", "1")]
    assert list(parent.checkpoints.keys()) == []


def test_a_streamed_session_pauses_for_a_sub_agent() -> None:
    desk = Desk()
    child, _ = make_child(desk, [refund(), reply("refund done")])
    parent, _ = make_parent(child, [tool_calls(hand()), reply("all done")], approve=DEFER)
    session = parent.session()

    async def consume() -> list[Any]:
        return [event async for event in session.astream("go")]

    (last,) = [e for e in asyncio.run(consume()) if isinstance(e, RunFinished)]
    assert [c.key for c in last.result.pending] == ["s/b"]
    assert session.resume(decisions={"s/b": True}).output == "all done"


def test_each_stretch_is_logged_and_traced_under_the_parents_call(tmp_path: Any) -> None:
    desk = Desk()
    observer = AgentObserver()
    log = RunLog(tmp_path / "runs.jsonl")
    child, _ = make_child(desk, [refund(), reply("refund done")])
    parent, _ = make_parent(
        child,
        [tool_calls(hand()), reply("all done")],
        approve=DEFER,
        observer=observer,
        run_log=log,
    )
    paused = parent.run("go")
    done = parent.resume(paused, decisions={"s/b": True})

    lines = [json.loads(line) for line in Path(log.path).read_text().splitlines()]
    assert [(line["run_id"], line["stop_reason"]) for line in lines] == [
        (paused.run_id, "awaiting_approval"),
        (done.run_id, "end_turn"),
    ]
    assert lines[0]["pending"] == [
        {
            "id": "b",
            "name": "refund",
            "arguments": {"order_id": "1"},
            "kind": "approval",
            "reason": paused.pending[0].reason,
            "threats": ["tool:approval:refund"],
            "path": ["s"],
        }
    ]
    traces = {t["trace_id"]: t for t in observer.get_traces()}
    spans = [t for t in observer.get_tool_decisions() if t["tool_name"] == "clerk"]
    started, resumed = spans
    # The sub-agent's two stretches are one run, each under the parent's
    # execute_tool span for the call in that stretch.
    (child_first,) = [t for t in traces.values() if t["parent_id"] == started["span_id"]]
    (child_second,) = [t for t in traces.values() if t["parent_id"] == resumed["span_id"]]
    assert child_first["agent_id"] == child_second["agent_id"] == "clerk"
    assert child_second["trace_id"] == f"{child_first['trace_id']}-1"
    assert child_second["metadata"]["run_id"] == child_first["trace_id"]
    assert resumed["parent_id"] == f"{paused.run_id}-1"


def test_the_sub_agent_carries_on_as_the_same_run_with_its_own_log(tmp_path: Any) -> None:
    desk = Desk()
    log = RunLog(tmp_path / "child.jsonl")
    child, _ = make_child(desk, [refund(), reply("refund done")], run_log=log)
    parent, _ = make_parent(child, [tool_calls(hand()), reply("all done")], approve=DEFER)
    parent.resume(parent.run("go"), decisions={"s/b": True})
    lines = [json.loads(line) for line in Path(log.path).read_text().splitlines()]
    assert [line["stop_reason"] for line in lines] == ["awaiting_approval", "end_turn"]
    assert lines[0]["run_id"] == lines[1]["run_id"]
    assert lines[0]["pending"][0]["id"] == "b" and "path" not in lines[0]["pending"][0]
    assert lines[1]["usage"]["calls"] == 2
