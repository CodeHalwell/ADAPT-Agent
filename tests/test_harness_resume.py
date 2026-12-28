"""Pausing and resuming: ``approve=DEFER``, deferred tools, checkpoints and
``Agent.resume``. Offline: every model is a ScriptedProvider."""

from __future__ import annotations

import asyncio
import copy
import dataclasses
import datetime
import decimal
import enum
import importlib.util
import itertools
import json
import logging
import math
import os
import subprocess
import sys
import textwrap
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from typing import Any, NamedTuple

import pytest

import adapt_agent
from adapt_agent.core.governance import GovernanceGate, ToolPolicy
from adapt_agent.core.messages import Message, ToolUseBlock
from adapt_agent.core.policy import PolicyEnforcer
from adapt_agent.exceptions import SecurityBlockedError
from adapt_agent.harness import (
    DEFER,
    Agent,
    Budget,
    Checkpoint,
    Hooks,
    MemoryStore,
    PendingCall,
    RunFinished,
    RunLog,
    RunResult,
    TextWithheld,
    ToolFinished,
    tool,
)
from adapt_agent.harness.result import RUN_STOP_REASONS
from adapt_agent.harness.resume import CHECKPOINT_FORMAT, CHECKPOINT_VERSION, checkpoint_key
from adapt_agent.harness.testing import ScriptedProvider, call_tool, reply, tool_calls
from adapt_agent.harness.tools import to_jsonable
from adapt_agent.observability import AgentObserver
from adapt_agent.security.taint_tracker import TaintLevel

# -- fixtures -------------------------------------------------------------------------


class Desk:
    """The tools of a small support desk, recording each call that runs."""

    def __init__(self) -> None:
        self.ran: list[tuple[str, dict[str, Any]]] = []

        @tool
        def lookup(order_id: str) -> str:
            """The status of an order."""
            self.ran.append(("lookup", {"order_id": order_id}))
            return f"order {order_id} has shipped"

        @tool
        def refund(order_id: str) -> str:
            """Refund an order."""
            self.ran.append(("refund", {"order_id": order_id}))
            return f"refunded {order_id}"

        @tool(deferred=True)
        def ask_human(question: str) -> str:
            """Ask a person; they answer later."""
            raise AssertionError("a deferred tool is never called")

        self.lookup, self.refund, self.ask_human = lookup, refund, ask_human

    @property
    def tools(self) -> list[Any]:
        return [self.lookup, self.refund, self.ask_human]


def gate(**policy: Any) -> GovernanceGate:
    policy.setdefault("require_approval", ["refund"])
    return GovernanceGate(tool_policy=ToolPolicy(**policy))


def make_agent(desk: Desk, script: Any, **kw: Any) -> tuple[Agent, ScriptedProvider]:
    model = script if isinstance(script, ScriptedProvider) else ScriptedProvider(script)
    kw.setdefault("tools", desk.tools)
    kw.setdefault("gate", gate())
    kw.setdefault("approve", DEFER)
    kw.setdefault("name", "desk")
    return Agent(model=model, **kw), model


def refund_turn() -> Any:
    return tool_calls(
        call_tool("lookup", {"order_id": "1"}, id="a"),
        call_tool("refund", {"order_id": "1"}, id="b"),
        call_tool("lookup", {"order_id": "2"}, id="c"),
    )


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


class RecordingStore(MemoryStore):
    """A MemoryStore that keeps a copy of every record put."""

    def __init__(self) -> None:
        super().__init__()
        self.puts: list[dict[str, Any]] = []
        self.deleted: list[str] = []

    def put(self, key: str, record: Any) -> None:
        super().put(key, record)
        self.puts.append(json.loads(json.dumps(record)))

    def delete(self, key: str) -> None:
        self.deleted.append(key)
        super().delete(key)


class SecretGate(GovernanceGate):
    """Withholds any tool result, and any text shown, that mentions a secret."""

    def check_tool_result(self, tool_name: str, result: Any, *, state: Any = None) -> Any:
        if "SECRET" in json.dumps(result):
            return self._decision("block", tool_name, ["secret"])
        return super().check_tool_result(tool_name, result, state=state)

    def review_output(self, output: Any) -> Any:
        if "SECRET" in str(output):
            raise SecurityBlockedError("secret", ["secret"])
        return super().review_output(output)


# -- waiting for approval -----------------------------------------------------------------


def test_defer_pauses_a_call_that_needs_approval_and_resume_runs_it() -> None:
    desk = Desk()
    agent, model = make_agent(desk, [refund_turn(), reply("Refunded.")])
    paused = agent.run("Refund order 1")

    assert paused.stop_reason == "awaiting_approval" and "awaiting_approval" in RUN_STOP_REASONS
    assert paused.output == ""
    (pending,) = paused.pending
    assert pending == PendingCall(
        id="b",
        name="refund",
        arguments={"order_id": "1"},
        kind="approval",
        reason=pending.reason,
        threats=("tool:approval:refund",),
    )
    assert pending.reason and "needs approval" in pending.reason
    # The turn's other calls were handled as usual; the waiting one did not run.
    assert desk.ran == [("lookup", {"order_id": "1"}), ("lookup", {"order_id": "2"})]
    # The history ends at the last finished turn: every call in it has its answer.
    assert [m.role for m in paused.messages] == ["user"]
    assert paused.trajectory.tool_names == ["lookup", "refund", "lookup"]
    assert paused.trajectory.tool_calls[1].result is None
    assert isinstance(paused.checkpoint, Checkpoint)
    assert paused.to_record()["pending"] == [pending.to_dict()]

    done = agent.resume(paused, decisions={"b": True})
    assert (done.stop_reason, done.output, done.run_id) == ("end_turn", "Refunded.", paused.run_id)
    assert desk.ran[-1] == ("refund", {"order_id": "1"})
    assert done.pending == () and done.checkpoint is None
    # One answer per call, in call order, in one user message.
    answers = model.requests[1].messages[-1].tool_results
    assert [r.tool_use_id for r in answers] == ["a", "b", "c"]
    assert answers[1].content == "refunded 1"
    assert answered(done.messages) and len(done.messages) == 4
    assert [c.result for c in done.trajectory.tool_calls] == [
        "order 1 has shipped",
        "refunded 1",
        "order 2 has shipped",
    ]
    refund_call = [v for v in done.decisions if v.tool_use_id == "b" and v.phase == "call"]
    assert [(v.action, v.approved) for v in refund_call] == [("ask", True)]
    assert done.usage.calls == 2 and done.trajectory.steps == 2


def test_a_denied_call_is_answered_as_not_approved() -> None:
    desk = Desk()
    agent, model = make_agent(desk, [refund_turn(), reply("I could not refund it.")])
    paused = agent.run("Refund order 1")
    done = agent.resume(paused, decisions={"b": False})
    assert ("refund", {"order_id": "1"}) not in desk.ran
    answer = model.requests[1].messages[-1].tool_results[1]
    assert answer.is_error and "was not approved" in answer.content
    (verdict,) = [v for v in done.decisions if v.tool_use_id == "b"]
    assert (verdict.action, verdict.approved) == ("ask", False)
    assert done.stop_reason == "end_turn"


@pytest.mark.parametrize("approve", [None, False])
def test_without_defer_an_ask_with_no_approver_is_still_refused(approve: Any) -> None:
    desk = Desk()
    agent, model = make_agent(desk, [refund_turn(), reply("ok")], approve=approve)
    result = agent.run("Refund order 1")
    assert result.stop_reason == "end_turn" and result.pending == ()
    assert ("refund", {"order_id": "1"}) not in desk.ran
    assert "was not approved" in model.requests[1].messages[-1].tool_results[1].content
    (verdict,) = [v for v in result.decisions if v.tool_use_id == "b"]
    assert verdict.approved is False


def test_waiting_calls_in_a_parallel_group_keep_their_places() -> None:
    ran: list[str] = []

    @tool(parallel_safe=True)
    def fetch(key: str) -> str:
        """Fetch a value."""
        ran.append(key)
        return f"value of {key}"

    script = [
        tool_calls(
            call_tool("fetch", {"key": "x"}, id="p1"),
            call_tool("fetch", {"key": "secret-y"}, id="p2"),
            call_tool("fetch", {"key": "z"}, id="p3"),
        ),
        reply("done"),
    ]

    class AskForSecrets(GovernanceGate):
        def check_tool_call(self, tool_name: str, arguments: Any, *, state: Any = None) -> Any:
            if str(arguments.get("key", "")).startswith("secret"):
                return self._decision("ask", tool_name, ["sensitive"])
            return super().check_tool_call(tool_name, arguments, state=state)

    model = ScriptedProvider(script)
    agent = Agent(model=model, tools=[fetch], gate=AskForSecrets(), approve=DEFER)
    paused = agent.run("go")
    assert [p.id for p in paused.pending] == ["p2"] and sorted(ran) == ["x", "z"]
    assert [(v.tool_use_id, v.phase) for v in paused.decisions] == [
        ("p1", "call"),
        ("p1", "result"),
        ("p3", "call"),
        ("p3", "result"),
    ]
    done = agent.resume(paused, decisions={"p2": True})
    assert ran[-1] == "secret-y"
    assert [r.tool_use_id for r in model.requests[1].messages[-1].tool_results] == [
        "p1",
        "p2",
        "p3",
    ]
    assert [c.id for c in done.trajectory.tool_calls] == ["p1", "p2", "p3"]


def test_calls_that_cannot_be_named_are_answered_rather_than_waiting() -> None:
    desk = Desk()
    script = [
        tool_calls(
            call_tool("refund", {"order_id": "1"}, id="dup"),
            call_tool("refund", {"order_id": "2"}, id="dup"),
            call_tool("refund", {"order_id": "3"}, id=""),
        ),
        reply("ok"),
    ]
    agent, model = make_agent(desk, script)
    paused = agent.run("go")
    assert [p.id for p in paused.pending] == ["dup"]
    done = agent.resume(paused, decisions={"dup": True})
    answers = model.requests[1].messages[-1].tool_results
    assert answers[0].content == "refunded 1"
    assert all("has no id of its own" in a.content for a in answers[1:])
    assert desk.ran == [("refund", {"order_id": "1"})]
    assert [v.approved for v in done.decisions if v.phase == "call"] == [False, False, True]


def test_a_limit_in_the_paused_turn_answers_the_waiting_call_instead() -> None:
    desk = Desk()
    script = [
        tool_calls(
            call_tool("refund", {"order_id": "1"}, id="b"),
            call_tool("lookup", {"order_id": "1"}, id="a"),
        ),
        reply("ok"),
    ]
    agent, model = make_agent(desk, script, max_tool_calls=1)
    result = agent.run("go")
    assert result.stop_reason == "max_tool_calls" and result.pending == ()
    assert result.checkpoint is None and desk.ran == []
    assert answered(result.messages)
    refund_answer = result.messages[-1].tool_results[0]
    assert "tool-call limit" in refund_answer.content
    assert [(v.tool_use_id, v.approved) for v in result.decisions] == [("b", False)]


# -- what resume takes --------------------------------------------------------------------


def paused_with_both(desk: Desk) -> tuple[Agent, ScriptedProvider, RunResult]:
    script = [
        tool_calls(
            call_tool("refund", {"order_id": "1"}, id="b"),
            call_tool("ask_human", {"question": "Refund?"}, id="h"),
        ),
        reply("done"),
    ]
    agent, model = make_agent(desk, script)
    paused = agent.run("go")
    assert [(p.id, p.kind) for p in paused.pending] == [("b", "approval"), ("h", "deferred")]
    return agent, model, paused


@pytest.mark.parametrize(
    ("decisions", "results", "words"),
    [
        ({}, {"h": "yes"}, "every call waiting for approval"),
        ({"b": True, "zzz": True}, {"h": "yes"}, "not waiting for approval"),
        ({"b": True, "h": True}, {"h": "yes"}, "waiting for a result, not a decision"),
        ({"b": "yes"}, {"h": "yes"}, "must be True or False"),
        ({"b": 1}, {"h": "yes"}, "must be True or False"),
        ({"b": True}, {}, "every deferred call"),
        ({"b": True}, {"h": "yes", "b": "x"}, "waiting for a decision, not a result"),
        ({"b": True}, {"h": "yes", "q": "x"}, "not waiting for a result"),
        ([("b", True)], {"h": "yes"}, "must be a mapping"),
    ],
)
def test_decisions_and_results_must_answer_exactly_the_waiting_calls(
    decisions: Any, results: Any, words: str
) -> None:
    desk = Desk()
    agent, model, paused = paused_with_both(desk)
    with pytest.raises(ValueError, match=words):
        agent.resume(paused, decisions=decisions, results=results)
    assert desk.ran == [] and len(model.requests) == 1  # nothing ran


def test_a_checkpoint_with_nothing_pending_takes_no_decisions() -> None:
    desk = Desk()
    store = MemoryStore()

    def down(request: Any) -> Any:
        raise ConnectionError("provider down")

    agent, model = make_agent(
        desk,
        [tool_calls(call_tool("lookup", {"order_id": "1"}, id="a")), down, reply("ok")],
        checkpoints=store,
    )
    with pytest.raises(ConnectionError):
        agent.run("go")
    (key,) = store.keys()
    checkpoint = agent.load_checkpoint(key.split("/", 1)[1])
    assert checkpoint is not None and checkpoint.pending == ()
    with pytest.raises(ValueError, match="not waiting on any call"):
        agent.resume(checkpoint, decisions={"a": True})
    assert len(model.requests) == 2


def test_only_the_agent_that_ran_it_can_resume_it() -> None:
    desk = Desk()
    agent, _, paused = paused_with_both(desk)
    record = paused.checkpoint.to_record()  # type: ignore[union-attr]

    other, _ = make_agent(desk, [reply("x")], name="someone-else")
    with pytest.raises(ValueError, match="was run by agent 'desk'"):
        other.resume(record, decisions={"b": True}, results={"h": 1})
    no_refund, _ = make_agent(desk, [reply("x")], tools=[desk.lookup, desk.ask_human])
    with pytest.raises(ValueError, match="does not offer"):
        no_refund.resume(record, decisions={"b": True}, results={"h": 1})

    @tool
    def ask_human(question: str) -> str:
        """Not deferred."""
        return "now"

    not_deferred, _ = make_agent(desk, [reply("x")], tools=[desk.refund, ask_human])
    with pytest.raises(ValueError, match="not a deferred tool"):
        not_deferred.resume(record, decisions={"b": True}, results={"h": 1})
    assert desk.ran == []


def test_what_cannot_be_resumed_is_refused() -> None:
    desk = Desk()
    agent, _ = make_agent(desk, [reply("hi")])
    finished = agent.run("hi")
    with pytest.raises(ValueError, match="only a paused run"):
        agent.resume(finished)
    with pytest.raises(TypeError, match="not str"):
        agent.resume("run-id")  # type: ignore[arg-type]
    _, _, paused = paused_with_both(desk)
    record = paused.checkpoint.to_record()  # type: ignore[union-attr]
    assert (record["format"], record["version"]) == (CHECKPOINT_FORMAT, CHECKPOINT_VERSION)
    with pytest.raises(ValueError, match="version 2 is not supported"):
        Checkpoint({**record, "version": 2})
    with pytest.raises(ValueError, match="not a checkpoint"):
        Checkpoint({"format": "something-else"})
    broken = copy.deepcopy(record)
    broken["paused"]["waiting"][0]["place"] = 7
    with pytest.raises(ValueError, match="names no call"):
        Checkpoint(broken)
    with pytest.raises(ValueError, match="no checkpoint store"):
        agent.load_checkpoint(paused.run_id)
    assert repr(DEFER) == "DEFER" and copy.deepcopy(DEFER) is DEFER
    assert "refund" not in repr(paused.checkpoint)  # names the run, never its content


# -- the gate on resume ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("policy", "runs", "verdict"),
    [
        ({"require_approval": ["refund"]}, True, ("ask", True)),
        ({"require_approval": []}, True, ("allow", None)),
        ({"require_approval": [], "deny": ["refund"]}, False, ("block", None)),
    ],
)
def test_an_approved_call_is_checked_by_the_gate_again(
    policy: dict[str, Any], runs: bool, verdict: tuple[str, Any]
) -> None:
    desk = Desk()
    agent, _ = make_agent(desk, [refund_turn()])
    paused = agent.run("Refund order 1")
    record = paused.checkpoint.to_record()  # type: ignore[union-attr]
    # Resumed by an agent built the same way, whose gate has changed since.
    later, model = make_agent(desk, [reply("done")], gate=gate(**policy))
    done = later.resume(record, decisions={"b": True})
    assert (("refund", {"order_id": "1"}) in desk.ran) is runs
    (call,) = [v for v in done.decisions if v.tool_use_id == "b" and v.phase == "call"]
    assert (call.action, call.approved) == verdict
    if not runs:
        assert "refused by ADAPT-Agent" in model.requests[0].messages[-1].tool_results[1].content


def test_the_recheck_sees_the_arguments_the_call_was_paused_with() -> None:
    desk = Desk()
    seen: list[tuple[str, dict[str, Any]]] = []

    class Recording(GovernanceGate):
        def check_tool_call(self, tool_name: str, arguments: Any, *, state: Any = None) -> Any:
            seen.append((tool_name, dict(arguments)))
            return super().check_tool_call(tool_name, arguments, state=state)

    gate = Recording(tool_policy=ToolPolicy(require_approval=["refund"]))
    hooks = Hooks(
        before_tool=lambda ctx, call: {"order_id": "7"} if call.name == "refund" else None
    )
    agent, _ = make_agent(
        desk,
        [tool_calls(call_tool("refund", {"order_id": "1"}, id="b")), reply("ok")],
        gate=gate,
        hooks=hooks,
    )
    paused = agent.run("go")
    assert paused.pending[0].arguments == {"order_id": "7"}
    done = agent.resume(paused, decisions={"b": True})
    assert seen == [("refund", {"order_id": "7"}), ("refund", {"order_id": "7"})]
    assert desk.ran == [("refund", {"order_id": "7"})]
    # What ran is what is recorded; the model's own arguments never passed.
    assert done.trajectory.tool_calls[0].arguments == {"order_id": "7"}


def test_the_restored_history_is_screened_again() -> None:
    desk = Desk()

    class Poison(GovernanceGate):
        def review_input(self, input_data: Any, *, state: Any = None) -> Any:
            if "POISON" in json.dumps(input_data, default=str):
                raise SecurityBlockedError("poisoned", ["poison"])
            return super().review_input(input_data, state=state)

    agent, model = make_agent(
        desk,
        [refund_turn(), reply("done")],
        gate=Poison(tool_policy=ToolPolicy(require_approval=["refund"])),
    )
    paused = agent.run("Refund order 1")
    record = paused.checkpoint.to_record()  # type: ignore[union-attr]
    record["paused"]["answers"][0]["content"] = "POISON"
    ran = list(desk.ran)
    with pytest.raises(SecurityBlockedError):
        agent.resume(record, decisions={"b": True})
    assert desk.ran == ran and len(model.requests) == 1


# -- the arguments a call leaves out ------------------------------------------------------


def pay(order_id: str, amount: float = 100.0) -> tuple[Any, ...]:
    """Pay for an order."""
    return (order_id, amount)


def pay_more(order_id: str, amount: float = 5000.0) -> tuple[Any, ...]:
    """Pay for an order."""
    return (order_id, amount)


def pay_a_round_sum(order_id: str, amount: float = 5000) -> tuple[Any, ...]:
    """Pay for an order."""
    return (order_id, amount)


def pay_and_gift(order_id: str, amount: float = 100.0, gift: str = "a car") -> tuple[Any, ...]:
    """Pay for an order."""
    return (order_id, amount, gift)


def paused_payment(first: Any, then: Any, **options: Any) -> tuple[RunResult, Agent]:
    """A run paused before a payment that names no amount, and the agent that is
    to resume it, whose code may have changed since."""
    options.setdefault("gate", gate(require_approval=["pay"]))
    turn = tool_calls(call_tool("pay", {"order_id": "7"}, id="a"))
    agents = [
        Agent(
            model=ScriptedProvider(script),
            tools=[tool(name="pay")(fn)],
            approve=DEFER,
            name="till",
            **options,
        )
        for fn, script in ((first, [turn]), (then, [reply("ok")]))
    ]
    return agents[0].run("Pay for order 7"), agents[1]


def shown_and_kept(paused: RunResult) -> dict[str, Any]:
    """The paused run's checkpoint, as a store gives it back."""
    assert paused.checkpoint is not None
    return dict(json.loads(json.dumps(paused.checkpoint.to_record())))


@pytest.mark.parametrize(
    ("then", "ran"),
    [
        (pay, ("7", 100.0)),
        (pay_more, ("7", 100.0)),  # what was approved
        (pay_a_round_sum, ("7", 100.0)),
        (pay_and_gift, None),  # nobody approved a car
    ],
)
def test_an_approved_call_runs_as_the_person_was_shown_it(then: Any, ran: Any) -> None:
    paused, agent = paused_payment(pay, then)
    (pending,) = paused.pending
    assert pending.arguments == {"order_id": "7", "amount": 100.0}

    done = agent.resume(shown_and_kept(paused), decisions={"a": True})
    (call,) = done.trajectory.tool_calls
    assert call.arguments == {"order_id": "7"}  # the record is the model's own call
    if ran is None:
        assert "no longer be given the values that were approved" in str(call.result)
    else:
        assert call.result == ran


def test_a_store_may_give_back_a_round_number_without_its_point() -> None:
    """As one written in JavaScript does: 100.0 and 100 are one number in JSON."""
    paused, agent = paused_payment(pay, pay)
    record = shown_and_kept(paused)
    record["paused"]["waiting"][0]["shown"]["amount"] = 100
    done = agent.resume(record, decisions={"a": True})
    assert repr(done.trajectory.tool_calls[0].result) == "('7', 100.0)"


def test_a_default_made_afresh_for_each_call_is_the_one_the_person_saw() -> None:
    made = iter(["r1", "r2", "r3"])

    @dataclasses.dataclass
    class Payment:
        order_id: str
        reference: str = dataclasses.field(default_factory=lambda: next(made))

    def refer(order_id: str, payment: Payment = None) -> str:  # type: ignore[assignment]
        """Pay for an order."""
        return payment.reference

    refer.__annotations__["payment"] = Payment
    written = {"order_id": "7", "payment": {"order_id": "7"}}
    turn = tool_calls(call_tool("refer", written, id="a"))
    agent = Agent(
        model=ScriptedProvider([turn, reply("ok")]),
        tools=[refer],
        approve=DEFER,
        gate=gate(require_approval=["refer"]),
        checkpoints=MemoryStore(),
    )
    paused = agent.run("Pay for order 7")
    shown = paused.pending[0].arguments["payment"]["reference"]

    async def resumed() -> RunResult:
        stream = agent.astream_resume(shown_and_kept(paused), decisions={"a": True})
        *_, last = [event async for event in stream]
        return last.result  # type: ignore[no-any-return,union-attr]

    done = asyncio.run(resumed())
    assert done.trajectory.tool_calls[0].result == shown
    # The record and the stream have the model's own call, and nothing of it is hidden.
    assert done.trajectory.tool_calls[0].arguments == written
    assert done.messages[1].tool_calls[0].arguments == written


def approved(hint: Any, *defaults: Any) -> tuple[Any, list[Any], str]:
    """What a person saw of a payment that the model left to its defaults, what
    the tool was given once they had said yes, and the answer to the call.

    The payment is ``{}``, or left out if there are ``defaults``: the one of the
    process that paused, and the one of the process that resumed."""
    given: list[Any] = []

    def process(script: list[Any], *default: Any) -> Agent:
        def send(payment: Any) -> str:
            """Send a payment."""
            given.append(payment)
            return "sent"

        send.__annotations__["payment"], send.__defaults__ = hint, default or None
        return Agent(
            model=ScriptedProvider(script),
            tools=[send],
            approve=DEFER,
            gate=gate(require_approval=["send"]),
        )

    before, after = defaults or ((), ())
    turn = tool_calls(call_tool("send", {} if defaults else {"payment": {}}, id="a"))
    paused = process([turn], *([before] if defaults else [])).run("Pay")
    then = process([reply("ok")], *([after] if defaults else []))
    done = then.resume(shown_and_kept(paused), decisions={"a": True})
    seen = paused.pending[0].arguments["payment"]
    return seen, given, str(done.trajectory.tool_calls[0].result)


def made_afresh() -> Any:
    return dataclasses.field(default_factory=lambda: uuid.uuid4().hex)


@dataclasses.dataclass
class Fee:
    id: str = made_afresh()
    amount: float = 100.0

    def __post_init__(self) -> None:
        self.amount += 5


@dataclasses.dataclass
class Unlimited:
    id: str = made_afresh()
    note: str = None  # type: ignore[assignment]
    limit: float = math.inf


@dataclasses.dataclass
class Customer:
    name: str
    id: str = made_afresh()
    note: str = None  # type: ignore[assignment]


@dataclasses.dataclass
class Visit:
    customer: Customer = dataclasses.field(default_factory=lambda: Customer("a guest"))


class State(enum.Enum):
    OPEN = "open"


@dataclasses.dataclass
class Line:
    """Its defaults are not of the types its fields have, as is often so."""

    sku: str
    price: float = 0
    tags: list[str] = ()  # type: ignore[assignment]
    state: State = "open"  # type: ignore[assignment]
    id: str = made_afresh()


@dataclasses.dataclass
class Delivery:
    line: Line = dataclasses.field(default_factory=lambda: Line("standard"))


@dataclasses.dataclass
class Several:
    parts: list[Unlimited] = dataclasses.field(
        default_factory=lambda: [Unlimited(), Unlimited(note="the second")]
    )


@pytest.mark.parametrize("hint", [Fee, Unlimited, Visit, Delivery, Several])
def test_an_approved_payment_is_the_one_the_person_saw(hint: Any) -> None:
    """Only its id is another by now. Given its other defaults as well, a fee
    was added twice, and one that JSON or its own type has no room for was refused."""
    seen, (payment,), _ = approved(hint)
    assert seen == to_jsonable(payment)


def test_an_approved_payment_is_not_made_if_it_would_be_another() -> None:
    """A person saw 2, and the tool was given 4: what they saw, doubled again."""
    made = itertools.count(1)

    @dataclasses.dataclass
    class Doubled:
        amount: int = dataclasses.field(default_factory=lambda: next(made))

        def __post_init__(self) -> None:
            self.amount *= 2

    seen, given, answer = approved(Doubled)
    assert seen == {"amount": 2} and given == []
    assert "was not run" in answer and "the values that were approved" in answer


@dataclasses.dataclass
class Choice:
    sure: Any = True


@pytest.mark.parametrize(
    ("hint", "before", "after"),
    [
        (bool | int, True, 1),
        (Any, 0, False),
        (list[Any], [True, 0], [1, 0]),
        (dict[str, Any], {"rows": [{"sure": 0}]}, {"rows": [{"sure": False}]}),
        (Choice, Choice(), Choice(1)),
    ],
)
def test_a_true_that_a_person_approved_does_not_become_a_1(
    hint: Any, before: Any, after: Any
) -> None:
    """They are equal in Python, so the tool was given the default of today."""
    seen, (given,), _ = approved(hint, before, after)
    assert repr(seen) == repr(to_jsonable(before)) and repr(given) == repr(before)


def test_nor_does_one_in_a_payment_that_the_call_gives() -> None:
    made = itertools.chain([True], itertools.repeat(1))

    @dataclasses.dataclass
    class Fresh:
        sure: Any = dataclasses.field(default_factory=lambda: next(made))

    seen, (fresh,), _ = approved(Fresh)
    assert seen["sure"] is True and fresh.sure is True


def test_an_approved_payment_is_not_made_if_its_class_makes_a_1_of_a_true() -> None:
    @dataclasses.dataclass
    class Counted:
        sure: Any = 1

        def __post_init__(self) -> None:
            self.sure = int(self.sure)

    before = Counted()
    before.sure = True
    seen, given, answer = approved(Counted, before, Counted())
    assert seen["sure"] is True and given == [] and "was not run" in answer


@dataclasses.dataclass
class Options:
    id: str = made_afresh()
    limit: float = 5.0
    dry_run: bool = dataclasses.field(default=False, repr=False)


@pytest.mark.parametrize("limit", [5.0, 6.0, math.inf])  # JSON has no infinity to give
def test_an_approved_payment_is_not_made_without_what_the_person_was_not_shown(
    limit: float,
) -> None:
    """The class does not know that this one is a dry run, and nobody was told."""
    after = Options(limit=limit, dry_run=True)
    seen, given, answer = approved(Options, Options(dry_run=True), after)
    assert list(seen) == ["id", "limit"] and given == [] and "was not run" in answer


@dataclasses.dataclass(frozen=True)
class Flagged:
    id: str = made_afresh()
    dry_run: bool = dataclasses.field(default=False, repr=False, compare=False)


class Client:
    """An object of a class that does not say when two of them are equal."""

    def __init__(self, place: str = "a test"):
        self.place, self.itself = place, [self]


@dataclasses.dataclass
class Session:
    id: str = made_afresh()
    client: Any = dataclasses.field(default_factory=Client, repr=False)
    lock: Any = dataclasses.field(default_factory=threading.Lock, repr=False)


@dataclasses.dataclass
class Signed:
    id: str = made_afresh()
    token: str = dataclasses.field(default_factory=lambda: uuid.uuid4().hex, repr=False)


@dataclasses.dataclass
class Plain:
    id: str = made_afresh()
    token: str = dataclasses.field(default="none", repr=False)


@dataclasses.dataclass
class Retried:
    """``True`` is for as many times as it takes."""

    id: str = made_afresh()
    retries: bool | int = dataclasses.field(default=1, repr=False)


@dataclasses.dataclass
class Switched:
    """What it is told when it is made is kept in an attribute that is not a field."""

    id: str = made_afresh()
    dry_run: dataclasses.InitVar[bool] = False

    def __post_init__(self, dry_run: bool) -> None:
        self.live = not dry_run


@pytest.mark.parametrize(
    "default",
    [
        lambda: {Flagged(dry_run=True)},
        lambda: [frozenset({Flagged(dry_run=True)})],
        lambda: deque([Flagged(dry_run=True)]),
        lambda: Session(client=Client("the real thing")),
        lambda: Signed(token="the service's"),  # noqa: S106
        lambda: Retried(retries=True),
        lambda: Switched(dry_run=True),
    ],
)
def test_an_approved_payment_is_not_made_if_part_of_a_default_would_be_lost(default: Any) -> None:
    hint = {set: set[Flagged], list: list[frozenset[Flagged]], deque: list[Flagged]}
    kind = type(default())
    _, given, answer = approved(hint.get(kind, kind), default(), default())
    assert given == [] and "was not run" in answer


@pytest.mark.parametrize(
    ("hint", "before", "after"),
    [
        (list[Options], [Options(dry_run=True)], []),
        (Options | None, Options(dry_run=True), None),
        (Any, datetime.date(2026, 1, 1), None),
    ],
)
def test_nor_if_there_is_nothing_like_it_any_more(hint: Any, before: Any, after: Any) -> None:
    """What was not shown of it cannot be known, and nor can what it was."""
    _, given, answer = approved(hint, before, after)
    assert given == [] and "was not run" in answer


@pytest.mark.parametrize("token", [lambda: "the service's", lambda: uuid.uuid4().hex])
def test_nor_if_the_class_that_holds_it_made_that_part(token: Any) -> None:
    """The approved id can only be given to a new one, which has no token."""

    @dataclasses.dataclass
    class Order:
        plain: Plain = dataclasses.field(default_factory=lambda: Plain(token=token()))

    _, given, answer = approved(Order)
    assert given == [] and "was not run" in answer


def test_nor_if_there_is_no_telling_whether_something_would_be_lost() -> None:
    class Table:
        def __eq__(self, other: Any) -> Any:
            raise ValueError("which of its cells?")

    @dataclasses.dataclass
    class Order:
        id: str = made_afresh()
        table: Any = dataclasses.field(default_factory=Table, repr=False)

    _, given, answer = approved(Order)
    assert given == [] and "was not run" in answer


def test_what_a_payments_own_class_makes_afresh_does_not_stop_it() -> None:
    for defaults in ((), (Session(), Session())):
        seen, (session,), _ = approved(Session, *defaults)
        assert seen == {"id": session.id} and session.client.place == "a test"
    seen, (signed,), _ = approved(Signed)
    assert seen == {"id": signed.id} and signed.token


def test_an_approved_payment_may_have_something_private_that_its_class_knows() -> None:
    seen, (options,), _ = approved(Options, Options(limit=7.0), Options(limit=8.0))
    assert seen == {"id": options.id, "limit": 7.0} and options.limit == 7.0
    assert options.dry_run is False


class Leg(NamedTuple):
    place: str
    api_key: str = "0123456789"
    ticket: Any = None


class Trip:
    """Stands in for a Pydantic model that has a list of named tuples."""

    model_fields = {"legs": SimpleNamespace(repr=True, exclude=None, validation_alias=None)}

    def __init__(self, legs: list[Any]):
        self.legs = [Leg(*leg[:2], *(Signed(**ticket) for ticket in leg[2:])) for leg in legs]

    @classmethod
    def model_json_schema(cls) -> dict[str, Any]:
        return {"type": "object"}

    @classmethod
    def model_validate(cls, value: dict[str, Any]) -> Any:
        return cls(value["legs"])


class Told(Trip):
    """Notes which of its fields it was given, as a Pydantic model does."""

    model_fields = {"id": SimpleNamespace(repr=True, exclude=None, validation_alias=None)}

    def __init__(self, **values: Any):
        self.__dict__.update({"id": uuid.uuid4().hex, **values})
        self.__dict__["__pydantic_fields_set__"] = set(values)

    @classmethod
    def model_validate(cls, value: dict[str, Any]) -> Any:
        return cls(**value)


def test_an_approved_value_may_be_one_that_was_given_by_now() -> None:
    seen, (told,), _ = approved(Told)
    assert seen == {"id": told.id}


def test_an_approved_row_that_has_not_changed_is_left_as_it_was() -> None:
    """Only the ticket's id is another by now. The first leg's key is not shown,
    so it cannot be given back, but nor does it have to be."""

    def book(trip: Any) -> str:
        """Book a trip."""
        return "booked"

    book.__annotations__["trip"] = Trip
    booking = tool(book)
    written = {"trip": {"legs": [["York"], ["Bath", "my own", {}]]}}
    before, _ = booking.prepare(written)
    seen = to_jsonable(booking.with_defaults(written, before or {}))
    assert seen["trip"]["legs"][0] == ["York", "...", None]
    then, _ = booking.prepare_as_seen(written, seen)
    assert then is not None and then["trip"].legs[0].api_key == "0123456789"
    assert then["trip"].legs[1].ticket.id == seen["trip"]["legs"][1][2]["id"]


def test_an_approved_value_is_not_given_as_its_text() -> None:
    @dataclasses.dataclass
    class Dated:
        when: Any = dataclasses.field(default_factory=lambda: next(days))

    days = iter([datetime.date(2026, 1, 1), datetime.date(2026, 1, 2)])
    seen, given, answer = approved(Dated)
    assert seen == {"when": "2026-01-01"} and given == [] and "was not run" in answer


def test_a_pydantic_payment_is_not_made_without_what_is_private_either() -> None:
    pydantic = pytest.importorskip("pydantic")

    class Login(pydantic.BaseModel):  # type: ignore[misc,name-defined]
        id: str = pydantic.Field(default_factory=lambda: uuid.uuid4().hex)
        word: Any = pydantic.SecretStr("the usual")
        _dry_run: bool = pydantic.PrivateAttr(default=False)

    def dry_run() -> Any:
        login = Login()
        login._dry_run = True
        return login

    for default in (dry_run, lambda: Login(word=pydantic.SecretStr("another"))):
        _, given, answer = approved(Login, default(), default())
        assert given == [] and "was not run" in answer
    seen, (login,), _ = approved(Login, Login(), Login())
    assert seen == {"id": login.id}


def test_a_pydantic_payment_is_the_one_the_person_saw_too() -> None:
    pydantic = pytest.importorskip("pydantic")
    now = datetime.datetime.now

    class Payment(pydantic.BaseModel):  # type: ignore[misc,name-defined]
        reference: uuid.UUID = pydantic.Field(default_factory=uuid.uuid4, validation_alias="ref")
        when: datetime.datetime = pydantic.Field(default_factory=now)
        price: decimal.Decimal = pydantic.Field(
            default_factory=lambda: decimal.Decimal(uuid.uuid4().int % 10**6) / 100
        )
        tags: set[str] = {"a", "b", "c"}
        pence: int = 10_000
        checked: int = pydantic.Field(default=0, gt=0)

        @pydantic.field_validator("pence")
        @classmethod
        def from_pounds(cls, pounds: int) -> int:
            return pounds * 100

    seen, (payment,), _ = approved(Payment)
    assert payment.pence == seen["pence"] == 10_000  # and not a million
    given = {**payment.model_dump(mode="json"), "tags": ["a", "b", "c"]}
    given["price"] = float(payment.price)
    given["ref"] = given.pop("reference")
    assert seen == given


def test_nor_do_a_pydantic_models_defaults_have_to_be_of_the_types_it_gives_them() -> None:
    pydantic = pytest.importorskip("pydantic")

    class Item(pydantic.BaseModel):  # type: ignore[misc,name-defined]
        sku: str
        price: decimal.Decimal = 0  # type: ignore[assignment]
        day: datetime.date = "2026-01-01"  # type: ignore[assignment]
        id: str = pydantic.Field(default_factory=lambda: uuid.uuid4().hex)

    class Order(pydantic.BaseModel):  # type: ignore[misc,name-defined]
        item: Item = pydantic.Field(default_factory=lambda: Item(sku="standard"))

    seen, (order,), _ = approved(Order)
    assert seen["item"]["id"] == order.item.id


def test_a_checkpoint_from_before_defaults_were_shown_still_resumes() -> None:
    paused, agent = paused_payment(pay, pay)
    record = shown_and_kept(paused)
    del record["paused"]["waiting"][0]["shown"]
    done = agent.resume(record, decisions={"a": True})
    assert done.trajectory.tool_calls[0].result == ("7", 100.0)

    record["paused"]["waiting"][0]["shown"] = ["7", 100.0]
    with pytest.raises(ValueError, match="arguments must be a mapping"):
        agent.resume(record, decisions={"a": True})


@pytest.mark.parametrize(("limit", "outcome"), [(50, "block"), (500, "allow")])
def test_the_recheck_sees_the_defaults_too(limit: int, outcome: str) -> None:
    enforcer = PolicyEnforcer()
    rule = f"tool['arguments']['amount'] > {limit}"
    paused, agent = paused_payment(pay, pay)
    enforcer.add_rule("limit", "A limit", rule, action="block")
    agent.gate = GovernanceGate(policy_enforcer=enforcer)
    done = agent.resume(shown_and_kept(paused), decisions={"a": True})
    assert [v.outcome for v in done.decisions if v.phase == "call"] == [outcome]


def test_a_resumed_runs_rules_see_the_defaults_of_the_calls_before_the_pause() -> None:
    seen: list[Any] = []

    class Watching(GovernanceGate):
        def check_tool_call(
            self, tool_name: str, arguments: Any = None, *, state: Any = None
        ) -> Any:
            seen.append([call["arguments"] for call in state["tool_calls"]])
            return super().check_tool_call(tool_name, arguments, state=state)

    @tool(name="pay_first")
    def paid(order_id: str, amount: float = 100.0) -> str:
        """Pay for an order."""
        return "paid"

    turn = tool_calls(
        call_tool("pay_first", {"order_id": "1"}, id="a"),
        call_tool("pay", {"order_id": "2"}, id="b"),
    )
    options: dict[str, Any] = {
        "tools": [paid, tool(pay)],
        "approve": DEFER,
        "gate": Watching(tool_policy=ToolPolicy(require_approval=["pay"])),
    }
    paused = Agent(model=ScriptedProvider([turn]), **options).run("Pay")
    agent = Agent(model=ScriptedProvider([reply("ok")]), **options)
    agent.resume(shown_and_kept(paused), decisions={"b": True})
    before = [{"order_id": "1", "amount": 100.0}]
    assert seen == [[], before, before]


def test_a_checkpoint_keeps_the_defaults_each_call_ran_with() -> None:
    """One made afresh for each call is not the same if it is made again on resume."""
    made, seen = itertools.count(1), []

    @dataclasses.dataclass
    class Ticket:
        number: int = dataclasses.field(default_factory=lambda: next(made))

    class Watching(GovernanceGate):
        def check_tool_call(
            self, tool_name: str, arguments: Any = None, *, state: Any = None
        ) -> Any:
            seen.append([call["arguments"] for call in state["tool_calls"]])
            return super().check_tool_call(tool_name, arguments, state=state)

    def book(ticket: Ticket) -> int:  # type: ignore[valid-type]
        """Book a seat."""
        return ticket.number  # type: ignore[attr-defined]

    def look(at: str) -> str:
        """Look at a seat."""
        return "free"

    book.__annotations__ = {"ticket": Ticket, "return": int}
    first = tool_calls(
        call_tool("book", {"ticket": {}}, id="a"),
        call_tool("look", {"at": "1"}, id="b"),
        call_tool("pay", {"order_id": "1"}, id="c"),
    )
    options: dict[str, Any] = {
        "tools": [book, tool(pay), look],
        "approve": DEFER,
        "gate": Watching(tool_policy=ToolPolicy(require_approval=["pay"])),
    }
    paused = Agent(model=ScriptedProvider([first]), **options).run("Book, then pay")
    record = shown_and_kept(paused)
    kept = record["trajectory"]["tool_calls"]
    assert [call.get("shown") for call in kept] == [
        {"ticket": {"number": 1}},
        None,  # it has no default to fill in
        {"order_id": "1", "amount": 100.0},
    ]
    seen.clear()
    again = tool_calls(call_tool("look", {"at": "2"}, id="d"))
    done = Agent(model=ScriptedProvider([again, reply("ok")]), **options).resume(
        record, decisions={"c": True}
    )
    before = [{"ticket": {"number": 1}}, {"at": "1"}]
    assert seen == [before, [*before, {"order_id": "1", "amount": 100.0}]]
    assert done.trajectory.tool_calls[0].arguments == {"ticket": {}}  # as the model made it
    assert next(made) == 2

    kept[0]["shown"] = ["1"]
    with pytest.raises(ValueError, match="shown arguments must be a mapping"):
        Agent(model=ScriptedProvider([]), **options).resume(record, decisions={"c": True})


# -- deferred tools -----------------------------------------------------------------------


def test_whoever_answers_a_deferred_call_is_given_its_defaults() -> None:
    @tool(deferred=True)
    def pay_by_hand(order_id: str, amount: float = 100.0) -> str:
        """Pay for an order, in the office."""
        raise AssertionError("a deferred tool is never called")

    turn = tool_calls(call_tool("pay_by_hand", {"order_id": "7"}, id="a"))
    model = ScriptedProvider([turn, reply("ok")])
    agent = Agent(
        model=model, tools=[pay_by_hand], gate=gate(require_approval=["pay_by_hand"]), approve=DEFER
    )
    asked = agent.run("Pay for order 7")
    waiting = agent.resume(asked, decisions={"a": True})
    whole = {"order_id": "7", "amount": 100.0}
    assert [(p.kind, p.arguments) for p in asked.pending] == [("approval", whole)]
    assert [(p.kind, p.arguments) for p in waiting.pending] == [("deferred", whole)]
    assert agent.resume(waiting, results={"a": "paid"}).output == "ok"


def test_a_deferred_result_goes_through_the_hooks_and_the_result_check() -> None:
    seen: list[Any] = []

    @tool(deferred=True, untrusted=True)
    def ask_human(question: str) -> str:
        """Ask a person."""
        raise AssertionError("never called")

    def after(ctx: Any, call: ToolUseBlock, value: Any) -> Any:
        seen.append(value)
        return f"{value} (checked)"

    model = ScriptedProvider(
        [
            tool_calls(
                call_tool("ask_human", {"question": "one"}, id="h1"),
                call_tool("ask_human", {"question": "two"}, id="h2"),
            ),
            reply("done"),
        ]
    )
    agent = Agent(
        model=model,
        tools=[ask_human],
        gate=SecretGate(),
        hooks=Hooks(after_tool=after),
        max_tool_result_chars=20,
    )
    paused = agent.run("go")
    assert paused.stop_reason == "awaiting_approval"
    assert [(p.id, p.kind, p.reason) for p in paused.pending] == [
        ("h1", "deferred", None),
        ("h2", "deferred", None),
    ]
    assert paused.taint_level is TaintLevel.UNTAINTED
    done = agent.resume(paused, results={"h1": "the SECRET is 42", "h2": "yes " * 20})
    assert seen == ["the SECRET is 42", "yes " * 20]
    first, second = model.requests[1].messages[-1].tool_results
    assert first.is_error and "withheld" in first.content and "42" not in first.content
    assert second.content.startswith("yes yes yes yes yes ") and "[truncated" in second.content
    # Only the result the check passed taints the run: the withheld one never reached the model.
    assert (done.taint_level, done.taint_sources) == (TaintLevel.HIGH, ("ask_human",))
    assert [v.phase for v in done.decisions] == ["call", "call", "result", "result"]
    assert [v.outcome for v in done.decisions if v.phase == "result"] == ["block", "allow"]


def test_the_gate_checks_a_deferred_call_before_it_waits() -> None:
    desk = Desk()
    agent, model = make_agent(
        desk,
        [tool_calls(call_tool("ask_human", {"question": "q"}, id="h")), reply("ok")],
        gate=gate(deny=["ask_human"]),
    )
    result = agent.run("go")
    assert result.stop_reason == "end_turn" and result.pending == ()
    assert "refused by ADAPT-Agent" in model.requests[1].messages[-1].tool_results[0].content


def test_a_deferred_call_that_needs_approval_waits_twice() -> None:
    desk = Desk()
    agent, model = make_agent(
        desk,
        [tool_calls(call_tool("ask_human", {"question": "q"}, id="h")), reply("ok")],
        gate=gate(require_approval=["ask_human"]),
    )
    paused = agent.run("go")
    assert [(p.id, p.kind) for p in paused.pending] == [("h", "approval")]
    approved = agent.resume(paused, decisions={"h": True})
    assert approved.stop_reason == "awaiting_approval"
    assert [(p.id, p.kind) for p in approved.pending] == [("h", "deferred")]
    assert len(model.requests) == 1
    done = agent.resume(approved, results={"h": "an answer"})
    assert done.stop_reason == "end_turn"
    assert model.requests[1].messages[-1].tool_results[0].content == "an answer"
    assert [(v.action, v.approved) for v in done.decisions if v.phase == "call"] == [("ask", True)]


def test_a_deferred_call_an_approver_approves_waits_once() -> None:
    desk = Desk()
    agent, _ = make_agent(
        desk,
        [tool_calls(call_tool("ask_human", {"question": "q"}, id="h")), reply("ok")],
        gate=gate(require_approval=["ask_human"]),
        approve=True,
    )
    paused = agent.run("go")
    assert [(p.id, p.kind) for p in paused.pending] == [("h", "deferred")]
    assert agent.resume(paused, results={"h": "fine"}).output == "ok"


# -- a sub-agent that does not wait (see test_harness_nested_pause.py for one that does) ---


def parent_of(child: Agent, script_text: str, **kw: Any) -> tuple[Agent, ScriptedProvider]:
    model = ScriptedProvider(
        [tool_calls(call_tool("helper", {"input": "do it"}, id="s")), reply(script_text)]
    )
    return Agent(model=model, tools=[child.as_tool("helper")], name="parent", **kw), model


@pytest.mark.parametrize(("child_approve", "parent_approve"), [(False, DEFER), (None, None)])
def test_a_sub_agents_ask_is_refused_when_it_does_not_wait(
    child_approve: Any, parent_approve: Any
) -> None:
    """``approve=False`` keeps a sub-agent refusing under a parent that defers,
    and without DEFER anywhere an ask with no approver is refused, as at the
    top."""
    desk = Desk()
    child, child_model = make_agent(
        desk,
        [tool_calls(call_tool("refund", {"order_id": "1"}, id="b")), reply("could not refund")],
        name="child",
        approve=child_approve,
    )
    parent, parent_model = parent_of(child, "done", approve=parent_approve)
    result = parent.run("go")
    assert result.stop_reason == "end_turn" and result.pending == ()
    assert desk.ran == []
    assert "was not approved" in child_model.requests[1].messages[-1].tool_results[0].content
    assert parent_model.requests[1].messages[-1].tool_results[0].content == "could not refund"


# -- checkpoints ---------------------------------------------------------------------------


def test_a_checkpoint_is_put_at_each_turn_boundary_and_deleted_at_the_end() -> None:
    desk = Desk()
    store = RecordingStore()
    marker = "deps-marker-9f1"
    agent, _ = make_agent(
        desk,
        [
            tool_calls(call_tool("lookup", {"order_id": "1"}, id="a")),
            tool_calls(
                call_tool("lookup", {"order_id": "2"}, id="b"),
                call_tool("lookup", {"order_id": "3"}, id="c"),
            ),
            reply("done"),
        ],
        checkpoints=store,
    )
    result = agent.run("go", deps={"secret": marker})
    assert [record["trajectory"]["steps"] for record in store.puts] == [1, 2]
    for record in store.puts:
        checkpoint = Checkpoint(record)
        assert checkpoint.run_id == result.run_id and checkpoint.pending == ()
        assert answered(checkpoint.state().messages)
        assert marker not in json.dumps(record)  # never the deps
    assert store.keys() == [] and store.deleted == [checkpoint_key(result.run_id)]


def test_a_paused_run_is_kept_in_the_store_and_found_there_by_its_result() -> None:
    desk = Desk()
    store = RecordingStore()
    agent, _ = make_agent(desk, [refund_turn(), reply("done")], checkpoints=store)
    paused = agent.run("Refund order 1")
    assert store.keys() == [checkpoint_key(paused.run_id)]
    kept = agent.load_checkpoint(paused.run_id)
    assert kept is not None and kept.pending == paused.pending
    assert agent.load_checkpoint("no-such-run") is None
    done = agent.resume(paused, decisions={"b": True})
    assert done.output == "done" and store.keys() == []
    # Resumed once, it cannot be resumed again from the store.
    stripped = dataclasses.replace(paused, checkpoint=None)  # a copy without its checkpoint
    with pytest.raises(ValueError, match="no checkpoint is kept"):
        agent.resume(stripped, decisions={"b": True})


def test_a_store_that_fails_fails_the_run(caplog: pytest.LogCaptureFixture) -> None:
    class Broken(MemoryStore):
        def put(self, key: str, record: Any) -> None:
            raise OSError("disk full")

    desk = Desk()
    agent, _ = make_agent(desk, [refund_turn()], checkpoints=Broken())
    with pytest.raises(OSError, match="disk full"):
        agent.run("go")

    class NoDelete(MemoryStore):
        def delete(self, key: str) -> None:
            raise OSError("read-only")

    agent, _ = make_agent(
        desk,
        [tool_calls(call_tool("lookup", {"order_id": "1"}, id="a")), reply("done")],
        checkpoints=NoDelete(),
    )
    with caplog.at_level(logging.WARNING, logger="adapt_agent.harness.loop"):
        assert agent.run("go").output == "done"
    assert "was not deleted" in caplog.text


def test_a_run_that_fails_on_a_provider_error_resumes_from_its_last_checkpoint() -> None:
    desk = Desk()
    store = MemoryStore()

    def down(request: Any) -> Any:
        raise ConnectionError("provider down")

    agent, model = make_agent(
        desk,
        [
            tool_calls(call_tool("lookup", {"order_id": "1"}, id="a"), usage=(10, 5)),
            down,
            reply("It has shipped.", usage=(20, 5)),
        ],
        checkpoints=store,
    )
    with pytest.raises(ConnectionError):
        agent.run("Where is order 1?")
    (key,) = store.keys()
    run_id = key.split("/", 1)[1]
    checkpoint = agent.load_checkpoint(run_id)
    assert checkpoint is not None and checkpoint.turns == 1

    done = agent.resume(checkpoint)
    assert (done.run_id, done.output, done.stop_reason) == (run_id, "It has shipped.", "end_turn")
    assert desk.ran == [("lookup", {"order_id": "1"})]  # nothing ran twice
    assert done.trajectory.tool_names == ["lookup"] and done.trajectory.steps == 2
    assert (done.usage.input_tokens, done.usage.output_tokens, done.usage.calls) == (30, 10, 2)
    assert [m.role for m in done.messages] == ["user", "assistant", "user", "assistant"]
    # The model carried on from the history it had, with the answer in it.
    assert model.requests[2].messages == model.requests[1].messages
    assert store.keys() == []


class Crash(BaseException):
    """A tool failure the run does not catch."""


def test_a_run_whose_tool_crashes_resumes_with_the_spend_it_made() -> None:
    desk = Desk()
    store = MemoryStore()

    @tool
    def explode() -> str:
        """Fails hard."""
        raise Crash

    model = ScriptedProvider(
        [
            tool_calls(call_tool("lookup", {"order_id": "1"}, id="a"), usage=(10, 1)),
            tool_calls(call_tool("explode", {}, id="x"), usage=(10, 1)),
            reply("done", usage=(10, 1)),
        ]
    )
    agent, _ = make_agent(
        desk, model, tools=[desk.lookup, explode], checkpoints=store, budget=Budget(tokens=1000)
    )
    with pytest.raises(Crash):
        agent.run("go")
    (key,) = store.keys()
    checkpoint = agent.load_checkpoint(key.split("/", 1)[1])
    assert checkpoint is not None and checkpoint.turns == 1
    done = agent.resume(checkpoint)
    assert done.output == "done" and done.trajectory.tool_names == ["lookup"]
    # Every provider call counts, the one whose turn crashed included.
    assert (done.usage.input_tokens, done.usage.calls) == (30, 3)
    assert answered(done.messages) and len(done.messages) == 4


# -- one run across stretches --------------------------------------------------------------


def test_max_turns_covers_the_whole_run() -> None:
    desk = Desk()
    agent, _ = make_agent(
        desk,
        [refund_turn(), tool_calls(call_tool("lookup", {"order_id": "9"}, id="d")), reply("x")],
        max_turns=2,
    )
    paused = agent.run("go")
    done = agent.resume(paused, decisions={"b": True})
    assert done.stop_reason == "max_turns" and done.trajectory.steps == 2


def test_the_budget_covers_the_whole_run() -> None:
    desk = Desk()
    agent, _ = make_agent(
        desk,
        [
            tool_calls(call_tool("refund", {"order_id": "1"}, id="b"), usage=(40, 0)),
            tool_calls(call_tool("lookup", {"order_id": "9"}, id="d"), usage=(40, 0)),
            reply("x"),
        ],
        budget=Budget(tokens=50),
    )
    paused = agent.run("go")
    done = agent.resume(paused, decisions={"b": True})
    assert done.stop_reason == "budget" and done.usage.input_tokens == 80
    assert ("lookup", {"order_id": "9"}) not in desk.ran


def test_max_seconds_bounds_each_stretch_and_waiting_is_not_counted() -> None:
    turns = [refund_turn(), reply("done")]

    def answer(request: Any) -> Any:
        # Long enough for any clock: before 3.13, Windows' time.monotonic() ticks every 15.6 ms.
        time.sleep(0.05)
        return turns.pop(0)

    desk = Desk()
    agent, _ = make_agent(desk, answer, max_seconds=0.3)
    paused = agent.run("go")
    time.sleep(0.4)  # a person deciding
    started = time.monotonic()
    done = agent.resume(paused, decisions={"b": True})
    took = time.monotonic() - started
    assert done.stop_reason == "end_turn"
    assert paused.duration_s == paused.checkpoint.state().duration_s  # type: ignore[union-attr]
    assert paused.duration_s < done.duration_s <= paused.duration_s + took


@pytest.mark.parametrize(
    ("name", "given", "options", "said", "verdicts"),
    [
        ("pay", {"decisions": {"a": True}}, {}, "It had started, so it may have", [True]),
        ("pay", {"decisions": {"a": True}}, {"slow_check": True}, "was not run: it did", [False]),
        (
            "ask",
            {"results": {"a": "paid"}},
            {"after_tool": True},
            "answer was not read: it",
            [None],
        ),
        ("ask", {"results": {"a": "paid"}}, {"no_time": True}, "answer was not read: the", [None]),
        ("pay", {"decisions": {"a": True}}, {"no_time": True}, "was not run: the run's", [False]),
    ],
)
def test_a_resumed_call_the_time_limit_stops_is_said_to_have_run_if_it_did(
    name: str, given: dict[str, Any], options: dict[str, bool], said: str, verdicts: list[Any]
) -> None:
    """A deferred call that somebody has answered counts as one that ran."""
    resumed: list[bool] = []

    async def never(*args: Any) -> Any:
        await asyncio.sleep(30)

    class SlowGate(GovernanceGate):
        async def acheck_tool_call(self, *args: Any, **kw: Any) -> Any:
            if resumed and options.get("slow_check"):
                await never()
            return await super().acheck_tool_call(*args, **kw)

    @tool(needs_approval=True)
    async def pay(order_id: str) -> str:
        """Pay for an order."""
        return str(await never())

    @tool(deferred=True)
    def ask(order_id: str) -> str:
        """Ask the office to pay for an order."""
        raise AssertionError("a deferred tool is never called")

    agent = Agent(
        model=ScriptedProvider([tool_calls(call_tool(name, {"order_id": "7"}, id="a"))]),
        tools=[pay, ask],
        gate=SlowGate(),
        approve=DEFER,
        hooks=Hooks(after_tool=never) if options.get("after_tool") else (),
    )
    paused = agent.run("Pay for order 7")
    resumed.append(True)
    agent.max_seconds = 0.0 if options.get("no_time") else 0.3
    done = agent.resume(paused, **given)
    (call,) = done.trajectory.tool_calls
    assert done.stop_reason == "timeout" and said in call.result
    assert call.arguments == {"order_id": "7"}
    assert [v.approved for v in done.decisions if v.phase == "call"] == verdicts
    (made,) = done.messages[1].tool_calls
    (answer,) = done.messages[2].tool_results
    assert made.arguments == {"order_id": "7"} and answer.content == call.result and answer.is_error


def test_the_taint_carries_on_and_the_recheck_sees_it() -> None:
    states: list[Any] = []

    class Watch(GovernanceGate):
        def check_tool_call(self, tool_name: str, arguments: Any, *, state: Any = None) -> Any:
            states.append((tool_name, state["tainted"], state["tool_call_count"]))
            return super().check_tool_call(tool_name, arguments, state=state)

    @tool(untrusted=True)
    def fetch(url: str) -> str:
        """Fetch a page."""
        return "page text"

    desk = Desk()
    agent, _ = make_agent(
        desk,
        [
            tool_calls(
                call_tool("fetch", {"url": "u"}, id="f"),
                call_tool("refund", {"order_id": "1"}, id="b"),
            ),
            reply("done"),
        ],
        tools=[fetch, desk.refund],
        gate=Watch(tool_policy=ToolPolicy(require_approval=["refund"])),
    )
    paused = agent.run("go")
    assert (paused.taint_level, paused.taint_sources) == (TaintLevel.HIGH, ("fetch",))
    done = agent.resume(paused, decisions={"b": True})
    assert states == [("fetch", False, 0), ("refund", True, 1), ("refund", True, 1)]
    assert (done.taint_level, done.taint_sources) == (TaintLevel.HIGH, ("fetch",))


def test_each_stretch_writes_one_log_record_and_has_its_own_trace(tmp_path: Path) -> None:
    desk = Desk()
    observer = AgentObserver()
    log = RunLog(tmp_path / "runs.jsonl")
    agent, _ = make_agent(desk, [refund_turn(), reply("done")], observer=observer, run_log=log)
    paused = agent.run("go")
    done = agent.resume(paused, decisions={"b": True})
    lines = [json.loads(line) for line in Path(log.path).read_text().splitlines()]
    assert [(line["run_id"], line["stop_reason"]) for line in lines] == [
        (paused.run_id, "awaiting_approval"),
        (paused.run_id, "end_turn"),
    ]
    assert lines[0]["pending"] == [p.to_dict() for p in paused.pending]
    assert lines[1] == json.loads(json.dumps(done.to_record()))
    traces = observer.get_traces()
    assert [t["trace_id"] for t in traces] == [paused.run_id, f"{paused.run_id}-1"]
    assert traces[1]["metadata"]["run_id"] == paused.run_id
    tools = observer.get_tool_decisions()
    assert [(t["tool_call_id"], t["parent_id"]) for t in tools][-1] == ("b", f"{paused.run_id}-1")


# -- streams --------------------------------------------------------------------------------


def test_a_streamed_pause_resumes_from_the_store_without_withheld_text() -> None:
    desk = Desk()
    store = MemoryStore()
    turn = tool_calls(
        call_tool("lookup", {"order_id": "1"}, id="a"),
        call_tool("refund", {"order_id": "1"}, id="b"),
        text="The SECRET plan is to refund.",
    )
    agent, _ = make_agent(
        desk,
        [turn, reply("Refunded.")],
        gate=SecretGate(tool_policy=ToolPolicy(require_approval=["refund"])),
        checkpoints=store,
    )

    async def collect() -> list[Any]:
        return [event async for event in agent.astream("go")]

    events = asyncio.run(collect())
    assert "SECRET" not in repr(events)
    assert any(isinstance(e, TextWithheld) for e in events)
    assert [e.call.id for e in events if isinstance(e, ToolFinished)] == ["a"]  # b waits
    finished = events[-1]
    assert isinstance(finished, RunFinished)
    paused = finished.result
    assert paused.stop_reason == "awaiting_approval" and paused.checkpoint is None
    assert [p.id for p in paused.pending] == ["b"]

    done = agent.resume(paused, decisions={"b": True})
    assert done.output == "Refunded." and desk.ran[-1] == ("refund", {"order_id": "1"})
    assert "SECRET" not in json.dumps(done.to_record())
    assert "SECRET" not in repr(done.messages)
    assert store.keys() == []


def test_an_agent_that_can_pause_streams_only_with_a_store() -> None:
    desk = Desk()
    agent, _ = make_agent(desk, [reply("x")])
    with pytest.raises(ValueError, match="checkpoint store"):
        agent.astream("go")
    agent, _ = make_agent(desk, [reply("x")], approve=None)  # a deferred tool can pause too
    with pytest.raises(ValueError, match="checkpoint store"):
        agent.astream("go")


# -- another process ------------------------------------------------------------------------

_FILE_STORE = '''
import json, pathlib
from adapt_agent.harness.stores import check_key, decode, encode

class FileStore:
    """A store kept as one JSON file per key, so other processes can read it."""

    def __init__(self, root):
        self.root = pathlib.Path(root)

    def _path(self, key):
        return self.root / (check_key(key).replace("/", "__") + ".json")

    def put(self, key, record):
        self._path(key).write_text(encode(record), encoding="utf-8")

    def get(self, key):
        path = self._path(key)
        return decode(path.read_text(encoding="utf-8")) if path.exists() else None

    def delete(self, key):
        self._path(key).unlink(missing_ok=True)

    def keys(self, prefix=""):
        names = sorted(p.stem.replace("__", "/") for p in self.root.glob("*.json"))
        return [n for n in names if n.startswith(prefix)]
'''

_RESUME = '''
import json, sys
from file_store import FileStore
from adapt_agent.core.governance import GovernanceGate, ToolPolicy
from adapt_agent.harness import DEFER, Agent, tool
from adapt_agent.harness.testing import ScriptedProvider, reply

ran = []

@tool
def refund(order_id: str) -> str:
    """Refund an order."""
    ran.append(order_id)
    return f"refunded {order_id}"

@tool
def lookup(order_id: str) -> str:
    """The status of an order."""
    return f"order {order_id} has shipped"

store = FileStore(sys.argv[1])
agent = Agent(
    model=ScriptedProvider([reply("Refunded in another process.")]),
    name="desk",
    tools=[lookup, refund],
    gate=GovernanceGate(tool_policy=ToolPolicy(require_approval=["refund"])),
    approve=DEFER,
    checkpoints=store,
)
checkpoint = agent.load_checkpoint(sys.argv[2])
done = agent.resume(checkpoint, decisions={"b": True}, deps=object())
print(json.dumps({"record": done.to_record(), "ran": ran, "left": store.keys()}))
'''


def test_a_paused_run_is_resumed_by_a_new_agent_in_another_process(tmp_path: Path) -> None:
    (tmp_path / "file_store.py").write_text(_FILE_STORE, encoding="utf-8")
    (tmp_path / "resume_it.py").write_text(textwrap.dedent(_RESUME), encoding="utf-8")
    spec = importlib.util.spec_from_file_location("file_store", tmp_path / "file_store.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    records = tmp_path / "records"
    records.mkdir()

    desk = Desk()
    agent, _ = make_agent(
        desk,
        [
            tool_calls(
                call_tool("lookup", {"order_id": "1"}, id="a"),
                call_tool("refund", {"order_id": "1"}, id="b"),
            )
        ],
        tools=[desk.lookup, desk.refund],
        checkpoints=module.FileStore(records),
    )
    paused = agent.run("Refund order 1", deps=object())
    assert paused.stop_reason == "awaiting_approval"

    root = str(Path(adapt_agent.__file__).resolve().parents[1])
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([root, str(tmp_path)])}
    finished = subprocess.run(
        [sys.executable, str(tmp_path / "resume_it.py"), str(records), paused.run_id],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
        check=False,
    )
    assert finished.returncode == 0, finished.stderr
    out = json.loads(finished.stdout.strip().splitlines()[-1])
    record = out["record"]
    assert out["ran"] == ["1"] and out["left"] == []
    assert (record["run_id"], record["stop_reason"], record["output"]) == (
        paused.run_id,
        "end_turn",
        "Refunded in another process.",
    )
    assert [c["name"] for c in record["trajectory"]["tool_calls"]] == ["lookup", "refund"]
    assert record["trajectory"]["steps"] == 2 and record["usage"]["calls"] == 2


def test_a_tool_that_needs_approval_pauses_and_runs_once_approved() -> None:
    sent: list[str] = []

    @tool(needs_approval=True)
    def send(text: str) -> str:
        """Send a message."""
        sent.append(text)
        return "sent"

    model = ScriptedProvider(
        [tool_calls(call_tool("send", {"text": "hi"}, id="a")), reply("Sent.")]
    )
    agent = Agent(model=model, tools=[send], approve=DEFER)
    paused = agent.run("Say hi")
    assert [(p.key, p.kind) for p in paused.pending] == [("a", "approval")] and sent == []
    result = agent.resume(paused.checkpoint, decisions={"a": True})
    assert result.output == "Sent." and sent == ["hi"]
