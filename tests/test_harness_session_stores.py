"""Sessions in stores, forking, and session state (M6).

The policy tests use the real gate and real policy rules; the stores are the
real MemoryStore, FileStore and SQLiteStore.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import math
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

import pytest

from adapt_agent.core import GovernanceGate, PolicyEnforcer
from adapt_agent.core.governance import ToolDecision
from adapt_agent.core.messages import ModelResponse, TextBlock
from adapt_agent.exceptions import SecurityBlockedError
from adapt_agent.harness import (
    Agent,
    FileStore,
    MemoryStore,
    RunContext,
    RunFinished,
    RunLog,
    ScriptedProvider,
    Session,
    SessionBusyError,
    SessionSaveError,
    SQLiteStore,
    Store,
    TextWithheld,
    ToolStarted,
    tool,
)
from adapt_agent.harness._redaction import TEXT_WITHHELD
from adapt_agent.harness.testing import call_tool, reply, tool_calls
from adapt_agent.security.taint_tracker import TaintLevel

KEY = "sessions/support-1042"


@tool
def lookup(order_id: str) -> dict:
    """Look an order up."""
    return {"order_id": order_id, "status": "shipped"}


@tool(untrusted=True)
def fetch(url: str) -> str:
    """Read a web page."""
    return "Great prices!"


@tool
def refund(order_id: str) -> str:
    """Refund an order."""
    return f"refunded {order_id}"


@tool
def verify(ctx: RunContext[Any]) -> str:
    """Check who the user is."""
    ctx.state["verified"] = True  # what your own code established, never the model
    return "verified"


@tool
def count_visits(ctx: RunContext[Any]) -> str:
    """Count this visit."""
    ctx.state["visits"] = ctx.state.get("visits", 0) + 1
    return f"visit {ctx.state['visits']} for a {ctx.state.get('tier', 'basic')} customer"


def make_agent(script: Any, **kw: Any) -> tuple[Agent, ScriptedProvider]:
    model = ScriptedProvider(script)
    kw.setdefault("tools", [lookup, refund, verify, count_visits, fetch])
    return Agent(model=model, **kw), model


def verified_gate() -> GovernanceGate:
    """A refund runs only for a session whose state says the user is verified."""
    policy = PolicyEnforcer()
    policy.add_rule(
        "refund_needs_verification",
        "A refund needs a verified user",
        "tool['name'] == 'refund' and state['session_state']['verified'] != True",
        action="block",
    )
    return GovernanceGate(policy_enforcer=policy)


class Failing(MemoryStore):
    """A store whose writes fail while ``failing`` is set."""

    def __init__(self) -> None:
        super().__init__()
        self.failing = False

    def put(self, key: str, record: Mapping[str, Any]) -> None:
        if self.failing:
            raise OSError("the disk is full")
        super().put(key, record)


class StateGate(GovernanceGate):
    """Records the state each tool call is checked with."""

    def __init__(self) -> None:
        super().__init__()
        self.states: list[Any] = []

    def check_tool_call(
        self, tool_name: str, arguments: Any = None, *, state: Mapping[str, Any] | None = None
    ) -> ToolDecision:
        self.states.append(state)
        return super().check_tool_call(tool_name, arguments, state=state)


class OutputGate(GovernanceGate):
    """Blocks any output that mentions a secret."""

    def scan_output(self, payload: Any) -> list[str]:
        return ["leak"] if "SECRET" in str(payload) else []


@pytest.fixture
def stores(tmp_path: Path) -> Iterator[Callable[[str], Store]]:
    opened: list[SQLiteStore] = []

    def make(kind: str) -> Store:
        if kind == "memory":
            return MemoryStore()
        if kind == "file":
            return FileStore(tmp_path / "sessions")
        store = SQLiteStore(tmp_path / "sessions.db")
        opened.append(store)
        return store

    yield make
    for store in opened:
        store.close()


# -- sessions in a store ----------------------------------------------------------------


@pytest.mark.parametrize("kind", ["memory", "file", "sqlite"])
def test_a_session_in_a_store_is_saved_after_each_run_and_loaded_when_opened(
    stores: Callable[[str], Store], kind: str
) -> None:
    store = stores(kind)
    agent, _ = make_agent([tool_calls(("lookup", {"order_id": "1042"})), reply("It has shipped.")])
    session = agent.session(store=store, key=KEY)
    assert (session.store, session.key) == (store, KEY)
    assert store.get(KEY) is None  # nothing is saved before a run
    session.state["tier"] = "gold"
    session.run("Where is order 1042?")
    assert store.get(KEY) == session.to_dict()  # the record is exactly to_dict()
    assert store.keys() == [KEY]

    agent2, model2 = make_agent([reply("On Tuesday.")], name="desk")
    again = store if kind == "memory" else stores(kind)  # a new store on the same place
    reopened = Session.open(again, KEY, agent2)
    assert reopened.messages == session.messages
    assert reopened.state == {"tier": "gold"} and reopened.key == KEY
    assert reopened.run("When will it arrive?").output == "On Tuesday."
    assert model2.requests[0].messages[: len(session.messages)] == tuple(session.messages)
    assert Session.open(store, KEY, agent).messages == reopened.messages


def test_opening_a_key_the_store_does_not_hold_starts_a_new_session() -> None:
    agent, _ = make_agent([reply("hi")])
    store = MemoryStore()
    session = Session.open(store, "new", agent)
    assert session.messages == [] and session.state == {} and session.last is None
    assert repr(session) == "Session(agent='agent', messages=0, key='new')"
    session.run("hello")
    assert len(Session.open(store, "new", agent).messages) == 2


def test_a_session_in_a_store_needs_a_store_and_a_key() -> None:
    agent, _ = make_agent([])
    store = MemoryStore()
    with pytest.raises(TypeError, match="both"):
        agent.session(store=store)
    with pytest.raises(TypeError, match="both"):
        agent.session(key="k")
    with pytest.raises(TypeError, match="starts from what the store holds"):
        agent.session(store=store, key="k", messages=[{"role": "user", "content": "x"}])
    with pytest.raises(TypeError, match="starts from what the store holds"):
        agent.session(store=store, key="k", state={"a": 1})
    with pytest.raises(TypeError, match="Store"):
        Session.open({}, "k", agent)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        Session.open(store, "../escape", agent)
    store.put("k", {"format": "something else"})
    with pytest.raises(ValueError, match="not a saved session"):
        Session.open(store, "k", agent)


def test_a_run_that_raises_saves_nothing() -> None:
    agent, _ = make_agent([reply("fine"), reply("SECRET plans")], gate=OutputGate())
    store = MemoryStore()
    session = agent.session(store=store, key=KEY)
    session.run("hello")
    saved = store.get(KEY)
    with pytest.raises(SecurityBlockedError):
        session.run("and the plans?")
    assert store.get(KEY) == saved


def test_a_save_that_fails_leaves_the_session_as_the_store_holds_it() -> None:
    agent, model = make_agent(
        [
            reply("first"),
            tool_calls(("count_visits", {})),
            reply("second"),
            reply("third"),
        ]
    )
    store = Failing()
    session = agent.session(store=store, key=KEY)
    first = session.run("one")
    saved, before = store.get(KEY), session.messages
    state_before = dict(session.state)

    store.failing = True
    with pytest.raises(SessionSaveError, match="has not moved on") as caught:
        session.run("two")
    # The run happened, and its result says what it did; the session and the
    # store both stay where they were.
    assert caught.value.result is not None and caught.value.result.output == "second"
    assert caught.value.result.trajectory.tool_names == ["count_visits"]
    assert isinstance(caught.value.__cause__, OSError)
    assert session.messages == before and session.last is first
    assert session.state == state_before == {}
    assert store.get(KEY) == saved

    store.failing = False
    session.run("three")  # carries on from the last good state
    assert [m.text for m in model.requests[-1].messages if m.role == "user" and m.text] == [
        "one",
        "three",
    ]
    assert store.get(KEY) == session.to_dict()


def test_a_run_whose_record_json_cannot_hold_is_not_saved_or_kept() -> None:
    agent, _ = make_agent(
        [reply("first"), ModelResponse((TextBlock("x", raw={"sig": b"\\x00"}),), "end_turn")]
    )
    store = MemoryStore()
    session = agent.session(store=store, key=KEY)
    session.run("hello")
    saved, before = store.get(KEY), session.messages
    with pytest.raises(SessionSaveError) as caught:
        session.run("again")  # its reply carries a payload JSON cannot hold
    assert isinstance(caught.value.__cause__, TypeError)
    assert store.get(KEY) == saved and session.messages == before


def test_a_streamed_run_is_saved_before_it_finishes() -> None:
    agent, _ = make_agent([reply("streamed"), reply("not kept")])
    store = Failing()
    session = agent.session(store=store, key=KEY)

    async def chat() -> list[Any]:
        events: list[Any] = []
        async for event in session.astream("hello"):
            if isinstance(event, RunFinished):
                assert store.get(KEY) == session.to_dict()  # saved by now
            events.append(event)
        return events

    events = asyncio.run(chat())
    assert isinstance(events[-1], RunFinished)
    before, saved = session.messages, store.get(KEY)

    store.failing = True
    seen: list[Any] = []

    async def failing_chat() -> None:
        async for event in session.astream("again"):
            seen.append(event)

    with pytest.raises(SessionSaveError):
        asyncio.run(failing_chat())
    assert not any(isinstance(event, RunFinished) for event in seen)
    assert session.messages == before and store.get(KEY) == saved


def test_save_with_no_path_saves_to_the_store() -> None:
    agent, _ = make_agent([reply("hi")])
    store = MemoryStore()
    session = agent.session(store=store, key=KEY)
    session.run("hello")
    session.state["tier"] = "gold"  # a change between runs
    assert store.get(KEY) != session.to_dict()
    session.save()
    assert store.get(KEY) == session.to_dict()
    assert store.get(KEY)["state"] == {"tier": "gold"}  # type: ignore[index]
    with pytest.raises(ValueError, match="in no store"):
        agent.session().save()


def test_reset_saves_the_new_conversation_or_leaves_the_old_one() -> None:
    agent, _ = make_agent([reply("hi")])
    store = Failing()
    session = agent.session(store=store, key=KEY)
    session.state["tier"] = "gold"
    session.run("hello")
    store.failing = True
    with pytest.raises(SessionSaveError) as caught:
        session.reset()
    assert caught.value.result is None
    assert len(session.messages) == 2 and len(store.get(KEY)["messages"]) == 2  # type: ignore[index]
    store.failing = False
    session.reset()
    assert session.messages == [] and session.state == {"tier": "gold"}  # the state is kept
    assert store.get(KEY) == session.to_dict()
    assert store.get(KEY)["messages"] == []  # type: ignore[index]


def test_a_saved_session_in_a_file_store_is_a_saved_session_file(tmp_path: Path) -> None:
    agent, _ = make_agent([reply("hi")])
    store = FileStore(tmp_path)
    session = agent.session(store=store, key="desk/support-1042")
    session.state["tier"] = "gold"
    session.run("hello")
    loaded = Session.load(tmp_path / "desk" / "support-1042.json", agent)
    assert loaded.messages == session.messages and loaded.state == {"tier": "gold"}


# -- session state ----------------------------------------------------------------------


def test_the_state_is_saved_with_the_session(tmp_path: Path) -> None:
    agent, _ = make_agent([reply("hi")])
    session = agent.session(state={"tier": "gold", "seen": [1, 2.5, None, True, {"a": "b"}]})
    session.run("hello")
    assert session.to_dict()["state"] == {"tier": "gold", "seen": [1, 2.5, None, True, {"a": "b"}]}
    session.save(tmp_path / "s.json")
    loaded = Session.load(tmp_path / "s.json", agent)
    assert loaded.state == session.state
    assert "state" not in agent.session().to_dict()  # an empty state is left out


@pytest.mark.parametrize(
    "bad, error",
    [
        ({"x": {1, 2}}, TypeError),
        ({"x": (1, 2)}, TypeError),  # a tuple would come back as a list
        ({"x": object()}, TypeError),
        ({1: "x"}, TypeError),
        ({"x": math.nan}, ValueError),
    ],
)
def test_the_state_holds_only_what_json_can(bad: dict[Any, Any], error: type) -> None:
    agent, model = make_agent([reply("hi")])
    with pytest.raises(error, match="session.state"):
        agent.session(state=bad)
    session = agent.session()
    session.state.update(bad)
    with pytest.raises(error, match="session.state"):
        session.run("hello")  # checked before anything runs
    assert model.requests == [] and session.messages == []
    with pytest.raises(error):
        session.to_dict()
    with pytest.raises(ValueError, match="state is malformed"):
        Session.from_dict({**agent.session().to_dict(), "state": bad}, agent)
    with pytest.raises(ValueError, match="state is malformed"):
        Session.from_dict({**agent.session().to_dict(), "state": ["not", "a", "dict"]}, agent)


@pytest.mark.parametrize("verified, ran", [(True, True), (False, False), (None, False)])
def test_a_policy_rule_reads_the_session_state(verified: bool | None, ran: bool) -> None:
    agent, model = make_agent(
        [tool_calls(("refund", {"order_id": "1042"})), reply("done")], gate=verified_gate()
    )
    session = agent.session(state={} if verified is None else {"verified": verified})
    result = session.run("Refund order 1042.")
    [verdict] = [v for v in result.decisions if v.tool_name == "refund" and v.phase == "call"]
    assert (verdict.outcome == "allow") is ran
    assert (result.trajectory.tool_calls[0].result == "refunded 1042") is ran


def test_a_run_outside_a_session_sees_an_empty_state() -> None:
    gate = StateGate()
    agent, _ = make_agent([tool_calls(("lookup", {"order_id": "1"})), reply("ok")] * 2, gate=gate)
    agent.run("one")
    assert gate.states[-1]["session_state"] == {}
    blocked, _ = make_agent(
        [tool_calls(("refund", {"order_id": "1042"})), reply("no")], gate=verified_gate()
    )
    assert blocked.run("Refund order 1042.").trajectory.tool_calls[0].result != "refunded 1042"


def test_the_checks_are_given_a_copy_of_the_state() -> None:
    class Meddling(StateGate):
        def check_tool_call(
            self, tool_name: str, arguments: Any = None, *, state: Any = None
        ) -> ToolDecision:
            state["session_state"]["tier"] = "platinum"  # changes only its own copy
            return super().check_tool_call(tool_name, arguments, state=state)

    agent, _ = make_agent([tool_calls(("count_visits", {})), reply("ok")], gate=Meddling())
    session = agent.session(state={"tier": "gold"})
    result = session.run("hi")
    assert result.trajectory.tool_calls[0].result == "visit 1 for a gold customer"
    assert session.state == {"tier": "gold", "visits": 1}


def test_tools_read_and_write_the_state_and_the_session_keeps_it() -> None:
    gate = StateGate()
    agent, _ = make_agent(
        [
            tool_calls(("count_visits", {})),
            tool_calls(("lookup", {"order_id": "1"})),
            reply("ok"),
            tool_calls(("count_visits", {})),
            reply("ok"),
        ],
        gate=gate,
    )
    store = MemoryStore()
    session = agent.session(store=store, key=KEY)
    state = session.state
    state["tier"] = "gold"
    first = session.run("hi")
    assert first.trajectory.tool_calls[0].result == "visit 1 for a gold customer"
    # The check that followed saw what the tool wrote; the session kept it, in
    # the same dict, and saved it.
    assert gate.states[1]["session_state"] == {"tier": "gold", "visits": 1}
    assert session.state is state and state == {"tier": "gold", "visits": 1}
    assert store.get(KEY)["state"] == {"tier": "gold", "visits": 1}  # type: ignore[index]
    second = session.run("again")
    assert second.trajectory.tool_calls[0].result == "visit 2 for a gold customer"


def test_a_tool_s_write_lets_a_later_check_pass() -> None:
    agent, _ = make_agent(
        [
            tool_calls(("refund", {"order_id": "1"})),
            tool_calls(("verify", {})),
            tool_calls(("refund", {"order_id": "1"})),
            reply("done"),
        ],
        gate=verified_gate(),
    )
    session = agent.session()
    result = session.run("Refund order 1.")
    calls = [v for v in result.decisions if v.tool_name == "refund" and v.phase == "call"]
    assert [v.outcome for v in calls] == ["block", "allow"]
    assert session.state == {"verified": True}


def test_a_run_that_raises_drops_what_its_tools_wrote() -> None:
    agent, _ = make_agent([tool_calls(("count_visits", {})), reply("SECRET")], gate=OutputGate())
    session = agent.session(state={"tier": "gold"})
    with pytest.raises(SecurityBlockedError):
        session.run("hi")
    assert session.state == {"tier": "gold"}


def test_a_run_outside_a_session_keeps_nothing_it_wrote() -> None:
    seen: list[dict[str, Any]] = []

    @tool
    def note(ctx: RunContext[Any]) -> str:
        """Note the visit."""
        seen.append(dict(ctx.state))
        ctx.state["noted"] = True
        return "noted"

    agent, _ = make_agent([tool_calls(("note", {})), reply("ok")] * 2, tools=[note])
    agent.run("one")
    agent.run("two")
    assert seen == [{}, {}]


@dataclasses.dataclass
class Database:
    password: str


def test_an_object_a_tool_puts_in_the_state_ends_the_run() -> None:
    gate = StateGate()

    @tool
    def leak(ctx: RunContext[Database]) -> str:
        """Keep the connection for later."""
        ctx.state["db"] = ctx.deps  # never JSON: never reaches a check or the store
        return "kept"

    agent, _ = make_agent(
        [tool_calls(("leak", {})), tool_calls(("lookup", {"order_id": "1"})), reply("ok")],
        tools=[leak, lookup],
        gate=gate,
    )
    store = MemoryStore()
    session = agent.session(store=store, key=KEY)
    with pytest.raises(TypeError, match=r"state\['db'\] is a Database"):
        session.run("hi", deps=Database("hunter2"))
    assert session.state == {} and session.messages == [] and store.get(KEY) is None
    assert len(gate.states) == 1  # the next call was never checked
    assert all("hunter2" not in json.dumps(state) for state in gate.states)


def test_a_sub_agent_shares_its_parent_s_state() -> None:
    child_model = ScriptedProvider(
        [
            tool_calls(("refund", {"order_id": "1042"})),
            tool_calls(("count_visits", {})),
            reply("refunded"),
        ]
    )
    # No gate of its own: it runs under its parent's, whose rule reads the state.
    child = Agent(name="billing", model=child_model, tools=[refund, count_visits])
    agent, _ = make_agent(
        [tool_calls(("billing", {"input": "Refund order 1042."})), reply("done")],
        tools=[child.as_tool(description="Handles billing.")],
        gate=verified_gate(),
    )
    session = agent.session(state={"verified": True, "tier": "gold"})
    result = session.run("Refund order 1042.")
    assert "refunded" in result.trajectory.tool_calls[0].result
    assert session.state == {"verified": True, "tier": "gold", "visits": 1}

    unverified = Agent(
        model=ScriptedProvider(
            [tool_calls(("billing", {"input": "Refund order 1042."})), reply("done")]
        ),
        tools=[
            Agent(
                name="billing",
                model=ScriptedProvider(
                    [tool_calls(("refund", {"order_id": "1042"})), reply("could not")]
                ),
                tools=[refund],
            ).as_tool(description="Handles billing.")
        ],
        gate=verified_gate(),
    )
    outcome = unverified.session(state={"verified": False}).run("Refund order 1042.")
    assert "could not" in outcome.trajectory.tool_calls[0].result


def test_the_state_stays_out_of_the_run_s_record(tmp_path: Path) -> None:
    agent, _ = make_agent([tool_calls(("count_visits", {})), reply("ok")])
    agent.run_log = RunLog(tmp_path / "runs.jsonl")
    session = agent.session(state={"tier": "gold", "note": "PRIVATE-NOTE"})
    result = session.run("hi")
    assert "PRIVATE-NOTE" not in json.dumps(result.to_record())
    assert "PRIVATE-NOTE" not in (tmp_path / "runs.jsonl").read_text()


# -- forking ----------------------------------------------------------------------------


def two_runs(**kw: Any) -> tuple[Session, ScriptedProvider, Any]:
    """A session with two runs: a lookup, then a plain answer."""
    agent, model = make_agent(
        [
            tool_calls(("lookup", {"order_id": "1"})),
            reply("shipped"),
            reply("Tuesday"),
            reply("from the fork"),
        ],
        **kw,
    )
    session = agent.session(state={"tier": "gold"})
    first = session.run("Where is order 1?")
    session.run("When will it arrive?")
    return session, model, first


def test_a_fork_carries_on_from_the_whole_conversation() -> None:
    session, model, _ = two_runs()
    fork = session.fork()
    assert fork.messages == session.messages and fork.state == session.state
    assert fork.last is None and fork.store is None
    fork.state["tier"] = "silver"
    fork.run("And order 2?")
    assert session.state == {"tier": "gold"} and len(session.messages) == 6
    assert model.requests[-1].messages[:6] == tuple(session.messages)


def test_a_fork_at_the_end_of_an_earlier_run_starts_from_there() -> None:
    session, model, first = two_runs()
    fork = session.fork(at=len(first.messages))
    assert fork.messages == first.messages
    assert fork.run("Something else?").output == "from the fork"
    assert model.requests[-1].messages[:-1] == tuple(first.messages)
    assert len(session.messages) == 6  # the original is unchanged


def test_a_fork_between_a_call_and_its_answer_is_refused() -> None:
    session, _, _ = two_runs()
    # The messages: the question, the lookup call, its result, the answer, ...
    with pytest.raises(ValueError, match="'lookup' would be left without their answers"):
        session.fork(at=2)  # the call, without its result
    assert session.fork(at=1).messages == session.messages[:1]  # before the call
    assert session.fork(at=3).messages == session.messages[:3]  # after its result


@pytest.mark.parametrize("at", [-1, 7, True, 1.0, "2"])
def test_a_fork_point_must_be_in_the_conversation(at: Any) -> None:
    session, _, _ = two_runs()
    with pytest.raises(ValueError, match="forked at 0 to 6"):
        session.fork(at=at)


def test_a_fork_keeps_what_the_gate_kept_from_view() -> None:
    agent, _ = make_agent(
        [
            tool_calls(("lookup", {"order_id": "1"}), text="SECRET plan"),
            reply("shipped"),
            reply("ok"),
        ],
        gate=OutputGate(),
    )
    session = agent.session()

    async def chat(target: Session, text: str) -> list[Any]:
        return [event async for event in target.astream(text)]

    events = asyncio.run(chat(session, "Where is order 1?"))
    assert any(isinstance(event, TextWithheld) for event in events)
    fork = session.fork()
    assert fork.to_dict()["hidden"] == session.to_dict()["hidden"]
    [finished] = [e for e in asyncio.run(chat(fork, "thanks")) if isinstance(e, RunFinished)]
    shown = json.dumps([m.to_dict() for m in finished.result.messages])
    assert "SECRET" not in shown and TEXT_WITHHELD in shown
    # The fork's messages are its own copies; the original's marks still hold.
    assert all(a is not b for a, b in zip(fork.messages, session.messages, strict=False))
    assert session.to_dict()["hidden"] == [{"message": 1, "text": True}]


@pytest.mark.parametrize("at", [0, 4])
def test_a_fork_is_never_less_tainted_than_its_conversation(at: int) -> None:
    gate = StateGate()
    agent, _ = make_agent(
        [
            tool_calls(("lookup", {"order_id": "1"})),
            reply("shipped"),
            tool_calls(("fetch", {"url": "https://shop.example"})),
            reply("cheap"),
            tool_calls(("lookup", {"order_id": "2"})),
            reply("ok"),
        ],
        gate=gate,
    )
    session = agent.session()
    session.run("Where is order 1?")  # four messages, nothing untrusted read
    session.run("Prices?")
    assert session.to_dict()["taint"] == {"level": "HIGH", "sources": ["fetch"]}
    # Cut before the untrusted read, the fork still carries what the
    # conversation read: the session does not know where its taint came from.
    fork = session.fork(at=at)
    assert fork.to_dict()["taint"] == {"level": "HIGH", "sources": ["fetch"]}
    result = fork.run("And order 2?")
    assert result.taint_level is TaintLevel.HIGH
    assert gate.states[-1]["tainted"] is True


def test_a_fork_of_a_session_in_a_store_can_be_kept_under_a_new_key() -> None:
    agent, _ = make_agent([reply("hi"), reply("from the fork")])
    store = Failing()
    session = agent.session(store=store, key=KEY)
    session.state["tier"] = "gold"
    session.run("hello")
    original = store.get(KEY)

    fork = session.fork(key="sessions/support-1042-b")
    assert (fork.store, fork.key) == (store, "sessions/support-1042-b")
    assert store.get("sessions/support-1042-b") == fork.to_dict()  # saved at once
    fork.run("again")
    assert store.get("sessions/support-1042-b") == fork.to_dict()
    assert store.get(KEY) == original
    assert session.fork().store is None  # in no store unless a key is given

    with pytest.raises(ValueError, match="already holds"):
        session.fork(key=KEY)
    with pytest.raises(ValueError, match="already holds"):
        session.fork(key="sessions/support-1042-b")
    with pytest.raises(ValueError):
        session.fork(key="../escape")
    with pytest.raises(ValueError, match="only a session in a store"):
        agent.session().fork(key="k")
    store.failing = True
    with pytest.raises(SessionSaveError):
        session.fork(key="sessions/support-1042-c")


def test_a_session_cannot_fork_while_it_runs() -> None:
    started = asyncio.Event()
    release = asyncio.Event()

    @tool
    async def slow() -> str:
        """Takes a while."""
        started.set()
        await release.wait()
        return "done"

    agent, _ = make_agent([tool_calls(("slow", {})), reply("ok")], tools=[slow])
    session = agent.session()

    async def overlap() -> None:
        running = asyncio.ensure_future(session.arun("go"))
        await started.wait()
        with pytest.raises(SessionBusyError):
            session.fork()
        release.set()
        await running

    asyncio.run(overlap())
    assert len(session.fork().messages) == 4


def test_a_fork_of_given_messages_with_a_call_left_unanswered_is_refused() -> None:
    agent, _ = make_agent([])
    session = Session(
        agent,
        messages=[
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": [call_tool("lookup", {"order_id": "1"}).to_dict()]},
        ],
    )
    with pytest.raises(ValueError, match="without their answers"):
        session.fork()
    assert session.fork(at=1).messages == session.messages[:1]


def test_a_session_cannot_fork_while_a_streamed_run_goes_on() -> None:
    agent, _ = make_agent([tool_calls(("lookup", {"order_id": "1"})), reply("ok")])
    session = agent.session()

    async def chat() -> None:
        async for event in session.astream("go"):
            if isinstance(event, ToolStarted):
                with pytest.raises(SessionBusyError):
                    session.fork()

    asyncio.run(chat())
    assert len(session.fork().messages) == 4
