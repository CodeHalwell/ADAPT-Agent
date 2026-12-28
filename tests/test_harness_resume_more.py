"""Resuming, carried further: a resumed run streamed, a paused state resumed
once where the agent keeps checkpoints, and a session's failed run carried on
in the session. Offline: every model is a ScriptedProvider."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import threading
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Any

import pytest

import adapt_agent
from adapt_agent.core.governance import GovernanceGate, ToolPolicy
from adapt_agent.exceptions import SecurityBlockedError
from adapt_agent.harness import (
    DEFER,
    Agent,
    Checkpoint,
    Event,
    FileStore,
    Hooks,
    MemoryStore,
    RunFinished,
    RunResult,
    Session,
    SessionSaveError,
    SQLiteStore,
    Store,
    TextEvent,
    TextWithheld,
    ToolFinished,
    ToolStarted,
    tool,
)
from adapt_agent.harness.resume import checkpoint_key
from adapt_agent.harness.stores import encode, swap
from adapt_agent.harness.testing import ScriptedProvider, call_tool, reply, tool_calls

# -- fixtures -------------------------------------------------------------------------


class Crash(BaseException):
    """A failure the run does not catch, as when a process dies mid-call."""


class Desk:
    """The tools of a small support desk, recording each call that runs.
    ``crashes`` makes that many refunds raise :class:`Crash` as they start."""

    def __init__(self, crashes: int = 0) -> None:
        self.ran: list[tuple[str, str]] = []
        self.crashes = crashes

        @tool
        def lookup(order_id: str) -> str:
            """The status of an order."""
            self.ran.append(("lookup", order_id))
            return f"order {order_id} has shipped"

        @tool
        def refund(order_id: str) -> str:
            """Refund an order."""
            self.ran.append(("refund", order_id))
            if self.crashes:
                self.crashes -= 1
                raise Crash
            return f"refunded {order_id}"

        self.lookup, self.refund = lookup, refund
        self.tools = [lookup, refund]


class SecretGate(GovernanceGate):
    """Withholds any text shown that mentions a secret; refunds need approval."""

    def __init__(self) -> None:
        super().__init__(tool_policy=ToolPolicy(require_approval=["refund"]))

    def review_output(self, output: Any) -> Any:
        if "SECRET" in str(output):
            raise SecurityBlockedError("secret", ["secret"])
        return super().review_output(output)


def make_agent(desk: Desk, script: list[Any], **kw: Any) -> Agent:
    kw.setdefault("tools", desk.tools)
    kw.setdefault("gate", SecretGate())
    kw.setdefault("approve", DEFER)
    kw.setdefault("name", "desk")
    return Agent(model=ScriptedProvider(script), **kw)


def refund_turn(order_id: str = "1", call_id: str = "b", text: str = "") -> Any:
    return tool_calls(
        call_tool("lookup", {"order_id": order_id}, id="a"),
        call_tool("refund", {"order_id": order_id}, id=call_id),
        text=text,
    )


def down(request: Any) -> Any:
    raise ConnectionError("provider down")


def collect(events: AsyncIterator[Event]) -> list[Event]:
    async def go() -> list[Event]:
        return [event async for event in events]

    return asyncio.run(go())


def finished(events: list[Event]) -> RunResult:
    last = events[-1]
    assert isinstance(last, RunFinished)
    return last.result


@pytest.fixture(params=["memory", "file", "sqlite"])
def store(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[Store]:
    """Each of the stores the harness has."""
    if request.param == "memory":
        yield MemoryStore()
    elif request.param == "file":
        yield FileStore(tmp_path / "checkpoints")
    else:
        with SQLiteStore(tmp_path / "checkpoints.db") as kept:
            yield kept


# -- a resumed run, streamed --------------------------------------------------------------


def test_a_consumer_that_only_saw_events_resumes_and_finishes(store: Store) -> None:
    desk = Desk()
    agent = make_agent(
        desk,
        [
            refund_turn(text="The SECRET plan is to refund."),
            tool_calls(call_tool("lookup", {"order_id": "2"}, id="c"), text="A SECRET ledger."),
            reply("Refunded."),
        ],
        checkpoints=store,
    )
    paused = finished(collect(agent.astream("Refund order 1")))
    assert paused.stop_reason == "awaiting_approval" and paused.checkpoint is None
    assert [call.id for call in paused.pending] == ["b"]

    events = collect(agent.astream_resume(paused, decisions={"b": True}))
    assert "SECRET" not in repr(events)
    # The call the run waited on comes first, as it is answered; then the turns.
    assert [type(event) for event in events] == [
        ToolStarted,
        ToolFinished,
        TextWithheld,
        ToolStarted,
        ToolFinished,
        TextEvent,
        RunFinished,
    ]
    assert [e.call.id for e in events if isinstance(e, (ToolStarted, ToolFinished))] == [
        "b",
        "b",
        "c",
        "c",
    ]
    assert events[1].result.content == "refunded 1"  # type: ignore[union-attr]
    done = finished(events)
    assert (done.run_id, done.stop_reason, done.output) == (paused.run_id, "end_turn", "Refunded.")
    assert done.checkpoint is None and done.trajectory.steps == 3
    assert "SECRET" not in json.dumps(done.to_record()) and "SECRET" not in repr(done.messages)
    assert desk.ran == [("lookup", "1"), ("refund", "1"), ("lookup", "2")]
    assert store.keys() == []


def test_a_streamed_resume_yields_the_public_copy_whatever_it_resumes() -> None:
    desk = Desk()
    store = MemoryStore()
    agent = make_agent(
        desk,
        [refund_turn(text="The SECRET plan is to refund."), reply("Refunded.")],
        checkpoints=store,
    )
    paused = finished(collect(agent.astream("Refund order 1")))
    checkpoint = agent.load_checkpoint(paused.run_id)
    assert checkpoint is not None
    assert "SECRET" in json.dumps(checkpoint.to_record())  # the replay record keeps it

    events = collect(agent.astream_resume(checkpoint, decisions={"b": True}))
    assert "SECRET" not in repr(events)
    done = finished(events)
    assert done.output == "Refunded." and done.checkpoint is None
    assert [m.role for m in done.messages] == ["user", "assistant", "user", "assistant"]
    assert done.messages[1].text.startswith("[withheld by ADAPT-Agent")


def test_a_streamed_resume_that_pauses_again_ends_as_a_streamed_pause() -> None:
    desk = Desk()
    store = MemoryStore()
    agent = make_agent(
        desk,
        [
            refund_turn(),
            tool_calls(call_tool("refund", {"order_id": "2"}, id="d")),
            reply("Both refunded."),
        ],
        checkpoints=store,
    )
    paused = finished(collect(agent.astream("Refund orders 1 and 2")))
    again = finished(collect(agent.astream_resume(paused, decisions={"b": True})))
    assert again.stop_reason == "awaiting_approval" and again.checkpoint is None
    assert [call.id for call in again.pending] == ["d"] and again.run_id == paused.run_id
    assert store.keys() == [checkpoint_key(paused.run_id)]
    # The first pause is spent: the run has moved on from it.
    with pytest.raises(ValueError, match="resumed, or has moved on"):
        agent.resume(paused, decisions={"b": True})
    done = finished(collect(agent.astream_resume(again, decisions={"d": True})))
    assert done.output == "Both refunded." and done.trajectory.steps == 3
    assert desk.ran == [("lookup", "1"), ("refund", "1"), ("refund", "2")]
    assert store.keys() == []


def test_a_streamed_resume_is_refused_before_anything_runs() -> None:
    desk = Desk()
    store = MemoryStore()
    agent = make_agent(desk, [refund_turn(), reply("Refunded.")], checkpoints=store)
    paused = agent.run("Refund order 1")
    key = checkpoint_key(paused.run_id)
    kept = store.get(key)
    # An agent that can pause streams only with a store, as for astream.
    with pytest.raises(ValueError, match="checkpoint store"):
        make_agent(Desk(), []).astream_resume(paused, decisions={"b": True})

    seen: list[Event] = []

    async def consume(decisions: dict[str, bool]) -> None:
        async for event in agent.astream_resume(paused, decisions=decisions):
            seen.append(event)

    with pytest.raises(ValueError, match="not waiting"):
        asyncio.run(consume({"b": True, "zz": False}))
    with pytest.raises(ValueError, match="decisions must name every call"):
        asyncio.run(consume({}))
    # Nothing ran, and the store still keeps the paused state as it was.
    assert seen == [] and desk.ran == [("lookup", "1")] and store.get(key) == kept
    done = finished(collect(agent.astream_resume(paused, decisions={"b": True})))
    assert done.output == "Refunded." and desk.ran[-1] == ("refund", "1")


def test_closing_a_streamed_resume_early_stops_the_run() -> None:
    desk = Desk()
    store = MemoryStore()
    agent = make_agent(
        desk,
        [refund_turn(), tool_calls(call_tool("lookup", {"order_id": "2"}, id="c")), "never"],
        checkpoints=store,
    )
    paused = agent.run("Refund order 1")

    async def first_event() -> Event:
        events = agent.astream_resume(paused, decisions={"b": True})
        event = await anext(events)
        await events.aclose()
        return event

    event = asyncio.run(first_event())
    assert isinstance(event, ToolStarted) and event.call.id == "b"
    assert ("lookup", "2") not in desk.ran


def test_a_session_streams_its_resumed_run() -> None:
    desk = Desk()
    agent = make_agent(
        desk,
        [
            refund_turn(text="The SECRET plan is to refund."),
            tool_calls(call_tool("refund", {"order_id": "2"}, id="d")),
            reply("Both refunded."),
            reply("You're welcome."),
        ],
    )
    session = agent.session(state={"verified": True})
    started = finished(collect(session.astream("Refund orders 1 and 2")))
    assert [call.id for call in session.pending] == ["b"]

    events = collect(session.astream_resume(decisions={"b": True}))
    assert "SECRET" not in repr(events)
    again = finished(events)
    # It paused again: the session holds the run again, without a checkpoint store.
    assert again.stop_reason == "awaiting_approval" and [c.id for c in session.pending] == ["d"]
    assert session.last is not again and session.last is not None
    assert session.last.checkpoint is not None  # the session keeps the full record

    done = finished(collect(session.astream_resume(decisions={"d": True})))
    assert (done.output, done.run_id) == ("Both refunded.", started.run_id)
    assert session.pending == () and session.last is not None
    assert session.last.output == "Both refunded." and len(session.messages) == 6
    assert desk.ran == [("lookup", "1"), ("refund", "1"), ("refund", "2")]
    assert session.run("Thanks!").output == "You're welcome."


# -- resuming once ------------------------------------------------------------------------


def test_a_paused_state_is_resumed_once(store: Store) -> None:
    desk = Desk()
    agent = make_agent(desk, [refund_turn(), reply("Refunded."), "never"], checkpoints=store)
    paused = agent.run("Refund order 1")
    assert agent.resume(paused, decisions={"b": True}).output == "Refunded."
    with pytest.raises(ValueError, match="no longer keeps it"):
        agent.resume(paused, decisions={"b": True})
    assert paused.checkpoint is not None
    with pytest.raises(ValueError, match="no longer keeps it"):
        agent.resume(paused.checkpoint.to_record(), decisions={"b": True})
    assert desk.ran == [("lookup", "1"), ("refund", "1")]


def test_two_resumes_of_one_paused_state_at_once_run_it_once(store: Store) -> None:
    desk = Desk()
    started = threading.Event()
    release = threading.Event()

    @tool
    def refund(order_id: str) -> str:
        """Refund an order."""
        desk.ran.append(("refund", order_id))
        if not started.is_set():  # the first to run waits for the second resume
            started.set()
            release.wait(10)
        return f"refunded {order_id}"

    agent = make_agent(
        desk, [refund_turn(), reply("Refunded.")], tools=[desk.lookup, refund], checkpoints=store
    )
    paused = agent.run("Refund order 1")
    results: list[Any] = []

    def resume() -> None:
        try:
            results.append(agent.resume(paused, decisions={"b": True}))
        except ValueError as exc:
            results.append(exc)

    first = threading.Thread(target=resume)
    first.start()
    assert started.wait(10)
    # The first resume is still running the approved call: the state is taken up.
    assert store.get(checkpoint_key(paused.run_id))["claimed"] is True
    resume()
    release.set()
    first.join(10)
    refused, done = results
    assert isinstance(refused, ValueError) and "no longer keeps it" in str(refused)
    assert isinstance(done, RunResult) and done.output == "Refunded."
    assert desk.ran.count(("refund", "1")) == 1


def test_a_streamed_pause_is_resumed_once(store: Store) -> None:
    desk = Desk()
    copies: list[RunResult] = []
    tried: list[str] = []

    @tool
    def refund(order_id: str) -> str:
        """Refund an order."""
        desk.ran.append(("refund", order_id))
        if copies:  # the same copy, resumed again while its run goes on: once
            try:
                agent.resume(copies.pop(), decisions={"b": True})
            except ValueError as exc:
                tried.append(str(exc))
        return f"refunded {order_id}"

    agent = make_agent(
        desk, [refund_turn(), reply("Refunded.")], tools=[desk.lookup, refund], checkpoints=store
    )
    paused = finished(collect(agent.astream("Refund order 1")))
    copies.append(paused)
    done = agent.resume(paused, decisions={"b": True})
    assert done.output == "Refunded."
    assert len(tried) == 1 and "has been resumed" in tried[0]
    with pytest.raises(ValueError, match="no checkpoint"):
        agent.resume(paused, decisions={"b": True})
    assert desk.ran.count(("refund", "1")) == 1


def test_a_resume_that_raised_is_carried_on_from_what_the_store_keeps(store: Store) -> None:
    desk = Desk(crashes=1)
    agent = make_agent(desk, [refund_turn(), reply("Refunded.")], checkpoints=store)
    paused = agent.run("Refund order 1")
    with pytest.raises(Crash):
        agent.resume(paused, decisions={"b": True})
    # The state it paused with was taken up: it is not resumed again as it was.
    with pytest.raises(ValueError, match="no longer keeps it"):
        agent.resume(paused, decisions={"b": True})
    kept = agent.load_checkpoint(paused.run_id)
    assert kept is not None and [call.id for call in kept.pending] == ["b"]
    done = agent.resume(kept, decisions={"b": True})
    assert done.output == "Refunded." and done.run_id == paused.run_id
    # At least once: the call that was running when the resume failed ran again.
    assert desk.ran == [("lookup", "1"), ("refund", "1"), ("refund", "1")]
    assert store.keys() == []


def test_without_a_store_resuming_once_is_the_callers() -> None:
    desk = Desk()
    agent = make_agent(desk, [refund_turn(), reply("Refunded."), reply("Refunded again.")])
    paused = agent.run("Refund order 1")
    assert agent.resume(paused, decisions={"b": True}).output == "Refunded."
    assert agent.resume(paused, decisions={"b": True}).output == "Refunded again."
    assert desk.ran.count(("refund", "1")) == 2
    # With a store, the same is refused (see above); the stores swap atomically.
    kept = MemoryStore()
    kept.put("k", {"n": 0})
    assert swap(kept, "k", {"n": 0}, {"n": 1}) is True
    assert swap(kept, "k", {"n": 0}, {"n": 2}) is False and kept.get("k") == {"n": 1}


class PlainStore:
    """A store of one's own, without ``swap``."""

    def __init__(self) -> None:
        self.records: dict[str, Any] = {}

    def put(self, key: str, record: Any) -> None:
        self.records[key] = json.loads(json.dumps(record))

    def get(self, key: str) -> Any:
        record = self.records.get(key)
        return None if record is None else json.loads(json.dumps(record))

    def delete(self, key: str) -> None:
        self.records.pop(key, None)

    def keys(self, prefix: str = "") -> list[str]:
        return sorted(key for key in self.records if key.startswith(prefix))


def test_a_store_without_swap_is_read_compared_and_written() -> None:
    plain = PlainStore()
    assert not hasattr(plain, "swap") and isinstance(plain, Store)
    assert swap(plain, "k", {"n": 0}, {"n": 1}) is False and plain.get("k") is None
    plain.put("k", {"n": 0})
    assert swap(plain, "k", {"n": 0}, {"n": 1}) is True and plain.get("k") == {"n": 1}
    assert swap(plain, "k", {"n": 0}, {"n": 2}) is False and plain.get("k") == {"n": 1}

    desk = Desk()
    agent = make_agent(desk, [refund_turn(), reply("Refunded.")], checkpoints=plain)
    paused = agent.run("Refund order 1")
    assert agent.resume(paused, decisions={"b": True}).output == "Refunded."
    with pytest.raises(ValueError, match="no longer keeps it"):
        agent.resume(paused, decisions={"b": True})
    assert desk.ran.count(("refund", "1")) == 1


def contend(store: Store, key: str, expected: dict[str, Any], threads: int) -> list[int]:
    """Swap ``expected`` under ``key`` from ``threads`` threads at once; the
    numbers of those whose swap succeeded."""
    barrier = threading.Barrier(threads)
    won: list[int] = []

    def contend(n: int) -> None:
        barrier.wait(10)
        if swap(store, key, expected, {**expected, "by": n}):
            won.append(n)

    running = [threading.Thread(target=contend, args=(n,)) for n in range(threads)]
    for thread in running:
        thread.start()
    for thread in running:
        thread.join(10)
    return won


def test_of_swaps_from_one_record_at_once_exactly_one_succeeds(
    store: Store, tmp_path: Path
) -> None:
    key = "checkpoints/run"
    for round in range(10):
        store.put(key, {"round": round})
        won = contend(store, key, {"round": round}, 6)
        assert len(won) == 1
        assert store.get(key) == {"round": round, "by": won[0]}
    assert store.keys() == [key]
    if isinstance(store, FileStore):  # the record and the store's lock, nothing half-written
        names = [name for _, _, files in os.walk(tmp_path / "checkpoints") for name in files]
        assert sorted(names) == [".lock", "run.json"]


@pytest.mark.parametrize("meanwhile", ["put", "delete"])
def test_a_write_while_a_file_swap_compares_waits_for_it(
    meanwhile: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from adapt_agent.harness import stores

    store = FileStore(str(tmp_path))
    store.put("checkpoints/run", {"n": 0})
    read = stores.read
    writers: list[threading.Thread] = []
    seen: list[str | None] = []

    def write() -> None:
        if meanwhile == "put":
            store.put("checkpoints/run", {"n": "newer"})
        else:
            store.delete("checkpoints/run")

    def racing(path: str) -> str | None:
        if not writers:  # the swap compares the record: another writer goes now
            writers.append(threading.Thread(target=write))
            writers[0].start()
            writers[0].join(0.3)  # it waits for the swap
            seen.append(read(path))
        return read(path)

    monkeypatch.setattr(stores, "read", racing)
    assert swap(store, "checkpoints/run", {"n": 0}, {"n": 1}) is True
    writers[0].join(10)
    assert seen == [encode({"n": 0})]  # nothing was written while it compared
    # The write went after the swap, so it is what is kept.
    assert store.get("checkpoints/run") == ({"n": "newer"} if meanwhile == "put" else None)


_SWAP = """
import json, os, sys, time
from adapt_agent.harness.stores import FileStore, SQLiteStore, swap

kind, where, go, n = sys.argv[1:]
store = FileStore(where) if kind == "file" else SQLiteStore(where)
print("ready", flush=True)
while not os.path.exists(go):
    time.sleep(0.001)
print(json.dumps(swap(store, "checkpoints/run", {"n": 0}, {"n": int(n)})), flush=True)
"""


@pytest.mark.parametrize("kind", ["file", "sqlite"])
def test_of_swaps_from_several_processes_at_once_one_succeeds(kind: str, tmp_path: Path) -> None:
    where = str(tmp_path / ("records" if kind == "file" else "records.db"))
    store: Store = FileStore(where) if kind == "file" else SQLiteStore(where)
    store.put("checkpoints/run", {"n": 0})
    go = tmp_path / "go"
    root = str(Path(adapt_agent.__file__).resolve().parents[1])
    env = {**os.environ, "PYTHONPATH": root}
    processes = [
        subprocess.Popen(
            [sys.executable, "-c", _SWAP, kind, where, str(go), str(n)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        for n in range(1, 5)
    ]
    try:
        for process in processes:
            assert process.stdout is not None
            assert process.stdout.readline().strip() == "ready"
        go.touch()
        outcomes = [process.communicate(timeout=60) for process in processes]
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
    assert all(process.returncode == 0 for process in processes), outcomes
    won = [n for n, (out, _) in enumerate(outcomes, start=1) if json.loads(out) is True]
    assert len(won) == 1 and store.get("checkpoints/run") == {"n": won[0]}
    if isinstance(store, SQLiteStore):
        store.close()


# -- a session's failed run -------------------------------------------------------------------


def test_a_sessions_failed_run_is_carried_on_in_the_session(tmp_path: Path) -> None:
    sessions = FileStore(tmp_path / "sessions")
    checkpoints = SQLiteStore(tmp_path / "checkpoints.db")
    desk = Desk()
    agent = make_agent(
        desk,
        [tool_calls(call_tool("lookup", {"order_id": "1"}, id="a")), down],
        checkpoints=checkpoints,
    )
    session = agent.session(store=sessions, key="support/ada")
    session.state["verified"] = True
    with pytest.raises(ConnectionError):
        session.run("Where is order 1?")
    # The session is as it was before the run, and holds the run to carry on.
    assert session.messages == [] and session.last is None and session.pending == ()
    run_id = session.failed
    assert run_id is not None and checkpoints.keys() == [checkpoint_key(run_id)]
    saved = sessions.get("support/ada")
    assert saved["failed"] == run_id and saved["messages"] == [] and "paused" not in saved
    checkpoints.close()

    # Another process carries it on, with a new agent and stores.
    checkpoints, later = SQLiteStore(tmp_path / "checkpoints.db"), Desk()
    again = make_agent(
        later, [reply("Order 1 has shipped."), reply("You're welcome.")], checkpoints=checkpoints
    )
    reopened = Session.open(FileStore(tmp_path / "sessions"), "support/ada", again)
    assert reopened.failed == run_id
    done = reopened.resume()
    assert (done.run_id, done.output, done.stop_reason) == (
        run_id,
        "Order 1 has shipped.",
        "end_turn",
    )
    assert desk.ran == [("lookup", "1")] and later.ran == []  # nothing ran twice
    # The session moved on, as after any run.
    assert reopened.failed is None and reopened.last is done
    assert reopened.messages == done.messages and len(done.messages) == 4
    assert reopened.state == {"verified": True}
    assert "failed" not in sessions.get("support/ada") and checkpoints.keys() == []
    with pytest.raises(ValueError, match="no paused run, nor a failed one"):
        reopened.resume()
    assert reopened.run("Thanks!").output == "You're welcome."
    checkpoints.close()


def test_a_session_carries_on_only_a_checkpoint_that_starts_from_it() -> None:
    store = MemoryStore()
    desk = Desk()
    script = [tool_calls(call_tool("lookup", {"order_id": "1"}, id="a")), down]
    agent = make_agent(
        desk, script + [reply("Shipped."), reply("Hello."), reply("x")], checkpoints=store
    )
    ada = agent.session(state={"verified": True})
    with pytest.raises(ConnectionError):
        ada.run("Where is order 1?")
    run_id = ada.failed
    assert run_id is not None
    kept = agent.load_checkpoint(run_id)
    assert kept is not None

    # Another session, with the same (empty) conversation, taint and state.
    bob = agent.session(state={"verified": True})
    with pytest.raises(ValueError, match="does not start from this session"):
        bob.resume(kept)
    with pytest.raises(ValueError, match="does not start from this session"):
        bob.resume(kept.to_record())
    # A run no session started.
    plain = make_agent(Desk(), script, checkpoints=store)
    with pytest.raises(ConnectionError):
        plain.run("Where is order 1?")
    [other] = [key for key in store.keys() if key != checkpoint_key(run_id)]
    with pytest.raises(ValueError, match="does not start from this session"):
        ada.resume(store.get(other))
    # The session's own, once its state has changed since the run started.
    ada.state["verified"] = False
    with pytest.raises(ValueError, match="does not start from this session"):
        ada.resume()
    ada.state["verified"] = True
    assert desk.ran == [("lookup", "1")] and ada.failed == run_id
    assert store.get(checkpoint_key(run_id)) == kept.to_record()  # nothing was taken up

    # Once the session has moved on, its old failed run no longer starts from it.
    assert ada.run("Hi").output == "Shipped."
    assert ada.failed is None
    with pytest.raises(ValueError, match="no paused run, nor a failed one"):
        ada.resume()
    with pytest.raises(ValueError, match="does not start from this session"):
        ada.resume(kept)
    with pytest.raises(TypeError, match="Checkpoint or a checkpoint record"):
        ada.resume("checkpoints/" + run_id)  # type: ignore[arg-type]


def test_a_session_saved_before_its_run_failed_carries_the_run_on(tmp_path: Path) -> None:
    sessions = MemoryStore()
    checkpoints = MemoryStore()
    desk = Desk()
    agent = make_agent(
        desk,
        [
            reply("Hello."),
            tool_calls(call_tool("lookup", {"order_id": "1"}, id="a")),
            down,
            reply("Order 1 has shipped."),
        ],
        checkpoints=checkpoints,
    )
    session = agent.session(store=sessions, key="support/ada")
    session.run("Hi")
    before = sessions.get("support/ada")
    with pytest.raises(ConnectionError):
        session.run("Where is order 1?")
    run_id = session.failed
    assert run_id is not None
    # As if the process died before the session was saved holding the run.
    sessions.put("support/ada", before)
    reopened = Session.open(sessions, "support/ada", agent)
    assert reopened.failed is None
    with pytest.raises(ValueError, match="no paused run, nor a failed one"):
        reopened.resume()
    checkpoint = agent.load_checkpoint(run_id)
    assert checkpoint is not None
    done = reopened.resume(checkpoint)
    assert (done.run_id, done.output) == (run_id, "Order 1 has shipped.")
    assert reopened.last is done and len(reopened.messages) == 6
    assert desk.ran == [("lookup", "1")] and checkpoints.keys() == []


def test_a_sessions_resume_that_raised_holds_what_the_store_keeps() -> None:
    store = MemoryStore()
    desk = Desk(crashes=1)
    agent = make_agent(
        desk,
        [refund_turn(), down, reply("Refunded."), reply("Bye.")],
        checkpoints=store,
    )
    session = agent.session(state={"verified": True})
    paused = session.run("Refund order 1")
    assert [call.id for call in session.pending] == ["b"]

    # The refund crashes as it runs: its call still waits, and the session holds the run paused.
    with pytest.raises(Crash):
        session.resume(decisions={"b": True})
    assert [call.id for call in session.pending] == ["b"] and session.failed is None
    assert session.to_dict()["paused"] == store.get(checkpoint_key(paused.run_id))
    with pytest.raises(ValueError, match="no longer keeps it"):
        agent.resume(paused, decisions={"b": True})

    # The refund runs, then the provider fails: its calls answered, the run is held as failed.
    with pytest.raises(ConnectionError):
        session.resume(decisions={"b": True})
    assert session.pending == () and session.failed == paused.run_id
    with pytest.raises(ValueError, match="not waiting"):
        session.resume(decisions={"b": True})
    done = session.resume()
    assert (done.output, done.run_id) == ("Refunded.", paused.run_id)
    assert session.failed is None and session.pending == () and session.last is done
    # At least once: the refund that crashed ran again.
    assert desk.ran == [("lookup", "1"), ("refund", "1"), ("refund", "1")]
    assert session.run("Thanks").output == "Bye." and store.keys() == []


def test_a_session_holding_a_failed_run_takes_new_input_and_forgets_it() -> None:
    store = MemoryStore()
    lookup = tool_calls(call_tool("lookup", {"order_id": "1"}, id="a"))
    agent = make_agent(Desk(), [lookup, down, reply("Hello."), lookup, down], checkpoints=store)
    session = agent.session()
    with pytest.raises(ConnectionError):
        session.run("Where is order 1?")
    run_id = session.failed
    assert run_id is not None and "failed" in session.to_dict()
    assert session.fork().failed is None  # a fork starts afresh
    assert session.run("Hi").output == "Hello."  # a failed run does not block new input
    assert session.failed is None and "failed" not in session.to_dict()
    # Its checkpoint is left in the store, but no longer starts from the session.
    assert store.keys() == [checkpoint_key(run_id)]
    with pytest.raises(ValueError, match="does not start from this session"):
        session.resume(store.get(checkpoint_key(run_id)))

    with pytest.raises(ConnectionError):
        session.run("Where is order 1, again?")
    assert session.failed not in (None, run_id)
    session.reset()  # forgets a failed run, as it does a paused one
    assert session.failed is None and "failed" not in session.to_dict()


def test_a_session_whose_agent_keeps_no_checkpoints_holds_no_failed_run() -> None:
    agent = make_agent(
        Desk(),
        [tool_calls(call_tool("lookup", {"order_id": "1"}, id="a")), down, reply("Hello.")],
    )
    session = agent.session()
    with pytest.raises(ConnectionError):
        session.run("Where is order 1?")
    assert session.failed is None and "failed" not in session.to_dict()
    with pytest.raises(ValueError, match="no paused run, nor a failed one"):
        session.resume()
    assert session.run("Hi").output == "Hello."


def test_a_saved_sessions_failed_run_is_checked_when_loaded() -> None:
    agent = make_agent(Desk(), [], checkpoints=MemoryStore())
    data = agent.session().to_dict()
    assert isinstance(data["id"], str) and data["id"]
    assert Session.from_dict({**data, "failed": "run-1"}, agent).failed == "run-1"
    with pytest.raises(ValueError, match="failed run must be a run id"):
        Session.from_dict({**data, "failed": 7}, agent)
    with pytest.raises(ValueError, match="id must be text"):
        Session.from_dict({**data, "id": ""}, agent)
    # A session saved before sessions had ids loads, with a new one.
    old = {key: value for key, value in data.items() if key != "id"}
    assert Session.from_dict(old, agent).to_dict()["id"] != data["id"]


def test_a_checkpoint_from_a_stream_copy_resumed_through_a_session_is_refused() -> None:
    store = MemoryStore()
    agent = make_agent(Desk(), [refund_turn(), reply("Refunded.")], checkpoints=store)
    paused = finished(collect(agent.astream("Refund order 1")))
    session = agent.session()
    kept = agent.load_checkpoint(paused.run_id)
    assert isinstance(kept, Checkpoint)
    with pytest.raises(ValueError, match="does not start from this session"):
        session.resume(kept, decisions={"b": True})


# -- a session in a store resumes its paused run once -----------------------------------


class FailingPuts(MemoryStore):
    """A store whose puts fail while ``failing`` is set; swaps still work."""

    def __init__(self) -> None:
        super().__init__()
        self.failing = False

    def put(self, key: str, record: Any) -> None:
        if self.failing:
            raise OSError("disk full")
        super().put(key, record)


class CountingSwaps(MemoryStore):
    """A store that counts its swaps."""

    def __init__(self) -> None:
        super().__init__()
        self.swaps = 0

    def swap(self, key: str, expected: Any, record: Any) -> bool:
        self.swaps += 1
        return super().swap(key, expected, record)


def test_two_sessions_opened_from_one_record_resume_its_paused_run_once(store: Store) -> None:
    desk = Desk()
    agent = make_agent(desk, [refund_turn(), reply("Refunded.")])  # no checkpoint store
    first = agent.session(store=store, key="sessions/s1")
    assert first.run("Refund order 1").stop_reason == "awaiting_approval"
    one, two = (Session.open(store, "sessions/s1", agent) for _ in range(2))

    assert one.resume(decisions={"b": True}).output == "Refunded."
    # The store has moved on from the record the others opened: nothing runs.
    for other in (two, first):
        with pytest.raises(ValueError, match="no longer keeps the session as this object"):
            other.resume(decisions={"b": True})
    assert desk.ran == [("lookup", "1"), ("refund", "1")]
    assert Session.open(store, "sessions/s1", agent).pending == ()


def test_a_session_opened_while_its_run_is_taken_up_does_not_resume_it() -> None:
    store, ran, meanwhile = MemoryStore(), [], []

    @tool
    def refund(order_id: str) -> str:
        """Refund an order."""
        ran.append(order_id)
        if len(ran) == 1:  # while the first resume runs, another worker tries
            other = Session.open(store, "s", agent)
            meanwhile.append([call.key for call in other.pending])
            try:
                other.resume(decisions={"b": True})
            except ValueError as exc:
                meanwhile.append(str(exc))
        return f"refunded {order_id}"

    desk = Desk()
    agent = make_agent(desk, [refund_turn(), reply("Refunded.")], tools=[desk.lookup, refund])
    session = agent.session(store=store, key="s")
    session.run("Refund order 1")
    assert session.resume(decisions={"b": True}).output == "Refunded."
    assert ran == ["1"] and session.pending == ()
    assert meanwhile[0] == ["b"] and "taken up by a resume already" in meanwhile[1]
    assert "paused" not in (store.get("s") or {})


def test_a_stored_sessions_resume_that_raises_puts_its_record_back(store: Store) -> None:
    desk = Desk(crashes=1)
    agent = make_agent(desk, [refund_turn(), reply("Refunded.")])
    session = agent.session(store=store, key="s")
    session.run("Refund order 1")
    before = store.get("s")
    with pytest.raises(Crash):
        session.resume(decisions={"b": True})
    assert store.get("s") == before and [call.key for call in session.pending] == ["b"]
    # Without a checkpoint store, resuming again answers the call again.
    again = Session.open(store, "s", agent)
    assert again.resume(decisions={"b": True}).output == "Refunded."
    assert desk.ran == [("lookup", "1"), ("refund", "1"), ("refund", "1")]


def test_a_stored_sessions_resume_refused_for_its_answers_changes_nothing() -> None:
    store = CountingSwaps()
    desk = Desk()
    agent = make_agent(desk, [refund_turn(), reply("Refunded.")])
    session = agent.session(store=store, key="s")
    session.run("Refund order 1")
    before = store.get("s")
    with pytest.raises(ValueError, match="not waiting"):
        session.resume(decisions={"b": True, "zz": False})
    assert store.swaps == 0 and store.get("s") == before
    assert session.resume(decisions={"b": True}).output == "Refunded."
    assert store.swaps == 1


@pytest.mark.parametrize("checkpoints", [False, True])
def test_a_session_whose_save_fails_after_a_resume_lets_the_run_go(checkpoints: bool) -> None:
    desk, kept = Desk(), FailingPuts()
    extra: dict[str, Any] = {"checkpoints": MemoryStore()} if checkpoints else {}
    agent = make_agent(desk, [refund_turn(), reply("Refunded."), reply("Hello.")], **extra)
    session = agent.session(store=kept, key="s")
    session.run("Refund order 1")
    kept.failing = True
    with pytest.raises(SessionSaveError) as raised:
        session.resume(decisions={"b": True})
    assert raised.value.result is not None and raised.value.result.output == "Refunded."
    # Carried on once, the run cannot be again: the session lets it go and takes new input.
    assert session.pending == () and session.failed is None
    with pytest.raises(ValueError, match="no paused run, nor a failed one"):
        session.resume(decisions={"b": True})
    kept.failing = False
    session.save()
    assert "paused" not in (kept.get("s") or {})
    assert session.run("Hi").output == "Hello."
    assert desk.ran == [("lookup", "1"), ("refund", "1")]


# -- a resumed call cut off by the time limit -----------------------------------------------


def test_a_resumed_call_cut_off_by_the_time_limit_keeps_its_one_verdict() -> None:
    release, started = threading.Event(), []

    @tool
    def refund(order_id: str) -> str:
        """Refund an order."""
        started.append(order_id)
        release.wait(5)
        return f"refunded {order_id}"

    desk = Desk()
    agent = make_agent(
        desk, [refund_turn(), reply("unused")], tools=[desk.lookup, refund], max_seconds=0.3
    )
    paused = agent.run("Refund order 1")
    try:
        done = agent.resume(paused, decisions={"b": True})
    finally:
        release.set()
    assert done.stop_reason == "timeout" and started == ["1"]
    # Approved and checked again, it started: one verdict, not a denial after it.
    verdicts = [v.approved for v in done.decisions if v.phase == "call" and v.tool_use_id == "b"]
    assert verdicts == [True]


def test_a_resumed_call_cut_off_before_its_tool_starts_keeps_its_one_verdict() -> None:
    """A hook around the tool used up the time, after the gate had checked the call again."""

    async def slow(ctx: Any, call: Any, call_next: Any) -> Any:
        if call.name == "refund":
            await asyncio.sleep(30)
        return await call_next()

    desk = Desk()
    agent = make_agent(
        desk, [refund_turn(), reply("unused")], hooks=Hooks(around_tool=slow), max_seconds=0.3
    )
    paused = agent.run("Refund order 1")
    done = agent.resume(paused, decisions={"b": True})
    assert done.stop_reason == "timeout" and ("refund", "1") not in desk.ran
    verdicts = [v.approved for v in done.decisions if v.phase == "call" and v.tool_use_id == "b"]
    assert verdicts == [True]
    (answer,) = [c.result for c in done.trajectory.tool_calls if c.name == "refund"]
    assert "was not run" in answer and "may have" not in answer
