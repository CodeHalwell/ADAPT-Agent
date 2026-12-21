"""A run that pauses for a person, and carries on later in another process.

A support agent may refund an order only once a person has approved it, and
asks the warehouse about a lost parcel through a deferred tool, which someone
there answers later. With ``approve=DEFER`` the refund waits for a decision
instead of being refused, the warehouse question waits for its answer, and the
run pauses with ``stop_reason="awaiting_approval"``. Its state is kept in an
SQLite database, so a new ``Agent`` object, as a new process would build it,
loads the checkpoint and carries the run on with the decision and the answer,
each named by the waiting call's ``PendingCall.key``. A checkpoint is taken up
once: resuming the same state again is refused.

Then the same with a session kept in the store: the session holds its paused
run, refuses new input until the run is carried on, and ``Session.resume``
finishes it.

``ScriptedProvider`` plays the model, so the example needs no key, and the
database lives in a temporary folder. The harness is experimental: its API may
change before it is declared stable.
"""

import tempfile
from pathlib import Path

from adapt_agent.core import GovernanceGate, ToolPolicy
from adapt_agent.harness import (
    DEFER,
    Agent,
    ScriptedProvider,
    Session,
    SessionBusyError,
    SQLiteStore,
    tool,
)
from adapt_agent.harness.testing import call_tool, reply, tool_calls

ORDERS = {"1045": {"status": "not delivered", "total": 45.0}}


@tool
def lookup_order(order_id: str) -> dict:
    """The status and total of an order."""
    return {"order_id": order_id, **ORDERS[order_id]}


@tool
def refund(order_id: str, amount: float) -> str:
    """Refund an order."""
    return f"Refunded £{amount:.2f} on order {order_id}."


@tool(deferred=True)
def ask_warehouse(order_id: str, question: str) -> str:
    """Ask the warehouse team about a parcel. They answer later, from outside the run."""


def support_agent(model: ScriptedProvider, store: SQLiteStore) -> Agent:
    """The agent, built the same way in every process: the same name and tools."""
    return Agent(
        name="support",
        model=model,
        system_prompt="You are a concise support agent.",
        tools=[lookup_order, refund, ask_warehouse],
        gate=GovernanceGate(tool_policy=ToolPolicy(require_approval=["refund"])),
        approve=DEFER,  # a refund waits for a person's decision, rather than being refused
        checkpoints=store,  # each run keeps its state under "checkpoints/<run id>"
    )


def first_process(database: Path) -> str:
    """Start the run. It pauses, and its state stays in the database."""
    print("== 1. A run that pauses ==")
    model = ScriptedProvider(
        [
            tool_calls(("lookup_order", {"order_id": "1045"})),
            tool_calls(
                call_tool(
                    "ask_warehouse",
                    {"order_id": "1045", "question": "Was the parcel lost?"},
                    id="ask_1",
                ),
                call_tool("refund", {"order_id": "1045", "amount": 45.0}, id="refund_1"),
                text="I'll check with the warehouse and start a refund.",
            ),
        ]
    )
    with SQLiteStore(database) as store:
        paused = support_agent(model, store).run(
            "My parcel for order 1045 never came. Can I have my £45 back?"
        )
        print(f"stopped: {paused.stop_reason} after {paused.trajectory.steps} model calls")
        for call in paused.pending:
            print(f"  waiting: {call.key:8} {call.kind:8} {call.name} {dict(call.arguments)}")
        kept = [key.replace(paused.run_id, "<run id>") for key in store.keys()]
        print(f"kept in the database: {kept}")
    # Only the run id needs to reach the next process (in a queue, say).
    return paused.run_id


def second_process(database: Path, run_id: str) -> None:
    """A new Agent object loads the checkpoint and carries the run on.

    The answers must name exactly the waiting calls: anything else is refused
    before anything runs. The approved refund goes through the gate's call
    check again before it runs, and the warehouse's answer through its result
    check. A checkpoint is taken up once: resuming the same state again, here
    or in another process at the same time, is refused before anything runs.
    """
    print("\n== 2. A new agent carries the run on ==")
    model = ScriptedProvider([reply("The parcel was lost, so I've refunded £45 on order 1045.")])
    with SQLiteStore(database) as store:
        agent = support_agent(model, store)
        checkpoint = agent.load_checkpoint(run_id)
        keys = [call.key for call in checkpoint.pending]
        print(f"loaded: {checkpoint.turns} model calls so far, waiting on {keys}")

        # Answers naming anything but the waiting calls are refused before anything runs.
        try:
            agent.resume(checkpoint, decisions={"refund_2": True})
        except ValueError as exc:
            print(f"wrong answers -> ValueError: {exc}")

        # A person approves the refund, and the warehouse sends its answer.
        decisions, results = {}, {}
        for call in checkpoint.pending:
            if call.kind == "approval":
                decisions[call.key] = True
            else:  # "deferred"
                results[call.key] = "Yes, the courier lost it."
        done = agent.resume(checkpoint, decisions=decisions, results=results)

        print(f"answer: {done.output}")
        print(f"the same run: {done.run_id == run_id}, {done.trajectory.steps} model calls in all")
        # The approved refund was checked again before it ran, the warehouse's answer too.
        print("verdicts:")
        for verdict in done.decisions:
            approved = f" (approved: {verdict.approved})" if verdict.approved is not None else ""
            print(f"  {verdict.phase:6} {verdict.tool_name:13} {verdict.outcome}{approved}")
        sent = [result.content for result in model.requests[0].messages[-1].tool_results]
        print(f"the model was sent: {sent}")
        print(f"kept in the database once it finished: {store.keys()}")

        # A checkpoint is taken up once: the same state again is refused.
        try:
            agent.resume(checkpoint, decisions=decisions, results=results)
        except ValueError as exc:
            reason = str(exc).replace(run_id, "<run id>").split(" (")[0]
            print(f"the same checkpoint again -> ValueError: {reason}")


def a_session(database: Path) -> None:
    """A session in the store holds its paused run until it is carried on."""
    print("\n== 3. A session holds its paused run ==")
    model = ScriptedProvider(
        [tool_calls(call_tool("refund", {"order_id": "1046", "amount": 20.0}, id="refund_9"))]
    )
    with SQLiteStore(database) as store:
        session = support_agent(model, store).session(store=store, key="sessions/alice")
        print(f"stopped: {session.run('Please refund order 1046.').stop_reason}")
        print(f"the session waits on: {[call.key for call in session.pending]}")

    # Later, in another process: the session is opened, paused run and all.
    model = ScriptedProvider([reply("Order 1046 is refunded.")])
    with SQLiteStore(database) as store:
        later = Session.open(store, "sessions/alice", support_agent(model, store))
        try:
            later.run("Is anyone there?")
        except SessionBusyError:
            print("new input while it waits -> SessionBusyError")
        done = later.resume(decisions={call.key: True for call in later.pending})
        print(f"answer: {done.output}")
        print(f"waiting now: {later.pending}, messages: {len(later.messages)}")
        print(f"kept in the database: {store.keys()}")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        database = Path(folder) / "support.db"
        run_id = first_process(database)
        second_process(database, run_id)
        a_session(database)
