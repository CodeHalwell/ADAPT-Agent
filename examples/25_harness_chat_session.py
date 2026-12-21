"""A chat on the harness: streamed, remembered, and kept in a database.

A lab assistant holds a conversation over several messages:

1. **Streaming.** ``session.astream`` yields events as the run goes. Text is
   shown only once the gate has screened it.
2. **Sessions.** The conversation lives in an SQLite database under a key, so a
   new process opens it and carries on where the last one stopped.
3. **State.** ``session.state`` holds what your own code has established. Here
   a policy rule reads it, and refuses the solvent store until the chemist has
   signed in.
4. **Memory.** Notes the agent chose to keep are found again in a different
   conversation, but only for the same person.
5. **Forking.** A copy of the conversation tries another question without
   changing the original.

``ScriptedProvider`` plays the model, so the example needs no key, and the
database lives in a temporary folder. The harness is experimental: its API may
change before it is declared stable.
"""

import asyncio
import tempfile
from pathlib import Path

from adapt_agent.core import GovernanceGate, PolicyEnforcer
from adapt_agent.harness import (
    Agent,
    Memory,
    RunContext,
    RunFinished,
    ScriptedProvider,
    Session,
    SQLiteStore,
    TextEvent,
    ToolFinished,
    ToolStarted,
    tool,
)
from adapt_agent.harness.testing import reply, tool_calls

KEY_HOLDERS = {"priya"}


@tool
def sign_in(ctx: RunContext[str]) -> str:
    """Sign the chemist in to the solvent store."""
    ctx.state["signed_in"] = ctx.deps in KEY_HOLDERS
    return "signed in" if ctx.state["signed_in"] else "not a key holder"


@tool
def open_solvent_store(solvent: str) -> str:
    """Unlock the cupboard a solvent is kept in."""
    return f"the {solvent} cupboard is open for five minutes"


def signed_in_only() -> GovernanceGate:
    policy = PolicyEnforcer()
    policy.add_rule(
        "solvents_need_sign_in",
        "The solvent store opens only for a chemist who has signed in",
        "tool['name'] == 'open_solvent_store' and state['session_state']['signed_in'] != True",
        action="block",
    )
    return GovernanceGate(policy_enforcer=policy, agent_id="lab")


def lab_agent(model: ScriptedProvider, store: SQLiteStore) -> Agent:
    """The agent, built the same way in every process."""
    return Agent(
        name="lab",
        model=model,
        system_prompt="You are a concise lab assistant.",
        tools=[sign_in, open_solvent_store],
        context_providers=[Memory(store=store, scope=lambda ctx: ctx.deps)],
        gate=signed_in_only(),
    )


async def chat(session: Session, message: str, chemist: str) -> None:
    """Send one message and print the run's events as they arrive."""
    print(f"{chemist}: {message}")
    async for event in session.astream(message, deps=chemist):
        match event:
            case TextEvent():
                print(f"  lab: {event.text}")
            case ToolStarted():
                print(f"  [{event.call.name} started]")
            case ToolFinished(result=result) if result.is_error:
                print(f"  [{event.call.name} refused]")
            case RunFinished():
                print(f"  [{event.result.stop_reason}]")


async def first_process(store: SQLiteStore) -> None:
    print("== 1. A streamed chat, with a rule on the session's state ==")
    model = ScriptedProvider(
        [
            tool_calls(("open_solvent_store", {"solvent": "acetone"}), text="I'll open it."),
            tool_calls(("sign_in", {}), text="You need to be signed in first."),
            tool_calls(("open_solvent_store", {"solvent": "acetone"})),
            reply("The acetone cupboard is open for five minutes."),
            tool_calls(("remember", {"text": "Uses acetone for cleaning glassware."})),
            reply("I'll remember that."),
        ]
    )
    session = lab_agent(model, store).session(store=store, key="priya-monday")
    await chat(session, "Please open the acetone cupboard.", "priya")
    await chat(session, "I use acetone for cleaning glassware, by the way.", "priya")


async def second_process(store: SQLiteStore) -> None:
    print("\n== 2. Another process carries the conversation on ==")
    model = ScriptedProvider([reply("Acetone."), reply("Ethanol would do, but dries slower.")])
    session = Session.open(store, "priya-monday", lab_agent(model, store))
    print(f"opened with {len(session.messages)} messages, state {session.state}")
    await chat(session, "Which solvent did I ask for?", "priya")

    print("\n== 3. A fork asks something else ==")
    fork = session.fork()
    await chat(fork, "Could I use ethanol instead?", "priya")
    print(f"messages: {len(session.messages)} in the original, {len(fork.messages)} in the fork")


async def memory_across_conversations(store: SQLiteStore) -> None:
    print("\n== 4. Notes outlast the conversation, and stay with their owner ==")
    for chemist in ("priya", "tom"):
        model = ScriptedProvider([tool_calls(("recall", {"query": "acetone"})), reply("Done.")])
        result = await lab_agent(model, store).arun("What do I use acetone for?", deps=chemist)
        print(f"{chemist} recalls: {result.trajectory.tool_calls[0].result}")


async def main() -> None:
    with tempfile.TemporaryDirectory() as folder, SQLiteStore(Path(folder) / "lab.db") as store:
        await first_process(store)
        await second_process(store)
        await memory_across_conversations(store)


if __name__ == "__main__":
    asyncio.run(main())
