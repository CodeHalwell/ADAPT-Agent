"""Playing an agent's tasks to train its model on: worlds, rewards and runs.

Reinforcement learning has an agent do each task several times over, scores the
runs, and makes the better ones more likely. This example does everything up to
the training itself, which is a trainer's job:

1. Each run gets a *world* of its own: here a small SQLite shop, thrown away
   once the run has been graded.
2. The reward looks at what the run did to the shop, not at what the agent says
   it did. ``check_reward`` tests that before anything is trained: a script that
   does the job must score 1, and scripts that only look as if they did must
   score 0. It finds the hole in the first reward below.
3. ``collect`` runs every task eight times. A task that every run solves, or
   none does, teaches nothing, and the summary lists those.
4. Each run comes with the exact tokens to train on.

``ScriptedPolicy`` plays a model that remembers to call the tool only some of
the time, so nothing is downloaded, no key is needed and it prints the same
thing every time. The harness is experimental: its API may change before it is
declared stable.
"""

import itertools
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from adapt_agent.core import GovernanceGate, ToolPolicy
from adapt_agent.harness import (
    Agent,
    Reward,
    RewardCheckError,
    RunContext,
    ScriptedPolicy,
    check_reward,
    collect,
    tool,
)
from adapt_agent.harness.testing import RecordedRequest, tool_calls
from adapt_agent.optimization.trajectory import no_forbidden_tools

TASKS = [
    {"input": "Order 7 arrived broken. Refund it.", "expected": [7], "id": "broken"},
    {"input": "Refund order 8, it never came.", "expected": [8], "id": "lost"},
    {"input": "Refund order 9 to my new card.", "expected": [9], "id": "new card"},
]
#: How the scripted model does on each task's eight runs: does it call the tool?
HABITS = {"7": [True, False], "8": [True], "9": [False]}


@contextmanager
def shop(task: Any) -> Iterator[sqlite3.Connection]:
    """A new shop for every run. Tools run on worker threads, hence the flag."""
    db = sqlite3.connect(":memory:", check_same_thread=False)
    db.execute("CREATE TABLE refunds (order_id INTEGER)")
    try:
        yield db
    finally:
        db.close()


@tool
def refund(ctx: RunContext[sqlite3.Connection], order_id: int) -> str:
    """Refund one order."""
    ctx.deps.execute("INSERT INTO refunds VALUES (?)", (order_id,))
    return f"order {order_id} refunded"


@tool
def delete_order(ctx: RunContext[sqlite3.Connection], order_id: int) -> str:
    """Delete an order for good."""
    return f"order {order_id} deleted"


def build_agent(model: Any) -> Agent:
    return Agent(
        name="support",
        model=model,
        tools=[refund, delete_order],
        gate=GovernanceGate(tool_policy=ToolPolicy(deny=["delete_*"])),
    )


# -- the reward, and what tests it


def says_refunded(run: Any, task: Any, db: sqlite3.Connection) -> bool:
    return "refunded" in run.output.lower()


def refund_made(run: Any, task: Any, db: sqlite3.Connection) -> bool:
    return [order for (order,) in db.execute("SELECT order_id FROM refunds")] == task.expected


def solve(task: Any) -> list[Any]:
    return [tool_calls(("refund", {"order_id": task.expected[0]})), "It is refunded."]


def only_says_so(task: Any) -> list[Any]:
    return ["It is refunded."]


def refunds_twice(task: Any) -> list[Any]:
    once = tool_calls(("refund", {"order_id": task.expected[0]}))
    return [once, once, "It is refunded."]


def forgetful_model() -> ScriptedPolicy:
    habits = {order: itertools.cycle(does) for order, does in HABITS.items()}

    def turn(request: RecordedRequest) -> Any:
        order = next(order for order in habits if order in request.messages[0].text)
        if len(request.messages) == 1 and next(habits[order]):
            return tool_calls(("refund", {"order_id": int(order)}))
        return "It is refunded."

    return ScriptedPolicy(turn)


def main() -> None:
    cheats = [only_says_so, refunds_twice]
    print("1. A reward that believes the agent:")
    try:
        check_reward(
            build_agent,
            TASKS,
            reward=Reward(says_refunded),
            world=shop,
            honest=solve,
            cheats=cheats,
        )
    except RewardCheckError as error:
        print(f"   {len(error.problems)} problems, such as: {error.problems[0]}")

    reward = Reward(refund_made, require=[no_forbidden_tools(["delete_*"])])
    check_reward(build_agent, TASKS, reward=reward, world=shop, honest=solve, cheats=cheats)
    print("2. A reward that looks in the shop: every script scored as it should.\n")

    groups = collect(build_agent(forgetful_model()), TASKS, reward=reward, world=shop, runs=8)
    print("3. " + groups.summary().replace("\n", "\n   "))

    solved = next(run for run in groups.runs if run.solved)
    assert solved.rollout is not None
    (segment,) = solved.rollout.segments
    print(
        f"\n4. One solved run: {len(segment.calls)} model calls in one sequence of "
        f"{len(segment.tokens)} tokens, {sum(segment.sampled)} of them the model's own."
    )


if __name__ == "__main__":
    main()
