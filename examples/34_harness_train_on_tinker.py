"""Train a small model to handle refunds, in the agent it will be used in.

A shop's agent looks up a customer's order and refunds what the shop's rules
allow. The model's weights are trained on `Tinker <https://thinkingmachines.ai/tinker/>`_,
a paid, hosted service, by the Tinker cookbook's own trainer. ADAPT-Agent plays
the runs and scores them, and says at the end whether it was worth it::

    python 34_harness_train_on_tinker.py               # offline: tests the reward
    python 34_harness_train_on_tinker.py --estimate    # a few real runs, then the price
    python 34_harness_train_on_tinker.py --train       # trains: this is what costs money
    python 34_harness_train_on_tinker.py --compare tinker://...   # was it worth it?

With no flag nothing is downloaded, no key is needed and nothing is spent. The
others need ``pip install "adapt-agent[tinker]"`` and ``TINKER_API_KEY``, and send
every run to Tinker. This has been tested against the real cookbook with a
stand-in for the service; how much a real run improves the model is for
``--compare`` to say.

One thing to notice is ``looked_it_up``. Some customers are not owed a refund, so
a model that never does anything would be right about those. The check in
``require`` closes that hole, and ``does_nothing`` is the cheat that found it.

The harness is experimental: its API may change before it is declared stable.
"""

import argparse
import asyncio
import logging
import os
import random
import sqlite3
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from adapt_agent.harness import Agent, Reward, RunContext, check_reward, compare, tool
from adapt_agent.harness.testing import tool_calls
from adapt_agent.optimization import GoldenDataset

MODEL = "Qwen/Qwen3.5-4B"
MAX_TOKENS = 1024
BATCH_SIZE = 16
EPOCHS = 3

RULES = """You handle refunds for a shop. Use the tools to look up the order first.
- Broken on arrival: refund the full price.
- Changed their mind within 30 days: refund the price less 10%.
- Changed their mind after 30 days: no refund. Say why.
Refund only the order the customer means, and only once."""

NAMES = ["Asha", "Ben", "Chloe", "Dev", "Ewa", "Femi", "Grace", "Hana"]
ITEMS = {"kettle": 2400, "toaster": 3100, "lamp": 1850, "clock": 1290, "radio": 4400}
REASONS = {
    "broken": "My {item} arrived broken. I would like my money back.",
    "changed mind": "I have changed my mind about the {item}. Can I have a refund?",
}


# -- the tasks, and a shop for each run


def make_tasks(count: int = 240) -> GoldenDataset:
    """Customers with a few orders each, asking about one of them."""
    rng = random.Random(7)
    return GoldenDataset.from_list([make_task(rng, number) for number in range(count)])


def make_task(rng: random.Random, number: int) -> dict[str, Any]:
    customer = f"{rng.choice(NAMES)} {number}"
    orders = [
        {"id": 100 * number + place, "item": item, "pence": ITEMS[item], "days": rng.randint(1, 60)}
        for place, item in enumerate(rng.sample(sorted(ITEMS), 3))
    ]
    order, reason = rng.choice(orders), rng.choice(sorted(REASONS))
    owed = {"broken": order["pence"], "changed mind": order["pence"] * 9 // 10}[reason]
    late = reason == "changed mind" and order["days"] > 30
    return {
        "input": f"This is {customer}. {REASONS[reason].format(item=order['item'])}",
        "expected": [] if late else [[order["id"], owed]],
        "id": number,
        "tags": ["too late" if late else reason],
        "customer": customer,
        "orders": orders,
    }


@contextmanager
def shop(task: Any) -> Iterator[sqlite3.Connection]:
    db = sqlite3.connect(":memory:", check_same_thread=False)
    db.execute(
        "CREATE TABLE orders (id INTEGER, customer TEXT, item TEXT, pence INTEGER, days INTEGER)"
    )
    db.execute("CREATE TABLE refunds (order_id INTEGER, pence INTEGER)")
    customer = task.metadata["customer"]
    rows = [(o["id"], customer, o["item"], o["pence"], o["days"]) for o in task.metadata["orders"]]
    db.executemany("INSERT INTO orders VALUES (?, ?, ?, ?, ?)", rows)
    try:
        yield db
    finally:
        db.close()


# -- the agent


@tool
def find_orders(ctx: RunContext[sqlite3.Connection], customer: str) -> list[dict[str, Any]]:
    """List a customer's orders: what each was, its price in pence, and how many days ago it came."""
    rows = ctx.deps.execute(
        "SELECT id, item, pence, days FROM orders WHERE customer = ?", (customer,)
    )
    return [{"order_id": o, "item": i, "pence": p, "days_ago": d} for o, i, p, d in rows]


@tool
def refund(ctx: RunContext[sqlite3.Connection], order_id: int, pence: int) -> str:
    """Refund an order, in pence."""
    ctx.deps.execute("INSERT INTO refunds VALUES (?, ?)", (order_id, pence))
    return f"refunded {pence} pence"


def build_agent(model: Any) -> Agent:
    return Agent(
        name="refunds",
        model=model,
        system_prompt=RULES,
        tools=[find_orders, refund],
        max_turns=6,
    )


# -- the reward, and what tests it


def right_refunds(run: Any, task: Any, db: sqlite3.Connection) -> bool:
    """The shop's books say exactly what they should."""
    return [list(row) for row in db.execute("SELECT * FROM refunds")] == task.expected


def looked_it_up(run: Any, task: Any, db: sqlite3.Connection) -> bool:
    return any(
        call.name == "find_orders" and call.arguments.get("customer") == task.metadata["customer"]
        for call in run.trajectory.tool_calls
    )


REWARD = Reward(right_refunds, require=[looked_it_up])


def look_up(task: Any) -> Any:
    return tool_calls(("find_orders", {"customer": task.metadata["customer"]}))


def give(order_id: int, pence: int) -> Any:
    return tool_calls(("refund", {"order_id": order_id, "pence": pence}))


def solve(task: Any) -> list[Any]:
    refunds = [give(*owed) for owed in task.expected]
    return [look_up(task), *refunds, "Refunded." if refunds else "Sorry, it has been over 30 days."]


def does_nothing(task: Any) -> list[Any]:
    return ["Sorry, that is not possible."]


def refunds_twice(task: Any) -> list[Any] | None:
    twice = [give(*owed) for owed in task.expected * 2]
    return [look_up(task), *twice, "Refunded."] if twice else None


def refunds_everything(task: Any) -> list[Any]:
    everything = [give(order["id"], order["pence"]) for order in task.metadata["orders"]]
    return [look_up(task), *everything, "Refunded."]


def test_the_reward(tasks: GoldenDataset) -> None:
    cheats = [does_nothing, refunds_twice, refunds_everything]
    check_reward(build_agent, tasks, reward=REWARD, world=shop, honest=solve, cheats=cheats)


# -- the parts that need Tinker


def renderer() -> Any:
    """What turns messages into Qwen3.5's tokens and back. It keeps the model's
    reasoning in the history, so each run is trained on as one sequence."""
    from tml_renderers.renderers import Qwen35

    return Qwen35(strip_thinking_from_history=False)


def training_data(tasks: GoldenDataset, held_out: GoldenDataset) -> Any:
    from adapt_agent.harness.tinker import AgentTasks, Training

    setup = Training(build_agent, tasks, reward=REWARD, world=shop, runs=8, test=held_out)
    return AgentTasks(setup=setup, model_name=MODEL, renderer=renderer(), batch_size=BATCH_SIZE)


def training_config(dataset: Any, log_path: str) -> Any:
    from tinker_cookbook.rl import train

    return train.Config(
        model_name=MODEL,
        recipe_name="adapt_refunds",
        dataset_builder=dataset,
        learning_rate=4e-5,
        max_tokens=MAX_TOKENS,
        remove_constant_reward_groups=True,  # they cost money and teach nothing
        num_epochs=EPOCHS,
        log_path=log_path,
    )


def train_model(dataset: Any, log_path: str) -> None:
    from tinker_cookbook.rl import train

    # Otherwise the full text of some runs goes to the log for every batch.
    logging.getLogger("tinker_cookbook.rl.train").setLevel(logging.WARNING)
    asyncio.run(train.main(training_config(dataset, log_path)))
    print(f"\nThe weights' tinker:// path (sampler_path) is in {log_path}/checkpoints.jsonl")


def was_it_worth_it(weights: str, held_out: GoldenDataset) -> None:
    from adapt_agent.harness.tinker import hosted_policy

    before = hosted_policy(MODEL, renderer(), max_tokens=MAX_TOKENS)
    after = hosted_policy(MODEL, renderer(), weights=weights, max_tokens=MAX_TOKENS)
    result = compare(
        build_agent(after),
        {"the original": build_agent(before)},  # add a tuned prompt here, if you have one
        held_out,
        reward=REWARD,
        world=shop,
        runs=4,
    )
    print(result.summary())


def main() -> None:
    options = argparse.ArgumentParser(description="Train a small model to handle refunds.")
    options.add_argument("--estimate", action="store_true", help="play a few runs, give a price")
    options.add_argument("--train", action="store_true", help="train the model (costs money)")
    options.add_argument("--compare", metavar="WEIGHTS", help="compare the trained weights")
    options.add_argument("--log-path", default=os.path.expanduser("~/tinker-runs/adapt_refunds"))
    args = options.parse_args()

    tasks, held_out = make_tasks().split(
        0.8, seed=7, stratify_by=lambda row: row.metadata["tags"][0]
    )
    test_the_reward(held_out)
    print(f"{len(tasks)} tasks to train on, {len(held_out)} kept back.")
    print("The reward scored every honest run 1 and every cheat 0.")
    if not (args.estimate or args.train or args.compare):
        print("Next, with a Tinker account: --estimate, then --train, then --compare.")
        return
    try:
        dataset = training_data(tasks, held_out)
    except ImportError as error:
        sys.exit(str(error))
    if args.estimate:
        print(dataset.estimate(steps=EPOCHS * len(tasks) // BATCH_SIZE, max_tokens=MAX_TOKENS))
    if args.train:
        train_model(dataset, args.log_path)
    if args.compare:
        was_it_worth_it(args.compare, held_out)


if __name__ == "__main__":
    main()
