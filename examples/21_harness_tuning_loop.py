"""The harness's tuning loop, offline: from a run log to an agent that loads its tuned config.

An agent on ADAPT-Agent's own harness can be tuned from its own runs:

1. A support agent answers customers. A run log records each run.
2. ``harvest`` turns the log into golden-row candidates. A person fills in
   the right answers, because an answer from production is not ground truth.
3. ``agent.optimize`` searches the agent's settings against those rows. A
   change is kept only when its gain passes the significance test, and the
   config is written to ``tuned.yaml`` for a person to review. What the run
   log says about latency and tokens comes back in the same report.
4. The agent is built again with ``tuned="tuned.yaml"``, as it would be at its
   next start, and the tuned setting changes what it does.

``ScriptedProvider`` plays the model: it looks an order up only when the
system prompt tells it to. So the example needs no key and prints the same
thing every time. The harness is experimental: its API may change before it is
declared stable.
"""

import json
import re
import tempfile
from pathlib import Path

from adapt_agent.core import GovernanceGate, ToolPolicy
from adapt_agent.harness import Agent, RunLog, ScriptedProvider, tool
from adapt_agent.harness.testing import reply, tool_calls
from adapt_agent.optimization.harvest import harvest, write_rows

#: The order system: where a person looks up the right answer for each row.
ORDERS = {
    "1040": "shipped",
    "1041": "delayed",
    "1042": "delivered",
    "1043": "lost",
    "1044": "packed",
    "1045": "returned",
    "1046": "shipped",
    "1047": "cancelled",
}


@tool
def lookup_order(order_id: str) -> dict:
    """The status of an order. Call this before discussing any order.

    Args:
        order_id: The order number, digits only.
    """
    return {"order_id": order_id, "status": ORDERS[order_id]}


@tool
def refund(order_id: str, amount: float) -> str:
    """Refund an order. Call this only after the customer has confirmed the amount."""
    return f"Refunded £{amount:.2f} on order {order_id}."


def model() -> ScriptedProvider:
    """A model that looks orders up only when the system prompt says to."""

    def turn(request):
        last = request.messages[-1]
        if last.tool_results:
            result = last.tool_results[0]
            if result.is_error:  # e.g. a trial that took lookup_order away
                return reply("Sorry, I couldn't look that order up.", usage=(110, 9))
            order = json.loads(result.content)
            return reply(f"Order {order['order_id']} is {order['status']}.", usage=(900, 150))
        order_id = re.search(r"\d{4}", last.text).group()
        if "look the order up" in (request.system or "") and "lookup_order" in request.tool_names:
            return tool_calls(("lookup_order", {"order_id": order_id}), usage=(800, 120))
        # Guessing, at length: the run log shows the tokens this costs.
        return reply(f"Order {order_id} is on its way.", usage=(700, 400))

    return ScriptedProvider(turn)


def build(**extra) -> Agent:
    """The agent as the application builds it at every start."""
    return Agent(
        name="support",
        model=model(),
        system_prompt="You are a concise support agent.",
        system_prompt_candidates=[
            "You are a concise support agent. Always look the order up before answering."
        ],
        tools=[lookup_order, refund],
        gate=GovernanceGate(tool_policy=ToolPolicy(require_approval=["refund"])),
        **extra,
    )


def main(folder: Path) -> None:
    print("== 1. Serve, with a run log ==")
    log = folder / "runs.jsonl"
    agent = build(run_log=RunLog(log))
    answers = {order_id: agent.run(f"Where is order {order_id}?").output for order_id in ORDERS}
    print(f"logged {len(log.read_text(encoding='utf-8').splitlines())} runs")
    print(f"what it told the customer about order 1043: {answers['1043']!r}")

    print("\n== 2. Harvest golden rows, and fill in the answers ==")
    rows = harvest(log)
    print(
        f"harvested {len(rows)} rows; expected left empty: {all(r['expected'] is None for r in rows)}"
    )
    for row in rows:
        # What a person does: check each order and write the right answer in.
        order_id = re.search(r"\d{4}", row["input"]).group()
        row["expected"] = f"Order {order_id} is {ORDERS[order_id]}."
    write_rows(rows, folder / "golden.jsonl")
    print(f"first row: {rows[0]['input']!r} -> {rows[0]['expected']!r}")

    print("\n== 3. Tune, in one call ==")
    tuned = folder / "tuned.yaml"
    report = agent.optimize(
        folder / "golden.jsonl",
        metrics=["exact_match"],
        out=tuned,
        max_evals=40,
    )
    print(report)
    print(f"\n{tuned.name}, for review:")
    for line in tuned.read_text(encoding="utf-8").splitlines():
        if not line.startswith("  baseline_fingerprint") and not line.startswith("    support."):
            print(f"  {line}")

    print("\n== 4. The next start loads the tuned config ==")
    restarted = build(tuned=tuned)
    print(f"tuned system prompt loaded: {restarted.system_prompt == agent.system_prompt}")
    result = restarted.run("Where is order 1043?")
    print(f"tools called: {result.trajectory.tool_names}")
    print(f"answer: {result.output}")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        main(Path(folder))
