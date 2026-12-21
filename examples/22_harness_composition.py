"""Three harness agents run as one: one trace, one budget, and a handoff a policy denies.

A support desk of three agents, put together with ``handoff``: ``triage``
reads the customer's message and passes it on, ``orders`` checks the order,
and ``refunds`` pays the money back. Refunds takes a case only from the orders
desk, once the order has been checked, so triage's gate denies
``transfer_to_refunds``. A handoff is a tool call, so the gate sees it like
any other: the denied transfer is refused, shows in the verdicts and the
trajectory, and triage carries on and hands the case to orders instead.

The three runs are governed and measured as one: every step passes its own
agent's gate under its own name, they share one budget, and an observer
records one trace with each agent's run under it.

``ScriptedProvider`` plays each model, so the example needs no key and prints
the same thing every time. The harness is experimental: its API may change
before it is declared stable.
"""

from datetime import datetime

from adapt_agent.core import GovernanceGate, ToolPolicy
from adapt_agent.harness import Agent, Budget, ScriptedProvider, handoff, tool
from adapt_agent.harness.testing import call_tool, reply, tool_calls
from adapt_agent.observability import AgentObserver

ORDERS = {"1045": {"status": "lost in transit", "total": 45.0}}


@tool
def lookup_order(order_id: str) -> dict:
    """The status and total of an order."""
    return {"order_id": order_id, **ORDERS[order_id]}


@tool
def refund(order_id: str, amount: float) -> str:
    """Refund an order."""
    return f"Refunded £{amount:.2f} on order {order_id}."


def desk(budget: Budget, observer: AgentObserver | None = None):
    """The three agents and the handoff that runs them, each model scripted afresh."""
    triage = Agent(
        name="triage",
        model=ScriptedProvider(
            [
                # Straight to refunds: the policy below refuses this.
                tool_calls(call_tool("transfer_to_refunds"), usage=(300, 20)),
                # Told it was refused, the model carries on and picks orders.
                tool_calls(
                    call_tool("transfer_to_orders"),
                    text="The order needs checking first.",
                    usage=(380, 15),
                ),
            ]
        ),
        system_prompt="Route the customer to the right desk.",
        # Triage's own gate: refunds takes a case only from the orders desk.
        gate=GovernanceGate(tool_policy=ToolPolicy(deny=["transfer_to_refunds"])),
    )
    orders = Agent(
        name="orders",
        model=ScriptedProvider(
            [
                tool_calls(("lookup_order", {"order_id": "1045"}), usage=(420, 18)),
                tool_calls(
                    call_tool("transfer_to_refunds"),
                    text="Order 1045 was lost in transit; £45 is due.",
                    usage=(500, 22),
                ),
            ]
        ),
        system_prompt="Check the order, then pass a refund case to refunds.",
        tools=[lookup_order],
    )
    refunds = Agent(
        name="refunds",
        model=ScriptedProvider(
            [
                tool_calls(("refund", {"order_id": "1045", "amount": 45.0}), usage=(560, 20)),
                reply("I've refunded £45 on order 1045.", usage=(620, 24)),
            ]
        ),
        system_prompt="Refund orders the orders desk has checked.",
        tools=[refund],
    )
    # max_handoffs=2 lets orders hand the case on once triage has handed it over.
    return handoff(
        triage,
        to=[orders, refunds],
        max_handoffs=2,
        name="desk",
        budget=budget,
        observer=observer,
    )


def print_trace(observer: AgentObserver, trace_id: str) -> None:
    """Print a composition's trace as a tree, from the observer's in-memory records.

    Each agent's run is a ``harness.run`` trace, which the OpenTelemetry bridge
    exports as an ``invoke_agent`` span; its model calls and tool calls are
    ``chat`` and ``execute_tool`` spans, logged on it as events.
    """
    traces = observer.get_traces()
    root = next(t for t in traces if t["trace_id"] == trace_id)
    print(f"{root['operation']} {root['agent_id']} ({root['status']})")

    # Each step's trace, and the composition's own events (its handoffs), in time order.
    when = datetime.fromisoformat
    items = [(when(t["start_time"]), 1, t) for t in traces if t["parent_id"] == trace_id]
    items += [(when(e["timestamp"]), 0, e) for e in root["events"]]
    items.sort(key=lambda item: item[:2])
    for i, (_, _, item) in enumerate(items):
        last = i == len(items) - 1
        branch, indent = ("`-- ", "    ") if last else ("|-- ", "|   ")
        if "trace_id" not in item:
            print(f"{branch}{item['event_type']}: {item['description']}")
            continue
        print(f"{branch}invoke_agent {item['agent_id']} ({item['status']})")
        spans = [e for e in item["events"] if e["event_type"] in ("model_call", "tool_decision")]
        for j, event in enumerate(spans):
            twig = "`-- " if j == len(spans) - 1 else "|-- "
            if event["event_type"] == "model_call":
                tokens = event["metadata"]["input_tokens"] + event["metadata"]["output_tokens"]
                print(f"{indent}{twig}chat {event['description'].split(':')[0]} ({tokens} tokens)")
            else:
                name, verdict = event["description"].split(": ")
                print(f"{indent}{twig}execute_tool {name:20} {verdict}")


def main() -> None:
    observer = AgentObserver()
    limit = Budget(tokens=5_000)
    composition = desk(limit, observer)
    result = composition.run("My parcel for order 1045 never came. Can I have my money back?")

    print("== 1. Three agents, one run ==")
    print(f"answer: {result.output}")
    print(f"steps: {[(step.agent, step.stop_reason) for step in result.steps]}")

    print("\n== 2. A handoff the policy denies ==")
    print("verdicts, each under the name of the agent whose gate gave it:")
    for verdict in result.decisions:
        threats = f"  {list(verdict.threats)}" if verdict.threats else ""
        print(
            f"  {verdict.decision.agent_id:8} {verdict.phase:6} {verdict.tool_name:20} "
            f"{verdict.outcome}{threats}"
        )
    print(f"trajectory: {result.trajectory.tool_names}")
    triage_model = composition.first.provider
    refused = triage_model.requests[1].messages[-1].tool_results[0]
    print(f"triage was told: {refused.content}")

    print("\n== 3. One trace ==")
    print_trace(observer, result.run_id)

    print("\n== 4. One budget ==")
    calls = result.usage.calls
    print(f"spent {result.usage.total_tokens:,} of {limit.tokens:,} tokens in {calls} model calls")
    for step in result.steps:
        print(f"  {step.agent:8} {step.usage.total_tokens:,} tokens")
    # The same desk with a budget its three agents cannot finish within: the
    # limit covers every step, so it stops the run part-way through orders.
    tight = Budget(tokens=1_000)
    stopped = desk(tight).run("My parcel for order 1045 never came. Can I have my money back?")
    print(f"with a budget of {tight.tokens:,} tokens: stopped by {stopped.stop_reason!r}")
    print(f"  steps run: {[(step.agent, step.stop_reason) for step in stopped.steps]}")
    # A model call is never cut off part-way, so the one that reached the limit counts in full.
    print(f"  spent {stopped.usage.total_tokens:,} tokens, the last call's included")


if __name__ == "__main__":
    main()
