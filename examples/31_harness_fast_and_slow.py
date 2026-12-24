"""Fast and slow thinking: a small model for the easy requests, offline.

A help desk for a library answers with a large model. A decision model, which
picks from given options in a fraction of the time, sends each easy request to
a smaller one:

- a route for each request, the agent's own model being the choice whenever the
  decision model is not sure;
- a struggling light run, which moves up to the agent's own model;
- a question about each tool call, whose answer can hold it for a person;
- an outage of the decision model, which changes nothing but the price;
- a search for the setting that costs least, whose answers are as good.

Run it as it is and scripts play every model, at made-up prices::

    python examples/31_harness_fast_and_slow.py

With the ``system-one`` extra and TYPESAFE_API_KEY set, the real System One
makes the routing decisions, and the scripts still play the other models::

    python examples/31_harness_fast_and_slow.py --system-one

The harness is experimental: its API may change before it is declared stable.
"""

import argparse

from adapt_agent.harness import (
    Agent,
    Ask,
    ChoiceAnswer,
    DecisionModel,
    Route,
    Router,
    RoutingDecision,
    RunResult,
    ScriptedDecisions,
    ScriptedProvider,
    SystemOne,
    tool,
)
from adapt_agent.harness.testing import call_tool, reply, tool_calls
from adapt_agent.optimization.pricing import set_model_prices

SHELVES = range(1, 33)
EASY = {
    "When do you open?": "We open at 9.",
    "Is there wifi?": "Yes, in every room.",
    "Can I renew online?": "Yes, up to twice.",
    "Where do I return books?": "At the desk by the door.",
} | {f"Where is shelf {n}?": f"On floor {n // 10}." for n in SHELVES}
HARD = {
    "Compare the two tax guides for a sole trader.": "The second covers sole traders in depth.",
    "Which edition should I cite for a 1998 case?": "The 1997 edition: the next came out in 1999.",
    "Plan a term's reading on the Hanse.": "Start with trade, then law, then decline.",
    "Is this will valid in Scotland?": "Not as it stands: it needs a witness.",
} | {
    f"What on shelf {n} suits a beginner?": f"Book {n * 7 % 40}, for its glossary." for n in SHELVES
}
ANSWERS = EASY | HARD
# Seventy-two questions can show that a cheaper setting loses less than one answer in ten.
GOLDEN = [{"inputs": question, "expected": answer} for question, answer in ANSWERS.items()]


@tool
def write_off_fine(member: str) -> str:
    """Write off a member's fine."""
    return "written off"


@tool
def renew_loan(barcode: str) -> str:
    """Renew a loan."""
    raise LookupError("no loan has that barcode")


def help_desk(request):
    """Plays both models: the small one knows only the easy answers."""
    question = request.messages[0].text
    model = request.settings.get("model", "large")
    if question.startswith("Renew") and model == "small":
        return tool_calls(call_tool("renew_loan", {"barcode": "?"}), usage=(700, 20))
    if question.startswith("Write off") and not request.messages[-1].tool_results:
        return tool_calls(call_tool("write_off_fine", {"member": "ines"}), usage=(700, 20))
    if model == "small" and question not in EASY:
        return reply("Please ask at the desk.", usage=(700, 40))
    otherwise = "I couldn't do that from here. Please bring your card to the desk."
    return reply(ANSWERS.get(question, otherwise), usage=(700, 40))


def decide(request):
    """Plays the decision model, which is less sure when it is wrong."""
    if "ask" in request.questions:
        return 0.92 if request.state["tool"] == "write_off_fine" else 0.05
    question = request.state
    if question in EASY or question.startswith("Renew"):
        return ChoiceAnswer("simple", 0.66)
    return ChoiceAnswer("simple", 0.55) if question in ANSWERS else ChoiceAnswer("default", 0.9)


def desk(decisions: DecisionModel, *, min_confidence: float = 0.6) -> Agent:
    simple = Route("simple", "Opening hours, renewals and other everyday questions.", model="small")
    return Agent(
        name="desk",
        model=ScriptedProvider(help_desk, model="large"),
        tools=[write_off_fine, renew_loan],
        router=Router(decisions, [simple], min_confidence=min_confidence),
        ask=Ask(decisions, "Would this call be hard to undo?", name="hard_to_undo"),
    )


def describe(decision: RoutingDecision) -> str:
    why = f" ({decision.reason})" if decision.reason else ""
    if decision.point == "ask" and decision.probabilities:
        return f"ask {decision.tool}: {decision.probabilities['yes']:.0%} likely{why}"
    sure = "" if decision.confidence is None else f", confidence {decision.confidence:.2f}"
    return f"{decision.point}: {decision.route}{sure}{why}"


def show(result: RunResult) -> None:
    """Print a run's decisions, and what it said and cost."""
    for decision in result.routing:
        print(f"  {describe(decision)}")
    cost = "unknown" if result.cost_usd is None else f"${result.cost_usd:.6f}"
    print(f"  {result.model} says: {result.output}  [{cost}]")


def tune() -> None:
    """Start too careful, and let the optimiser find what the routes can bear."""
    agent = desk(ScriptedDecisions(decide, usage=(60, 1)), min_confidence=0.9)
    report = agent.optimize(GOLDEN, metrics=["exact_match"], objective="cost", margin=0.1)
    result = report.result
    print(f"  score: {result.baseline_score:.2f} -> {result.best_score:.2f}")
    print(f"  shown to hold within {result.margin} (p={result.p_value:.3f}, {result.n_rows} rows)")
    print(f"  cost per run: ${result.baseline_cost:.6f} -> ${result.best_cost:.6f}")
    print(f"  kept: {result.best_config}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Routing on ADAPT-Agent's harness")
    parser.add_argument("--system-one", action="store_true", help="ask the real System One")
    live = parser.parse_args().system_one
    # USD per million input and output tokens, made up for this example.
    set_model_prices({"large": (5, 25), "small": (0.5, 2.5), "scripted-decisions": (0.1, 0.1)})
    decisions = SystemOne() if live else ScriptedDecisions(decide, usage=(60, 1))
    agent = desk(decisions)

    print("== 1. An easy request, and a hard one")
    for question in ("When do you open?", "Is this will valid in Scotland?"):
        show(agent.run(question))

    print("\n== 2. A light run that struggles moves up")
    show(agent.run("Renew my book, please."))

    print("\n== 3. A call that would be hard to undo needs a person, and nobody is there to ask")
    show(agent.run("Write off my fine."))

    print("\n== 4. The decision model is down")
    down = ScriptedDecisions(lambda request: ConnectionError("no route to host"))
    show(desk(down).run("When do you open?"))

    print("\n== 5. Tuned for cost")
    tune()


if __name__ == "__main__":
    main()
