"""How often the optimisers' verdict is wrong, on made-up agents whose truth is known.

A verdict cannot be checked on a real agent, as nobody knows whether its new
prompt is better. Here each run makes an agent up: a table of which questions
each candidate answers rightly, and what that costs. The output is how often
``improved`` came back ``True``. Where no candidate is better, that has to stay
under ``alpha`` (5%). Where one is, it is the power of the test: how often that
one was applied, and beside it how often another was.

``docs/optimization.md`` quotes these figures::

    python scripts/verdict_error_rates.py                        # everything, 100 runs each
    python scripts/verdict_error_rates.py noisy cost --runs 300  # names that start so
    python scripts/verdict_error_rates.py --list

A run is seeded by its number, so the figures come out the same again. A part of
the runs can go to another process with ``--first``.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import math
import random
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from adapt_agent.optimization import (
    EvaluationHarness,
    Example,
    GoldenDataset,
    GridSearchOptimizer,
    OptimizableAgent,
    Parameter,
    ParameterKind,
)
from adapt_agent.optimization.metrics import Metric

#: ``answer(candidate, question, run)``: is it right? Candidate 0 is the untuned agent.
Answer = Callable[[int, int, int], bool]


def unit(*key: Any) -> float:
    """A number in [0, 1) that is always the same for ``key``."""
    return int.from_bytes(hashlib.sha256(repr(key).encode()).digest()[:8], "big") / 2**64


def nothing_better(candidate: int, question: int, run: int) -> bool:
    """Every candidate is right on a random 60% of the questions, each its own."""
    return unit(run, candidate, question) < 0.6


def one_better(place: int) -> Answer:
    """The candidate at ``place`` fixes half of what the untuned agent gets wrong."""

    def answer(candidate: int, question: int, run: int) -> bool:
        if candidate != place:
            return nothing_better(candidate, question, run)
        return nothing_better(0, question, run) or unit(run, "fixed", question) < 0.5

    return answer


def cheaper_but(breaks: float, fixes: float = 0.0) -> Answer:
    """The candidate turns ``breaks`` of the right answers wrong, and ``fixes`` of the wrong right."""

    def answer(candidate: int, question: int, run: int) -> bool:
        where = unit(run, question)
        if candidate == 0:
            return where >= fixes
        return not fixes <= where < fixes + breaks

    return answer


def a_tenth(candidate: int, question: int, run: int) -> float:
    return 1.0 if candidate == 0 else 0.1


def the_same(candidate: int, question: int, run: int) -> float:
    """What a run costs varies by 30%, and not with the candidate."""
    return 0.7 + 0.6 * unit(run, "cost", candidate, question)


@dataclass(frozen=True)
class Scenario:
    what: str
    rows: int
    candidates: int
    answer: Answer
    #: The candidate that is better than the untuned agent, if one is.
    better: int = 0
    #: How often an answer comes out the other way round.
    slip: float = 0.0
    cost: Callable[[int, int, int], float] | None = None
    options: dict[str, Any] = field(default_factory=dict)

    def winner(self, run: int) -> int:
        """Tune one made-up agent: the candidate that ``improved`` it, or 0 for none."""
        live, rng = {"candidate": 0}, random.Random(run)

        def agent(question: int) -> dict[str, Any]:
            chosen = live["candidate"]
            right = self.answer(chosen, question, run) != (rng.random() < self.slip)
            spent = self.cost(chosen, question, run) if self.cost else 0.0
            return {"right": right, "usage": {"cost_usd": spent}}

        knob = Parameter(
            name="candidate",
            kind=ParameterKind.HYPERPARAM,
            candidates=list(range(self.candidates + 1)),
            getter=lambda: live["candidate"],
            setter=lambda value: live.__setitem__("candidate", value),
        )
        harness = EvaluationHarness(Metric("right", lambda out, expected: float(out["right"])))
        search = GridSearchOptimizer(harness, max_evals=self.candidates + 1, **self.options)
        questions = GoldenDataset(Example(inputs=i, expected=True) for i in range(self.rows))
        tuned = OptimizableAgent.from_callable(agent, parameters=[knob])
        return live["candidate"] if search.optimize(tuned, questions).improved else 0


def for_cost(margin: float) -> dict[str, Any]:
    return {"objective": "cost", "margin": margin}


SCENARIOS = {
    "still-30x20": Scenario("no candidate is better", 30, 20, nothing_better),
    "noisy-30x5": Scenario("the same, and 5% of answers slip", 30, 5, nothing_better, slip=0.05),
    "noisy-30x20": Scenario("the same, of more candidates", 30, 20, nothing_better, slip=0.05),
    "noisy-60x20": Scenario("the same, on more rows", 60, 20, nothing_better, slip=0.05),
    "noisy-gain-60x5": Scenario("one is 20 points better", 60, 5, one_better(3), 3, slip=0.05),
    "gain-60x50": Scenario("one of fifty is 20 points better", 60, 50, one_better(25), 25),
    "gain-60x50-cv": Scenario(
        "the same, cross-validated", 60, 50, one_better(25), 25, options={"verify": "cv"}
    ),
    "cost-same-30x5": Scenario(
        "no candidate is cheaper", 30, 5, cheaper_but(0), cost=the_same, options=for_cost(0.5)
    ),
}
for margin, sizes in {0.02: (160, 300), 0.05: (100, 200), 0.1: (40, 100)}.items():
    for size in sizes:
        SCENARIOS[f"cost-loss-{margin:g}-{size}"] = Scenario(
            "cheaper, and loses exactly the margin",
            size,
            1,
            cheaper_but(margin),
            cost=a_tenth,
            options=for_cost(margin),
        )
        SCENARIOS[f"cost-hold-{margin:g}-{size}"] = Scenario(
            "cheaper and as good (breaks 2%, fixes 2%)",
            size,
            1,
            cheaper_but(0.02, fixes=0.02),
            better=1,
            cost=a_tenth,
            options=for_cost(margin),
        )


def interval(hits: int, runs: int) -> tuple[float, float]:
    """Wilson's 95% interval for a rate."""
    rate, z = hits / runs, 1.96
    middle = (rate + z * z / (2 * runs)) / (1 + z * z / runs)
    half = z * math.sqrt(rate * (1 - rate) / runs + (z / (2 * runs)) ** 2) / (1 + z * z / runs)
    return max(0.0, middle - half), min(1.0, middle + half)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("names", nargs="*", help="scenarios whose name starts so (default: all)")
    parser.add_argument("--runs", type=int, default=100, help="made-up agents per scenario")
    parser.add_argument("--first", type=int, default=0, help="number of the first run")
    parser.add_argument("--list", action="store_true", help="name the scenarios and stop")
    args = parser.parse_args(argv)
    chosen = [n for n in SCENARIOS if not args.names or n.startswith(tuple(args.names))]
    if not chosen or args.runs < 1:
        parser.error("no such scenario, or no runs")
    logging.disable(logging.CRITICAL)
    for name in chosen:
        scenario = SCENARIOS[name]
        if args.list:
            print(f"{name:22} {scenario.what}")
            continue
        winners = [scenario.winner(run) for run in range(args.first, args.first + args.runs)]
        found = sum(winner > 0 for winner in winners)
        hits = winners.count(scenario.better) if scenario.better else found
        low, high = interval(hits, args.runs)
        rate = f"{hits}/{args.runs} = {hits / args.runs:.1%} ({low:.1%} to {high:.1%})"
        other = f"; another one: {found - hits}" if found > hits else ""
        kind = "power" if scenario.better else "error"
        print(f"{name:22} {kind} {rate:36} {scenario.what}{other}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
