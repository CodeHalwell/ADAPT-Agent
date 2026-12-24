"""The winner of a search on an agent that does not answer the same way twice.

The final verdict measures it afresh, which used to be taken as enough: the
p-value was not corrected for how many candidates the winner was chosen from.
New measurements take away the luck of the draw. The luck of the rows stays.
"""

from __future__ import annotations

import hashlib
import random
from collections.abc import Callable
from typing import Any

import pytest

from adapt_agent.optimization import (
    EvaluationHarness,
    Example,
    GoldenDataset,
    GridSearchOptimizer,
    OptimizableAgent,
    Parameter,
    ParameterKind,
)
from adapt_agent.optimization.metrics import exact_match

#: How often an answer comes out the other way round.
SLIP = 0.05


def unit(*parts: Any) -> float:
    return int(hashlib.sha256(repr(parts).encode()).hexdigest(), 16) / 2**256


def rows(n: int) -> GoldenDataset:
    return GoldenDataset([Example(inputs=f"q{i}", expected="yes") for i in range(n)])


def noisy_agent(
    suits: Callable[[str, str], bool], prompts: list[str], seed: int
) -> tuple[dict[str, str], OptimizableAgent]:
    """An agent right where its prompt ``suits`` the question, but for a slip."""
    state, rng = {"prompt": prompts[0]}, random.Random(seed)

    def answer(question: str) -> str:
        return "yes" if suits(state["prompt"], question) != (rng.random() < SLIP) else "no"

    prompt = Parameter(
        name="prompt",
        kind=ParameterKind.PROMPT,
        candidates=prompts,
        getter=lambda: state["prompt"],
        setter=lambda value: state.__setitem__("prompt", value),
    )
    return state, OptimizableAgent.from_callable(answer, parameters=[prompt])


def search(**options: Any) -> GridSearchOptimizer:
    return GridSearchOptimizer(EvaluationHarness(exact_match()), max_evals=30, **options)


def no_better(run: int) -> Callable[[str, str], bool]:
    """Every prompt suits a random 60% of the questions, each its own."""
    return lambda prompt, question: unit(run, prompt, question) < 0.6


@pytest.mark.slow
def test_the_best_of_twenty_that_are_no_better_is_not_an_improvement() -> None:
    """A prompt picked because it suits these questions suits them again.

    Uncorrected, about one run in four reported an improvement here.
    """
    runs, improved, noisy = 24, 0, 0
    for run in range(runs):
        prompts = [f"p{i}" for i in range(21)]
        state, agent = noisy_agent(no_better(run), prompts, seed=run)
        result = search().optimize(agent, rows(30))
        improved += result.improved
        noisy += result.nondeterministic
        if not result.improved:
            assert state["prompt"] == "p0"
        assert result.p_value is None or result.n_comparisons == 20
    assert noisy >= 20
    assert improved <= 2


def test_the_correction_can_be_switched_off() -> None:
    for run in range(24):
        prompts = [f"p{i}" for i in range(21)]
        state, agent = noisy_agent(no_better(run), prompts, seed=run)
        if search(correct_multiple_comparisons=False).optimize(agent, rows(30)).improved:
            assert state["prompt"] != "p0"
            return
    raise AssertionError("no lucky winner in 24 runs")


def test_a_real_gain_survives_the_correction() -> None:
    def suits(prompt: str, question: str) -> bool:
        return prompt == "better" or unit(prompt, question) < 0.5

    state, agent = noisy_agent(suits, ["p0", "p1", "p2", "better", "p4", "p5"], seed=5)
    result = search().optimize(agent, rows(40))
    assert result.nondeterministic is True and result.n_comparisons == 5
    assert result.improved and state["prompt"] == "better"
    assert any("best of 5 candidate" in note for note in result.recommendations)
