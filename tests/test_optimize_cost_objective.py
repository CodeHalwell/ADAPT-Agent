"""``objective="cost"``: a cheaper configuration, whose score holds.

A candidate is kept only when its runs cost less than the best so far's on the
same rows, and the paired test shows its score is not worse than the untuned
agent's by more than ``margin``. Everything is offline: an agent here is a
table of what each model answers and costs.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pytest

from adapt_agent.optimization.dataset import Example, GoldenDataset
from adapt_agent.optimization.evaluation import EvaluationHarness
from adapt_agent.optimization.metrics import Metric
from adapt_agent.optimization.optimizers import (
    CoordinateAscentOptimizer,
    EvolutionaryOptimizer,
    GridSearchOptimizer,
    Optimizer,
    PipelineOptimizer,
    cost_pair,
    make_default_optimizer,
)
from adapt_agent.optimization.parameters import Parameter, ParameterKind
from adapt_agent.optimization.significance import compare_rows
from adapt_agent.optimization.target import OptimizableAgent

#: What a run on each model costs, in USD.
COSTS = {"big": 0.010, "mid": 0.006, "small": 0.001, "huge": 0.050}


def rows(n: int, start: int = 0) -> GoldenDataset:
    return GoldenDataset(
        [Example(inputs=f"q{i}", expected=f"a{i}") for i in range(start, start + n)]
    )


def agent_on(
    models: list[str],
    *,
    wrong: Mapping[str, set[int]] | None = None,
    cost: Callable[[str, int], float | None] | None = None,
    knobs: Mapping[str, list[Any]] | None = None,
) -> tuple[OptimizableAgent, dict[str, Any], list[str]]:
    """An agent with a ``model`` knob, wrong on the rows ``wrong`` names."""
    state: dict[str, Any] = {"model": "big"}
    asked: list[str] = []
    spaces: dict[str, list[Any]] = {"model": models, **(knobs or {})}
    for name in spaces:
        state.setdefault(name, 0)

    def run(question: str) -> dict[str, Any]:
        row, model = int(question[1:]), state["model"]
        asked.append(model)
        answer = "wrong" if row in (wrong or {}).get(model, set()) else f"a{row}"
        spent = COSTS[model] if cost is None else cost(model, row)
        usage = {"input_tokens": 10} if spent is None else {"cost_usd": spent}
        return {"output": answer, "usage": usage}

    def knob(name: str) -> Parameter:
        return Parameter(
            name,
            ParameterKind.MODEL if name == "model" else ParameterKind.HYPERPARAM,
            getter=lambda: state[name],
            setter=lambda value: state.__setitem__(name, value),
            candidates=spaces[name],
        )

    return OptimizableAgent.from_callable(run, parameters=[knob(n) for n in spaces]), state, asked


def right(output: Any, expected: Any, example: Any = None) -> float:
    return float(output["output"] == expected)


HARNESS = EvaluationHarness(Metric("right", right))


def search(kind: type[Optimizer] = GridSearchOptimizer, **kw: Any) -> Optimizer:
    kw.setdefault("objective", "cost")
    return kind(HARNESS, **kw)


def test_a_cheaper_model_that_answers_as_well_is_applied() -> None:
    agent, state, _ = agent_on(["big", "small"])
    result = search().optimize(agent, rows(8))
    assert result.improved and result.significant
    assert state["model"] == "small" and result.best_config == {"model": "small"}
    assert (result.baseline_cost, result.best_cost) == (0.010, 0.001)
    assert (result.objective, result.margin, result.min_detectable_effect) == ("cost", 0.02, None)
    assert "cost=$0.01 -> $0.001 (-90%)" in str(result)
    record = result.to_dict()
    assert (record["objective"], record["best_cost"]) == ("cost", 0.001)
    tried = {trial.config.get("model"): trial.cost_usd for trial in result.history}
    assert tried["small"] == 0.001 and tried["big"] == 0.010


def test_a_score_search_would_not_take_it_and_says_nothing_of_cost() -> None:
    agent, state, _ = agent_on(["big", "small"])
    result = search(objective="score").optimize(agent, rows(8))
    assert not result.improved and state["model"] == "big"
    assert result.baseline_cost is None and result.margin is None
    assert "objective" not in result.to_dict() and "cost=" not in str(result)


@pytest.mark.parametrize("n_wrong", [1, 4])
def test_a_cheaper_model_that_answers_worse_is_not_applied(n_wrong: int) -> None:
    agent, state, _ = agent_on(["big", "small"], wrong={"small": set(range(n_wrong))})
    result = search().optimize(agent, rows(10))
    assert state["model"] == "big" and not result.improved


def test_a_better_score_is_no_reason_to_pay_more() -> None:
    agent, state, _ = agent_on(["big", "huge"], wrong={"big": set(range(6))})
    result = search().optimize(agent, rows(10))
    assert not result.improved and state["model"] == "big"


def test_the_cheapest_of_those_whose_score_holds_wins() -> None:
    for kind in (GridSearchOptimizer, EvolutionaryOptimizer):
        agent, state, _ = agent_on(["big", "mid", "small", "huge"], wrong={"small": {0, 1, 2}})
        result = search(kind, max_evals=12).optimize(agent, rows(10))
        assert state["model"] == "mid", kind.__name__
        assert result.best_cost == pytest.approx(0.006)


def test_too_few_rows_prove_nothing() -> None:
    agent, state, _ = agent_on(["big", "small"])
    result = search(min_improvement=0.0).optimize(agent, rows(3))
    assert not result.improved


@pytest.mark.parametrize("options", [{}, {"verify": "cv", "cv_folds": 3}])
def test_too_few_rows_to_see_a_rare_loss_are_reported(options: dict[str, Any]) -> None:
    def notes(margin: float, objective: str = "cost") -> list[str]:
        agent, _, _ = agent_on(["big", "small"])
        optimizer = search(margin=margin, objective=objective, **options)
        found = optimizer.optimize(agent, rows(12)).recommendations
        return [note for note in found if note.startswith("Rare losses")]

    assert "About 149 rows are needed" in notes(0.02)[0]
    assert notes(0.25) == [], "0.75 ** 12 is below 0.05"
    assert notes(1.5) == [] and notes(0.02, "score") == []


def test_an_unknown_cost_is_refused_when_the_baseline_has_run() -> None:
    def cost(model: str, row: int) -> float | None:
        return None if row == 3 else 0.01

    for options in ({}, {"verify": "cv", "cv_folds": 2}):
        agent, _, asked = agent_on(["big", "small"], cost=cost)
        with pytest.raises(ValueError, match="1 of the baseline's 8 did not report one"):
            search(**options).optimize(agent, rows(8))
        assert set(asked) == {"big"}, "nothing was searched"


def test_a_candidate_whose_cost_is_unknown_is_never_the_cheaper_one() -> None:
    def cost(model: str, row: int) -> float | None:
        return None if (model, row) == ("mid", 2) else COSTS[model]

    agent, state, _ = agent_on(["big", "mid"], cost=cost)
    assert not search().optimize(agent, rows(8)).improved
    assert state["model"] == "big"

    agent, state, _ = agent_on(["big", "small", "mid"], cost=cost)
    assert search().optimize(agent, rows(8)).improved
    assert state["model"] == "small", "it did not displace one that is known to be cheaper"


# -- the final checks ----------------------------------------------------------------


def test_the_held_out_rows_must_agree() -> None:
    agent, state, _ = agent_on(["big", "small"])
    result = search().optimize(agent, rows(8), val_dataset=rows(8, start=20))
    assert state["model"] == "small"
    assert (result.validation_baseline_cost, result.validation_cost) == (0.010, 0.001)
    assert result.significance_basis == "held_out"

    agent, state, _ = agent_on(["big", "small"], wrong={"small": {20, 21, 22}})
    result = search().optimize(agent, rows(8), val_dataset=rows(8, start=20))
    assert state["model"] == "big"
    assert result.rejected_config == {"model": "small"}


def test_a_winner_that_costs_more_on_the_held_out_rows_is_not_applied() -> None:
    def cost(model: str, row: int) -> float:
        return 0.02 if model == "small" and row >= 20 else COSTS[model]

    agent, state, _ = agent_on(["big", "small"], cost=cost)
    result = search().optimize(agent, rows(8), val_dataset=rows(8, start=20))
    assert state["model"] == "big"
    assert result.rejected_reason == "not cheaper on the held-out set"


@pytest.mark.parametrize("options", [{}, {"repeats": 1}, {"detect_nondeterminism": False}])
def test_a_resumed_search_does_not_trust_what_a_winner_cost_before(
    tmp_path: Path, options: dict[str, Any]
) -> None:
    prices = {"big": 0.002, "small": 0.001}
    options = {**options, "checkpoint_path": tmp_path / "run.jsonl", "holdout_fraction": 0}

    target, state, _ = agent_on(["big", "small"], cost=lambda model, row: prices[model])
    assert search(**options).optimize(target, rows(200)).improved and state["model"] == "small"

    prices["small"] = 0.05
    target, state, asked = agent_on(["big", "small"], cost=lambda model, row: prices[model])
    result = search(**options).optimize(target, rows(200))
    assert not result.improved and state["model"] == "big"
    assert result.history[-1].cost_usd == pytest.approx(0.05)
    assert asked.count("small") == 200, "measured again, once"


def test_a_resumed_search_does_not_trust_what_a_folds_baseline_cost_before(tmp_path: Path) -> None:
    prices = {"big": 0.010, "mid": 0.006}
    options: dict[str, Any] = {"checkpoint_path": tmp_path / "run.jsonl", "verify": "cv"}

    target, state, _ = agent_on(["big", "mid"], cost=lambda model, row: prices[model])
    assert search(**options).optimize(target, rows(300)).improved and state["model"] == "mid"

    prices["big"] = 0.002
    target, state, _ = agent_on(["big", "mid"], cost=lambda model, row: prices[model])
    result = search(**options).optimize(target, rows(300))
    assert state["model"] == "big"
    assert result.validation_cost == pytest.approx(0.002), "no fold chose the dearer model"


def test_cross_validation_judges_the_cost_on_the_folds_left_out() -> None:
    agent, state, _ = agent_on(["big", "small"])
    result = search(verify="cv", cv_folds=3).optimize(agent, rows(12))
    assert state["model"] == "small"
    assert (result.validation_baseline_cost, result.validation_cost) == (
        pytest.approx(0.010),
        pytest.approx(0.001),
    )

    agent, state, _ = agent_on(["big", "small"], wrong={"small": {0, 5, 9}})
    result = search(verify="cv", cv_folds=3).optimize(agent, rows(12))
    assert state["model"] == "big"


# -- losses do not add up ---------------------------------------------------------------


def test_small_losses_do_not_add_up_from_one_stage_to_the_next() -> None:
    """Each of the two knobs saves money and loses 0.015: either is within the
    margin of 0.02, both are not, whichever stage tries the second."""
    state = {"first": 0, "second": 0}

    def run(question: str) -> dict[str, Any]:
        off = state["first"] + state["second"]
        return {"lost": 0.015 * off, "usage": {"cost_usd": 0.01 - 0.004 * off}}

    def knob(name: str, kind: ParameterKind) -> Parameter:
        return Parameter(
            name,
            kind,
            getter=lambda: state[name],
            setter=lambda value: state.__setitem__(name, value),
            candidates=[0, 1],
        )

    knobs = [knob("first", ParameterKind.HYPERPARAM), knob("second", ParameterKind.ROUTING)]
    agent = OptimizableAgent.from_callable(run, parameters=knobs)
    quality = Metric("quality", lambda output, expected, example=None: 1.0 - output["lost"])
    harness = EvaluationHarness(quality)
    stages = [
        CoordinateAscentOptimizer(harness, kinds=(kind,))
        for kind in (ParameterKind.HYPERPARAM, ParameterKind.ROUTING)
    ]
    result = PipelineOptimizer(harness, stages, objective="cost").optimize(agent, rows(10))
    assert state["first"] + state["second"] == 1
    assert result.best_cost == pytest.approx(0.006)


def test_the_default_optimizer_takes_the_objective() -> None:
    agent, state, _ = agent_on(["big", "small"], knobs={"temperature": [0, 1]})
    optimizer = make_default_optimizer(HARNESS, objective="cost", margin=0.05)
    result = optimizer.optimize(agent, rows(8))
    assert state["model"] == "small" and result.margin == 0.05


# -- the pieces -------------------------------------------------------------------------


@pytest.mark.parametrize(
    "options",
    [
        {"objective": "speed"},
        {"margin": 0},
        {"margin": -0.1},
        {"margin": math.inf},
        {"margin": math.nan},
        {"margin": True},
        {"margin": "0.02"},
    ],
)
def test_options_that_make_no_sense_are_refused(options: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="objective must be|margin must be"):
        search(**{"objective": "cost", **options})


def test_the_test_is_that_the_loss_is_within_the_margin() -> None:
    same = compare_rows([1.0] * 6, [1.0] * 6, margin=0.02)
    assert same.significant and same.delta == 0.0
    assert not compare_rows([1.0] * 6, [1.0] * 6).significant
    assert not compare_rows([1.0] * 6, [0.98] * 6, margin=0.02).significant
    assert compare_rows([1.0] * 6, [0.99] * 6, margin=0.02).significant


def test_costs_are_compared_over_the_rows_both_sides_ran() -> None:
    assert cost_pair([1.0, None, 3.0], [2.0, 9.0, None]) == (1.0, 2.0)
    assert cost_pair([1.0, None], [None, 2.0]) is None
    assert cost_pair(None, [1.0]) is None
