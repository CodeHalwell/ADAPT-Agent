"""``objective="cost"``: a cheaper configuration, whose score holds.

A candidate is kept only when its runs cost less than the best so far's on the
same rows, and the paired test shows its score is not worse than the untuned
agent's by more than ``margin``. Everything is offline: an agent here is a
table of what each model answers and costs.

A handful of rows on which nothing went wrong shows neither. Six unchanged rows
used to "prove" that a score holds within 0.02, and a configuration that costs
the same as the old one came out cheaper by chance in most runs.
"""

from __future__ import annotations

import hashlib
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
    saving_p_value,
)
from adapt_agent.optimization.parameters import Parameter, ParameterKind
from adapt_agent.optimization.significance import (
    compare_rows,
    margin_p_value,
    min_rows_for_margin,
    smallest_margin,
)
from adapt_agent.optimization.target import OptimizableAgent

#: What a run on each model costs, in USD.
COSTS = {"big": 0.010, "mid": 0.006, "small": 0.001, "huge": 0.050}

#: Rows enough for an unchanged score to be shown to hold within 0.02: 0.98 ** 149 < 0.05.
ENOUGH = 160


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
    result = search().optimize(agent, rows(ENOUGH))
    assert result.improved and result.significant
    assert result.p_value == pytest.approx(0.98**ENOUGH)
    assert result.cost_p_value is not None and result.cost_p_value < 1e-9
    assert state["model"] == "small" and result.best_config == {"model": "small"}
    assert (result.baseline_cost, result.best_cost) == pytest.approx((0.010, 0.001))
    assert (result.objective, result.margin, result.min_detectable_effect) == ("cost", 0.02, None)
    assert "cost=$0.01 -> $0.001 (-90%)" in str(result)
    record = result.to_dict()
    assert (record["objective"], record["best_cost"]) == ("cost", result.best_cost)
    assert record["cost_p_value"] == result.cost_p_value
    tried = {trial.config.get("model"): trial.cost_usd for trial in result.history}
    assert (tried["big"], tried["small"]) == (result.baseline_cost, result.best_cost)


def test_a_score_search_would_not_take_it_and_says_nothing_of_cost() -> None:
    agent, state, _ = agent_on(["big", "small"])
    result = search(objective="score").optimize(agent, rows(8))
    assert not result.improved and state["model"] == "big"
    assert result.baseline_cost is None and result.margin is None and result.cost_p_value is None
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


@pytest.mark.parametrize("n_rows", [3, 12, 148])
def test_too_few_rows_prove_nothing(n_rows: int) -> None:
    """A model that turns one right answer in fifty wrong shows no loss on 148
    rows one time in twenty."""
    agent, state, _ = agent_on(["big", "small"])
    result = search().optimize(agent, rows(n_rows))
    assert state["model"] == "small", "the best guess is still applied"
    assert not result.improved and not result.significant
    notes = "\n".join(result.recommendations)
    assert "Small sample" in notes and "that its score holds is unproven" in notes
    assert "Too few rows for the margin" in notes and "at least 149 needed" in notes

    agent, state, _ = agent_on(["big", "small"])
    result = search(allow_small_sample=False).optimize(agent, rows(n_rows))
    assert state["model"] == "big" and result.best_config == {}
    assert any("only a candidate that scores significantly" in n for n in result.recommendations)


def test_on_too_few_rows_a_candidate_must_have_lost_nothing() -> None:
    """One answer in a hundred is inside the margin, which a hundred rows cannot show."""
    agent, state, _ = agent_on(["big", "small"], wrong={"small": {4}})
    assert not search().optimize(agent, rows(100)).improved and state["model"] == "big"


def test_a_better_score_needs_no_margin_shown() -> None:
    agent, state, _ = agent_on(["big", "small"], wrong={"big": set(range(8))})
    result = search(allow_small_sample=False).optimize(agent, rows(20))
    assert state["model"] == "small" and result.improved
    assert result.p_value == pytest.approx(0.5**8)


def margin_notes(train: int, held_out: int = 0, **options: Any) -> list[str]:
    agent, _, _ = agent_on(["big", "small"])
    unseen = rows(held_out, start=1000) if held_out else None
    found = search(**options).optimize(agent, rows(train), val_dataset=unseen).recommendations
    return [note for note in found if note.startswith("Too few rows for the margin")]


UNPROVEN = "a candidate that scores no worse on them is kept as unproven"
BETTER = "only a candidate that scores significantly better on them can be kept"


@pytest.mark.parametrize(
    "train, held_out, options, n_rows, kept",
    [
        (12, 0, {}, 12, UNPROVEN),
        (12, 0, {"allow_small_sample": False}, 12, BETTER),
        (200, 30, {}, 30, UNPROVEN),
        (30, 200, {"allow_small_sample": False}, 30, BETTER),
        (30, 200, {"validation_gate": False}, 30, UNPROVEN),
        (12, 0, {"verify": "cv", "cv_folds": 3}, 12, BETTER),
        (150, 0, {"verify": "cv", "cv_folds": 3, "allow_small_sample": False}, 100, BETTER),
    ],
)
def test_the_warning_is_about_the_rows_that_fall_short(
    train: int, held_out: int, options: dict[str, Any], n_rows: int, kept: str
) -> None:
    (note,) = margin_notes(train, held_out, **options)
    assert f"margin: {n_rows} row(s) cannot show a loss" in note and kept in note


def test_rows_enough_for_the_margin_say_nothing_about_it() -> None:
    assert margin_notes(12, margin=0.25) == [], "0.75 ** 12 is below 0.05"
    assert margin_notes(12, margin=1.5) == [] and margin_notes(12, objective="score") == []
    assert margin_notes(30, 200) == [], "the held-out rows can show it"
    assert margin_notes(150, verify="cv", cv_folds=3) == []


def test_a_loss_just_inside_the_margin_is_not_shown_to_be() -> None:
    agent, state, _ = agent_on(["big", "small"], wrong={"small": {1, 2, 3}})
    result = search().optimize(agent, rows(ENOUGH))
    assert state["model"] == "big" and not result.improved
    tried = result.history[-1]
    assert tried.delta == pytest.approx(-3 / ENOUGH) and tried.delta > -0.02
    assert tried.p_value is not None and tried.p_value > 0.3 and not tried.accepted


def test_the_winner_of_several_is_corrected_for_having_been_chosen() -> None:
    models = ["big", "small", "mid", "huge"]
    agent, state, _ = agent_on(models)
    result = search().optimize(agent, rows(ENOUGH))
    assert result.n_comparisons == 3 and result.p_value == pytest.approx(3 * 0.98**ENOUGH)
    assert state["model"] == "big" and result.inconclusive
    needed = min_rows_for_margin(0.05 / 3, 0.02)
    assert any(f"it takes at least {needed} rows" in note for note in result.recommendations)

    agent, state, _ = agent_on(models)
    result = search().optimize(agent, rows(needed))
    assert state["model"] == "small" and result.improved


# -- a saving that is only luck ------------------------------------------------------


def jitter(*key: Any) -> float:
    """A cost that varies from row to row, and not with the model on average."""
    digest = hashlib.sha256(repr(key).encode()).digest()
    return 0.01 * (0.7 + 0.6 * int.from_bytes(digest[:4], "big") / 2**32)


def test_the_cheapest_of_several_that_cost_the_same_is_not_a_saving() -> None:
    """One of six is always the cheapest: this used to be reported nearly every time."""
    saved = cheaper = 0
    for run in range(30):
        models = ["big", "a", "b", "c", "d", "e"]
        agent, state, _ = agent_on(models, cost=lambda model, row, run=run: jitter(run, model, row))
        result = search(margin=0.5).optimize(agent, rows(30))
        saved += result.improved
        cheaper += any(trial.accepted for trial in result.history)
        if not result.improved:
            assert state["model"] == "big"
    assert cheaper >= 25, "the search itself does find one that looks cheaper"
    assert saved <= 3


def test_a_real_saving_is_told_from_the_noise() -> None:
    def cost(model: str, row: int) -> float:
        return jitter(model, row) * (0.7 if model == "small" else 1.0)

    agent, state, _ = agent_on(["big", "small", "mid"], cost=cost)
    result = search(margin=0.5).optimize(agent, rows(40))
    assert state["model"] == "small" and result.improved
    assert result.cost_p_value is not None and result.cost_p_value <= 0.05


def test_a_saving_that_could_be_chance_is_refused_on_held_out_rows() -> None:
    def cost(model: str, row: int) -> float:
        dearer = {21, 23, 24, 26, 28}
        return COSTS["big"] + (0.0 if model == "big" else 0.004 if row in dearer else -0.005)

    agent, state, _ = agent_on(["big", "small"], cost=cost)
    result = search(margin=0.5).optimize(agent, rows(8), val_dataset=rows(10, start=20))
    assert state["model"] == "big" and result.inconclusive
    assert result.rejected_reason == "saving not significant on the held-out set"
    assert result.validation_cost is not None and result.validation_baseline_cost is not None
    assert result.validation_cost < result.validation_baseline_cost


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
    assert search(margin=0.5).optimize(agent, rows(8)).improved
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


def test_an_automatic_hold_out_is_one_that_can_show_the_margin() -> None:
    for n_rows, basis in ((400, "training"), (4 * 149, "held_out_auto")):
        agent, state, _ = agent_on(["big", "small"])
        result = search().optimize(agent, rows(n_rows))
        assert result.significance_basis == basis and result.improved
        assert result.verified is (basis != "training") and state["model"] == "small"
        skipped = any("could not show a loss to be smaller" in n for n in result.recommendations)
        assert skipped is (basis == "training")
    assert any("at least 595 rows" in n for n in search_notes(400))


def search_notes(n_rows: int, **options: Any) -> list[str]:
    agent, _, _ = agent_on(["big", "small"])
    return search(**options).optimize(agent, rows(n_rows)).recommendations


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
    result = search(verify="cv", cv_folds=3, margin=0.25).optimize(agent, rows(12))
    assert state["model"] == "small" and result.improved and result.verified
    assert (result.validation_baseline_cost, result.validation_cost) == (
        pytest.approx(0.010),
        pytest.approx(0.001),
    )
    assert result.cost_p_value == pytest.approx(0.5**12)

    agent, state, _ = agent_on(["big", "small"], wrong={"small": {0, 5, 9}})
    result = search(verify="cv", cv_folds=3, margin=0.25).optimize(agent, rows(12))
    assert state["model"] == "big"


def test_cross_validation_confirms_no_margin_its_rows_cannot_show() -> None:
    agent, state, _ = agent_on(["big", "small"])
    result = search(verify="cv", cv_folds=3).optimize(agent, rows(12))
    assert state["model"] == "big" and result.inconclusive
    assert result.rejected_reason == "too few rows to tell"


# -- losses do not add up ---------------------------------------------------------------


def test_small_losses_do_not_add_up_from_one_stage_to_the_next() -> None:
    """Each of the two knobs saves money and loses 0.15: either is within the
    margin of 0.2, both are not, whichever stage tries the second."""
    state = {"first": 0, "second": 0}

    def run(question: str) -> dict[str, Any]:
        off = state["first"] + state["second"]
        return {"lost": 0.15 * off, "usage": {"cost_usd": 0.01 - 0.004 * off}}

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
    options: dict[str, Any] = {"objective": "cost", "margin": 0.2, "holdout_fraction": 0}
    pipeline = PipelineOptimizer(harness, stages, **options)
    result = pipeline.optimize(agent, rows(100))
    assert state["first"] + state["second"] == 1 and result.improved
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


@pytest.mark.parametrize("margin, needed", [(0.02, 149), (0.05, 59), (0.1, 29), (0.5, 5)])
def test_the_test_is_that_the_loss_is_within_the_margin(margin: float, needed: int) -> None:
    assert min_rows_for_margin(0.05, margin) == needed
    same = compare_rows([1.0] * needed, [1.0] * needed, margin=margin)
    assert same.significant and same.delta == 0.0
    assert same.p_value == pytest.approx((1 - margin) ** needed)
    assert not compare_rows([1.0] * needed, [1.0] * needed).significant
    fewer = compare_rows([1.0] * (needed - 1), [1.0] * (needed - 1), margin=margin)
    assert not fewer.decidable and not fewer.significant
    assert f"at least {needed} needed" in fewer.describe()
    lost = compare_rows([1.0] * needed, [1.0 - margin] * needed, margin=margin)
    assert lost.decidable and not lost.significant
    limit = smallest_margin(needed, 0.05)
    assert limit is not None and limit <= margin and smallest_margin(4, 0.05) is None


def tail_when_the_margin_is_lost(n: int, broke: int, fixed: int, margin: float) -> float:
    """The same p-value from a textbook: of all agents that lose ``margin``, the most
    likely one's rate of fixes solves a quadratic (Tango 1998), and the tail is a sum."""
    b = -(broke + fixed) + (2 * n + fixed - broke) * margin
    c = -fixed * margin * (1 - margin)
    gains = (math.sqrt(b * b - 8 * n * c) - b) / (4 * n)
    tail = 0.0
    for up in range(n + 1):
        for down in range(min(n - up, up - (fixed - broke)) + 1):
            ways = math.comb(n, up) * math.comb(n - up, down)
            same = (1 - 2 * gains - margin) ** (n - up - down)
            tail += ways * gains**up * (gains + margin) ** down * same
    return tail


@pytest.mark.parametrize("margin", [0.05, 0.1, 0.2])
def test_the_margin_test_agrees_with_the_textbook(margin: float) -> None:
    for broke, fixed in ((0, 0), (0, 2), (1, 0), (1, 4), (3, 3), (4, 9)):
        n = 40
        if (fixed - broke) / n <= -margin:
            continue
        deltas = [-1.0] * broke + [1.0] * fixed + [0.0] * (n - broke - fixed)
        expected = tail_when_the_margin_is_lost(n, broke, fixed, margin)
        assert margin_p_value(deltas, margin) == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize("n, margin", [(30, 0.1), (60, 0.05), (25, 0.2)])
def test_an_agent_that_loses_the_margin_passes_one_time_in_twenty(n: int, margin: float) -> None:
    """Exactly, over every outcome. Flipping signs passed it up to 67% of the time."""
    passes: dict[tuple[int, int], bool] = {}
    for gains in (0.0, 0.02, 0.1, 0.25):
        losses, passed = gains + margin, 0.0
        for fixed in range(n + 1):
            for broke in range(n - fixed + 1):
                ways = math.comb(n, fixed) * math.comb(n - fixed, broke)
                rest = (1 - gains - losses) ** (n - fixed - broke)
                chance = ways * gains**fixed * losses**broke * rest
                if chance < 1e-7:
                    continue
                if (fixed, broke) not in passes:
                    after = [1.0] * fixed + [0.0] * broke + [0.5] * (n - fixed - broke)
                    before = [0.0] * fixed + [1.0] * broke + [0.5] * (n - fixed - broke)
                    passes[fixed, broke] = compare_rows(before, after, margin=margin).significant
                passed += chance * passes[fixed, broke]
        assert passed <= 0.05, gains


def test_graded_scores_are_tested_without_assuming_the_worst_was_seen() -> None:
    """A small loss on every row leaves room for a rare whole one, so it takes more rows."""
    before, after = [1.0] * 400, [0.98] * 400
    assert compare_rows(before, after, margin=0.05).significant
    assert not compare_rows(before[:60], after[:60], margin=0.05).significant
    wobble = [0.5 + 0.1 * math.sin(7 * i) for i in range(200)]
    again = [0.5 + 0.1 * math.sin(7 * i + 1) for i in range(200)]
    first = margin_p_value([b - a for a, b in zip(wobble, again, strict=True)], 0.05)
    second = margin_p_value([b - a for a, b in zip(wobble, again, strict=True)], 0.05)
    assert first == second <= 0.05, "simulated, from a fixed seed"


def test_a_margin_needs_scores_with_a_known_worst() -> None:
    with pytest.raises(ValueError, match="between 0 and 1"):
        margin_p_value([0.0, -3.0], 0.02)
    with pytest.raises(ValueError, match="margin must be above 0"):
        min_rows_for_margin(0.05, 0.0)
    assert margin_p_value([], 0.02) == 1.0
    assert margin_p_value([0.0] * 5, 1.0) == 0.0 and min_rows_for_margin(0.05, 2.0) == 5


def test_what_each_row_saved_is_tested_row_by_row() -> None:
    assert saving_p_value([2.0] * 6, [1.0] * 6) == pytest.approx(0.5**6)
    assert saving_p_value([2e-9] * 6, [1e-9] * 6) == pytest.approx(0.5**6), "however small"
    assert saving_p_value([1.0] * 6, [1.0] * 6) == 1.0
    assert saving_p_value([1.0, None, 3.0], [None, 2.0, math.nan]) == 1.0
    assert saving_p_value([], []) == 1.0


def test_costs_are_compared_over_the_rows_both_sides_ran() -> None:
    assert cost_pair([1.0, None, 3.0], [2.0, 9.0, None]) == (1.0, 2.0)
    assert cost_pair([1.0, None], [None, 2.0]) is None
    assert cost_pair(None, [1.0]) is None
