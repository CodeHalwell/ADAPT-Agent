"""Regression tests for the optimiser's statistical verdict.

The hold-out power rule, the selection-adjusted training test, the
inconclusive/no-gain distinction, the interval width, the confirming re-run
before an acceptance, and the dataset helpers that support them.
"""

from __future__ import annotations

import hashlib
import random

import pytest

from adapt_agent.optimization import (
    EvaluationHarness,
    Example,
    GoldenDataset,
    GridSearchOptimizer,
    OptimizableAgent,
    Parameter,
    ParameterKind,
    compare_rows,
    min_detectable_effect,
)
from adapt_agent.optimization.metrics import exact_match
from adapt_agent.optimization.significance import (
    selection_adjusted_p_value,
    sign_flip_p_value,
)


def harness() -> EvaluationHarness:
    return EvaluationHarness(exact_match())


def rows(n: int, expected: str = "yes") -> GoldenDataset:
    return GoldenDataset([Example(inputs=f"q{i}", expected=expected) for i in range(n)])


def unit(*parts) -> float:
    return int(hashlib.sha256(repr(parts).encode()).hexdigest(), 16) / 2**256


def make_agent(answer, candidates):
    """An agent whose answer to a row is ``answer(prompt, question)``."""
    state = {"a.prompt": candidates[0]}
    agent = OptimizableAgent.from_callable(
        lambda question: answer(state["a.prompt"], question),
        parameters=[
            Parameter(
                name="a.prompt",
                kind=ParameterKind.PROMPT,
                candidates=list(candidates),
                getter=lambda: state["a.prompt"],
                setter=lambda value: state.__setitem__("a.prompt", value),
            )
        ],
    )
    return state, agent


def null_agent(rep: int, n_candidates: int, p: float = 0.6):
    """Every prompt is right on a random ``p`` of the rows: none is better."""
    return make_agent(
        lambda prompt, question: "yes" if unit(rep, prompt, question) < p else "no",
        [f"p{i}" for i in range(n_candidates + 1)],
    )


# -- the best of many no-effect candidates is not an improvement --------------


@pytest.mark.slow
def test_the_best_of_fifty_no_effect_candidates_is_not_reported_as_a_gain():
    """Unadjusted, this reported an improvement in about a third of runs.

    Deterministic (the agent's answers are hashed from the run number), and
    large enough to tell the nominal 5% from a level that has drifted: at a
    true rate of 12% a count this low would turn up about once in 300 tries.
    """
    runs, improved, naive = 150, 0, 0
    for rep in range(runs):
        state, agent = null_agent(rep, n_candidates=50)
        result = GridSearchOptimizer(harness(), max_evals=60).optimize(agent, rows(30))
        improved += result.improved
        naive += any(t.accepted for t in result.history)
        if not result.improved:
            assert state["a.prompt"] == "p0"
    assert naive >= 40, "the search itself does accept lucky candidates along the way"
    assert improved <= 7  # under 5% of 150


def test_the_training_verdict_reports_how_many_candidates_it_was_chosen_from():
    state, agent = make_agent(
        lambda prompt, question: "yes" if prompt == "good" else "no",
        ["base", "b1", "b2", "good", "b4"],
    )
    result = GridSearchOptimizer(harness()).optimize(agent, rows(12))
    assert result.improved and state["a.prompt"] == "good"
    assert result.significance_basis == "training"
    assert result.n_comparisons == 4
    assert result.verified is False  # significant, but on the rows that chose it
    assert result.to_dict()["n_comparisons"] == 4
    assert any("best of 4 candidate" in note for note in result.recommendations)


def test_the_adjustment_can_be_switched_off():
    lucky = None
    for rep in range(200):
        state, agent = null_agent(rep, n_candidates=50)
        result = GridSearchOptimizer(harness(), max_evals=60).optimize(agent, rows(30))
        if not result.improved and any(t.accepted for t in result.history):
            lucky = rep
            break
    assert lucky is not None
    state, agent = null_agent(lucky, n_candidates=50)
    result = GridSearchOptimizer(
        harness(), max_evals=60, correct_multiple_comparisons=False
    ).optimize(agent, rows(30))
    assert result.improved is True  # the old, over-confident verdict


def test_selection_adjusted_p_value_matches_the_plain_test_for_one_candidate():
    deltas = [1.0, 1.0, 0.0, 1.0, -1.0, 1.0, 1.0, 0.0]
    assert selection_adjusted_p_value(deltas, []) == pytest.approx(sign_flip_p_value(deltas))
    assert selection_adjusted_p_value(deltas, [deltas]) == pytest.approx(sign_flip_p_value(deltas))


def test_selection_adjusted_p_value_grows_with_independent_rivals():
    rng = random.Random(0)
    best = [1.0] * 5 + [0.0] * 5 + [-1.0]
    rivals = [[rng.choice([-1.0, 0.0, 1.0]) for _ in best] for _ in range(40)]
    alone = selection_adjusted_p_value(best, [])
    crowded = selection_adjusted_p_value(best, rivals)
    assert crowded > alone
    # Exact copies are one candidate, not forty.
    copies = [list(best) for _ in range(40)]
    assert selection_adjusted_p_value(best, copies) == pytest.approx(alone)


def test_correlated_rivals_cost_far_less_than_independent_ones():
    """Forty variations on the winner are not forty independent chances.

    They do cost something, as each differs on rows the winner did not move,
    but a fraction of what unrelated candidates cost, and nothing like the
    forty-fold a Bonferroni division would charge.
    """
    rng = random.Random(0)
    best = [1.0] * 7 + [0.0] * 22 + [-1.0]

    def variation():
        rows_ = list(best)
        for i in rng.sample(range(len(rows_)), 2):
            rows_[i] = rng.choice([-1.0, 0.0, 1.0])
        return rows_

    correlated = [variation() for _ in range(40)]
    distinct = {tuple(r) for r in correlated} - {tuple(best)}
    assert len(distinct) >= 25, "these must be different candidates, not copies"
    independent = [[rng.choice([-1.0, 0.0, 1.0]) for _ in best] for _ in range(40)]
    alone = sign_flip_p_value(best)
    among_correlated = selection_adjusted_p_value(best, correlated)
    among_independent = selection_adjusted_p_value(best, independent)
    assert alone < among_correlated < among_independent / 2
    assert among_correlated < alone * 5


def test_a_clearly_worse_rival_does_not_hide_a_real_gain():
    """Sign-flipping a large real loss would otherwise make it a large imaginary gain."""
    best = [1.0] * 6 + [0.0] * 12
    disaster = [-1.0] * 12 + [0.0] * 6
    assert selection_adjusted_p_value(best, [disaster]) == pytest.approx(sign_flip_p_value(best))


# -- the hold-out is taken only when it can confirm something ------------------


def test_no_power_cliff_where_the_automatic_hold_out_used_to_start():
    """At 38 rows a ten-row hold-out rejected most real gains."""

    def build(rep):
        def answer(prompt, question):
            ok = unit(rep, question) < 0.6
            if prompt == "better" and not ok:
                ok = unit(rep, "fix", question) < 0.5
            return "yes" if ok else "no"

        return make_agent(answer, ["p0", "better"])

    applied = {}
    for n in (37, 38, 40):
        hits = 0
        for rep in range(40):
            state, agent = build(rep)
            result = GridSearchOptimizer(harness()).optimize(agent, rows(n))
            assert result.significance_basis in {"training", ""}
            hits += state["a.prompt"] == "better"
        applied[n] = hits
    assert min(applied.values()) >= 30
    assert abs(applied[38] - applied[37]) <= 4


@pytest.mark.parametrize("n_rows, basis", [(196, "training"), (200, "held_out_auto")])
def test_the_automatic_hold_out_starts_where_it_can_confirm_ten_points(n_rows, basis):
    _, agent = make_agent(
        lambda prompt, question: "yes" if prompt == "good" else "no", ["b", "good"]
    )
    result = GridSearchOptimizer(harness()).optimize(agent, rows(n_rows))
    assert result.significance_basis == basis
    if basis == "training":
        assert any("hold-out" in note or "held-out" in note for note in result.recommendations)
    else:
        assert result.min_detectable_effect == pytest.approx(0.1)
        assert result.verified is True


def test_holdout_mde_none_restores_the_row_count_rule():
    _, agent = make_agent(
        lambda prompt, question: "yes" if prompt == "good" else "no", ["b", "good"]
    )
    result = GridSearchOptimizer(harness(), holdout_mde=None).optimize(agent, rows(40))
    assert result.significance_basis == "held_out_auto"
    assert result.min_detectable_effect == pytest.approx(0.5)  # ten rows: 50 points


def test_min_detectable_effect():
    assert min_detectable_effect(50, 0.05) == pytest.approx(0.1)
    assert min_detectable_effect(10, 0.05) == pytest.approx(0.5)
    assert min_detectable_effect(4, 0.05) is None  # no result on 4 rows reaches p <= 0.05
    assert min_detectable_effect(0, 0.05) is None


# -- inconclusive is not "did not generalise" ---------------------------------


def held_out_answer(prompt: str, question: str, gain_rows: int, loss_rows: int, n_val: int) -> str:
    """Both prompts get the last five held-out rows right, but ``good`` loses ``loss_rows`` of them.

    ``good`` also fixes every training row and the first ``gain_rows`` held-out rows.
    """
    if not question.startswith("v"):
        return "yes" if prompt == "good" else "no"
    index = int(question[1:])
    if prompt == "good":
        return "yes" if index < gain_rows or index >= n_val - 5 + loss_rows else "no"
    return "yes" if index >= n_val - 5 else "no"


def held_out_run(gain_rows: int, loss_rows: int = 0, n_val: int = 20):
    """``good`` fixes every training row, and ``gain_rows`` of the held-out rows."""

    def answer(prompt, question):
        return held_out_answer(prompt, question, gain_rows, loss_rows, n_val)

    state, agent = make_agent(answer, ["base", "good"])
    val = GoldenDataset([Example(inputs=f"v{i}", expected="yes") for i in range(n_val)])
    result = GridSearchOptimizer(harness()).optimize(agent, rows(12), val_dataset=val)
    return state, result


def test_a_positive_but_unconfirmed_held_out_gain_is_called_inconclusive():
    state, result = held_out_run(gain_rows=2)
    assert state["a.prompt"] == "base" and result.validation_rejected
    assert result.inconclusive is True
    assert "inconclusive" in result.rejected_reason
    assert result.delta == pytest.approx(0.1)
    assert result.min_detectable_effect == pytest.approx(0.25)
    assert result.to_dict()["inconclusive"] is True


def test_no_held_out_gain_is_not_called_inconclusive():
    state, result = held_out_run(gain_rows=0, loss_rows=2)
    assert state["a.prompt"] == "base" and result.validation_rejected
    assert result.inconclusive is False
    assert "no gain" in result.rejected_reason


def test_a_confirmed_held_out_gain_is_verified():
    state, result = held_out_run(gain_rows=15)
    assert state["a.prompt"] == "good"
    assert result.verified is True and result.inconclusive is False
    assert result.headline_improvement == result.delta == pytest.approx(0.75)
    assert result.train_improvement == result.improvement == 1.0


# -- the interval matches the one-sided test ----------------------------------


def test_the_interval_is_the_one_consistent_with_the_one_sided_test():
    rng = random.Random(3)
    incumbent = [0.0] * 400
    challenger = [0.05 + rng.gauss(0, 1) for _ in incumbent]
    comparison = compare_rows(incumbent, challenger, alpha=0.05, interval=True)
    assert comparison.confidence == pytest.approx(0.90)
    wide = compare_rows(incumbent, challenger, alpha=0.025, interval=True)
    assert wide.ci_low < comparison.ci_low < comparison.ci_high < wide.ci_high
    assert "90% CI" in comparison.describe()
    # A significant one-sided result has a lower bound above zero.
    strong = compare_rows(incumbent, [0.3 + c for c in challenger], alpha=0.05, interval=True)
    assert strong.significant and strong.ci_low > 0
    assert strong.to_dict()["confidence"] == pytest.approx(0.90)


def test_a_comparison_says_how_few_rows_carried_it():
    comparison = compare_rows([0.0] * 30, [1.0] * 2 + [0.0] * 28, alpha=0.05)
    assert comparison.n_changed == 2
    assert "only 2 row(s) changed" in comparison.describe()
    assert comparison.min_detectable_effect == pytest.approx(5 / 30)


# -- a single lucky measurement is confirmed before it is accepted ------------


def test_a_winner_that_does_not_reproduce_switches_the_run_to_repeats():
    """A flaky candidate beside a steady baseline slips past the baseline-only probe."""
    rng = random.Random(1)
    state, agent = make_agent(
        # "steady" is right on every other row; "flaky" on a random half.
        lambda prompt, question: (
            ("yes" if int(question[1:]) % 2 else "no")
            if prompt == "steady"
            else ("yes" if rng.random() < 0.5 else "no")
        ),
        ["steady", "flaky"],
    )
    # First measurement of "flaky" is rigged to look perfect.
    lucky = iter([True] * 12)
    original = agent._runner

    def runner(question):
        if state["a.prompt"] == "flaky" and next(lucky, False):
            return "yes"
        return original(question)

    agent._runner = runner
    result = GridSearchOptimizer(harness()).optimize(agent, rows(12))
    assert result.nondeterministic is True
    assert result.repeats > 1
    assert state["a.prompt"] == "steady"  # the lucky draw was not applied


def test_a_reproducible_winner_costs_one_confirming_pass():
    calls = []

    def answer(prompt, question):
        calls.append(prompt)
        return "yes" if prompt == "good" else "no"

    state, agent = make_agent(answer, ["base", "good"])
    result = GridSearchOptimizer(harness()).optimize(agent, rows(8))
    assert result.nondeterministic is False and state["a.prompt"] == "good"
    assert calls.count("good") == 2 * 8


# -- dataset helpers ----------------------------------------------------------


def labelled(n_a: int, n_b: int) -> GoldenDataset:
    return GoldenDataset(
        [Example(inputs=f"a{i}", expected="x", metadata={"kind": "a"}) for i in range(n_a)]
        + [Example(inputs=f"b{i}", expected="x", metadata={"kind": "b"}) for i in range(n_b)]
    )


def test_a_stratified_split_keeps_each_group_on_both_sides():
    data = labelled(36, 4)
    train, test = data.split(0.75, seed=0, stratify_by="kind")
    assert len(train) + len(test) == 40
    kinds = [example.metadata["kind"] for example in test]
    assert kinds.count("b") == 1 and kinds.count("a") == 9
    again = data.split(0.75, seed=0, stratify_by="kind")[1]
    assert [e.inputs for e in again] == [e.inputs for e in test]


def test_fingerprint_duplicates_and_overlap():
    data = GoldenDataset(
        [
            Example(inputs="q1", expected="a"),
            Example(inputs="q2", expected="b"),
            Example(inputs="q1", expected="a"),
        ]
    )
    same = GoldenDataset([Example(inputs=e.inputs, expected=e.expected) for e in data])
    assert data.fingerprint() == same.fingerprint()
    assert data.fingerprint() != GoldenDataset(list(data)[:2]).fingerprint()
    assert [len(group) for group in data.duplicates()] == [2]
    other = GoldenDataset([Example(inputs="q2", expected="b"), Example(inputs="q9", expected="z")])
    assert len(data.overlap(other)) == 1


def test_a_held_out_row_that_is_also_a_training_row_is_refused():
    _, agent = make_agent(
        lambda prompt, question: "yes" if prompt == "good" else "no", ["b", "good"]
    )
    val = GoldenDataset(
        [Example(inputs="q0", expected="yes")]
        + [Example(inputs=f"v{i}", expected="yes") for i in range(9)]
    )
    # The gate could not verify a result checked on a seen row: refused before spending a call.
    with pytest.raises(ValueError, match="1 of the 10 val_dataset rows"):
        GridSearchOptimizer(harness()).optimize(agent, rows(10), val_dataset=val)
    clean = GridSearchOptimizer(harness()).optimize(
        agent, rows(10), val_dataset=GoldenDataset(list(val)[1:])
    )
    assert not any("Held-out leak" in note for note in clean.recommendations)


# -- cross-fitted verification (verify="cv") ------------------------------------


def cv_power_agent(rep: int = 0, base: float = 0.6, fix: float = 0.5):
    """A candidate ("better") that repairs about half the baseline's failures."""
    box = {"prompt": "p0"}

    def agent(question):
        ok = unit(rep, question) < base
        if box["prompt"] == "better" and not ok:
            ok = unit(rep, "fix", question) < fix
        return "yes" if ok else "no"

    param = Parameter(
        "a.prompt",
        ParameterKind.PROMPT,
        candidates=["p0", "better"],
        getter=lambda: box["prompt"],
        setter=lambda v: box.__setitem__("prompt", v),
    )
    return OptimizableAgent.from_callable(agent, parameters=[param]), box


def test_cross_validation_verifies_a_real_gain_on_a_set_too_small_to_hold_out():
    agent, box = cv_power_agent()
    result = GridSearchOptimizer(harness(), verify="cv").optimize(agent, rows(100))
    assert result.improved and result.verified
    assert result.significance_basis == "held_out_cv"
    assert result.cv_folds == 5
    assert result.cv_agreement is not None and 0.0 <= result.cv_agreement <= 1.0
    assert result.to_dict()["cv_folds"] == 5
    assert box["prompt"] == "better"
    assert result.p_value is not None and result.p_value <= 0.05


def test_cross_validation_rejects_the_best_of_many_no_effect_candidates():
    improved = 0
    for rep in range(12):
        state, agent = null_agent(rep, 20)
        result = GridSearchOptimizer(harness(), verify="cv", max_evals=21).optimize(agent, rows(40))
        improved += bool(result.improved)
        assert result.significance_basis == "held_out_cv"
        if not result.improved:
            assert state["a.prompt"] == "p0"  # the agent is left as it was
    assert improved <= 1


def test_a_cross_validated_rejection_keeps_the_candidate_for_inspection():
    _state, agent = null_agent(3, 20)
    result = GridSearchOptimizer(harness(), verify="cv", max_evals=21).optimize(agent, rows(40))
    if result.improved:  # pragma: no cover - seed-dependent guard
        pytest.skip("this seed happened to pass")
    assert result.best_config == {}
    if result.validation_rejected:
        assert result.rejected_config
        assert "cross-validation" in result.rejected_reason


@pytest.mark.parametrize("bad", [1, 0, -3, 2.5, "five"])
def test_a_nonsense_fold_count_is_refused(bad):
    with pytest.raises(ValueError, match="cv_folds"):
        GridSearchOptimizer(harness(), verify="cv", cv_folds=bad)


def test_an_unknown_verify_mode_is_refused():
    with pytest.raises(ValueError, match="verify"):
        GridSearchOptimizer(harness(), verify="jackknife")


def test_cross_validation_needs_two_rows_per_fold():
    agent, _ = cv_power_agent()
    with pytest.raises(ValueError, match="cv_folds"):
        GridSearchOptimizer(harness(), verify="cv", cv_folds=5).optimize(agent, rows(9))


def test_cross_validation_costs_one_search_per_fold_plus_one():
    agent, _box = cv_power_agent()
    plain_agent, _ = cv_power_agent()
    plain = GridSearchOptimizer(harness()).optimize(plain_agent, rows(60))
    result = GridSearchOptimizer(harness(), verify="cv", cv_folds=3).optimize(agent, rows(60))
    assert result.cv_folds == 3
    # Never more than (folds + 1) plain searches' worth of agent calls.
    assert 0 < result.agent_calls <= (3 + 1) * plain.agent_calls + 60


def test_fold_searches_do_not_read_each_others_measurements():
    """The evaluation cache keys a dataset by identity.

    Fold parts are built and dropped one after another, so a freed part's id
    used to be handed to the next one, whose search then read reports
    measured on other rows. That showed up as a deterministic agent being
    declared non-deterministic.

    The call bound counts the baseline and the candidate on all rows, the
    same on each fold's training part, the winner once on each held-out part,
    and the re-probes.
    """
    from adapt_agent.optimization import CoordinateAscentOptimizer
    from adapt_agent.optimization.proposers import CandidateProposer

    for n in (80, 100):
        agent, _box = cv_power_agent()
        result = CoordinateAscentOptimizer(
            harness(), proposers=[CandidateProposer()], verify="cv"
        ).optimize(agent, rows(n))
        assert result.repeats == 1
        assert not any("non-deterministic" in note for note in result.recommendations)
        assert result.agent_calls <= 17 * n


def test_folds_partition_the_dataset():
    data = rows(23)
    folds = data.fold_indices(5, seed=1)
    assert sorted(i for fold in folds for i in fold) == list(range(23))
    assert {len(fold) for fold in folds} <= {4, 5}
    assert data.fold_indices(5, seed=1) == folds  # reproducible
    pairs = data.folds(5, seed=1)
    assert len(pairs) == 5
    for (train, test), fold in zip(pairs, folds, strict=True):
        assert len(test) == len(fold) and len(train) + len(test) == 23


def test_stratified_folds_spread_each_group():
    data = labelled(20, 10)
    for fold in data.fold_indices(5, seed=0, stratify_by="kind"):
        groups = [data[i].metadata["kind"] for i in fold]
        assert groups.count("a") == 4 and groups.count("b") == 2


# -- group_by: rows sharing a key are never separated -------------------------


def repeated(n: int = 40, repeats: tuple[int, ...] = (3, 9, 17, 30)) -> GoldenDataset:
    rows = [Example(f"q{i}", "a") for i in range(n)]
    return GoldenDataset([*rows, *(Example(f"q{i}", "b") for i in repeats)])


def inputs(data) -> set:
    return {example.inputs for example in data}


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_grouped_split_matches_the_plain_split_without_repeats(seed):
    data = GoldenDataset(Example(f"q{i}", "a") for i in range(30))
    plain = data.split(0.75, seed=seed)
    grouped = data.split(0.75, seed=seed, group_by=lambda e: e.inputs)
    assert [list(part) for part in plain] == [list(part) for part in grouped]


@pytest.mark.parametrize("seed", range(5))
def test_grouped_split_never_separates_a_repeated_input(seed):
    train, holdout = repeated().split(0.75, seed=seed, group_by=lambda e: e.inputs)
    assert not inputs(train) & inputs(holdout)
    assert len(train) + len(holdout) == 44 and abs(len(holdout) - 11) <= 1


def test_grouped_split_cannot_be_stratified_as_well():
    with pytest.raises(ValueError, match="not both"):
        repeated().split(0.75, stratify_by="category", group_by="category")


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_grouped_folds_match_plain_folds_without_repeats(seed):
    data = GoldenDataset(Example(f"q{i}", "a") for i in range(23))
    assert data.fold_indices(4, seed=seed) == data.fold_indices(
        4, seed=seed, group_by=lambda e: e.inputs
    )


@pytest.mark.parametrize("seed", range(5))
def test_grouped_folds_keep_a_repeated_input_in_one_fold(seed):
    data = repeated()
    for train, test in data.folds(5, seed=seed, group_by=lambda e: e.inputs):
        assert not inputs(train) & inputs(test)
        assert 7 <= len(test) <= 10


def test_grouped_folds_need_a_group_per_fold():
    data = GoldenDataset([Example("q", "a")] * 6 + [Example("r", "a")] * 6)
    with pytest.raises(ValueError, match="only 2 distinct group"):
        data.fold_indices(3, group_by=lambda e: e.inputs)
