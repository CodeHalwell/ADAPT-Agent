import pytest

from adapt_agent import optimization as opt


def rows(prefix, count=10):
    return opt.GoldenDataset(opt.Example(f"{prefix}{i}", "yes") for i in range(count))


def tune(train, holdout=None, *, cap=10, perfect=False, calls=None, **options):
    choice = {"answer": "no"}
    knob = opt.Parameter(
        "answer",
        opt.ParameterKind.PROMPT,
        candidates=["no", "yes"],
        getter=lambda: choice["answer"],
        setter=lambda value: choice.update(answer=value),
    )

    def answer(question):
        if calls is not None:
            calls.append(question)
        return "yes" if perfect else choice["answer"]

    target = opt.OptimizableAgent.from_callable(answer, parameters=[knob])
    harness = opt.EvaluationHarness(opt.exact_match(), max_results=cap)
    result = opt.GridSearchOptimizer(harness, **options).optimize(
        target, train, val_dataset=holdout
    )
    return result, choice["answer"]


@pytest.mark.parametrize("size", [1, 10])
def test_overlapping_validation_is_refused_before_any_agent_call(size):
    # The gate could never verify a result here, so the search is not run.
    holdout = opt.GoldenDataset([opt.Example("q0", "yes"), *rows("v", size - 1)])
    calls = []
    with pytest.raises(ValueError, match="1 of the .* val_dataset rows"):
        tune(rows("q"), holdout, calls=calls)
    assert calls == []


def test_duplicate_inputs_across_folds_are_refused_before_any_agent_call():
    data = opt.GoldenDataset([opt.Example("q", "yes")] * 10)
    calls = []
    with pytest.raises(ValueError, match="overlapping inputs"):
        tune(data, verify="cv", cv_folds=2, calls=calls)
    assert calls == []


def test_cross_validation_keeps_repeated_inputs_in_one_fold():
    data = opt.GoldenDataset([*rows("q", 12), opt.Example("q3", "yes"), opt.Example("q7", "yes")])
    result, live = tune(data, verify="cv", cv_folds=3, cap=1000, allow_small_sample=True)
    assert result.significance_basis == "held_out_cv"
    assert live == "yes" and result.cv_folds == 3


def test_automatic_split_keeps_repeated_inputs_on_one_side():
    # Four repeated rows among 240 used to straddle the split, and the gate
    # then refused a gain it could have verified.
    data = opt.GoldenDataset(
        [*rows("q", 240), *[opt.Example(f"q{i}", "yes") for i in (3, 50, 99, 200)]]
    )
    result, live = tune(data, cap=1000)
    assert live == "yes" and result.verified and not result.validation_rejected


def test_automatic_split_cannot_verify_a_repeated_input():
    data = opt.GoldenDataset([opt.Example("q", "yes")] * 20)
    result, live = tune(data, holdout_fraction=0.5, holdout_mde=None)
    assert live == "no" and not result.verified and result.validation_rejected


def test_disabled_gate_keeps_the_training_verdict_without_claiming_verification():
    result, live = tune(rows("q"), rows("q"), validation_gate=False)
    assert live == "yes" and not result.verified and result.significance_basis == "training"


@pytest.mark.parametrize("size", [5, 10])
def test_missing_paired_scores_cannot_authorise_a_change(size):
    result, live = tune(rows("q", size), rows("v"), cap=5, allow_small_sample=False)
    assert live == "no" and not result.best_config
    assert not result.verified and any("max_results" in note for note in result.recommendations)


def test_repeated_cross_validation_uses_measured_baseline_on_unchanged_folds():
    result, live = tune(rows("q"), perfect=True, verify="cv", cv_folds=2, repeats=2)
    assert live == "no" and not result.best_config
    assert result.validation_score == result.validation_baseline_score == 1.0
