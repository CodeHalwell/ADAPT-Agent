import pytest

from adapt_agent import optimization as opt


def rows(prefix, count=10):
    return opt.GoldenDataset(opt.Example(f"{prefix}{i}", "yes") for i in range(count))


def tune(train, holdout=None, *, cap=10, perfect=False, **options):
    choice = {"answer": "no"}
    knob = opt.Parameter(
        "answer",
        opt.ParameterKind.PROMPT,
        candidates=["no", "yes"],
        getter=lambda: choice["answer"],
        setter=lambda value: choice.update(answer=value),
    )

    def answer(question):
        return "yes" if perfect else choice["answer"]

    target = opt.OptimizableAgent.from_callable(answer, parameters=[knob])
    harness = opt.EvaluationHarness(opt.exact_match(), max_results=cap)
    result = opt.GridSearchOptimizer(harness, **options).optimize(
        target, train, val_dataset=holdout
    )
    return result, choice["answer"]


@pytest.mark.parametrize("size", [1, 10])
def test_overlapping_validation_restores_the_live_agent(size):
    holdout = opt.GoldenDataset([opt.Example("q0", "yes"), *rows("v", size - 1)])
    result, live = tune(rows("q"), holdout)
    assert live == "no" and result.rejected_config == {"answer": "yes"}
    assert result.validation_rejected and not result.verified
    assert result.p_value is None and "overlap" in result.rejected_reason


def test_duplicate_inputs_across_folds_are_refused():
    data = opt.GoldenDataset([opt.Example("q", "yes")] * 10)
    with pytest.raises(ValueError, match="overlapping inputs"):
        tune(data, verify="cv", cv_folds=2)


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
