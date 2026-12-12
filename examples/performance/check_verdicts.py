"""Offline regression checks for ADAPT-Agent 0.7.0. Exit 1 if any verdict fails."""

import logging
from pathlib import Path
from tempfile import TemporaryDirectory

import adapt_agent
from adapt_agent import optimization as opt
from adapt_agent.exceptions import CheckpointMismatchError


def rows(prefix, count):
    return opt.GoldenDataset(opt.Example(f"{prefix}{i}", str(i)) for i in range(count))


def trial(train, validation=None, *, cap=10, perfect=False, **options):
    answers = {row.inputs: row.expected for row in train}
    enabled = False

    def toggle(value):
        nonlocal enabled
        enabled = value

    def answer(question):
        if perfect or enabled:
            return answers.get(question, "0")
        return "unknown"

    knob = opt.Parameter(
        "lookup",
        opt.ParameterKind.ROUTING,
        candidates=[False, True],
        getter=lambda: enabled,
        setter=toggle,
    )
    agent = opt.OptimizableAgent.from_callable(answer, parameters=[knob])
    harness = opt.EvaluationHarness(opt.exact_match(), max_results=cap)
    search = opt.GridSearchOptimizer(harness, allow_small_sample=False, **options)
    result = search.optimize(agent, train, val_dataset=validation)
    return result, enabled


def overlap():
    train = rows("train", 10)
    try:
        result, applied = trial(train, train)
    except ValueError as exc:
        return "overlap" in str(exc).lower(), f"10/10 shared inputs rejected ({exc})"
    details = f"10/10 shared inputs, verified={result.verified}, applied={applied}"
    return not result.verified, details


def truncated_reports():
    train, holdout = rows("train", 5), rows("test", 10)
    full, first = trial(train, holdout)
    capped, second = trial(train, holdout, cap=5)
    return full.p_value == 0.5 and not first and not second, (
        f"1/10 wins, max_results=10 applied={first} p={full.p_value}, "
        f"max_results=5 applied={second} p={capped.p_value}"
    )


def repeated_folds():
    scores = []
    for repeats in (1, 2):
        result, _ = trial(rows("cv", 10), perfect=True, verify="cv", cv_folds=2, repeats=repeats)
        scores.append((result.validation_baseline_score, result.validation_score))
    details = f"perfect agent, repeats=1 {scores[0]}, repeats=2 {scores[1]}"
    return scores == [(1.0, 1.0)] * 2, details


def checkpoint():
    data = opt.GoldenDataset(opt.Example(str(i), "correct") for i in range(8))

    def search(normalize, path=None):
        state = {"answer": "bad"}
        knob = opt.Parameter(
            "answer",
            opt.ParameterKind.PROMPT,
            candidates=["bad", "CORRECT"],
            getter=lambda: state["answer"],
            setter=lambda v: state.update(answer=v),
        )
        target = opt.OptimizableAgent.from_callable(lambda _: state["answer"], parameters=[knob])
        harness = opt.EvaluationHarness(opt.exact_match(normalize=normalize))
        optimizer = opt.GridSearchOptimizer(harness, repeats=1, checkpoint_path=path)
        return optimizer.optimize(target, data).best_score

    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "resume.jsonl"
        warm = search(True, path)
        fresh = search(False)
        try:
            resumed = search(False, path)
        except CheckpointMismatchError:
            return True, "Metric change detected"
        return (
            resumed == fresh,
            f"normalised={warm}, strict resumed={resumed}, strict fresh={fresh}",
        )


def main():
    logging.basicConfig(level=logging.ERROR)
    print(f"ADAPT-Agent {adapt_agent.__version__} ({adapt_agent.__file__})")
    failures = 0
    for check in (overlap, truncated_reports, checkpoint, repeated_folds):
        passed, details = check()
        print("PASS" if passed else "FAIL", check.__name__, details)
        failures += not passed
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
