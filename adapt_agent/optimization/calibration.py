"""Check an LLM judge against human labels before trusting its scores.

A judge is a measuring instrument, and an optimizer will happily climb
whatever it measures. Before gating a release or tuning an agent on a judged
metric, grade a few dozen outputs by hand and see how often the judge agrees::

    from adapt_agent.optimization.calibration import calibrate_judge

    report = calibrate_judge(judge, [
        {"input": "2+2?", "output": "4", "label": "pass"},
        {"input": "2+2?", "output": "5", "label": "fail"},
        {"input": "Capital of France?", "output": "Lyon", "human_score": 0.1},
    ])
    print(report)             # accuracy, Cohen's kappa, confusion counts, correlation
    report.disagreements      # the rows to read: fix the rubric, or the label

Nothing here calls a model on its own: it grades each row with the judge you
pass, so the cost is one judge call per labelled row (times ``samples``).
"""

from __future__ import annotations

import csv
import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_PASS_WORDS = frozenset({"pass", "passed", "true", "yes", "y", "1", "good", "correct"})
_FAIL_WORDS = frozenset({"fail", "failed", "false", "no", "n", "0", "bad", "incorrect"})


@dataclass
class JudgeCalibration:
    """How a judge's verdicts compare with human labels.

    ``accuracy`` is the share of rows where judge and human agree on
    pass/fail at ``threshold``. ``cohen_kappa`` is that agreement corrected
    for chance -- the number to watch when most rows pass, where a judge that
    passes everything still scores a high accuracy (kappa near 0). As a rough
    guide, below 0.4 the judge is not measuring what the labels measure; above
    0.6 is usable; above 0.8 is strong. From 50 labels it is good to about 0.2
    either way, from 200 to about 0.1. ``correlation`` is Pearson's r between
    the judge's score and the human *score*, for rows that carry one.

    The confusion counts take the human label as truth: a ``false_positive``
    is an output the judge passed and the human failed.
    """

    n: int = 0
    threshold: float = 0.6
    accuracy: float | None = None
    cohen_kappa: float | None = None
    precision: float | None = None
    recall: float | None = None
    true_positive: int = 0
    false_positive: int = 0
    true_negative: int = 0
    false_negative: int = 0
    #: Pearson's r of judge score vs human score (rows with a ``human_score``).
    correlation: float | None = None
    #: Mean absolute difference between judge score and human score.
    mean_abs_error: float | None = None
    #: Rows the judge could not grade (provider failure, unparseable reply).
    n_errors: int = 0
    #: Rows where judge and human disagree on pass/fail, for reading.
    disagreements: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "n": self.n,
            "threshold": self.threshold,
            "accuracy": self.accuracy,
            "cohen_kappa": self.cohen_kappa,
            "precision": self.precision,
            "recall": self.recall,
            "confusion": {
                "true_positive": self.true_positive,
                "false_positive": self.false_positive,
                "true_negative": self.true_negative,
                "false_negative": self.false_negative,
            },
            "correlation": self.correlation,
            "mean_abs_error": self.mean_abs_error,
            "n_errors": self.n_errors,
            "disagreements": list(self.disagreements),
        }

    def __str__(self) -> str:
        def show(value: float | None) -> str:
            return "n/a" if value is None else f"{value:.3f}"

        lines = [
            f"Judge calibration on {self.n} labelled row(s), pass threshold {self.threshold:g}",
            f"  accuracy      {show(self.accuracy)}",
            f"  Cohen's kappa {show(self.cohen_kappa)}",
            f"  precision     {show(self.precision)}   recall {show(self.recall)}",
            f"  judge pass / human pass: {self.true_positive}   "
            f"judge pass / human fail: {self.false_positive}",
            f"  judge fail / human pass: {self.false_negative}   "
            f"judge fail / human fail: {self.true_negative}",
        ]
        if self.correlation is not None or self.mean_abs_error is not None:
            lines.append(
                f"  score correlation {show(self.correlation)}   "
                f"mean abs error {show(self.mean_abs_error)}"
            )
        if self.n_errors:
            lines.append(f"  {self.n_errors} row(s) could not be graded and are not counted")
        return "\n".join(lines)


def read_human_score(row: Mapping[str, Any], index: int) -> float | None:
    raw = row.get("human_score")
    if raw is None or raw == "":
        return None
    if isinstance(raw, bool):
        raise ValueError(f"row {index}: human_score must be a number in [0, 1], got {raw!r}")
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"row {index}: human_score must be a number in [0, 1], got {raw!r}"
        ) from exc
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"row {index}: human_score must be in [0, 1], got {raw!r}")
    return value


def human_label(row: Mapping[str, Any], index: int, threshold: float) -> bool:
    raw = row.get("label")
    if raw is None or raw == "":
        score = read_human_score(row, index)
        if score is None:
            raise ValueError(
                f"row {index} has no human judgement: give it a 'label' (pass/fail) or a "
                "'human_score' in [0, 1]"
            )
        return score >= threshold
    if isinstance(raw, bool):
        return raw
    token = str(raw).strip().lower()
    if token in _PASS_WORDS:
        return True
    if token in _FAIL_WORDS:
        return False
    raise ValueError(f"row {index}: label must be pass/fail (or true/false, 1/0), got {raw!r}")


def pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2:
        return None
    mean_x, mean_y = sum(xs) / len(xs), sum(ys) / len(ys)
    var_x = sum((x - mean_x) ** 2 for x in xs)
    var_y = sum((y - mean_y) ** 2 for y in ys)
    if var_x <= 0.0 or var_y <= 0.0:
        return None  # a constant column has no correlation to report
    covariance = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys, strict=True))
    return covariance / math.sqrt(var_x * var_y)


def calibrate_judge(
    judge: Any,
    rows: Iterable[Mapping[str, Any]],
    *,
    threshold: float | None = None,
    criteria: str | None = None,
) -> JudgeCalibration:
    """Grade human-labelled rows with ``judge`` and report how well they agree.

    Args:
        judge: An :class:`~adapt_agent.optimization.judge.LLMJudge` (anything
            with ``score(input, output, expected, criteria=...)`` returning a
            verdict with ``score`` and ``metadata``).
        rows: Mappings with ``input`` and ``output``, optionally ``expected``
            and ``criteria``, and the human judgement: ``label``
            (``pass``/``fail``, ``true``/``false``, ``1``/``0``) and/or
            ``human_score`` in ``[0, 1]``. With only a ``human_score`` the
            label is that score against ``threshold``.
        threshold: The pass mark applied to both the judge's score and a
            ``human_score``. Defaults to the judge's ``pass_threshold``.
        criteria: Task criteria for rows that do not carry their own.

    Raises:
        ValueError: A row has no ``output`` or no human judgement, or there
            are no rows.
    """
    report = JudgeCalibration(threshold=pass_mark(judge, threshold))
    judge_scores: list[float] = []
    human_scores: list[float] = []
    seen = 0
    for index, row in enumerate(rows):
        seen += 1
        if not isinstance(row, Mapping):
            raise ValueError(f"row {index} must be a mapping, got {type(row).__name__}")
        if "output" not in row:
            raise ValueError(f"row {index} has no 'output' to grade")
        human_pass = human_label(row, index, report.threshold)
        human_score = read_human_score(row, index)
        verdict = judge.score(
            row.get("input"),
            row["output"],
            row.get("expected"),
            criteria=row.get("criteria") or criteria,
        )
        if getattr(verdict, "metadata", {}).get("error"):
            report.n_errors += 1
            continue
        score = float(verdict.score)
        record_verdict(report, row, index, verdict, score, human_pass)
        if human_score is not None:
            judge_scores.append(score)
            human_scores.append(human_score)
    if seen == 0:
        raise ValueError("calibrate_judge needs at least one labelled row")
    if report.n:
        add_agreement_rates(report)
    if judge_scores:
        report.correlation = pearson(judge_scores, human_scores)
        report.mean_abs_error = sum(
            abs(j - h) for j, h in zip(judge_scores, human_scores, strict=True)
        ) / len(judge_scores)
    return report


def pass_mark(judge: Any, threshold: float | None) -> float:
    """``threshold``, or else the judge's ``pass_threshold``, checked to be in [0, 1]."""
    if threshold is None:
        threshold = float(getattr(judge, "pass_threshold", 0.6))
    if isinstance(threshold, bool) or not 0.0 <= float(threshold) <= 1.0:
        raise ValueError(f"threshold must be in [0, 1], got {threshold!r}")
    return float(threshold)


def record_verdict(
    report: JudgeCalibration,
    row: Mapping[str, Any],
    index: int,
    verdict: Any,
    score: float,
    human_pass: bool,
) -> None:
    """Count one graded row in ``report``, and keep it for reading if judge and human disagree."""
    judge_pass = score >= report.threshold
    report.n += 1
    if judge_pass and human_pass:
        report.true_positive += 1
    elif judge_pass and not human_pass:
        report.false_positive += 1
    elif not judge_pass and human_pass:
        report.false_negative += 1
    else:
        report.true_negative += 1
    if judge_pass != human_pass:
        report.disagreements.append(
            {
                "index": index,
                "input": row.get("input"),
                "output": row["output"],
                "human": "pass" if human_pass else "fail",
                "judge": "pass" if judge_pass else "fail",
                "judge_score": score,
                "judge_reasoning": getattr(verdict, "reasoning", ""),
            }
        )


def add_agreement_rates(report: JudgeCalibration) -> None:
    """Set accuracy, Cohen's kappa, precision and recall from the confusion counts.

    Kappa stays ``None`` when each side gave one answer to every row: agreement
    beyond chance is then undefined, and reporting 1.0 would flatter the judge.
    """
    agree = report.true_positive + report.true_negative
    report.accuracy = agree / report.n
    judge_yes = (report.true_positive + report.false_positive) / report.n
    human_yes = (report.true_positive + report.false_negative) / report.n
    by_chance = judge_yes * human_yes + (1 - judge_yes) * (1 - human_yes)
    if by_chance < 1.0:
        report.cohen_kappa = (report.accuracy - by_chance) / (1.0 - by_chance)
    judged_pass = report.true_positive + report.false_positive
    human_passes = report.true_positive + report.false_negative
    report.precision = report.true_positive / judged_pass if judged_pass else None
    report.recall = report.true_positive / human_passes if human_passes else None


def load_labelled_rows(path: str | Path) -> list[dict[str, Any]]:
    """Read labelled rows from a ``.jsonl``, ``.json`` (a list) or ``.csv`` file.

    Columns / keys: ``input``, ``output``, optional ``expected`` and
    ``criteria``, and ``label`` and/or ``human_score`` (see
    :func:`calibrate_judge`).
    """
    source = Path(path)
    suffix = source.suffix.lower()
    if suffix not in (".jsonl", ".ndjson", ".json", ".csv"):
        raise ValueError(f"{source}: unknown format {suffix!r} (use .jsonl, .json or .csv)")
    text = source.read_text(encoding="utf-8")
    rows: list[Any]
    if suffix in (".jsonl", ".ndjson"):
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    elif suffix == ".json":
        loaded = json.loads(text)
        if not isinstance(loaded, list):
            raise ValueError(f"{source}: expected a JSON list of rows")
        rows = loaded
    else:
        rows = list(csv.DictReader(text.splitlines()))
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"{source}: row {index} is not an object")
    return rows


def calibrate_judge_from_file(
    judge: Any,
    path: str | Path,
    *,
    threshold: float | None = None,
    criteria: str | None = None,
) -> JudgeCalibration:
    """:func:`calibrate_judge` over the rows in ``path`` (see :func:`load_labelled_rows`)."""
    return calibrate_judge(judge, load_labelled_rows(path), threshold=threshold, criteria=criteria)


__all__ = [
    "JudgeCalibration",
    "calibrate_judge",
    "calibrate_judge_from_file",
    "load_labelled_rows",
]
