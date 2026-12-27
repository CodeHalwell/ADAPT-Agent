"""Exporting and comparing evaluation runs.

An :class:`~adapt_agent.optimization.evaluation.EvaluationReport` lives in
memory. To gate CI on it, archive it, or ask "did this change make the agent
worse?", it has to become a file and two files have to be comparable. This
module is that layer, and the ``adapt evaluate`` flags ``--output``,
``--junit`` and ``--baseline`` are thin wrappers over it:

* :func:`results_document` / :func:`to_json` -- the full run as JSON: summary,
  completeness, latency percentiles, usage, and one record per row (inputs,
  expected, output, every score, errors, per-turn detail).
* :func:`to_junit` -- JUnit XML, one ``<testcase>`` per row x metric, so any CI
  system renders failing rows natively. Failures carry the expected and actual
  values, truncated, and the whole document is size-capped.
* :func:`compare_runs` -- per-metric deltas between two runs and the rows that
  regressed or improved, matched by row ``id`` when the dataset has one, else
  by position.

Everything here is pure standard library.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any

from adapt_agent.optimization.evaluation import EvaluationReport, ExampleResult
from adapt_agent.optimization.significance import min_rows_for_significance, sign_flip_p_value

#: Version of the results-document layout written by :func:`results_document`.
RESULTS_SCHEMA_VERSION = 1

#: Score differences no larger than this are float noise, never a regression or an improvement.
FLOAT_NOISE = 1e-9

#: Longest rendering of one value (input / expected / output) in an export.
DEFAULT_MAX_FIELD_CHARS = 4_000
#: Size ceiling for a JUnit document; detail is dropped past it, never rows.
DEFAULT_JUNIT_MAX_BYTES = 5_000_000

# XML 1.0 cannot carry most C0 control characters at all, escaped or not.
_XML_ILLEGAL = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f￾￿]")


def truncate(text: str, limit: int) -> str:
    if limit <= 0 or len(text) <= limit:
        return text
    return text[: max(0, limit - 1)] + "…"


def save(text: str, path: str | Path | None) -> str:
    """Write ``text`` and a final newline to ``path`` when one is given; return ``text``."""
    if path is not None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text + "\n", encoding="utf-8")
    return text


def jsonable(value: Any, limit: int) -> Any:
    """A JSON-safe, size-bounded rendering of ``value``.

    Plain JSON values are kept as values so a baseline comparison reads them
    back unchanged; anything else (framework objects) becomes a truncated
    ``repr``-ish string rather than failing the export.
    """
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, str):
        return truncate(value, limit)
    try:
        text = json.dumps(value, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError):
        return truncate(str(value), limit)
    if len(text) <= limit:
        return json.loads(text)
    return truncate(text, limit)


def row_key(row: Mapping[str, Any]) -> str:
    row_id = row.get("id")
    return f"id:{row_id}" if row_id not in (None, "") else f"index:{row.get('index')}"


def index_rows(rows: Any) -> tuple[dict[str, list[Mapping[str, Any]]], set[str]]:
    """Rows by key, in order of appearance, plus the keys that repeat."""
    indexed: dict[str, list[Mapping[str, Any]]] = {}
    duplicates: set[str] = set()
    for row in rows:
        key = row_key(row)
        if key in indexed:
            duplicates.add(key)
        indexed.setdefault(key, []).append(row)
    return indexed, duplicates


def row_record(result: ExampleResult, limit: int) -> dict[str, Any]:
    record: dict[str, Any] = {
        "index": result.index,
        "id": result.row_id,
        "inputs": jsonable(result.inputs, limit),
        "expected": jsonable(result.expected, limit),
        "output": jsonable(result.output, limit),
        "scores": dict(result.scores),
        "error": result.error,
        "error_type": result.error_type,
        "transient": result.transient,
        "transient_metrics": list(result.transient_metrics),
        "not_applicable": list(getattr(result, "not_applicable", ()) or ()),
        "metric_errors": dict(result.metric_errors),
        "latency": result.latency,
        "attempts": result.attempts,
        "usage": dict(result.usage) if result.usage else None,
    }
    if result.turns is not None:
        record["turns"] = [
            {
                **{k: v for k, v in turn.items() if k not in ("input", "output", "expected")},
                "input": jsonable(turn.get("input"), limit),
                "expected": jsonable(turn.get("expected"), limit),
                "output": jsonable(turn.get("output"), limit),
            }
            for turn in result.turns
        ]
    return record


def results_document(
    report: EvaluationReport,
    *,
    max_field_chars: int = DEFAULT_MAX_FIELD_CHARS,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """The full run as a JSON-safe mapping (what :func:`to_json` writes).

    ``summary`` is :meth:`EvaluationReport.to_dict` plus completeness, latency
    percentiles, usage and metric-error counts; ``rows`` holds every *stored*
    per-row record (``max_results`` bounds that; ``summary.n_evaluated`` is
    always the true row count).
    """
    summary = report.to_dict()
    summary.update(
        {
            "completeness": report.completeness(),
            "latency_p50": report.latency_p50,
            "latency_p95": report.latency_p95,
            "usage": dict(report.usage),
            "n_metric_errors": report.n_metric_errors,
            "n_agent_errors": report.n_agent_errors,
            "transient_by_metric": dict(report.transient_by_metric),
            "n_not_applicable": dict(getattr(report, "n_not_applicable", {}) or {}),
        }
    )
    return {
        "schema": "adapt-agent/eval-results",
        "schema_version": RESULTS_SCHEMA_VERSION,
        "metadata": dict(metadata or {}),
        "summary": summary,
        "rows": [row_record(r, max_field_chars) for r in report.results],
    }


def to_json(
    report: EvaluationReport,
    path: str | Path | None = None,
    *,
    max_field_chars: int = DEFAULT_MAX_FIELD_CHARS,
    metadata: Mapping[str, Any] | None = None,
) -> str:
    """Serialise :func:`results_document` to JSON, writing ``path`` when given."""
    text = json.dumps(
        results_document(report, max_field_chars=max_field_chars, metadata=metadata),
        indent=2,
        ensure_ascii=False,
        default=str,
    )
    return save(text, path)


def load_results(path: str | Path) -> dict[str, Any]:
    """Read a results document written by :func:`to_json`.

    Raises:
        ValueError: If the file is not a results document.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "summary" not in data or "rows" not in data:
        raise ValueError(
            f"{path} is not an evaluation results file (write one with "
            "`adapt evaluate --output` or reporting.to_json)"
        )
    return data


# -- JUnit ---------------------------------------------------------------------


def xml_text(value: Any, limit: int) -> str:
    rendered = value if isinstance(value, str) else json.dumps(jsonable(value, limit), default=str)
    return _XML_ILLEGAL.sub("�", truncate(str(rendered), limit))


def row_label(result: ExampleResult) -> str:
    label = f"row {result.index}"
    return f"{label} [{result.row_id}]" if result.row_id else label


def threshold_for(
    thresholds: float | Mapping[str, float] | None, metric: str, default: float
) -> float:
    if isinstance(thresholds, Mapping):
        return float(thresholds.get(metric, default))
    if thresholds is not None:
        return float(thresholds)
    return default


def case_verdict(
    result: ExampleResult,
    metric: str,
    score: float,
    thresholds: float | Mapping[str, float] | None,
    default_threshold: float,
) -> tuple[str, dict[str, str]] | None:
    """The ``<skipped>``, ``<error>`` or ``<failure>`` a test case carries, as a tag
    and its attributes, or ``None`` when the case passed."""
    if metric in result.transient_metrics:
        return "skipped", {"message": "dropped as a transient infrastructure fault"}
    if metric in (getattr(result, "not_applicable", ()) or ()):
        return "skipped", {"message": "not applicable to this row (no reference)"}
    if result.error is not None and not result.transient:
        attrs = {"message": xml_text(result.error, 300), "type": result.error_type or "AgentError"}
        return "error", attrs
    cutoff = threshold_for(thresholds, metric, default_threshold)
    metric_error = result.metric_errors.get(metric)
    if metric_error is not None:
        return "failure", {"message": xml_text(f"{metric} errored: {metric_error}", 300)}
    if score < cutoff:
        return "failure", {"message": xml_text(f"{metric} = {score:.4f} < {cutoff:.4f}", 300)}
    return None


def case_detail(tag: str, result: ExampleResult, limit: int) -> str:
    """The body of an ``<error>`` (the input) or a ``<failure>`` (expected, actual, input)."""
    if tag == "error":
        return xml_text(result.inputs, limit)
    return (
        f"expected: {xml_text(result.expected, limit)}\n"
        f"actual:   {xml_text(result.output, limit)}\n"
        f"input:    {xml_text(result.inputs, limit)}"
    )


#: The suite counter each kind of non-passing case is tallied under.
_CASE_COUNTERS = {"skipped": "skipped", "error": "errors", "failure": "failures"}


def to_junit(
    report: EvaluationReport,
    path: str | Path | None = None,
    *,
    thresholds: float | Mapping[str, float] | None = None,
    suite_name: str = "adapt-agent-eval",
    max_field_chars: int = 1_000,
    max_bytes: int = DEFAULT_JUNIT_MAX_BYTES,
) -> str:
    """Render the run as JUnit XML: one ``<testcase>`` per row x metric.

    A case *fails* when its score is below its threshold -- ``thresholds`` as
    one number for every metric or a per-metric mapping, defaulting to the
    report's ``failure_threshold`` -- and carries the expected and actual
    values in the failure body. A row the agent raised on is an ``<error>``;
    a row dropped as a transient infrastructure fault is ``<skipped>`` (it
    was not measured), and so is a metric that does not apply to a row (a
    reference metric on a row with no ``expected``). Stored rows only (``max_results`` bounds them).

    Once the document approaches ``max_bytes``, failure bodies are reduced to
    their one-line message; cases are never dropped, so the pass/fail counts
    stay exact.
    """
    suite = ET.Element("testsuite", name=suite_name)
    counts = {"tests": 0, "failures": 0, "errors": 0, "skipped": 0}
    budget = max_bytes
    for result in report.results:
        label = row_label(result)
        for metric, score in sorted(result.scores.items()):
            counts["tests"] += 1
            case = ET.SubElement(
                suite,
                "testcase",
                classname=f"{suite_name}.{metric}",
                name=label,
                time=f"{result.latency:.6f}",
            )
            verdict = case_verdict(result, metric, score, thresholds, report.failure_threshold)
            if verdict is None:
                continue
            tag, attrs = verdict
            counts[_CASE_COUNTERS[tag]] += 1
            node = ET.SubElement(case, tag, attrs)
            if tag != "skipped" and budget > 0:
                node.text = case_detail(tag, result, max_field_chars)
                budget -= len(node.text) + 200
    for key, value in counts.items():
        suite.set(key, str(value))
    if budget <= 0:
        suite.set("truncated", "true")
    root = ET.Element("testsuites")
    root.append(suite)
    text = ET.tostring(root, encoding="unicode")
    return save('<?xml version="1.0" encoding="UTF-8"?>\n' + text, path)


# -- comparison ----------------------------------------------------------------


@dataclass
class RunComparison:
    """The difference between a run and a baseline run.

    ``metrics`` maps each metric present in both runs to ``{"baseline",
    "current", "delta"}``. ``regressed_rows`` / ``improved_rows`` list
    ``{"key", "metric", "baseline", "current"}`` for rows whose score moved by
    more than ``tolerance``; ``new_rows`` / ``missing_rows`` are row keys
    present in only one run. ``warnings`` flags anything that makes the
    comparison less than like-for-like (a partial run on either side, a
    different primary metric, rows matched by position, baseline rows that
    are gone, ids that repeat).

    ``tolerance`` applies to metric aggregates and ``row_tolerance`` to single
    rows. Differences no larger than :data:`FLOAT_NOISE` never count, whatever
    the tolerances, so re-serialised floats cannot fail a gate. With
    ``fail_on_missing`` set, baseline rows absent from the current run count
    as a regression: deleting the rows an agent fails is otherwise the
    cheapest way to raise its score.

    With ``alpha`` set, a metric regresses only if it also dropped by more
    than chance explains (see :attr:`p_values`), and a single row never does:
    ``regressed_rows`` then only lists them.
    """

    metrics: dict[str, dict[str, float]] = field(default_factory=dict)
    regressed_rows: list[dict[str, Any]] = field(default_factory=list)
    improved_rows: list[dict[str, Any]] = field(default_factory=list)
    new_rows: list[str] = field(default_factory=list)
    missing_rows: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    tolerance: float = 0.0
    row_tolerance: float = 0.0
    duplicate_rows: list[str] = field(default_factory=list)
    fail_on_missing: bool = False
    #: Metrics the baseline scored and the current run does not.
    missing_metrics: list[str] = field(default_factory=list)
    truncated_runs: list[str] = field(default_factory=list, init=False)
    #: The share of unchanged agents the gate may fail, when it is to allow for chance.
    alpha: float | None = None
    #: Each metric's differences, current minus baseline, on the rows both runs scored.
    deltas: dict[str, list[float]] = field(default_factory=dict, repr=False)

    @cached_property
    def p_values(self) -> dict[str, float]:
        """For each metric, how often an unchanged agent would do at least this
        badly: a paired test over the rows both runs scored (see
        :mod:`~adapt_agent.optimization.significance`)."""
        return {
            metric: sign_flip_p_value([-delta for delta in deltas])
            for metric, deltas in sorted(self.deltas.items())
        }

    @property
    def undecided(self) -> list[str]:
        """With ``alpha`` set, the metrics with too few rows for a drop to show by itself."""
        if self.alpha is None:
            return []
        needed = min_rows_for_significance(self.alpha / max(1, len(self.deltas)))
        return sorted(metric for metric, rows in self.deltas.items() if len(rows) < needed)

    @property
    def cannot_fail(self) -> bool:
        """With ``alpha`` set, whether no metric has the rows for a drop to show."""
        return self.alpha is not None and self.undecided == sorted(self.deltas)

    @property
    def regressed_metrics(self) -> list[str]:
        """Metrics whose aggregate dropped by more than ``tolerance``; with
        ``alpha`` set, those whose rows did, and by more than chance explains."""
        slack = max(self.tolerance, FLOAT_NOISE)
        if self.alpha is None:
            return sorted(m for m, d in self.metrics.items() if d["delta"] < -slack)
        means = {m: sum(self.deltas[m]) / len(self.deltas[m]) for m in self.deltas}
        return sorted(m for m in beyond_chance(self.p_values, self.alpha) if means[m] < -slack)

    @property
    def is_worse(self) -> bool:
        """A metric regressed or, unless ``alpha`` is set, a single row did."""
        return bool(self.regressed_metrics or (self.alpha is None and self.regressed_rows))

    @property
    def has_regression(self) -> bool:
        """A metric's aggregate dropped, or a row's score did (see :attr:`is_worse`).

        Also true when ``fail_on_missing`` is set and baseline rows -- or a
        whole metric the baseline scored -- are absent from the current run,
        or truncated records prevent a complete comparison.
        """
        if self.fail_on_missing and (
            self.missing_rows or self.missing_metrics or self.truncated_runs
        ):
            return True
        return self.is_worse

    def to_dict(self) -> dict[str, Any]:
        out = {
            "metrics": {k: dict(v) for k, v in self.metrics.items()},
            "regressed_metrics": self.regressed_metrics,
            "regressed_rows": list(self.regressed_rows),
            "improved_rows": list(self.improved_rows),
            "new_rows": list(self.new_rows),
            "missing_rows": list(self.missing_rows),
            "missing_metrics": list(self.missing_metrics),
            "truncated_runs": list(self.truncated_runs),
            "duplicate_rows": list(self.duplicate_rows),
            "warnings": list(self.warnings),
            "tolerance": self.tolerance,
            "row_tolerance": self.row_tolerance,
            "fail_on_missing": self.fail_on_missing,
            "has_regression": self.has_regression,
        }
        if self.alpha is not None:
            out.update(alpha=self.alpha, p_values=self.p_values, undecided=self.undecided)
        return out


def beyond_chance(p_values: Mapping[str, float], alpha: float) -> list[str]:
    """The metrics whose p-value counts at ``alpha`` when several are tested at once.

    Holm's method: the smallest is held to ``alpha`` over the number of
    metrics, the next to ``alpha`` over one fewer, and so on until one fails.
    With nothing changed, the chance of naming any metric is at most ``alpha``.
    """
    named: list[str] = []
    for metric in sorted(p_values, key=lambda each: p_values[each]):
        if p_values[metric] > alpha / (len(p_values) - len(named)):
            break
        named.append(metric)
    return named


def as_document(run: EvaluationReport | Mapping[str, Any]) -> Mapping[str, Any]:
    if isinstance(run, EvaluationReport):
        return results_document(run)
    if "summary" not in run or "rows" not in run:
        raise ValueError("expected an EvaluationReport or a results document (see to_json)")
    return run


def compare_runs(
    current: EvaluationReport | Mapping[str, Any],
    baseline: EvaluationReport | Mapping[str, Any],
    *,
    tolerance: float = 0.0,
    row_tolerance: float | None = None,
    fail_on_missing: bool = False,
    alpha: float | None = None,
) -> RunComparison:
    """Compare ``current`` with ``baseline``: aggregate deltas and moved rows.

    Either side may be a live report or a results document read back with
    :func:`load_results`. Rows are matched by their dataset ``id`` when both
    runs carry one (stable across reordering), otherwise by position -- which
    is flagged in ``warnings``, because inserting a row then shifts every match.
    A row excluded as transient on either side is not compared for the metric
    it lost, and neither is a metric that was not applicable to the row on
    either side (its stored score is a placeholder, not a measurement).

    Args:
        tolerance: How far a metric's aggregate may drop before it counts as a
            regression. The default ``0.0`` suits an agent that always answers
            the same, scored by deterministic metrics. For any other, set ``alpha``.
        row_tolerance: The same for a single row's score. Defaults to
            ``tolerance``, so a pass/fail row that flips is a regression
            whatever the ``tolerance``.
        fail_on_missing: Treat baseline rows, and whole metrics the baseline
            scored, that are absent from the current run as a regression (they
            are always reported in ``missing_rows`` / ``missing_metrics`` and
            ``warnings``). This also fails when either run stored fewer records
            than it evaluated, so a full comparison is impossible.
        alpha: For an agent, or a judge, whose answers vary: count a drop only
            if it is more than chance explains. An unchanged agent passes some
            rows it failed last time and fails others, so nearly every run has a
            row that dropped. A paired test over the rows asks whether the drops
            outweigh the gains, and fails an unchanged agent in at most this
            share of comparisons (``0.05`` is usual), however many metrics there
            are. ``tolerance`` still applies to the mean over the rows, and
            single rows are listed but never fail the gate. It takes a few dozen
            rows to notice even a large drop: see ``undecided``.
    """
    check_gate(tolerance, row_tolerance, alpha)
    row_tol = tolerance if row_tolerance is None else row_tolerance
    cur, base = as_document(current), as_document(baseline)
    out = RunComparison(
        tolerance=tolerance, row_tolerance=row_tol, fail_on_missing=fail_on_missing, alpha=alpha
    )
    compare_summaries(out, cur, base)
    compare_records(out, cur["rows"], base["rows"])
    if out.undecided:
        out.warnings.append(
            f"too few rows to tell a drop in {out.undecided} from chance at alpha={alpha:g}"
        )
    return out


def check_gate(tolerance: float, row_tolerance: float | None, alpha: float | None) -> None:
    """Refuse a tolerance below 0 or an ``alpha`` that is not between 0 and 1."""
    options = {"tolerance": tolerance, "row_tolerance": row_tolerance, "alpha": alpha}
    for label, value in options.items():
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{label} must be a number, got {value!r}")
        if label == "alpha" and not 0 < value < 1:
            raise ValueError(f"alpha must be between 0 and 1, got {value!r}")
        if not (math.isfinite(value) and value >= 0):
            raise ValueError(f"{label} must be finite and >= 0, got {value!r}")


def compare_summaries(out: RunComparison, cur: Mapping[str, Any], base: Mapping[str, Any]) -> None:
    cur_agg = cur["summary"].get("aggregate", {})
    base_agg = base["summary"].get("aggregate", {})
    for metric in sorted(set(cur_agg) & set(base_agg)):
        b, c = float(base_agg[metric]), float(cur_agg[metric])
        out.metrics[metric] = {"baseline": b, "current": c, "delta": c - b}
    only = sorted(set(cur_agg) ^ set(base_agg))
    if only:
        out.warnings.append(f"metrics present in only one run were not compared: {only}")
    out.missing_metrics = sorted(set(base_agg) - set(cur_agg))
    if out.missing_metrics:
        out.warnings.append(
            f"the current run does not score {out.missing_metrics}, which the baseline did; "
            "removing a metric an agent fails hides the failure"
        )
    if cur["summary"].get("primary_metric") != base["summary"].get("primary_metric"):
        out.warnings.append("the two runs have different primary metrics")
    for label, doc in (("current", cur), ("baseline", base)):
        stored = len(doc["rows"])
        total = doc["summary"].get("n_evaluated", stored)
        if stored < total:
            out.truncated_runs.append(label)
            out.warnings.append(
                f"the {label} run is truncated ({stored} of {total} rows stored). "
                "Raise max_results and rerun to compare all rows."
            )
        if not doc["summary"].get("is_complete", True):
            out.warnings.append(
                f"the {label} run is partial (rows dropped as transient); its aggregates "
                "cover a subset of the dataset"
            )


def compare_records(out: RunComparison, current: Any, baseline: Any) -> None:
    """Match the two runs' rows by key and record the ones that moved.

    Every row is compared, repeats included: the k-th row with an id against
    the baseline's k-th (or its last, if the baseline has fewer). Comparing only
    the first let a repeated id carry a regression unseen.
    """
    cur_rows, cur_dupes = index_rows(current)
    base_rows, base_dupes = index_rows(baseline)
    out.duplicate_rows = sorted(cur_dupes | base_dupes)
    if out.duplicate_rows:
        out.warnings.append(
            f"{len(out.duplicate_rows)} row id(s) appear more than once in a run "
            f"({', '.join(out.duplicate_rows[:5])}{', ...' if len(out.duplicate_rows) > 5 else ''}); "
            "repeats are compared in order of appearance, which is only like-for-like "
            "if both runs repeat them the same way. Make dataset ids unique."
        )
    if any(k.startswith("index:") for k in (*cur_rows, *base_rows)):
        out.warnings.append(
            "rows without an 'id' were matched by position; give dataset rows an 'id' "
            "so a reordered or extended dataset still compares like-for-like"
        )
    out.new_rows = sorted(set(cur_rows) - set(base_rows))
    out.missing_rows = sorted(set(base_rows) - set(cur_rows))
    if out.missing_rows:
        out.warnings.append(
            f"{len(out.missing_rows)} baseline row(s) are missing from the current run; "
            "the aggregates are not over the same rows, and dropping rows an agent fails "
            "raises its score"
        )
    for key in sorted(set(cur_rows) & set(base_rows)):
        base_group = base_rows[key]
        for position, c_row in enumerate(cur_rows[key]):
            b_row = base_group[min(position, len(base_group) - 1)]
            compare_row(out, key, c_row, b_row)


def compare_row(
    out: RunComparison, key: str, c_row: Mapping[str, Any], b_row: Mapping[str, Any]
) -> None:
    row_slack = max(out.row_tolerance, FLOAT_NOISE)
    skip = {
        metric
        for row in (c_row, b_row)
        for field in ("transient_metrics", "not_applicable")
        for metric in row.get(field) or ()
    }
    for metric in sorted(set(c_row.get("scores", {})) & set(b_row.get("scores", {}))):
        if metric in skip:
            continue
        b, c = float(b_row["scores"][metric]), float(c_row["scores"][metric])
        out.deltas.setdefault(metric, []).append(c - b)
        entry = {"key": key, "metric": metric, "baseline": b, "current": c}
        if c < b - row_slack:
            out.regressed_rows.append(entry)
        elif c > b + row_slack:
            out.improved_rows.append(entry)


__all__ = [
    "FLOAT_NOISE",
    "RESULTS_SCHEMA_VERSION",
    "RunComparison",
    "compare_runs",
    "load_results",
    "results_document",
    "to_json",
    "to_junit",
]
