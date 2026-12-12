"""Search on training rows, validate once, then replay on untouched cases."""

import json
from collections.abc import Callable
from pathlib import Path

import adapt_agent
from adapt_agent.optimization import (
    EvaluationHarness,
    EvaluationReport,
    GoldenDataset,
    GridSearchOptimizer,
    OptimizableAgent,
    OptimizationResult,
    RetryPolicy,
    compare_rows,
    exact_match,
    extract_output_text,
    load_tuned_config,
    to_json,
)


class CompleteRuns(EvaluationHarness):
    def evaluate(self, agent, dataset, *, concurrency=None) -> EvaluationReport:
        report = super().evaluate(agent, dataset, concurrency=concurrency)
        if report.n != len(dataset) or not report.is_complete:
            raise ValueError("Incomplete results. Retain one score per input.")
        for row in report.results:
            if row.error or row.metric_errors or row.not_applicable:
                raise ValueError(f"Cannot score {row.inputs!r} ({row.error or row.metric_errors})")
        return report


def splits(path: Path, replay_only: bool) -> dict[str, GoldenDataset]:
    names = ("test",) if replay_only else ("train", "validation", "test")
    groups = {key: [] for key in names}
    seen = set()
    for row in GoldenDataset.from_jsonl(path):
        if row.metadata.get("split") not in groups or not isinstance(row.inputs, str):
            raise ValueError(f"Each case needs a text input and a split in {names}")
        key = " ".join(row.inputs.casefold().split())
        if not key or key in seen or not isinstance(row.expected, str) or not row.expected.strip():
            raise ValueError(f"Empty or repeated case at {row.inputs!r}")
        seen.add(key)
        groups[row.metadata["split"]].append(row)
    if not all(groups.values()):
        raise ValueError(f"Supply rows for each split in {names}")
    return {name: GoldenDataset(rows) for name, rows in groups.items()}


def scores(report: EvaluationReport) -> list[float]:
    return [row.scores[report.primary_metric] for row in report.results]


def replay(
    build: Callable[[], OptimizableAgent],
    harness: CompleteRuns,
    path: Path,
    test: GoldenDataset,
    output: Path,
) -> bool:
    candidate = build()
    config = load_tuned_config(path, agent=candidate)
    if not config or config.check_baseline(candidate):
        raise ValueError("Missing settings or changed baseline")
    candidate.apply(config)
    before = harness.evaluate(build(), test)
    after = harness.evaluate(candidate, test)
    to_json(before, output / "baseline.json")
    to_json(after, output / "replay.json")
    change = compare_rows(scores(before), scores(after), interval=True)
    (output / "comparison.json").write_text(
        json.dumps(change.to_dict(), indent=2), encoding="utf-8"
    )
    show_results(before, after)
    print(change.describe())
    return change.significant


def show_results(before: EvaluationReport, after: EvaluationReport) -> None:
    print(f"Final test ({before.n})  {before.score:.2%} -> {after.score:.2%}")
    print(f"Mean time per case  {before.avg_latency*1000:.2f} -> {after.avg_latency*1000:.2f} ms")
    if before.usage:
        print(
            f"Model calls  {sum(bool(r.usage) for r in before.results)} -> "
            f"{sum(bool(r.usage) for r in after.results)}"
        )
        print(f"Tokens  {before.usage} -> {after.usage}")
    for base, tuned in zip(before.results, after.results, strict=True):
        if base.output != tuned.output or tuned.output != tuned.expected:
            print(f"  {base.inputs!r}  {base.output} -> {tuned.output}  (expected {base.expected})")


def run(
    build: Callable[[], OptimizableAgent], data: Path, output: Path, saved: Path | None = None
) -> bool:
    groups = splits(data, saved is not None)
    target = build()
    print(f"ADAPT-Agent {adapt_agent.__version__}  {target.name}  ({adapt_agent.__file__})")
    print(", ".join(f"{name} {len(rows)}" for name, rows in groups.items()), flush=True)
    harness = CompleteRuns(
        exact_match(normalize=False),
        retry=RetryPolicy(attempts=1),
        output_extractor=extract_output_text,
        max_results=max(map(len, groups.values())),
    )
    if saved:
        return replay(build, harness, saved, groups["test"], output)
    search = GridSearchOptimizer(harness, repeats=1, allow_small_sample=False, seed=0)
    result = search.optimize(target, groups["train"], val_dataset=groups["validation"])
    record_search(result, output, target.name)
    if not result.verified:
        print("Kept baseline.", result.rejected_reason or "No significant training gain.")
        return False
    print(
        f"Validation  {result.validation_baseline_score:.2%} -> {result.validation_score:.2%}"
        f"  p={result.p_value:.5g}"
    )
    print("Selected", result.best_config)
    path = output / "candidate.json"
    result.to_config(path)
    if load_tuned_config(path) != result.best_config:
        raise ValueError("The saved configuration differs from the selected settings")
    return replay(build, harness, path, groups["test"], output)


def record_search(result: OptimizationResult, output: Path, agent: str) -> None:
    print(f"Train baseline  {result.baseline_score:.2%}")
    for index, trial in enumerate(result.history, start=1):
        if trial.error or trial.p_value is None:
            raise ValueError(trial.error or "Missing paired trial scores")
        print(f"  Trial {index}  {trial.score:.2%}  p={trial.p_value:.5g}")
    summary = dict(
        result.to_dict(),
        agent=agent,
        version=adapt_agent.__version__,
        trials=[trial.to_dict() for trial in result.history],
    )
    (output / "search.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
