"""Compare two or more complete workflow benchmark runs without model calls."""

import argparse
import json
import math
from html import escape
from pathlib import Path
from statistics import fmean

ARMS = ("baseline", "challenger")
HOLDOUT = ("test", "challenge")
SPLITS = {"train", "validation", *HOLDOUT}
SHAPES = ("single", "sequence", "group_chat", "fan_out", "graph", "hierarchy")
FRAMEWORKS = {
    "langgraph",
    "microsoft",
    "openai-agents",
    "pydantic-ai",
    "google-adk",
    "crewai",
    "claude-agent",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def validate_counts(run):
    if "case_counts" not in run:
        return
    counts = run["case_counts"]
    require(
        isinstance(counts, dict)
        and counts.keys() == run["datasets"].keys()
        and all(type(value) is int and value > 0 for value in counts.values()),
        "Expected positive integer case_counts for each dataset",
    )


def manifests(dirs):
    runs = [read_json(folder / "manifest.json") for folder in dirs]
    first = runs[0]
    require(all(run["complete"] is True for run in runs), "Incomplete run")
    names = [run["framework"] for run in runs]
    require(set(names) <= FRAMEWORKS, "Unsupported framework")
    require(len(names) == len(set(names)), "Expected distinct frameworks")
    missing = object()
    for run in runs:
        run.setdefault("study", "prompts")
        run.setdefault("check_previous_router", False)
        require(run["study"] in ("prompts", "routing", "components", "joint"), "Unknown study")
        validate_counts(run)
        for field in ("mode", "model", "digest", "options", "datasets", "study"):
            require(first[field] == run[field], f"Mismatched {field}")
        for field in (
            "case_counts",
            "limits",
            "gbp_per_million",
            "ollama",
            "check_previous_router",
        ):
            require(first.get(field, missing) == run.get(field, missing), f"Mismatched {field}")
    require(first["mode"] in ("pilot", "full"), "Unknown run mode")
    require(
        first["model"] and first["digest"] and isinstance(first["options"], dict),
        "Missing model settings",
    )
    datasets = first["datasets"]
    require(
        datasets and set(datasets) <= set(SHAPES) and all(datasets.values()),
        "Invalid dataset fingerprints",
    )
    return first, dict(zip(names, dirs, strict=True))


def validate(row):
    require(row["arm"] in ARMS and row["split"] in SPLITS, "Unknown arm or split")
    require(row["input"].strip() and row["calls"], "Missing question or model calls")
    require(all(isinstance(row[k], str) for k in ("expected", "output")), "Missing answer")
    require(all(isinstance(row[k], bool) for k in ("correct", "critical")), "Missing scores")
    require(row["correct"] == (row["output"] == row["expected"]), "Incorrect score")
    for entry in [row, *row["calls"]]:
        require(0 <= entry["latency_ms"] < math.inf, "Invalid latency")
    for call in row["calls"]:
        require(
            call.get("format") is None or isinstance(call["format"], dict), "Invalid call format"
        )
        require(
            all(isinstance(call[k], str) for k in ("role", "system", "user", "output")),
            "Missing call data",
        )
        for field in ("input_tokens", "output_tokens"):
            require(type(call[field]) is int and call[field] >= 0, "Invalid token count")
    for tool in row["tools"]:
        require(
            isinstance(tool["name"], str)
            and tool["name"].strip()
            and isinstance(tool["output"], str),
            "Missing tool data",
        )


def cases(folder, expected_count=None):
    arms = {arm: {} for arm in ARMS}
    seen = set()
    with (folder / "rows.jsonl").open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            validate(row)
            key = row["arm"], " ".join(row["input"].casefold().split())
            require(key not in seen, f"Duplicate question in {folder}")
            seen.add(key)
            arms[row["arm"]][row["input"]] = row
    for arm, group in arms.items():
        if expected_count is not None:
            require(
                len(group) == expected_count,
                f"Expected {expected_count} cases for {arm} in {folder}, got {len(group)}",
            )
        require({r["split"] for r in group.values()} == SPLITS, f"Missing arm or split in {folder}")
    return arms


def questions(group):
    return {q: (r["split"], r["expected"], r["critical"]) for q, r in group.items()}


def challenger_label(summary):
    if summary.get("verified") is False:
        require(summary["decision"] == "keep", "Cannot promote an unverified challenger")
        return "diagnostic replay"
    return "verified winner" if summary["decision"] == "promote" else "challenger"


def metrics(shape, framework, arm, summary, group):
    rows = [r for r in group.values() if r["split"] in HOLDOUT]
    test = [r for r in rows if r["split"] == "test"]
    challenge = [r for r in rows if r["split"] == "challenge"]
    critical = [r for r in challenge if r["critical"]]
    misses = sum(not r["correct"] for r in critical)
    tokens = sum(c["input_tokens"] + c["output_tokens"] for r in rows for c in r["calls"])
    latency = fmean(r["latency_ms"] for r in rows)
    label = challenger_label(summary) if arm == "challenger" else arm
    choice = summary["decision"] if arm == "challenger" else "—"
    return (
        f"| {shape} | {framework} | {label} | {sum(r['correct'] for r in test)}/{len(test)} | "
        f"{sum(r['correct'] for r in challenge)}/{len(challenge)} | "
        f"{misses}/{len(critical)} | {tokens} | {latency:.1f} | {choice} |"
    )


def inputs(shape, row):
    calls = [
        (c["role"], c["system"], c["user"], json.dumps(c.get("format"), sort_keys=True))
        for c in row["calls"]
    ]
    return sorted(calls) if shape == "fan_out" else calls


def cell(text):
    return escape(" ".join(text.split())).replace("|", "&#124;")


def tools(row):
    return ", ".join(f"{cell(t['name'])} ({cell(t['output'])})" for t in row["tools"]) or "—"


def differences(shape, name, arm, left, right):
    for question, row in left.items():
        if row["split"] not in HOLDOUT:
            continue
        other = right[question]
        output = row["output"] != other["output"]
        prompts = inputs(shape, row) != inputs(shape, other)
        changed = output or row["tools"] != other["tools"]
        if changed or prompts:
            line = (
                f"| {shape} | {name} | {arm} | {row['split']} | {cell(question)} | "
                f"{'yes' if output else 'no'} | {'yes' if prompts else 'no'} | "
                f"{cell(row['output'])} | {cell(other['output'])} | {tools(row)} | {tools(other)} |"
            )
            yield arm == "challenger" and changed, line


def shape_report(shape, folders, count):
    runs = {name: cases(folder / shape, count) for name, folder in folders.items()}
    reference = next(iter(runs.values()))
    expected = questions(reference["baseline"])
    rows, mismatches, reasons = [], [], []
    for name, groups in runs.items():
        summary = read_json(folders[name] / shape / "summary.json")
        decision = summary["decision"]
        require(decision in ("keep", "promote"), f"Invalid decision for {shape}")
        if decision == "keep":
            reasons.append(f"{name} chose keep")
        for arm, group in groups.items():
            require(
                questions(group) == expected,
                f"Mismatched questions or labels for {shape} {name} {arm}",
            )
            rows.append(metrics(shape, name, arm, summary, group))
            if groups is not reference:
                mismatches.extend(differences(shape, name, arm, reference[arm], group))
    if any(blocks for blocks, _ in mismatches):
        reasons.append("challenger answers or tool calls differed")
    combined = "keep" if reasons else "promote"
    reason = (
        ", ".join(reasons) or "All frameworks promoted and agreed on challenger answers and tools"
    )
    return rows, f"| {shape} | {combined} | {reason} |", [line for _, line in mismatches]


def reference_metrics(shape, name, summary):
    if not ("single_changes" in summary or "previous_router" in summary):
        return
    control = (
        "Original settings" if summary.get("single_changes_arm") == "baseline" else "Single changes"
    )
    for key, label in (
        ("single_changes", control),
        ("previous_router", "Previous router"),
        ("splits", challenger_label(summary).capitalize()),
    ):
        if key not in summary:
            continue
        arm = "challenger" if key == "splits" else "baseline"
        scores = [summary[key][split][arm] for split in ("validation", "test", "challenge")]
        cells = " | ".join(f"{s['correct']}/{s['n']}" for s in scores)
        misses = sum(s["critical_misses"] for s in scores)
        yield f"| {shape} | {name} | {label} | {cells} | {misses} |"


def reference_table(run, folders):
    lines = []
    for shape in run["datasets"]:
        for name, folder in folders.items():
            summary = read_json(folder / shape / "summary.json")
            lines.extend(reference_metrics(shape, name, summary))
    if not lines:
        return []
    return [
        "",
        "## Results against existing settings",
        "",
        "Critical misses cover validation, test and challenge. The single-change search keeps the original settings if it finds no verified improvement.",
        "",
        "| Shape | Framework | Policy | Validation | Test | Challenge | Critical misses |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: |",
        *lines,
    ]


def compare(first: Path, second: Path, *others: Path) -> str:
    run, folders = manifests((first, second, *others))
    lines = [f"# {run['model']} · {run['mode']} · {run['study']}"]
    if run["mode"] == "pilot":
        lines += ["", "This small pilot checks the workflow. Use a full run to assess performance."]
    lines += [
        "",
        "Tokens and mean latency cover test and challenge cases. A verified winner passed the promotion checks. A diagnostic replay shows an alternative the optimiser rejected.",
        "",
        "| Shape | Framework | Arm | Test correct | Challenge correct | Critical challenge misses | Tokens | Mean ms | Decision |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    decisions, mismatches = [], []
    for shape in run["datasets"]:
        count = run.get("case_counts", {}).get(shape)
        rows, decision, changes = shape_report(shape, folders, count)
        lines.extend(rows)
        decisions.append(decision)
        mismatches.extend(changes)
    lines.extend(["", "| Shape | Combined decision | Reason |", "| --- | --- | --- |", *decisions])
    lines.extend(reference_table(run, folders))
    lines.extend(
        [
            "",
            f"## Test and challenge differences ({len(mismatches)})",
            "",
            f"Each framework is compared with {run['framework']}.",
            "",
        ]
    )
    if mismatches:
        lines.extend(
            [
                "| Shape | Framework | Arm | Split | Question | Output differs | Call inputs differ | Reference answer | Answer | Reference tools | Tools |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
                *mismatches,
            ]
        )
    else:
        lines.append("All final answers, tool calls and model call inputs matched.")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path, metavar="REFERENCE")
    parser.add_argument("others", type=Path, nargs="+", metavar="DIR")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        report = compare(args.first, *args.others)
        if args.output:
            with args.output.open("x", encoding="utf-8") as destination:
                destination.write(report)
        else:
            print(report, end="")
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
