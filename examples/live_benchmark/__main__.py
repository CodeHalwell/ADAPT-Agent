"""Run a bounded comparison against a locally installed Ollama model."""

import argparse
import hashlib
import json
import math
import platform
from importlib.metadata import version
from pathlib import Path

from .adapters import ADAPTERS
from .components import ComponentExperiment, alternatives, component_bound, component_graph
from .experiment import Experiment, save, select_cases
from .ollama import MODEL, Ollama
from .reference import check_reference, previous_router
from .results import summarise
from .tasks import TASKS, load_rows, routing_study


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--framework", choices=ADAPTERS, required=True)
    parser.add_argument("--shape", choices=["all", *TASKS], default="all")
    parser.add_argument(
        "--study", choices=["prompts", "routing", "components", "joint"], default="prompts"
    )
    parser.add_argument("--mode", choices=["pilot", "full"], default="pilot")
    parser.add_argument(
        "--check-previous-router",
        action="store_true",
        help="Also require a gain over the previous constrained graph router",
    )
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-calls", type=int, default=750)
    parser.add_argument("--max-mean-tokens", type=float)
    parser.add_argument("--max-mean-ms", type=float)
    parser.add_argument("--gbp-per-million", nargs=2, type=float, metavar=("INPUT", "OUTPUT"))
    args = parser.parse_args()
    if args.study == "routing" and args.shape not in ("all", "graph"):
        parser.error("The routing study requires the graph workload")
    if args.check_previous_router and (
        args.study not in ("components", "joint") or args.shape != "graph"
    ):
        parser.error(
            "--check-previous-router requires --study components or joint with --shape graph"
        )
    for value in (args.max_calls, args.max_mean_tokens, args.max_mean_ms):
        if value is not None and (not math.isfinite(value) or value <= 0):
            parser.error("Limits must be positive and finite")
    if any(not math.isfinite(rate) or rate < 0 for rate in args.gbp_per_million or []):
        parser.error("Token prices must be finite and non-negative")
    return args


def fingerprint(task, rows, study="prompts"):
    parts = [rows, task.prompts, task.candidate, task.focus]
    if task.choices:
        parts.append(task.choices)
    if study in ("components", "joint"):
        parts.append(alternatives(task))
    text = json.dumps(parts, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()


def call_bound(datasets):
    return sum(
        2 * len(rows) * (2 if shape == "hierarchy" else len(TASKS[shape].prompts))
        for shape, rows in datasets.items()
    )


def run_task(task, rows, args, model):
    shape = task.shape
    folder = args.output / shape
    folder.mkdir()
    count = model.count
    print(f"{shape} · {len(rows)} cases per arm", flush=True)
    experiment = ComponentExperiment if args.study in ("components", "joint") else Experiment
    ex = experiment(args.framework, model, task, rows, folder)
    if args.study == "joint":
        control = ComponentExperiment(args.framework, model, task, rows, folder / "singles")
        control.folder.mkdir()
        control_verified, control_rows = control.measure()
        ex.shared = control.measurements
        ex.max_pair_trials = 1
    verified, measurements = ex.measure()
    result = summarise(
        measurements,
        verified,
        args.mode,
        args.gbp_per_million,
        args.max_mean_tokens,
        args.max_mean_ms,
    )
    if args.study == "joint":
        control_arm = "challenger" if control_verified else "baseline"
        reference = [row for row in control_rows if row["arm"] == control_arm]
        result["single_changes_arm"] = control_arm
        check_reference(
            result, measurements, reference, args.gbp_per_million, name="single changes"
        )
    if args.check_previous_router:
        previous = previous_router(args.framework, model, task, rows, folder / "previous")
        check_reference(result, measurements, previous, args.gbp_per_million)
    save(folder / "summary.json", result)
    test = result["splits"]["test"]
    label = "test" if verified else "test (diagnostic replay)"
    print(
        f"{shape} · {label} {test['baseline']['correct']} → {test['challenger']['correct']}"
        f" of {test['baseline']['n']} · {model.count-count} model calls · {result['decision']}",
        flush=True,
    )


def workloads(args):
    if args.study == "routing":
        task, rows = routing_study()
        return {"graph": task}, {"graph": select_cases(rows, args.mode)}
    chosen = list(TASKS) if args.shape == "all" else [args.shape]
    tasks = {name: TASKS[name] for name in chosen}
    rows = {name: load_rows(name) for name in chosen}
    if args.study in ("components", "joint") and "graph" in chosen:
        tasks["graph"], rows["graph"] = component_graph(joint=args.study == "joint")
    return tasks, {name: select_cases(rows[name], args.mode) for name in chosen}


def main():
    args = arguments()
    tasks, datasets = workloads(args)
    bound = (
        component_bound(datasets, joint=args.study == "joint")
        if args.study in ("components", "joint")
        else call_bound(datasets)
    )
    if args.check_previous_router:
        bound += sum(case["split"] != "train" for case in datasets["graph"])
    if bound > args.max_calls:
        raise SystemExit(
            f"Up to {bound} model calls required. Choose fewer tasks or raise --max-calls."
        )
    print(f"{args.framework} · {args.mode} · up to {bound} local model calls", flush=True)
    sdk = ADAPTERS[args.framework]
    args.output.mkdir(parents=True, exist_ok=False)
    model = Ollama(args.model, args.max_calls)
    manifest = {
        "framework": args.framework,
        "sdk": version(sdk),
        "python": platform.python_version(),
        "ollama": model.version,
        "mode": args.mode,
        "model": args.model,
        "digest": model.digest,
        "options": dict(model.options, think=False),
        "gbp_per_million": args.gbp_per_million,
        "limits": {
            "calls": args.max_calls,
            "mean_ms": args.max_mean_ms,
            "mean_tokens": args.max_mean_tokens,
        },
        "study": args.study,
        "check_previous_router": args.check_previous_router,
        "case_counts": {name: len(rows) for name, rows in datasets.items()},
        "datasets": {
            name: fingerprint(tasks[name], rows, args.study) for name, rows in datasets.items()
        },
        "complete": False,
    }
    path = args.output / "manifest.json"
    save(path, manifest)
    for shape, rows in datasets.items():
        run_task(tasks[shape], rows, args, model)
    model.verify()
    save(path, dict(manifest, complete=True, model_calls=model.count))


if __name__ == "__main__":
    main()
