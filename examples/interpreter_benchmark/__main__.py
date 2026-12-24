"""Compare an agent that calls its tools with one that writes code to call them.

    python -m examples.interpreter_benchmark --model ollama:qwen3.5:2b \\
        --split dev --output dist/interpreter/try

Run the same command again to carry on where it stopped. See README.md.
"""

from __future__ import annotations

import argparse
import json
import platform
from collections.abc import Sequence
from importlib.metadata import version
from pathlib import Path
from typing import Any

from adapt_agent.harness.agent import tool_provider
from adapt_agent.optimization.pricing import set_model_prices
from examples.live_benchmark.ollama import Ollama, request

from .measure import ARMS, BenchmarkStopped, Setup, measure
from .report import as_text, summarise
from .tasks import PER_KIND, SPLITS, Task, fingerprint, make_tasks

#: What a local model is sent. A thinking model is told not to think, for both agents.
LOCAL_SETTINGS = {"temperature": 0, "seed": 7, "max_tokens": 4096, "reasoning_effort": "none"}
#: The longest task fits in this with room to spare. Ollama's own default can be 4,096.
MIN_CONTEXT = 32_768


def arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", required=True, help="PROVIDER:MODEL, such as ollama:qwen3.5:2b")
    parser.add_argument("--split", choices=SPLITS, default="dev")
    parser.add_argument("--output", type=Path, required=True, help="a folder for the results")
    parser.add_argument("--per-kind", type=int, help="dev only: how many tasks of each of 4 kinds")
    parser.add_argument("--description", type=Path, help="a file with new words for run_code")
    parser.add_argument("--settings", type=json.loads, help="a JSON object of request settings")
    parser.add_argument("--max-usd", type=float, help="the most to spend; needed if not local")
    parser.add_argument(
        "--usd-per-million",
        nargs=2,
        type=float,
        metavar=("INPUT", "OUTPUT"),
        help="what the model costs, for a million tokens; needed if not local",
    )
    args = parser.parse_args(argv)
    problem = misuse(args)
    if problem:
        parser.error(problem)
    return args


def misuse(args: argparse.Namespace) -> str | None:
    """Why these arguments are refused, if they are. The splits that decide keep to the plan."""
    if args.split != "dev" and args.per_kind is not None:
        return "--per-kind is only for --split dev: a verdict needs every task"
    if args.per_kind is not None and not 1 <= args.per_kind <= PER_KIND:
        return f"--per-kind must be from 1 to {PER_KIND}"
    if args.split == "test" and args.description:
        return "--split test is for the interpreter as it ships: judge new words on retest"
    if args.split == "retest" and not args.description:
        return "--split retest is for a new --description, tried once"
    if args.settings is not None and not isinstance(args.settings, dict):
        return "--settings must be a JSON object"
    return None if local_name(args.model) else unpriced(args)


def unpriced(args: argparse.Namespace) -> str | None:
    if args.max_usd is None or args.usd_per_million is None:
        return "a hosted model needs --max-usd and --usd-per-million"
    if not 0 < args.max_usd < float("inf"):
        return "--max-usd must be more than 0"
    return None


def local_name(model: str) -> str | None:
    provider, _, name = model.partition(":")
    return name if provider == "ollama" else None


def check_local(name: str) -> tuple[Ollama, dict[str, Any]]:
    """The local model, and what identifies it.

    Ollama cuts a conversation that outgrows the context it loaded the model
    with. Only the agent that reads the most would meet that, and it would lose
    for no reason of its own.
    """
    local = Ollama(name)
    request("generate", {"model": name}, timeout=300)
    context = next(
        (each.get("context_length") for each in request("ps")["models"] if each["name"] == name),
        None,
    )
    if not context or context < MIN_CONTEXT:
        raise BenchmarkStopped(
            f"Ollama loaded {name} with a context of {context or 'unknown'} tokens. Stop it, and "
            f"start it with OLLAMA_CONTEXT_LENGTH={MIN_CONTEXT} ollama serve"
        )
    return local, {"ollama": local.version, "digest": local.digest, "context": context}


def open_folder(folder: Path, manifest: dict[str, Any]) -> list[dict[str, Any]]:
    """Start ``folder``, or carry on in it: the rows it has. Refused if they are of another run."""
    path = folder / "manifest.json"
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        if any(folder.iterdir()):
            raise BenchmarkStopped(f"{folder} holds something else")
        path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return []
    before = json.loads(path.read_text(encoding="utf-8"))
    changed = sorted(
        key for key in before.keys() | manifest.keys() if before.get(key) != manifest.get(key)
    )
    if changed:
        raise BenchmarkStopped(f"{folder} was started with another {', '.join(changed)}")
    rows = folder / "rows.jsonl"
    lines = rows.read_text(encoding="utf-8").splitlines() if rows.exists() else []
    return [json.loads(each) for each in lines]


def left_to_do(tasks: Sequence[Task], rows: Sequence[dict[str, Any]]) -> list[tuple[Task, str]]:
    """The runs still to make. The agents take turns at going first."""
    done = {(row["task"], row["arm"]) for row in rows}
    order = [
        (task, arm)
        for place, task in enumerate(tasks)
        for arm in (ARMS if place % 2 == 0 else ARMS[::-1])
    ]
    return [(task, arm) for task, arm in order if (task.id, arm) not in done]


def run_all(
    setup: Setup,
    tasks: Sequence[Task],
    rows: list[dict[str, Any]],
    path: Path,
    max_usd: float | None,
) -> None:
    """Make every run that is left, adding each to ``rows`` and to the file as it ends."""
    for task, arm in left_to_do(tasks, rows):
        budget = None
        if max_usd is not None:
            budget = max_usd - sum(row.get("cost") or 0 for row in rows)
            if budget <= 0:
                raise BenchmarkStopped("the spending limit was reached")
        row = measure(setup, task, arm, budget)
        rows.append(row)
        with path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(row) + "\n")
        mark = "right" if row["right"] else "wrong"
        print(f"{len(rows)}/{2 * len(tasks)} {task.id} {arm}: {mark}", flush=True)


def benchmark(args: argparse.Namespace, tasks: Sequence[Task], rows: list[dict[str, Any]]) -> None:
    """Check the set-up, then make the runs that are left, adding them to ``rows``."""
    name = local_name(args.model)
    local, identity = check_local(name) if name else (None, {})
    settings = args.settings if args.settings is not None else (LOCAL_SETTINGS if name else {})
    words = args.description.read_text(encoding="utf-8").strip() if args.description else None
    manifest = {
        "model": args.model,
        "settings": settings,
        "usd_per_million": args.usd_per_million,
        "split": args.split,
        "tasks": len(tasks),
        "fingerprint": fingerprint(tasks),
        "description": words,
        "python": platform.python_version(),
        **{package: version(package) for package in ("adapt-agent", "pydantic-monty")},
        **identity,
    }
    rows += open_folder(args.output, manifest)
    model = tool_provider(args.model)
    if args.usd_per_million:
        set_model_prices({model.model: tuple(args.usd_per_million)})
    setup = Setup(model, settings, args.output / "transcripts.jsonl", words)
    run_all(setup, tasks, rows, args.output / "rows.jsonl", args.max_usd)
    if local:
        local.verify()


def write_report(args: argparse.Namespace, rows: list[dict[str, Any]], stopped: str | None) -> None:
    final = stopped is None and args.split != "dev"
    summary = {**summarise(rows, final=final), "stopped": stopped}
    text = as_text(summary, f"{args.model}, {args.split}")
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (args.output / "report.md").write_text(text, encoding="utf-8")
    print(f"\n{text}")


def main(argv: Sequence[str] | None = None) -> int:
    args = arguments(argv)
    tasks = make_tasks(args.split, args.per_kind or (2 if args.split == "dev" else PER_KIND))
    rows: list[dict[str, Any]] = []
    stopped = None
    try:
        benchmark(args, tasks, rows)
    except (BenchmarkStopped, KeyboardInterrupt) as reason:
        stopped = str(reason) or "interrupted"
    if rows:
        write_report(args, rows, stopped)
    if stopped:
        print(f"Stopped: {stopped}. Run the same command to carry on.")
    return 1 if stopped else 0


if __name__ == "__main__":
    raise SystemExit(main())
