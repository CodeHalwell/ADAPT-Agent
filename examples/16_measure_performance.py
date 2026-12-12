"""Measure the effect of tuning a supplier matcher or a local Ollama agent."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from performance.experiment import run
from performance.on_call import OnCall
from performance.suppliers import SupplierMatcher

AGENTS = {"suppliers": SupplierMatcher, "on_call": OnCall}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=AGENTS, nargs="?", default="suppliers")
    parser.add_argument("--data", type=Path, help="Use your own labelled JSONL cases")
    parser.add_argument("--replay", type=Path, help="Compare a saved candidate on new test cases")
    parser.add_argument("--output", type=Path, help="Keep the reports in a new directory")
    parser.add_argument("--require-gain", action="store_true", help="Exit 1 without a final gain")
    args = parser.parse_args()
    if args.replay and not args.data:
        parser.error("--replay requires a separate --data file containing test cases")
    data = args.data or Path(__file__).with_name("performance") / f"{args.task}.jsonl"
    try:
        with TemporaryDirectory() as tmp:
            folder = args.output or Path(tmp)
            if args.output:
                folder.mkdir(parents=True, exist_ok=False)
            confirmed = run(lambda: AGENTS[args.task]().agent(), data, folder, args.replay)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print("Final improvement confirmed" if confirmed else "No confirmed final improvement")
    if args.require_gain and not confirmed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
