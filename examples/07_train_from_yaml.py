"""Example 07: "Train" an agent from a declarative config (offline, no network).

This mirrors example 06 but drives the whole optimization run from a single
:class:`~adapt_agent.optimization.config.TrainingConfig` -- the same structure you
would normally write in a ``train.yaml`` file and run with::

    adapt-agent train train.yaml

(``train`` is ``optimize`` driven by a file instead of flags. A complete file
that runs as it stands is ``examples/train.example.yaml``: ``cd examples &&
adapt train train.example.yaml``.)

Here we build the config in-process and point it at agent code defined in this
very module (``__main__``), so the example runs with no API key and no network.
Swap the ``judge`` block for a real provider (``anthropic`` / ``openai`` / ...)
and point ``dataset.path`` at your golden data to train for real. The judge can be
flipped into an *adversary* with ``adversarial: true`` -- it then grades like a
harsh critic and proposes new tools/skills via ``optimizer.suggest_tools``.

The golden dataset has twelve rows: enough for a gain on every row to be
statistically significant. With three, the same gain would be reported as
unproven. The prefix knob is one no framework exposes, so the config declares
it explicitly; a temperature bound that exceeded the provider's range would be
clamped with a warning rather than crashing the run.

Run it with:

    python examples/07_train_from_yaml.py
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from adapt_agent.optimization.config import parse_training_config, run_training

# Agent code "spread across the project": an orchestrator with one tunable prefix knob.


class Cfg:
    """Holds the live, tunable knob the optimizer will rewrite in place."""

    prefix = ""


cfg = Cfg()


def run(question: str) -> str:
    """The system entrypoint (could route to many sub-agents)."""
    return f"{cfg.prefix}{question}"


def main() -> None:
    # 1. A golden dataset on disk (any of jsonl/json/csv), big enough to be significant.
    countries = (
        "France Japan Italy Egypt Spain Kenya Peru Norway Ghana Greece Ireland Portugal"
    ).split()
    rows = [{"input": c, "expected": f"ANSWER:{c}"} for c in countries]
    tmp = Path(tempfile.mkdtemp())
    data_path = tmp / "golden.jsonl"
    data_path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

    # 2. The training config (this is exactly what a YAML file encodes).
    config = parse_training_config(
        {
            "target": {
                "entrypoint": "__main__:run",  # callable input -> output
                "components": {"cfg": "__main__:cfg"},  # live knobs live here
            },
            "dataset": {"path": str(data_path), "format": "jsonl"},
            "metrics": ["exact_match"],
            "optimizer": {"type": "coordinate_ascent", "max_evals": 10, "seed": 0},
            # No framework exposes this knob, so it is declared explicitly.
            "parameters": [
                {
                    "name": "cfg.prefix",
                    "kind": "prompt",
                    "component": "cfg",
                    "attr": "prefix",
                    "candidates": ["", "ANSWER:"],
                }
            ],
        }
    )

    print("Baseline answer for France:", run("France"))
    result = run_training(config)

    print("\nResult:", result)
    print(
        "Verdict:",
        (
            "a confirmed improvement"
            if result.improved
            else "not confirmed (too few rows, or the gain did not hold)"
        ),
    )
    print("Best config:", result.best_config)
    print("Final prefix applied in place:", repr(cfg.prefix))
    print("Answer for France now:", run("France"))
    if result.recommendations:
        print("\nNotes from the run (advisory):")
        for tip in result.recommendations:
            print("  -", tip)


if __name__ == "__main__":
    main()
