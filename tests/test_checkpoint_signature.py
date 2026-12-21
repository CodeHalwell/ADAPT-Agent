"""A checkpoint must resume in a new process after edits that change no scoring code.

The harness signature in a checkpoint's header once hashed ``marshal.dumps`` of
each metric's code. That output carries the file name, the line numbers and
which constants happen to be shared, so a crashed run could not be resumed
after adding a comment above the metric, after a notebook kernel restart, on
Python 3.10/3.11 when a metric held a set literal, or once a module had been
loaded from ``.pyc``. Each was reported as "written by ... a different harness".
"""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

import adapt_agent
from adapt_agent.optimization.optimizers import callable_signature

PACKAGE_ROOT = Path(adapt_agent.__file__).resolve().parent.parent

METRIC = """
def score(output, expected):
    words = {"yes", "y", "true", "correct", "affirmative"}
    normalise = lambda text: str(text).strip().lower()
    return 1.0 if normalise(output) in words else 0.25
"""


def define(source: str, *, filename: str, leading_lines: int = 0):
    namespace = {"__name__": "user_metrics"}
    exec(compile("\n" * leading_lines + source, filename, "exec"), namespace)
    return namespace["score"]


def make_env(**extra: str) -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(PACKAGE_ROOT), env.get("PYTHONPATH")]))
    env.update(extra)
    return env


def test_the_signature_ignores_where_the_code_lives():
    here = define(METRIC, filename="/work/metrics.py")
    moved = define(METRIC, filename="/tmp/ipykernel_4242/cell.py", leading_lines=7)
    assert callable_signature(here) == callable_signature(moved)


@pytest.mark.parametrize(
    "changed",
    [
        METRIC.replace("0.25", "0.5"),  # a constant
        METRIC.replace(".lower()", ".upper()"),  # only an attribute name
        METRIC.replace('"correct", ', ""),  # a set member
        METRIC.replace(".strip()", ".rstrip()"),  # inside the nested lambda
        # How the arguments bind, with the body unchanged.
        METRIC.replace("(output, expected)", "(output, *expected)"),
        METRIC.replace("(output, expected)", "(output, **expected)"),
        METRIC.replace("(output, expected)", "(output, *, expected)"),
        METRIC.replace("(output, expected)", "(output, expected, /)"),
        METRIC.replace("(output, expected)", "(output, reference)"),
    ],
)
def test_the_signature_still_sees_a_change_to_the_scoring_code(changed):
    assert callable_signature(define(METRIC, filename="m.py")) != callable_signature(
        define(changed, filename="m.py")
    )


@pytest.mark.slow
def test_the_harness_signature_is_the_same_in_every_process(tmp_path):
    """Three processes agree, though their different hash seeds reorder sets.

    They share a fresh bytecode cache, so the first compiles every module
    from source and the others load them from ``.pyc``.
    """
    (tmp_path / "user_metrics.py").write_text(METRIC)
    script = textwrap.dedent("""
        import user_metrics
        from adapt_agent.optimization import EvaluationHarness, Metric
        from adapt_agent.optimization.metrics import available_metric_names, get_metric
        from adapt_agent.optimization.optimizers import harness_signature

        metrics = [
            get_metric(name) for name in available_metric_names() if name != "field_match"
        ]
        metrics.append(Metric("mine", user_metrics.score))
        print(harness_signature(EvaluationHarness(metrics, primary_metric="mine")))
        """)
    cache = tmp_path / "pycache"
    signatures = {
        subprocess.run(
            [sys.executable, "-c", script],
            cwd=tmp_path,
            env=make_env(PYTHONHASHSEED=seed, PYTHONPYCACHEPREFIX=str(cache)),
            capture_output=True,
            text=True,
            timeout=120,
            check=True,
        ).stdout.strip()
        for seed in ("1", "2", "3")
    }
    assert len(signatures) == 1 and all(signatures)


SCRIPT = """
import os, sys
from adapt_agent.optimization import (
    CoordinateAscentOptimizer, EvaluationHarness, GoldenDataset, Metric, OptimizableAgent,
    Parameter, ParameterKind,
)

def score(output, expected):
    return 1.0 if output in {expected, expected + "."} else 0.0

state = {"mode": "plain", "calls": 0}

def run(text):
    state["calls"] += 1
    if os.environ.get("CRASH_AT") == str(state["calls"]):
        raise SystemExit(3)
    return text.replace("q", "a") if state["mode"] == "fixed" else text

agent = OptimizableAgent(run, parameters=[Parameter(
    "mode", ParameterKind.HYPERPARAM, candidates=["plain", "fixed"],
    getter=lambda: state["mode"], setter=lambda value: state.update(mode=value))])
data = GoldenDataset.from_list([{"input": f"q{i}", "expected": f"a{i}"} for i in range(12)])
optimizer = CoordinateAscentOptimizer(
    EvaluationHarness([Metric("score", score)]), checkpoint_path=sys.argv[1], holdout_fraction=0
)
print(optimizer.optimize(agent, data).best_config["mode"], state["calls"])
"""


@pytest.mark.slow
def test_a_crashed_run_resumes_after_an_unrelated_edit(tmp_path):
    script = tmp_path / "tune.py"
    script.write_text(SCRIPT)

    def run(checkpoint: str, **env: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, str(script), str(tmp_path / checkpoint)],
            env=make_env(**env),
            capture_output=True,
            text=True,
            timeout=120,
        )

    clean = run("clean.jsonl")
    assert clean.returncode == 0, clean.stderr
    # Late enough to store several evaluations: the first is always re-measured to check it.
    assert run("resume.jsonl", CRASH_AT="40").returncode == 3
    script.write_text("# Retrying after the crash.\n\n" + SCRIPT)
    resumed = run("resume.jsonl")
    assert resumed.returncode == 0, resumed.stderr
    mode, calls = resumed.stdout.split()
    # The stored evaluations were reused, so it needed fewer agent calls.
    assert mode == clean.stdout.split()[0] == "fixed"
    assert int(calls) < int(clean.stdout.split()[1])
