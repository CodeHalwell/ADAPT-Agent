"""CLI behaviour fixed after the 0.6.0 review: results that could be lost or misread.

Each test pins one way the optimisation commands used to hand back a
confident-looking non-result: a run that could not be saved failing only after
it finished, a tuned config printed and then gone, a config that could not be
checked without running it, and a flag error that showed the wrong usage.
"""

from __future__ import annotations

import json
import pathlib
import sys

import pytest

from adapt_agent import cli
from adapt_agent.cli import main

_AGENT = """
import pathlib

STATE = {"prompt": "Answer the question."}
CALLS = pathlib.Path(__file__).with_suffix(".calls")


def run(q):
    with CALLS.open("a") as handle:
        handle.write("x")
    return "a" + q[1:] if "ONLY" in STATE["prompt"] else "wrong"


def flat(q):
    return "wrong"


def build():
    from adapt_agent.optimization import OptimizableAgent, Parameter, ParameterKind

    STATE["prompt"] = "Answer the question."
    p = Parameter(
        "agent.prompt",
        ParameterKind.PROMPT,
        value=STATE["prompt"],
        candidates=["Answer the question.", "Answer with ONLY the answer."],
        getter=lambda: STATE["prompt"],
        setter=lambda v: STATE.__setitem__("prompt", v),
        component="agent",
    )
    return OptimizableAgent.from_callable(run, parameters=[p], name="agent")


def build_flat():
    from adapt_agent.optimization import OptimizableAgent, Parameter, ParameterKind

    state = {"prompt": "a"}
    p = Parameter(
        "agent.prompt",
        ParameterKind.PROMPT,
        value="a",
        candidates=["a", "b"],
        getter=lambda: state["prompt"],
        setter=lambda v: state.__setitem__("prompt", v),
        component="agent",
    )
    return OptimizableAgent.from_callable(flat, parameters=[p], name="flat")
"""


@pytest.fixture()
def env(tmp_path, monkeypatch):
    module = f"_cli_fix_{tmp_path.name.replace('-', '_')}"
    (tmp_path / f"{module}.py").write_text(_AGENT, encoding="utf-8")
    data = tmp_path / "data.jsonl"
    rows = [{"input": f"q{i}", "expected": f"a{i}"} for i in range(12)]
    data.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.chdir(tmp_path)
    yield module, str(data), tmp_path
    sys.modules.pop(module, None)


def _optimize(module: str, data: str, *extra: str, factory: str = "build") -> list[str]:
    return [
        "optimize",
        f"{module}:{factory}()",
        "--data",
        data,
        "--metric",
        "exact_match",
        "--optimizer",
        "grid",
        *extra,
    ]


def _calls(tmp_path, module: str) -> int:
    path = tmp_path / f"{module}.calls"
    return len(path.read_text()) if path.exists() else 0


# -- positioning -----------------------------------------------------------------


def test_help_and_info_lead_with_evaluation_and_optimisation(capsys):
    with pytest.raises(SystemExit):
        main(["--help"])
    assert "evaluate and optimise LLM agents" in capsys.readouterr().out
    assert main(["info"]) == 0
    out = capsys.readouterr().out
    features = out.split("Features:")[1]
    assert features.index("Evals") < features.index("Guardrails")
    assert "Agent Development, Assessment, Protection & Tuning" in out  # said, as a footnote


def test_monitor_help_does_not_claim_to_monitor(capsys):
    with pytest.raises(SystemExit):
        main(["--help"])
    assert "does not stay running" in " ".join(capsys.readouterr().out.split())


# -- a run that cannot be saved fails before it starts ---------------------------


def test_save_config_with_an_unsupported_extension_fails_before_running(env, capsys):
    module, data, tmp_path = env
    code = main(_optimize(module, data, "--save-config", "tuned.toml"))
    assert code == cli.EXIT_COULD_NOT_RUN
    assert "unsupported extension" in capsys.readouterr().out
    assert _calls(tmp_path, module) == 0, "the agent ran before the path was checked"
    assert not (tmp_path / "tuned.toml").exists()


def test_save_config_to_a_directory_fails_before_running(env, capsys):
    module, data, tmp_path = env
    (tmp_path / "out.json").mkdir()
    assert main(_optimize(module, data, "--save-config", "out.json")) == cli.EXIT_COULD_NOT_RUN
    assert "is a directory" in capsys.readouterr().out
    assert _calls(tmp_path, module) == 0


def test_save_config_creates_a_missing_parent_directory(env, capsys):
    module, data, tmp_path = env
    target = tmp_path / "new" / "dir" / "tuned.json"
    assert main(_optimize(module, data, "--save-config", str(target))) == 0
    saved = json.loads(target.read_text())
    assert saved["agent.prompt"] == "Answer with ONLY the answer."


def test_json_provenance_says_whether_the_gain_was_confirmed(env, capsys):
    module, data, tmp_path = env
    assert main(_optimize(module, data, "--save-config", "tuned.json")) == 0
    provenance = json.loads((tmp_path / "tuned.json").read_text())["_provenance"]
    assert provenance["significant"] is True
    assert provenance["improved"] is True
    assert 0.0 <= provenance["p_value"] <= 0.05
    assert provenance["n_rows"] >= 1
    assert provenance["adapt_agent_version"] == cli.__version__


def test_a_saved_json_config_still_loads(env, capsys):
    from adapt_agent.optimization import load_tuned_config

    module, data, tmp_path = env
    assert main(_optimize(module, data, "--save-config", "tuned.json")) == 0
    assert load_tuned_config(tmp_path / "tuned.json") == {
        "agent.prompt": "Answer with ONLY the answer."
    }


def test_an_unsaved_result_says_it_was_not_saved(env, capsys):
    module, data, _ = env
    assert main(_optimize(module, data)) == 0
    out = capsys.readouterr().out
    assert "NOT SAVED" in out and "--save-config" in out
    assert main(_optimize(module, data, "--save-config", "tuned.yaml")) == 0
    assert "NOT SAVED" not in capsys.readouterr().out


# -- --output and --fail-if-not-improved -----------------------------------------


def test_optimize_output_writes_the_full_result(env, capsys):
    module, data, tmp_path = env
    assert main(_optimize(module, data, "--output", "result.json")) == 0
    assert "full result written to: result.json" in capsys.readouterr().out
    document = json.loads((tmp_path / "result.json").read_text())
    assert document["improved"] is True
    assert document["best_config"] == {"agent.prompt": "Answer with ONLY the answer."}
    assert "significant" in document and "p_value" in document


def test_output_into_an_unwritable_place_fails_before_running(env, capsys):
    module, data, tmp_path = env
    (tmp_path / "blocker").write_text("a file, not a directory")
    code = main(_optimize(module, data, "--output", "blocker/result.json"))
    assert code == cli.EXIT_COULD_NOT_RUN
    assert _calls(tmp_path, module) == 0


def test_fail_if_not_improved_exits_seven_only_without_an_improvement(env, capsys):
    module, data, _ = env
    assert main(_optimize(module, data, "--fail-if-not-improved")) == 0
    capsys.readouterr()
    code = main(_optimize(module, data, "--fail-if-not-improved", factory="build_flat"))
    assert code == cli.EXIT_NOT_IMPROVED == 7
    assert "GATE FAILED (exit 7)" in capsys.readouterr().out
    # Without the flag the same run is not a failure.
    assert main(_optimize(module, data, factory="build_flat")) == 0


def test_fail_if_not_improved_in_json(env, capsys):
    module, data, _ = env
    code = main(_optimize(module, data, "--fail-if-not-improved", "--json", factory="build_flat"))
    assert code == cli.EXIT_NOT_IMPROVED
    gates = json.loads(capsys.readouterr().out)["gates"]
    assert gates == {
        "passed": False,
        "exit_code": 7,
        "failures": ["no confirmed improvement (--fail-if-not-improved)"],
    }


def test_optimize_rejects_a_zero_budget_before_running(env, capsys):
    module, data, tmp_path = env
    assert main(_optimize(module, data, "--max-evals", "0")) == cli.EXIT_COULD_NOT_RUN
    assert "--max-evals must be at least 1" in capsys.readouterr().out
    assert _calls(tmp_path, module) == 0


# -- usage errors name the command that was typed --------------------------------


def test_an_unknown_flag_shows_the_subcommands_usage(env, capsys):
    module, data, _ = env
    with pytest.raises(SystemExit) as excinfo:
        main(_optimize(module, data, "--fail-under", "0.9"))
    assert excinfo.value.code == 2
    err = capsys.readouterr().err
    assert "optimize: error: unrecognized arguments: --fail-under 0.9" in err
    assert "--save-config" in err  # optimize's own usage, not the command list


def test_install_without_an_argument_names_the_choices(capsys):
    with pytest.raises(SystemExit):
        main(["install"])
    err = capsys.readouterr().err
    assert "{skill,skills}" in err
    assert "required: what" not in err


def test_help_states_the_defaults(capsys):
    with pytest.raises(SystemExit):
        main(["optimize", "--help"])
    out = " ".join(capsys.readouterr().out.split())
    assert "(default: 60)" in out and "(default: 0)" in out
    assert "--fail-if-not-improved" in out and "--output" in out


# -- train --check / validate on a training config ------------------------------

_TRAIN = """
target:
  entrypoint: "{module}:run"
dataset:
  path: '{data}'
metrics: [exact_match]
optimizer:
  type: grid
  max_evals: 5
"""


def _write_config(tmp_path, module: str, data: str, name: str = "train.yaml") -> str:
    path = tmp_path / name
    path.write_text(_TRAIN.format(module=module, data=data), encoding="utf-8")
    return str(path)


def test_train_check_validates_without_importing_or_running(env, capsys):
    module, data, tmp_path = env
    config = _write_config(tmp_path, module, data)
    assert main(["train", config, "--check"]) == 0
    out = capsys.readouterr().out
    assert "Training config is valid" in out
    assert f"{module}:run" in out and "max_evals=5" in out
    assert module not in sys.modules, "--check must not import the target"
    assert _calls(tmp_path, module) == 0


def test_train_check_reports_a_missing_dataset(env, capsys):
    module, _, tmp_path = env
    config = _write_config(tmp_path, module, "nowhere.jsonl")
    assert main(["train", config, "--check"]) == 1
    assert "dataset.path: no such file 'nowhere.jsonl'" in capsys.readouterr().out


def test_train_check_reports_a_malformed_config(env, capsys):
    _, _, tmp_path = env
    path = tmp_path / "broken.yaml"
    path.write_text("dataset:\n  path: x.jsonl\n", encoding="utf-8")  # no target
    assert main(["train", str(path), "--check", "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["valid"] is False and payload["kind"] == "training"
    assert payload["errors"]


def test_train_check_json_summary(env, capsys):
    module, data, tmp_path = env
    config = _write_config(tmp_path, module, data)
    assert main(["train", config, "--check", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["valid"] is True
    assert payload["summary"]["optimizer"] == "grid"
    assert payload["summary"]["max_evals"] == 5


def test_validate_recognises_a_yaml_training_config(env, capsys):
    module, data, tmp_path = env
    config = _write_config(tmp_path, module, data)
    assert main(["validate", config]) == 0
    out = capsys.readouterr().out
    assert "Training config is valid" in out
    assert "Invalid JSON" not in out


def test_validate_recognises_a_json_training_config(env, capsys):
    module, data, tmp_path = env
    path = tmp_path / "train.json"
    path.write_text(
        json.dumps({"target": {"entrypoint": f"{module}:run"}, "dataset": {"path": data}}),
        encoding="utf-8",
    )
    assert main(["validate", str(path), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["kind"] == "training"


def test_validate_still_treats_a_guardrail_config_as_one(tmp_path, capsys):
    path = tmp_path / "guard.json"
    path.write_text(json.dumps({"firewall": {"blocked_patterns": ["("]}}), encoding="utf-8")
    assert main(["validate", str(path)]) == 1
    assert "not a valid regex" in capsys.readouterr().out


def test_train_writes_output_and_honours_the_gate(env, capsys):
    module, data, tmp_path = env
    config = _write_config(tmp_path, module, data)
    # A bare runner has nothing to tune, so the run either reports no
    # improvement (exit 7 under the gate) or is refused outright (exit 1):
    # never a quiet success.
    code = main(["train", config, "--fail-if-not-improved", "--output", "train-result.json"])
    assert code in (cli.EXIT_NOT_IMPROVED, cli.EXIT_COULD_NOT_RUN)


# -- a metric that measured nothing ---------------------------------------------


def test_a_metric_error_on_some_rows_only_is_not_a_failed_run(env, capsys):
    module, _, tmp_path = env
    data = tmp_path / "mixed.jsonl"
    rows = [
        {"input": "q0", "expected": "a0", "expected_tools": ["search"]},
        {"input": "q1", "expected": "a1"},
    ]
    data.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    args = ["evaluate", f"{module}:flat", "--data", str(data), "--metric", "tool_called"]
    assert main(args) == cli.EXIT_OK
    assert "1 with a metric error" in capsys.readouterr().out
    assert main([*args, "--fail-on-error"]) == cli.EXIT_ERRORS


def test_row_summary_does_not_contradict_itself(env, capsys):
    module, data, _ = env
    assert main(["evaluate", f"{module}:flat", "--data", data, "--metric", "exact_match"]) == 0
    out = capsys.readouterr().out
    assert "12 scored (of which 0 errored and count as 0)" in out


# -- baseline comparison: missing rows and a per-row tolerance ----------------


def _baseline_fixture(tmp_path, monkeypatch, scores: dict[str, str]):
    """A dataset, a baseline recorded from an all-correct agent, then an agent answering `scores`."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    rows = [{"id": f"r{i}", "input": f"q{i}", "expected": "ok"} for i in range(4)]
    full = tmp_path / "full.jsonl"
    full.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    baseline = tmp_path / "baseline.json"
    (tmp_path / "base_good.py").write_text("def agent(q):\n    return 'ok'\n", encoding="utf-8")
    sys.modules.pop("base_good", None)
    recorded = main(
        [
            "evaluate",
            "base_good:agent",
            "--data",
            str(full),
            "--metric",
            "exact_match",
            "--output",
            str(baseline),
        ]
    )
    assert recorded == cli.EXIT_OK
    (tmp_path / "base_app.py").write_text(
        f"ANSWERS = {scores!r}\n\n\ndef agent(q):\n    return ANSWERS.get(q, 'wrong')\n",
        encoding="utf-8",
    )
    sys.modules.pop("base_app", None)
    return rows, full, baseline


def test_fail_on_missing_catches_a_dataset_that_lost_rows(tmp_path, monkeypatch, capsys) -> None:
    """Deleting the rows an agent fails raises its score; only the row set shows it."""
    rows, _, baseline = _baseline_fixture(tmp_path, monkeypatch, {f"q{i}": "ok" for i in range(4)})
    trimmed = tmp_path / "trimmed.jsonl"
    trimmed.write_text("\n".join(json.dumps(r) for r in rows[:3]), encoding="utf-8")
    common = [
        "evaluate",
        "base_app:agent",
        "--data",
        str(trimmed),
        "--baseline",
        str(baseline),
        "--metric",
        "exact_match",
    ]

    capsys.readouterr()
    assert main([*common, "--fail-on-regression"]) == cli.EXIT_OK
    capsys.readouterr()
    assert main([*common, "--fail-on-missing"]) == cli.EXIT_REGRESSION
    assert "1 baseline row(s) are missing" in capsys.readouterr().out


def test_fail_on_missing_passes_when_every_baseline_row_is_present(
    tmp_path, monkeypatch, capsys
) -> None:
    _, full, baseline = _baseline_fixture(tmp_path, monkeypatch, {f"q{i}": "ok" for i in range(4)})
    args = [
        "evaluate",
        "base_app:agent",
        "--data",
        str(full),
        "--baseline",
        str(baseline),
        "--metric",
        "exact_match",
    ]
    assert main([*args, "--fail-on-missing", "--fail-on-regression"]) == cli.EXIT_OK


def test_row_regression_tolerance_is_separate_from_the_aggregate_one(
    tmp_path, monkeypatch, capsys
) -> None:
    """One row dropping 1.0 moves the mean by 0.25: the two tolerances gate different things."""
    answers = {f"q{i}": "ok" for i in range(4)}
    answers["q3"] = "no"
    _, full, baseline = _baseline_fixture(tmp_path, monkeypatch, answers)
    args = [
        "evaluate",
        "base_app:agent",
        "--data",
        str(full),
        "--baseline",
        str(baseline),
        "--metric",
        "exact_match",
        "--fail-on-regression",
        "--regression-tolerance",
        "0.3",
    ]
    # Row tolerance defaults to the aggregate one, so the 1.0 row drop still fails.
    assert main(args) == cli.EXIT_REGRESSION
    capsys.readouterr()
    assert main([*args, "--row-regression-tolerance", "1.0"]) == cli.EXIT_OK


@pytest.mark.parametrize("flag", [["--fail-on-missing"], ["--row-regression-tolerance", "0.1"]])
def test_baseline_only_flags_need_a_baseline(flag, tmp_path, monkeypatch, capsys) -> None:
    _, full, _ = _baseline_fixture(tmp_path, monkeypatch, {})
    assert (
        main(["evaluate", "base_app:agent", "--data", str(full), "--metric", "exact_match", *flag])
        == cli.EXIT_COULD_NOT_RUN
    )
    captured = capsys.readouterr()
    assert "needs --baseline" in captured.out + captured.err


# -- run limits, the evidence behind a verdict, and interrupted runs ----------


def test_run_limits_reach_the_optimizer_and_the_harness(env, monkeypatch, capsys):
    module, data, _ = env
    seen = {}
    real = cli._build_optimizer

    def capture(name, harness, *args, **kwargs):
        seen["timeout"] = harness.timeout
        seen["limits"] = kwargs.get("limits")
        return real(name, harness, *args, **kwargs)

    monkeypatch.setattr(cli, "_build_optimizer", capture)
    args = _optimize(
        module,
        data,
        "--max-agent-calls",
        "500",
        "--max-seconds",
        "60",
        "--max-tokens",
        "100000",
        "--max-cost",
        "1.5",
        "--timeout",
        "2.5",
    )
    assert main(args) == cli.EXIT_OK
    assert seen["timeout"] == 2.5
    assert seen["limits"] == {
        "max_agent_calls": 500,
        "max_seconds": 60.0,
        "max_tokens": 100000,
        "max_cost": 1.5,
    }


def test_an_exhausted_budget_is_named_in_the_summary_and_the_json(env, capsys):
    module, data, _ = env
    # Twelve rows: one pass for the baseline fits, the search does not.
    args = _optimize(module, data, "--max-agent-calls", "12")
    assert main(args) == cli.EXIT_OK
    out = capsys.readouterr().out
    assert "stopped by : max_agent_calls=12" in out
    assert main([*args, "--json"]) == cli.EXIT_OK
    assert json.loads(capsys.readouterr().out)["budget_exhausted"].startswith("max_agent_calls=12")


@pytest.mark.parametrize(
    "flag", ["--max-agent-calls", "--max-seconds", "--max-tokens", "--timeout"]
)
def test_a_run_limit_of_zero_is_refused_before_the_agent_runs(flag, env, capsys):
    module, data, tmp_path = env
    assert main(_optimize(module, data, flag, "0")) == cli.EXIT_COULD_NOT_RUN
    assert f"{flag} must be greater than 0" in capsys.readouterr().out
    assert _calls(tmp_path, module) == 0


def test_train_takes_the_same_run_limits(env, monkeypatch, capsys):
    from adapt_agent.optimization import config as training

    module, data, tmp_path = env
    (tmp_path / "limited_app.py").write_text(
        f"from {module} import build\n\nagent = build()\n", encoding="utf-8"
    )
    monkeypatch.delitem(sys.modules, "limited_app", raising=False)
    config = _write_config(tmp_path, "limited_app", data).replace("\\", "/")
    text = pathlib.Path(config).read_text(encoding="utf-8").replace(":run", ":agent")
    pathlib.Path(config).write_text(text, encoding="utf-8")
    built = {}
    real = training.build_optimizer

    def capture(cfg, harness, judge):
        built["harness"] = harness
        built["optimizer"] = real(cfg, harness, judge)
        return built["optimizer"]

    monkeypatch.setattr(training, "build_optimizer", capture)
    checkpoint = tmp_path / "run.jsonl"
    code = main(
        [
            "train",
            config,
            "--max-agent-calls",
            "400",
            "--timeout",
            "3",
            "--checkpoint",
            str(checkpoint),
        ]
    )
    assert code == cli.EXIT_OK, capsys.readouterr().out
    assert built["optimizer"].max_agent_calls == 400
    assert built["harness"].timeout == 3.0
    assert checkpoint.is_file() and checkpoint.read_text(encoding="utf-8").strip()


def test_a_checkpoint_saves_paying_for_the_same_measurements_twice(env, capsys):
    module, data, tmp_path = env
    checkpoint = tmp_path / "ckpt" / "run.jsonl"
    checkpoint.parent.mkdir()
    args = _optimize(module, data, "--checkpoint", str(checkpoint))
    assert main(args) == cli.EXIT_OK
    first = _calls(tmp_path, module)
    assert checkpoint.read_text(encoding="utf-8").strip()
    assert main(args) == cli.EXIT_OK
    assert _calls(tmp_path, module) - first < first


def test_the_summary_says_whether_the_gain_was_verified_on_unseen_rows(env, capsys):
    module, data, tmp_path = env
    assert main(_optimize(module, data)) == cli.EXIT_OK
    out = capsys.readouterr().out
    assert "verified   : no -- measured on the rows the search selected on" in out
    assert "headline   : +1.0000 on training rows" in out

    held = tmp_path / "held.jsonl"
    rows = [{"input": f"q{i}", "expected": f"a{i}"} for i in range(100, 112)]
    held.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    assert main(_optimize(module, data, "--val-data", str(held))) == cli.EXIT_OK
    out = capsys.readouterr().out
    assert "verified   : yes, confirmed on held-out rows" in out
    assert "headline   : +1.0000 on held-out rows" in out
    assert "detectable :" in out


def test_the_json_result_carries_the_evidence_fields(env, capsys):
    module, data, _ = env
    assert main(_optimize(module, data, "--json")) == cli.EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    for field in (
        "verified",
        "headline_improvement",
        "inconclusive",
        "min_detectable_effect",
        "budget_exhausted",
    ):
        assert field in payload, field
    assert payload["verified"] is False and payload["improved"] is True


def test_fail_if_not_verified_is_stricter_than_fail_if_not_improved(env, capsys):
    module, data, tmp_path = env
    # Significant on the training rows: improved, but nothing unseen confirmed it.
    assert main(_optimize(module, data, "--fail-if-not-improved")) == cli.EXIT_OK
    assert main(_optimize(module, data, "--fail-if-not-verified")) == cli.EXIT_NOT_IMPROVED
    assert "not confirmed on held-out rows (--fail-if-not-verified)" in capsys.readouterr().out

    held = tmp_path / "held.jsonl"
    rows = [{"input": f"q{i}", "expected": f"a{i}"} for i in range(100, 112)]
    held.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    args = _optimize(module, data, "--val-data", str(held), "--fail-if-not-verified")
    assert main(args) == cli.EXIT_OK


_INTERRUPTING = """
STATE = {"prompt": "start", "calls": 0}


def run(q):
    STATE["calls"] += 1
    if STATE["calls"] > 50:
        raise KeyboardInterrupt
    return "a" + q[1:] if STATE["prompt"] == "good" else "wrong"


def build():
    from adapt_agent.optimization import OptimizableAgent, Parameter, ParameterKind

    p = Parameter(
        "agent.prompt",
        ParameterKind.PROMPT,
        candidates=["start", "good", "other", "another"],
        getter=lambda: STATE["prompt"],
        setter=lambda v: STATE.__setitem__("prompt", v),
        component="agent",
    )
    return OptimizableAgent.from_callable(run, parameters=[p], name="agent")
"""


def test_ctrl_c_reports_what_was_found_and_that_the_agent_was_restored(env, capsys):
    _, data, tmp_path = env
    (tmp_path / "interrupting.py").write_text(_INTERRUPTING, encoding="utf-8")
    sys.modules.pop("interrupting", None)
    output = tmp_path / "partial.json"
    saved = tmp_path / "tuned.yaml"
    args = [
        "optimize",
        "interrupting:build()",
        "--data",
        data,
        "--metric",
        "exact_match",
        "--optimizer",
        "grid",
        "--output",
        str(output),
        "--save-config",
        str(saved),
    ]
    try:
        assert main(args) == cli.EXIT_INTERRUPTED == 130
        out = capsys.readouterr().out
        assert "Interrupted" in out
        assert "restored to the configuration it started with" in out
        assert "agent.prompt = 'good'" in out and "not verified, not applied" in out
        assert "Pass --checkpoint PATH" in out
        assert sys.modules["interrupting"].STATE["prompt"] == "start"
        assert not saved.exists(), "an unfinished search must not write a tuned config"
        partial = json.loads(output.read_text(encoding="utf-8"))
        assert partial["status"] == "interrupted" and partial["agent_restored"] is True
        assert partial["interrupted"] == "KeyboardInterrupt"
    finally:
        sys.modules.pop("interrupting", None)


def test_an_optimizable_agent_target_raises_no_warning(env, recwarn):
    """`wrap(runner=None)` on a built OptimizableAgent used to trip its ignored-argument warning."""
    module, data, _ = env
    assert main(_optimize(module, data)) == cli.EXIT_OK
    assert not [w for w in recwarn if "IGNORED" in str(w.message)]


def test_a_runner_with_an_optimizable_agent_target_is_an_error_not_a_dropped_flag(env, capsys):
    module, data, _ = env
    args = _optimize(module, data, "--runner", f"{module}:flat")
    assert main(args) == cli.EXIT_COULD_NOT_RUN
    assert "--runner cannot be combined" in capsys.readouterr().out


# -- audit follow-ups: an agent that cannot run, and checks that cost nothing --

_BROKEN = """
STATE = {"prompt": "a"}


def run(q):
    raise RuntimeError("the model endpoint is not configured")


def build():
    from adapt_agent.optimization import OptimizableAgent, Parameter, ParameterKind

    p = Parameter(
        "agent.prompt",
        ParameterKind.PROMPT,
        candidates=["a", "b"],
        getter=lambda: STATE["prompt"],
        setter=lambda v: STATE.__setitem__("prompt", v),
        component="agent",
    )
    return OptimizableAgent.from_callable(run, parameters=[p], name="agent")


agent = build()
"""


@pytest.fixture()
def broken(env, monkeypatch):
    _, data, tmp_path = env
    (tmp_path / "broken_app.py").write_text(_BROKEN, encoding="utf-8")
    monkeypatch.delitem(sys.modules, "broken_app", raising=False)
    yield data, tmp_path
    sys.modules.pop("broken_app", None)


def test_optimizing_an_agent_that_fails_every_call_is_an_error_not_a_result(broken, capsys):
    """It used to print 'no improving configuration found' and exit 0."""
    data, tmp_path = broken
    saved = tmp_path / "tuned.yaml"
    args = _optimize("broken_app", data, "--save-config", str(saved))
    assert main(args) == cli.EXIT_ERRORS
    out = capsys.readouterr().out
    assert "every call to the agent failed on the baseline (12/12 rows)" in out
    assert "the model endpoint is not configured" in out
    assert not saved.exists()

    assert main([*_optimize("broken_app", data), "--json"]) == cli.EXIT_ERRORS
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "error" and payload["gates"]["exit_code"] == cli.EXIT_ERRORS


def test_training_an_agent_that_fails_every_call_is_an_error_too(broken, capsys):
    data, tmp_path = broken
    config = pathlib.Path(_write_config(tmp_path, "broken_app", data))
    config.write_text(config.read_text(encoding="utf-8").replace(":run", ":agent"), "utf-8")
    assert main(["train", str(config)]) == cli.EXIT_ERRORS
    assert "every call to the agent failed on the baseline" in capsys.readouterr().out


def test_the_cli_reads_the_baseline_from_the_result_and_patches_nothing(broken):
    """It used to wrap EvaluationHarness.evaluate for the length of the run."""
    from adapt_agent.optimization.evaluation import EvaluationHarness

    data, _ = broken
    before = EvaluationHarness.evaluate
    seen = []
    real = cli._finish_optimization

    def finish(*args, **kwargs):
        seen.append(EvaluationHarness.evaluate is before)
        return real(*args, **kwargs)

    cli._finish_optimization = finish
    try:
        main(_optimize("broken_app", data))
    finally:
        cli._finish_optimization = real
    assert seen == [True]
    assert not hasattr(cli, "_FirstEvaluation")


class _Baseline:
    baseline_failed = True
    baseline_rows = 4
    baseline_errors = 0
    baseline_transient_errors = 4
    baseline_first_error = "429 Too Many Requests"

    def to_dict(self) -> dict:
        return {"baseline_rows": 4}


def test_a_baseline_lost_to_transient_failures_exits_4_as_well(capsys) -> None:
    """That case raises, carrying the partial result: same outcome, same exit code."""
    import argparse

    from adapt_agent.exceptions import IncompleteEvaluationError

    exc = IncompleteEvaluationError("the baseline stayed incomplete")
    exc.partial_result = _Baseline()  # type: ignore[attr-defined]
    args = argparse.Namespace(json=False, output=None, save_config=None)
    assert cli._report_interrupted(args, exc) == cli.EXIT_ERRORS
    out = capsys.readouterr().out
    assert "every baseline row was dropped as a transient failure (4/4)" in out
    assert "429 Too Many Requests" in out

    args.json = True
    assert cli._report_interrupted(args, exc) == cli.EXIT_ERRORS
    assert json.loads(capsys.readouterr().out)["gates"]["exit_code"] == cli.EXIT_ERRORS


def test_a_baseline_that_measured_something_is_not_reported_as_unmeasured() -> None:
    class Fine(_Baseline):
        baseline_failed = False

    assert cli._baseline_unmeasured(Fine()) == ""
    assert cli._baseline_unmeasured(None) == ""


@pytest.mark.parametrize(
    "bad", [["--max-evals", "0"], ["--concurrency", "0"], ["--max-seconds", "0"]]
)
def test_a_refused_flag_leaves_no_directory_behind(bad, env, capsys):
    """Path checks create the parent directory, so they must come after the cheap checks."""
    module, data, tmp_path = env
    target = tmp_path / "made" / "by" / "accident" / "tuned.yaml"
    args = _optimize(module, data, *bad, "--save-config", str(target))
    assert main(args) == cli.EXIT_COULD_NOT_RUN
    assert not (tmp_path / "made").exists()


@pytest.mark.skipif(
    sys.platform == "win32" or getattr(__import__("os"), "geteuid", lambda: 1)() == 0,
    reason="needs a user for whom a read-only file is not writable",
)
@pytest.mark.parametrize("flag", ["--save-config", "--output", "--checkpoint"])
def test_an_existing_read_only_target_is_refused_before_the_run(flag, env, capsys):
    module, data, tmp_path = env
    target = tmp_path / ("locked.json" if flag != "--checkpoint" else "locked.jsonl")
    target.write_text("{}", encoding="utf-8")
    target.chmod(0o444)
    assert main(_optimize(module, data, flag, str(target))) == cli.EXIT_COULD_NOT_RUN
    assert "exists and is not writable" in capsys.readouterr().out
    assert _calls(tmp_path, module) == 0


def test_the_read_only_check_itself(tmp_path, monkeypatch):
    """The same check, independent of who runs the suite."""
    target = tmp_path / "locked.json"
    target.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(cli.os, "access", lambda path, mode: str(path) != str(target))
    with pytest.raises(ValueError, match="exists and is not writable"):
        cli._check_writable_path(str(target), "--output")


def test_check_loads_the_dataset_rather_than_only_finding_it(env, capsys):
    module, _, tmp_path = env
    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    config = _write_config(tmp_path, module, str(empty))
    assert main(["train", config, "--check"]) == cli.EXIT_COULD_NOT_RUN
    assert "has no rows" in capsys.readouterr().out

    broken_rows = tmp_path / "broken.jsonl"
    broken_rows.write_text('{"input": "q", "expected": "a"}\n{not json\n', encoding="utf-8")
    config = _write_config(tmp_path, module, str(broken_rows), name="t2.yaml")
    assert main(["train", config, "--check"]) == cli.EXIT_COULD_NOT_RUN
    assert "dataset.path:" in capsys.readouterr().out


def test_check_resolves_the_metrics_as_the_run_would(env, capsys):
    module, data, tmp_path = env
    config = pathlib.Path(_write_config(tmp_path, module, data))
    text = config.read_text(encoding="utf-8")
    config.write_text(text + "primary_metric: token_f1\n", encoding="utf-8")
    assert main(["train", str(config), "--check"]) == cli.EXIT_COULD_NOT_RUN
    assert "token_f1" in capsys.readouterr().out
    assert module not in sys.modules


def test_check_accepts_a_judge_metric_without_building_the_judge(env, capsys):
    """The judge's metric is the default primary; validating must not need its SDK or a key."""
    module, data, tmp_path = env
    config = pathlib.Path(_write_config(tmp_path, module, data))
    text = config.read_text(encoding="utf-8")
    config.write_text(text + "judge:\n  provider: anthropic\n", encoding="utf-8")
    assert main(["train", str(config), "--check"]) == cli.EXIT_OK, capsys.readouterr().out


# --- a metric the baseline scored and this run did not ------------------------


def test_fail_on_missing_catches_a_metric_that_was_dropped(tmp_path, monkeypatch, capsys) -> None:
    """Removing the metric an agent fails is as quiet a way to go green as removing rows."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    data = tmp_path / "d.jsonl"
    data.write_text(json.dumps({"id": "r0", "input": "q", "expected": "ok"}), encoding="utf-8")
    (tmp_path / "two_metric_app.py").write_text(
        "def agent(q):\n    return 'ok'\n", encoding="utf-8"
    )
    sys.modules.pop("two_metric_app", None)
    baseline = tmp_path / "baseline.json"
    common = ["evaluate", "two_metric_app:agent", "--data", str(data), "--metric", "exact_match"]
    assert main([*common, "--metric", "contains", "--output", str(baseline)]) == cli.EXIT_OK
    capsys.readouterr()

    assert main([*common, "--baseline", str(baseline), "--fail-on-regression"]) == cli.EXIT_OK
    assert "metrics the baseline scored and this run did not: ['contains']" in (
        capsys.readouterr().out
    )
    assert main([*common, "--baseline", str(baseline), "--fail-on-missing"]) == (
        cli.EXIT_REGRESSION
    )
    assert "baseline metric(s) ['contains'] are missing" in capsys.readouterr().out

    assert main([*common, "--baseline", str(baseline), "--json"]) == cli.EXIT_OK
    assert json.loads(capsys.readouterr().out)["baseline"]["missing_metrics"] == ["contains"]


# --- judge options and `adapt calibrate` --------------------------------------


class _Verdict:
    def __init__(self, score: float, error: str | None = None) -> None:
        self.score = score
        self.reasoning = "because"
        self.metadata = {"error": error} if error else {}


class _FakeJudge:
    """Passes any output containing "good"; fails to grade one containing "boom"."""

    pass_threshold = 0.6
    built: list[dict] = []

    def __init__(self, model=None, **options) -> None:
        type(self).built.append({"model": model, **options})

    def score(self, input, output, expected=None, criteria=None):
        if "boom" in str(output):
            return _Verdict(0.0, error="provider failure")
        return _Verdict(0.9 if "good" in str(output) else 0.1)

    def as_metric(self, name="judge", **_):
        from adapt_agent.optimization import Metric

        return Metric(name, lambda output, expected: self.score(None, output).score)


@pytest.fixture
def fake_judge(monkeypatch):
    from adapt_agent.optimization import judges

    _FakeJudge.built = []
    monkeypatch.setattr(
        judges, "get_judge", lambda provider, model=None, **kw: _FakeJudge(model, **kw)
    )
    return _FakeJudge


def _labels(tmp_path, rows) -> str:
    path = tmp_path / "labels.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return str(path)


_AGREEING = [
    {"input": "a", "output": "good one", "label": "pass"},
    {"input": "b", "output": "good two", "label": "pass"},
    {"input": "c", "output": "poor", "label": "fail"},
    {"input": "d", "output": "poor too", "label": "fail"},
]


def test_calibrate_reports_agreement_and_passes_its_gates(tmp_path, fake_judge, capsys) -> None:
    out = tmp_path / "calibration.json"
    code = main(
        [
            "calibrate",
            _labels(tmp_path, _AGREEING),
            "--judge",
            "claude",
            "--min-kappa",
            "0.8",
            "--min-accuracy",
            "0.9",
            "--output",
            str(out),
        ]
    )
    text = capsys.readouterr().out
    assert code == cli.EXIT_OK
    assert "4 labelled row(s)" in text and "Cohen's kappa 1.000" in text
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["cohen_kappa"] == 1.0 and saved["gates"]["passed"] is True


def test_calibrate_exits_3_when_the_judge_disagrees_with_the_labels(
    tmp_path, fake_judge, capsys
) -> None:
    rows = [
        {"input": "a", "output": "good", "label": "fail"},
        {"input": "b", "output": "good", "label": "pass"},
        {"input": "c", "output": "poor", "label": "pass"},
        {"input": "d", "output": "poor", "label": "fail"},
    ]
    code = main(["calibrate", _labels(tmp_path, rows), "--judge", "claude", "--min-kappa", "0.6"])
    text = capsys.readouterr().out
    assert code == cli.EXIT_THRESHOLD
    assert "GATE FAILED (exit 3)" in text and "--min-kappa" in text
    assert "row 0: human fail, judge pass" in text  # the rows to go and read


def test_calibrate_refuses_to_pass_a_kappa_gate_on_one_sided_labels(
    tmp_path, fake_judge, capsys
) -> None:
    """All passes, all agreed: accuracy is 1.0 and nothing has been shown about fails."""
    code = main(
        ["calibrate", _labels(tmp_path, _AGREEING[:2]), "--judge", "claude", "--min-kappa", "0.5"]
    )
    assert code == cli.EXIT_THRESHOLD
    assert "cannot be computed" in capsys.readouterr().out


def test_calibrate_exits_4_when_nothing_could_be_graded(tmp_path, fake_judge, capsys) -> None:
    rows = [{"input": "a", "output": "boom", "label": "pass"}]
    code = main(["calibrate", _labels(tmp_path, rows), "--judge", "claude", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert code == cli.EXIT_ERRORS
    assert payload["n"] == 0 and payload["n_errors"] == 1
    assert payload["gates"]["exit_code"] == cli.EXIT_ERRORS


def test_calibrate_reports_a_bad_labels_file_without_building_a_judge(
    tmp_path, fake_judge, capsys
) -> None:
    code = main(
        ["calibrate", _labels(tmp_path, [{"input": "a", "output": "x"}]), "--judge", "claude"]
    )
    assert code == 1
    assert "ERROR" in capsys.readouterr().out
    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    fake_judge.built = []
    assert main(["calibrate", str(empty), "--judge", "claude"]) == 1
    assert "has no rows" in capsys.readouterr().out
    assert fake_judge.built == []


@pytest.mark.parametrize(
    "flags",
    [["--min-kappa", "1.5"], ["--min-accuracy", "-0.1"], ["--threshold", "2"], ["--show", "-1"]],
)
def test_calibrate_refuses_out_of_range_gates(tmp_path, fake_judge, capsys, flags) -> None:
    code = main(["calibrate", _labels(tmp_path, _AGREEING), "--judge", "claude", *flags])
    assert code == 1
    assert flags[0] in capsys.readouterr().out
    assert fake_judge.built == []


def test_judge_samples_and_rate_limits_reach_the_judge(tmp_path, fake_judge) -> None:
    code = main(
        [
            "calibrate",
            _labels(tmp_path, _AGREEING),
            "--judge",
            "openai",
            "--judge-model",
            "some-model",
            "--judge-samples",
            "3",
            "--judge-rpm",
            "60",
            "--judge-tpm",
            "90000",
        ]
    )
    assert code == cli.EXIT_OK
    assert fake_judge.built == [
        {
            "model": "some-model",
            "samples": 3,
            "requests_per_minute": 60.0,
            "tokens_per_minute": 90000.0,
        }
    ]


def test_evaluate_passes_the_judge_options_through(tmp_path, monkeypatch, fake_judge) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    data = tmp_path / "d.jsonl"
    data.write_text(json.dumps({"input": "q", "expected": "good"}), encoding="utf-8")
    (tmp_path / "judged_app.py").write_text("def agent(q):\n    return 'good'\n", encoding="utf-8")
    sys.modules.pop("judged_app", None)
    args = ["evaluate", "judged_app:agent", "--data", str(data), "--judge", "claude"]
    assert main([*args, "--judge-samples", "2"]) == cli.EXIT_OK
    assert fake_judge.built == [{"model": None, "samples": 2}]


@pytest.mark.parametrize(
    "flags", [["--judge-samples", "0"], ["--judge-rpm", "0"], ["--judge-tpm", "-5"]]
)
def test_judge_options_out_of_range_are_refused(tmp_path, fake_judge, capsys, flags) -> None:
    code = main(["calibrate", _labels(tmp_path, _AGREEING), "--judge", "claude", *flags])
    assert code == 1
    assert flags[0] in capsys.readouterr().out


def test_a_judge_option_without_a_judge_is_an_error_not_a_no_op(
    tmp_path, monkeypatch, capsys
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    data = tmp_path / "d.jsonl"
    data.write_text(json.dumps({"input": "q", "expected": "ok"}), encoding="utf-8")
    (tmp_path / "plain_app.py").write_text("def agent(q):\n    return 'ok'\n", encoding="utf-8")
    sys.modules.pop("plain_app", None)
    code = main(
        [
            "evaluate",
            "plain_app:agent",
            "--data",
            str(data),
            "--metric",
            "exact_match",
            "--judge-rpm",
            "30",
        ]
    )
    assert code == 1
    assert "add --judge PROVIDER" in capsys.readouterr().out


# --- how the verdict is reached, guardrails, and errors with a known remedy ----


def _capture_optimizer(monkeypatch) -> dict:
    built: dict = {}
    real = cli._build_optimizer

    def capture(*args, **kwargs):
        built["optimizer"] = real(*args, **kwargs)
        return built["optimizer"]

    monkeypatch.setattr(cli, "_build_optimizer", capture)
    return built


def test_cross_validation_is_available_from_the_command_line(env, capsys):
    """Twelve rows cannot give up a hold-out; --verify cv still checks on unseen rows."""
    module, data, _ = env
    args = _optimize(module, data, "--verify", "cv", "--cv-folds", "3")
    assert main(args) == cli.EXIT_OK
    out = capsys.readouterr().out
    assert "3-fold cross-validation" in out
    assert main([*args, "--json"]) == cli.EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    assert payload["significance_basis"] == "held_out_cv" and payload["cv_folds"] == 3


def test_constraints_and_the_checkpoint_tag_reach_the_optimizer(env, monkeypatch, capsys):
    module, data, tmp_path = env
    built = _capture_optimizer(monkeypatch)
    code = main(
        _optimize(
            module,
            data,
            "--constraint",
            "latency_p95<=1.5",
            "--constraint",
            "exact_match >= 0.5:absolute",
            "--checkpoint",
            str(tmp_path / "run.jsonl"),
            "--checkpoint-tag",
            "agent-v2",
        )
    )
    assert code == cli.EXIT_OK, capsys.readouterr().out
    optimizer = built["optimizer"]
    assert optimizer.constraints == {
        "latency_p95": ("<=", 1.5, True),
        "exact_match": (">=", 0.5, False),
    }
    assert optimizer.checkpoint_tag == "agent-v2"


@pytest.mark.parametrize(
    ("flags", "message"),
    [
        (["--constraint", "latency"], "must be MEASURE<=LIMIT or MEASURE>=LIMIT"),
        (["--constraint", "latency<=fast"], "--constraint latency"),
        (["--constraint", "<=1.2"], "names no measure"),
        (["--constraint", "cost<=1.2", "--constraint", "cost<=1.5"], "twice"),
        (["--constraint", "cost<=1.2:sometimes"], "--constraint cost"),
        (["--cv-folds", "1"], "--cv-folds must be at least 2"),
        (["--checkpoint-tag", " "], "--checkpoint-tag must not be empty"),
    ],
)
def test_a_malformed_verdict_flag_is_refused_before_the_agent_is_called(
    env, capsys, flags, message
):
    module, data, tmp_path = env
    assert main(_optimize(module, data, *flags)) == cli.EXIT_COULD_NOT_RUN
    assert message in capsys.readouterr().out
    assert _calls(tmp_path, module) == 0


def test_a_checkpoint_from_another_run_is_refused_with_what_to_do(env, capsys):
    module, data, tmp_path = env
    checkpoint = tmp_path / "run.jsonl"
    base = _optimize(module, data, "--checkpoint", str(checkpoint))
    assert main([*base, "--checkpoint-tag", "v1"]) == cli.EXIT_OK
    before = checkpoint.read_text(encoding="utf-8")
    capsys.readouterr()

    assert main([*base, "--checkpoint-tag", "v2"]) == cli.EXIT_COULD_NOT_RUN
    out = capsys.readouterr().out
    assert "CheckpointMismatchError" in out
    assert "Delete the file or pass another path" in out
    assert checkpoint.read_text(encoding="utf-8") == before, "the other run's file was changed"

    assert main([*base, "--checkpoint-tag", "v2", "--json"]) == cli.EXIT_COULD_NOT_RUN
    assert "advice" in json.loads(capsys.readouterr().out)


def test_an_agent_that_keeps_hanging_exits_4_and_says_why(env, monkeypatch, capsys):
    from adapt_agent.optimization.evaluation import EvaluationHarness, HungAgentError

    module, data, _ = env

    def hang(self, *args, **kwargs):
        raise HungAgentError("8 abandoned calls are still running")

    monkeypatch.setattr(EvaluationHarness, "evaluate", hang)
    assert main(_optimize(module, data, "--timeout", "1")) == cli.EXIT_ERRORS
    out = capsys.readouterr().out
    assert "HungAgentError" in out and "raise --timeout" in out
    assert (
        main(["evaluate", f"{module}:run", "--data", data, "--metric", "exact_match"])
        == cli.EXIT_ERRORS
    )
    assert "HungAgentError" in capsys.readouterr().out


class _Unrestored:
    significance_basis = "training"
    verified = False
    significant = False
    headline_improvement = None
    inconclusive = False
    min_detectable_effect = None
    budget_exhausted = ""
    restore_failed = True


def test_an_agent_that_could_not_be_put_back_is_called_out() -> None:
    lines = "\n".join(cli._evidence_lines(_Unrestored()))
    assert "could NOT be put back" in lines and "restore_failed" in lines
    _Unrestored.restore_failed = False
    try:
        assert "could NOT" not in "\n".join(cli._evidence_lines(_Unrestored()))
    finally:
        _Unrestored.restore_failed = True


def test_an_interrupted_run_does_not_claim_a_restore_that_failed(capsys) -> None:
    import argparse

    class Partial:
        restore_failed = True
        baseline_score = 0.5
        best_score = 0.5
        history: list = []
        rejected_config: dict = {}

        def to_dict(self) -> dict:
            return {"baseline_score": 0.5}

    exc = KeyboardInterrupt()
    exc.partial_result = Partial()  # type: ignore[attr-defined]
    args = argparse.Namespace(json=False, output=None, save_config=None)
    assert cli._report_interrupted(args, exc) == cli.EXIT_INTERRUPTED
    out = capsys.readouterr().out
    assert "could NOT be put back" in out
    assert "was restored to the configuration it started with" not in out
    args.json = True
    cli._report_interrupted(args, exc)
    assert json.loads(capsys.readouterr().out)["agent_restored"] is False


def test_evaluate_says_when_a_metric_did_not_apply_to_some_rows(env, monkeypatch, capsys):
    from adapt_agent.optimization.evaluation import EvaluationHarness

    module, data, _ = env
    real = EvaluationHarness.evaluate

    def evaluate(self, *args, **kwargs):
        report = real(self, *args, **kwargs)
        report.n_not_applicable = {"exact_match": 3}
        return report

    monkeypatch.setattr(EvaluationHarness, "evaluate", evaluate)
    assert main(["evaluate", f"{module}:run", "--data", data, "--metric", "exact_match"]) == 0
    assert "exact_match did not apply to 3 row(s)" in capsys.readouterr().out


_VERDICT_KEYS = """
  verify: cv
  cv_folds: 3
  checkpoint_tag: agent-v2
  constraints:
    latency_p95: "<= 1.5"
    exact_match: [">=", 0.5, absolute]
"""


def test_a_training_config_can_set_the_verdict_and_the_guardrails(env, monkeypatch, capsys):
    from adapt_agent.optimization import config as training

    module, data, tmp_path = env
    (tmp_path / "verdict_app.py").write_text(
        f"from {module} import build\n\nagent = build()\n", encoding="utf-8"
    )
    monkeypatch.delitem(sys.modules, "verdict_app", raising=False)
    path = pathlib.Path(_write_config(tmp_path, "verdict_app", data).replace("\\", "/"))
    text = path.read_text(encoding="utf-8").replace(":run", ":agent")
    assert "optimizer:\n" in text
    path.write_text(text.replace("optimizer:\n", "optimizer:" + _VERDICT_KEYS, 1), encoding="utf-8")

    assert main(["train", str(path), "--check"]) == 0, capsys.readouterr().out
    spec = training.load_training_config(str(path)).optimizer
    assert (spec.verify, spec.cv_folds, spec.checkpoint_tag) == ("cv", 3, "agent-v2")
    assert spec.constraints == {
        "latency_p95": ("<=", 1.5),
        "exact_match": (">=", 0.5, "absolute"),
    }

    built = {}
    real = training.build_optimizer

    def capture(cfg, harness, judge):
        built["optimizer"] = real(cfg, harness, judge)
        return built["optimizer"]

    monkeypatch.setattr(training, "build_optimizer", capture)
    capsys.readouterr()
    # A flag overrides the file.
    assert main(["train", str(path), "--cv-folds", "2", "--json"]) == cli.EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    assert payload["significance_basis"] == "held_out_cv" and payload["cv_folds"] == 2
    assert built["optimizer"].constraints["exact_match"] == (">=", 0.5, False)
    assert built["optimizer"].checkpoint_tag == "agent-v2"


@pytest.mark.parametrize(
    ("line", "message"),
    [
        ("  verify: sometimes\n", "optimizer.verify must be 'holdout' or 'cv'"),
        ("  cv_folds: 1\n", "optimizer.cv_folds"),
        ("  constraints: fast\n", "optimizer.constraints must be a mapping"),
        ("  constraints: {latency: quick}\n", "optimizer.constraints.latency"),
        ("  constraints: {latency: ['<', 2]}\n", "must be '<=' or '>='"),
        ("  checkpoint_tag: ''\n", "optimizer.checkpoint_tag"),
    ],
)
def test_train_check_refuses_a_malformed_verdict_setting(env, capsys, line, message):
    module, data, tmp_path = env
    path = pathlib.Path(_write_config(tmp_path, module, data))
    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace("optimizer:\n", "optimizer:\n" + line, 1), encoding="utf-8")
    assert main(["train", str(path), "--check"]) == 1
    assert message in capsys.readouterr().out


def test_train_check_knows_cross_validation_needs_two_rows_a_fold(env, capsys):
    module, data, tmp_path = env  # twelve rows
    path = pathlib.Path(_write_config(tmp_path, module, data))
    text = path.read_text(encoding="utf-8")
    path.write_text(
        text.replace("optimizer:\n", "optimizer:\n  verify: cv\n  cv_folds: 7\n", 1),
        encoding="utf-8",
    )
    assert main(["train", str(path), "--check"]) == 1
    assert "cv_folds=7 needs at least 14 rows" in capsys.readouterr().out
    path.write_text(
        text.replace("optimizer:\n", "optimizer:\n  verify: cv\n  cv_folds: 6\n", 1),
        encoding="utf-8",
    )
    assert main(["train", str(path), "--check"]) == 0


# -- the adjusted floor, the judge's measures and what the proposers spent -------


def test_the_constraint_help_lists_the_judge_and_total_measures(capsys):
    with pytest.raises(SystemExit):
        main(["optimize", "--help"])
    text = " ".join(capsys.readouterr().out.split())
    for measure in ("judge_cost", "judge_tokens", "total_cost", "total_tokens"):
        assert measure in text, measure
    assert "the agent's, the scoring judge's and the proposers'" in text  # --max-tokens


def test_the_judge_and_total_measures_reach_the_optimizer(env, monkeypatch, capsys):
    module, data, _ = env
    built = _capture_optimizer(monkeypatch)
    # The toy agent reports no usage, so the run itself is refused once the
    # baseline shows there is nothing to bound; the flags must have parsed.
    main(
        _optimize(
            module,
            data,
            "--constraint",
            "total_cost<=1.2",
            "--constraint",
            "judge_tokens<=50000:absolute",
        )
    )
    capsys.readouterr()
    assert built["optimizer"].constraints == {
        "total_cost": ("<=", 1.2, True),
        "judge_tokens": ("<=", 50000.0, False),
    }


class _Evidence:
    significance_basis = "training"
    verified = False
    significant = False
    headline_improvement = None
    inconclusive = False
    min_detectable_effect: float | None = 0.1667
    min_detectable_effect_adjusted: float | None = 0.1667
    n_comparisons = 1
    budget_exhausted = ""
    restore_failed = False


def _evidence(**fields) -> str:
    return "\n".join(cli._evidence_lines(type("Result", (_Evidence,), fields)()))


def test_the_adjusted_floor_is_printed_beside_the_plain_one_only_when_they_differ():
    same = _evidence()
    assert "+0.1667 is the smallest gain this check could have confirmed" in same
    assert "adjusted" not in same and "chosen in advance" not in same

    differs = _evidence(min_detectable_effect_adjusted=0.3, n_comparisons=50)
    assert "+0.1667 is the smallest gain this check could have confirmed for one candidate" in (
        differs
    )
    assert "+0.3000 for the best of 50 candidates (min_detectable_effect_adjusted)" in differs


def test_an_adjusted_floor_of_none_says_nothing_could_have_been_confirmed():
    hopeless = _evidence(min_detectable_effect_adjusted=None, n_comparisons=40)
    assert "no gain could have been confirmed for the best of 40 candidates" in hopeless
    # With one configuration tested there is no selection to adjust for.
    assert "no gain" not in _evidence(min_detectable_effect_adjusted=None)
    # A result from before the field existed prints what it always did.
    legacy = "\n".join(cli._evidence_lines(_Unrestored()))
    assert "detectable" not in legacy


def test_spend_is_printed_per_spender_with_the_proposers_on_their_own_line():
    class Result:
        agent_calls = 1240
        usage = {
            "input_tokens": 120000.0,
            "output_tokens": 3400.0,
            "cost_usd": 0.41,
            "judge_input_tokens": 80000.0,
            "judge_output_tokens": 900.0,
            "judge_cost_usd": 0.2,
            "proposer_input_tokens": 15000.0,
            "proposer_output_tokens": 2100.0,
            "proposer_cost_usd": 0.0625,
            "proposer_calls": 6.0,
            "cache_read_tokens": 12.0,
        }

    assert cli._spend_lines(Result()) == [
        "  spent      :",
        "    agent    : 1,240 calls, 120,000 tokens in, 3,400 out, $0.4100, cache_read_tokens=12",
        "    judge    : 80,000 tokens in, 900 out, $0.2000",
        "    proposers: 6 calls, 15,000 tokens in, 2,100 out, $0.0625",
    ]


def test_spend_copes_with_what_was_not_reported():
    class Unpriced:  # a bare-callable proposer judge is counted by its calls alone
        agent_calls = 1
        usage = {"total_tokens": 900.0, "proposer_calls": 1.0}

    assert cli._spend_lines(Unpriced()) == [
        "  spent      :",
        "    agent    : 1 call, 900 tokens",
        "    proposers: 1 call",
    ]

    class Nothing:
        agent_calls = 0
        usage: dict = {}

    assert cli._spend_lines(Nothing()) == []
    assert cli._spend_lines(object()) == []


def test_the_summary_says_what_the_run_spent(env, capsys):
    module, data, tmp_path = env
    assert main(_optimize(module, data)) == cli.EXIT_OK
    out = capsys.readouterr().out
    assert "  spent      :" in out
    assert f"    agent    : {_calls(tmp_path, module)} calls" in out
    assert out.index("evaluations:") < out.index("spent      :") < out.index("best config:")
