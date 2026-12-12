import json
from types import SimpleNamespace

import pytest

from adapt_agent import cli
from adapt_agent.evaluation import evaluate_agent
from adapt_agent.optimization import OptimizationResult, compare_runs, load_tuned_config, to_json
from adapt_agent.optimization.optimizers import CONFIG_SCHEMA_VERSION, fingerprint_value


def test_dispatched_judge_receives_criteria_rubric_and_row_overrides():
    calls = []

    def grade(prompt, system=None):
        calls.append((prompt, system))
        return '{"score": 10, "reasoning": "ok"}'

    rows = [
        {"input": "plain", "expected": "Paris"},
        {"input": "first", "check": "judge"},
        {"input": "second", "check": "llm_judge", "criteria": "Prefer Lyon"},
    ]
    report = evaluate_agent(
        lambda _: "Paris",
        rows,
        metrics={"quality": "checks"},
        judge=grade,
        judge_criteria="Prefer Paris",
        judge_rubric="French city required",
    )
    assert report.score == 1.0 and len(calls) == 2
    assert "Prefer Paris" in calls[0][0]
    assert "Prefer Lyon" in calls[1][0] and "Prefer Paris" not in calls[1][0]
    assert all("French city required" in system for _, system in calls)


def test_list_valued_tool_checks_are_scored_independently():
    rows = [
        {"input": name, "check": {"name": "tool_sequence", "expected_tools": [name]}}
        for name in ("search", "read")
    ]
    report = evaluate_agent(lambda _: {"tool_calls": [{"name": "search"}]}, rows)
    assert report.n_metric_errors == 0
    assert [r.scores["checks"] for r in report.results] == [1.0, 0.0]


def report_for(inputs, *, limit=3):
    rows = [{"id": s, "input": s, "expected": s} for s in inputs]
    return evaluate_agent(str, rows, metrics="exact_match", max_results=limit)


@pytest.mark.parametrize("side", ["current", "baseline"])
def test_truncated_comparison_detects_hidden_rows_in_either_run(side):
    runs = dict.fromkeys(("current", "baseline"), report_for("a"))
    runs[side] = json.loads(to_json(report_for("abc", limit=1)))
    diff = compare_runs(**runs)
    assert not diff.has_regression
    assert any(side in message and "1 of 3" in message for message in diff.warnings)
    assert compare_runs(**runs, fail_on_missing=True).has_regression


@pytest.mark.parametrize("flag", ["--fail-on-regression", "--fail-on-missing"])
def test_strict_cli_rejects_truncated_baseline(tmp_path, flag, capsys):
    path = tmp_path / "baseline.json"
    to_json(report_for("abc", limit=1), path)
    data = tmp_path / "cases.jsonl"
    data.write_text('{"id":"a","input":"a","expected":"a"}\n')
    args = ["evaluate", "builtins:str", "--data", str(data), "--metric", "exact_match"]
    assert cli.main([*args, "--baseline", str(path), flag, "--json"]) == cli.EXIT_REGRESSION
    assert "truncated" in json.loads(capsys.readouterr().out)["gates"]["failures"][0]


def test_cli_json_export_detects_drift_in_an_untuned_parameter(tmp_path):
    result = OptimizationResult(
        best_config={"agent.prompt": "tuned"},
        best_score=1.0,
        baseline_score=0.0,
        baseline_fingerprint={"agent.model": fingerprint_value("original")},
    )
    path = tmp_path / "config.json"
    assert cli._save_tuned_config(result, str(path)) == []
    assert json.loads(path.read_text())["agent.prompt"] == "tuned"
    agent = SimpleNamespace(snapshot=lambda: {"agent.model": "changed"})
    with pytest.warns(UserWarning, match="agent.model"):
        config = load_tuned_config(path, agent=agent)
    assert config == result.best_config
    assert config.provenance["schema_version"] == CONFIG_SCHEMA_VERSION
