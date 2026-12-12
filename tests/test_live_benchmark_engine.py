"""Exercise the full search, export and fresh replay path without a model server."""

import json
import sys
from types import SimpleNamespace

import pytest

from examples.live_benchmark import __main__ as cli
from examples.live_benchmark import ollama
from examples.live_benchmark.adapters import ADAPTERS
from examples.live_benchmark.experiment import Experiment, select_cases
from examples.live_benchmark.results import arm_stats, summarise
from examples.live_benchmark.tasks import TASKS, load_rows, routing_study

MODULES = {
    "google-adk": "google.adk",
    "openai-agents": "agents",
    "microsoft": "agent_framework",
    "langgraph": "langgraph.graph",
    "crewai": "crewai",
    "pydantic-ai": "pydantic_ai",
    "claude-agent": "claude_agent_sdk",
}


@pytest.fixture(params=ADAPTERS)
def framework(request, tmp_path, monkeypatch):
    monkeypatch.setenv("CREWAI_STORAGE_DIR", str(tmp_path))
    monkeypatch.setenv("CREWAI_DISABLE_TELEMETRY", "true")
    monkeypatch.setenv("OTEL_SDK_DISABLED", "true")
    pytest.importorskip(MODULES[request.param])
    return request.param


def reply(text):
    return {"output": text, "input_tokens": 10, "output_tokens": 2, "stop": "stop"}


@pytest.mark.parametrize("shape", TASKS)
def test_sdk_pilot_replays_both_arms_on_every_shape(framework, shape, tmp_path):
    task = TASKS[shape]
    cases = select_cases(load_rows(shape), "pilot")
    scripted = {r["input"]: r for r in cases}
    roles = {text: role for role, text in task.prompts.items()} | {task.candidate: task.focus}

    def respond(system, user):
        row = scripted[user.splitlines()[0]]
        role = roles[system]
        stages = row.get("stages", {})
        assert user == task.message(role, row["input"], stages)
        return reply(stages.get(role, row["expected"]))

    verified, rows = Experiment(framework, respond, task, cases, tmp_path).measure()
    assert not verified
    assert len(rows) == 16 and all(row["correct"] for row in rows)
    assert len((tmp_path / "rows.jsonl").read_text().splitlines()) == 16
    assert summarise(rows, verified, "pilot")["decision"] == "keep"


def test_sdk_routing_config_reaches_real_tool_and_round_trips(framework, tmp_path):
    task, cases = routing_study()
    by_request = {task.candidate.format(q=r["input"]): r["route"] for r in cases}

    def respond(system, user, choices=()):
        assert system == task.prompts["router"]
        if not choices:
            return reply("no tool")
        assert choices == ("orders", "accounts")
        return reply(by_request[user])

    verified, rows = Experiment(framework, respond, task, cases, tmp_path).measure()
    assert verified and len(rows) == 84
    config = json.loads((tmp_path / "challenger.json").read_text())
    assert config["router"]["constrained"] is True
    for row in rows:
        assert len(row["calls"]) == 1
        assert len(row["tools"]) == int(row["arm"] == "challenger")
    assert summarise(rows, verified, "full")["decision"] == "promote"


def comparisons():
    for split in ("train", "validation", "test", "challenge"):
        for index in range(8):
            for arm in ("baseline", "challenger"):
                hit = arm == "challenger"
                yield {
                    "input": f"{split} {index}",
                    "arm": arm,
                    "split": split,
                    "critical": index == 0,
                    "expected": "page",
                    "output": "page" if hit else "queue",
                    "correct": hit,
                    "calls": [dict(reply("page" if hit else "queue"), role="triage")],
                    "tools": [],
                    "latency_ms": 10,
                }


def test_promotion_requires_holdout_gain_and_protects_critical_cases_and_limits():
    rows = list(comparisons())
    assert summarise(rows, True, "full")["decision"] == "promote"
    assert summarise(rows, True, "pilot")["decision"] == "keep"
    assert summarise(rows, False, "full")["decision"] == "keep"
    assert summarise(rows, True, "full", max_tokens=11)["decision"] == "keep"
    assert summarise(rows, True, "full", max_ms=9)["decision"] == "keep"
    challenge = next(r for r in rows if r["input"] == "challenge 0" and r["correct"])
    challenge.update(output="queue", correct=False)
    assert summarise(rows, True, "full")["reasons"] == ["critical miss on challenge"]


def test_count_actual_tool_mismatch_false_endorsements_and_cost():
    row = next(comparisons())
    row.update(route="orders", tools=[{"name": "accounts"}], stages={"triage": "page"})
    other = dict(row, expected="unknown", output="supported")
    stats = arm_stats([row, other], (1, 3))
    assert stats["route_hits"] == 0 and stats["tool_calls"] == 2
    assert stats["false_endorsements"] == 1
    assert stats["stage_errors"] == {"triage": 2}
    assert stats["estimated_gbp"] == 32 / 1e6


@pytest.mark.parametrize(
    "mode,study,expected",
    [
        ("pilot", "prompts", 176),
        ("full", "prompts", 624),
        ("full", "routing", 84),
    ],
)
def test_checks_call_limit_before_starting(mode, study, expected, tmp_path, monkeypatch):
    args = SimpleNamespace(shape="all", mode=mode, study=study)
    assert cli.call_bound(cli.workloads(args)[1]) == expected
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run",
            "--framework",
            "langgraph",
            "--output",
            str(tmp_path / "reports"),
            "--mode",
            mode,
            "--study",
            study,
            "--max-calls",
            str(expected - 1),
        ],
    )
    with pytest.raises(SystemExit, match=str(expected)):
        cli.main()
    assert not (tmp_path / "reports").exists()


def test_constrained_output_does_not_fall_back_to_free_text(monkeypatch):
    choices = ("orders", "accounts")
    assert ollama.parse_output(" Orders ", ()) == "orders"
    for value in ('"refunds"', '["orders"]', "orders", "null", "{}"):
        assert ollama.parse_output(value, choices) == "invalid"

    def request(path, body=None):
        if path == "tags":
            return {"models": [{"name": "local", "digest": "id"}]}
        if path == "version":
            return {"version": "1"}
        assert body["format"] == {"type": "string", "enum": list(choices)}
        return {
            "model": "local",
            "done": True,
            "message": {"content": '"orders"'},
            "prompt_eval_count": 4,
            "eval_count": 2,
            "done_reason": "stop",
        }

    monkeypatch.setattr(ollama, "request", request)
    model = ollama.Ollama("local", 1)
    assert model("system", "question", choices)["output"] == "orders"
    with pytest.raises(RuntimeError, match="limit"):
        model("system", "question")


def test_refuses_remote_aliases(monkeypatch):
    monkeypatch.setattr(
        ollama, "request", lambda path: {"models": [{"name": "alias", "remote_host": "remote"}]}
    )
    with pytest.raises(ValueError, match="locally installed"):
        ollama.Ollama("alias")


def test_detects_server_restart_on_a_new_ollama_version(monkeypatch):
    versions = iter(["v1", "v2"])

    def request(path):
        if path == "tags":
            return {"models": [{"name": "local", "digest": "same"}]}
        return {"version": next(versions)}

    monkeypatch.setattr(ollama, "request", request)
    model = ollama.Ollama("local")
    with pytest.raises(RuntimeError, match="Ollama"):
        model.verify()


def test_weak_baseline_gain_does_not_override_existing_router():
    from examples.live_benchmark.reference import check_reference

    rows = list(comparisons())
    summary = summarise(rows, True, "full")
    assert summary["decision"] == "promote"
    previous = [r for r in rows if r["arm"] == "challenger" and r["split"] != "train"]
    check_reference(summary, rows, previous)
    assert summary["decision"] == "keep"
    assert "no significant gain against previous router on test" in summary["reasons"]


def test_previous_router_adds_36_held_out_calls_before_starting(tmp_path, monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run",
            "--study",
            "components",
            "--shape",
            "graph",
            "--check-previous-router",
            "--framework",
            "langgraph",
            "--mode",
            "full",
            "--max-calls",
            "163",
            "--output",
            str(tmp_path / "out"),
        ],
    )
    with pytest.raises(SystemExit, match="164 model calls"):
        cli.main()
    assert not (tmp_path / "out").exists()
