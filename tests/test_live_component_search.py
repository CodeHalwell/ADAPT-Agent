"""Run real SDK workflows on synthetic cases and scripted model replies."""

import json
import sys
from dataclasses import replace

import pytest

from adapt_agent.optimization import load_tuned_config
from examples.live_benchmark import __main__ as cli
from examples.live_benchmark import components
from examples.live_benchmark.adapters import ADAPTERS
from examples.live_benchmark.experiment import SPLITS
from examples.live_benchmark.results import summarise
from examples.live_benchmark.tasks import BRANCHES, TASKS, read_rows
from tests.test_live_component_bindings import MODULES


@pytest.fixture(params=ADAPTERS)
def framework(request, monkeypatch, tmp_path):
    monkeypatch.setenv("CREWAI_STORAGE_DIR", str(tmp_path / "crewai"))
    monkeypatch.setenv("CREWAI_DISABLE_TELEMETRY", "true")
    monkeypatch.setenv("OTEL_SDK_DISABLED", "true")
    pytest.importorskip(MODULES[request.param])
    return request.param


def reply(output, choices):
    schema = {"enum": list(choices)} if choices else None
    return {
        "output": output,
        "input_tokens": 2,
        "output_tokens": 1,
        "stop": "stop",
        "format": schema,
    }


def check_router_trials(task, question, records):
    baseline = task.prompts["router"]
    requests = [r["calls"][0] for r in records if r["input"] == question]
    assert len(requests) == 4
    assert {(c["system"], c["user"], bool(c["format"])) for c in requests} == {
        (baseline, question, False),
        (task.candidate, question, False),
        (baseline, components.ROUTING.format(q=question), False),
        (baseline, question, True),
    }


@pytest.mark.parametrize("shape", TASKS)
def test_component_pilot_keeps_baseline_and_tries_each_setting_once(framework, shape, tmp_path):
    task = replace(TASKS[shape], records={"R100": ("held", "active")})
    expected = {"graph": "held", "fan_out": "ok|ok", "group_chat": "different"}.get(shape, "ok")
    stages = {"researcher": "ok", "critic": "different"} if shape == "group_chat" else {}
    case = {"expected": expected, "stages": stages, "critical": True}
    cases = [dict(case, input=f"R100. {s}", split=s) for s in SPLITS]
    calls = []

    def respond(system, user, choices=()):
        calls.append(system)
        if shape == "hierarchy" and system in (task.prompts["manager"], task.candidate):
            return reply("refunds", choices)
        return reply("orders" if shape == "graph" else "ok", choices)

    experiment = components.ComponentExperiment(framework, respond, task, cases, tmp_path)
    verified, rows = experiment.measure()
    assert not verified and summarise(rows, verified, "pilot")["decision"] == "keep"
    assert len(calls) == components.component_bound({shape: cases})
    assert len(rows) == 2 * len(cases)
    search = json.loads((tmp_path / "search.json").read_text())
    trials = search["trials"]
    assert all(not trial["accepted"] and len(trial["config"]) == 1 for trial in trials)
    settings = [next(iter(trial["config"])) for trial in trials]
    assert sorted(settings) == sorted(experiment.target().snapshot())
    if shape == "group_chat":
        assert settings[0] == "critic.prompt"
    if shape == "graph":
        assert set(settings) == {
            "router.prompt",
            "router.clarify_request",
            "router.restrict_choices",
        }
        check_router_trials(task, cases[0]["input"], read_rows(tmp_path / "trials.jsonl"))
    check_arm_calls(task, rows, tmp_path)


def check_arm_calls(task, rows, tmp_path):
    """Every call used its arm's prompts and choice restrictions (the challenger's, or none)."""
    challenger = json.loads((tmp_path / "challenger.json").read_text())
    for row in rows:
        changes = challenger if row["arm"] == "challenger" else {}
        for call in row["calls"]:
            role = call["role"]
            assert call["system"] == changes.get(f"{role}.prompt", task.prompts[role])
            assert bool(call["format"]) == changes.get(f"{role}.restrict_choices", False)


def graph_cases(monkeypatch):
    previous, fresh = [], []
    records = {"orders": "held", "accounts": "active"}
    for index in range(32):
        split = SPLITS[index // 8]
        route = BRANCHES["graph"][index % 2]
        text = "parcel" if route == "orders" else "login"
        row = {
            "input": f"R{100+index}. {text}",
            "split": split,
            "expected": records[route],
            "stages": {"router": route},
            "route": route,
            "critical": True,
            "records": records,
        }
        (previous if split == "train" else fresh).append(row)
    previous[-1]["split"] = "challenge"
    old = replace(TASKS["graph"], records={f"R{100+i}": ("held", "active") for i in range(8)})
    monkeypatch.setattr(components, "routing_study", lambda: (old, previous))
    monkeypatch.setattr(components, "read_rows", lambda path: fresh)
    monkeypatch.setattr(cli, "load_rows", lambda shape: previous)
    return components.component_graph()


class ToolSelector:
    count = 0
    version = digest = "offline"
    options = {}

    def verify(self):
        assert self.count == 80

    def __call__(self, system, user, choices=()):
        self.count += 1
        if choices:
            assert choices == BRANCHES["graph"]
        orders = ("parcel" in user) == bool(choices)
        return reply("orders" if orders else "accounts", choices)


def test_component_cli_verifies_and_replays_a_tool_choice_gain(framework, monkeypatch, tmp_path):
    task, cases = graph_cases(monkeypatch)
    assert sum(c["split"] == "train" for c in cases) == 8
    assert components.component_bound({"graph": cases}) == 80
    model = ToolSelector()
    monkeypatch.setattr(cli, "Ollama", lambda *args: model)
    output = tmp_path / "report"
    command = [
        "run",
        "--framework",
        framework,
        "--study",
        "components",
        "--shape",
        "graph",
        "--mode",
        "full",
        "--output",
        str(output),
        "--max-calls",
    ]
    monkeypatch.setattr(sys, "argv", [*command, "79"])
    with pytest.raises(SystemExit, match="80 model calls"):
        cli.main()
    assert not output.exists() and model.count == 0
    monkeypatch.setattr(sys, "argv", [*command, "80"])
    cli.main()
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["complete"] and manifest["study"] == "components"
    assert manifest["model_calls"] == model.count == 80
    folder = output / "graph"
    search = json.loads((folder / "search.json").read_text())
    assert search["verified"] and any("router (8)" in note for note in search["recommendations"])
    assert json.loads((folder / "summary.json").read_text())["decision"] == "promote"
    fresh = components.ComponentExperiment(framework, model, task, cases, folder).target()
    config = load_tuned_config(folder / "challenger.json", agent=fresh)
    assert config == search["best_config"] == {"router.restrict_choices": True}
    assert not config.check_baseline(fresh)
    fresh.apply(config)
    assert fresh.snapshot()["router.restrict_choices"] is True
    rows = read_rows(folder / "rows.jsonl")
    assert len(rows) == 64
    for row in rows:
        challenger = row["arm"] == "challenger"
        (tool,) = row["tools"]
        assert (tool["name"] == row["route"]) == row["correct"] == challenger
        assert tool["output"] == row["output"] == task.tool(tool["name"], row["input"])


def test_previous_router_runs_only_on_held_out_rows(framework, monkeypatch, tmp_path):
    from examples.live_benchmark.reference import previous_router

    task, cases = graph_cases(monkeypatch)
    model = ToolSelector()
    rows = previous_router(framework, model, task, cases, tmp_path / "reference")
    assert model.count == len(rows) == 24
    assert all(r["split"] != "train" and r["correct"] for r in rows)
    assert all(r["tools"][0]["name"] == r["route"] for r in rows)


class JointSelector(ToolSelector):
    def verify(self):
        assert self.count == 136

    def __call__(self, system, user, choices=()):
        self.count += 1
        if not choices:
            return reply("no tool", choices)
        matches = ("parcel" in user) == ("<request>" in user)
        return reply("orders" if matches else "accounts", choices)


def joint_model(task):
    alternatives = components.alternatives(task)["prompts"]
    roles = {p: role for prompts in (task.prompts, alternatives) for role, p in prompts.items()}

    def respond(system, user, choices=()):
        role = roles[system]
        if role == "manager":
            return reply("refunds" if choices else "shipping", choices)
        changed = system == alternatives[role]
        success = {
            "editor": "critic: ok" in user,
            "shipping": False,
            "verify": changed and "extract: ok" in user,
            "critic": changed and "researcher: ok" in user,
        }
        return reply("ok" if success.get(role, changed) else "miss", choices)

    return respond


@pytest.mark.parametrize(
    "shape,settings",
    [
        ("single", {"triage.prompt"}),
        ("sequence", {"extract.prompt", "verify.prompt"}),
        ("group_chat", {"researcher.prompt", "critic.prompt"}),
        ("fan_out", {"currency.prompt", "terms.prompt"}),
        ("hierarchy", {"manager.restrict_choices", "refunds.prompt"}),
    ],
)
def test_joint_search_replays_the_winning_settings_on_a_fresh_workflow(
    framework, shape, settings, tmp_path
):
    task = TASKS[shape]
    expected = "ok|ok" if shape == "fan_out" else "ok"
    stages = {task.focus: "refunds" if shape == "hierarchy" else "ok"}
    case = {"expected": expected, "stages": stages, "critical": True}
    cases = [dict(case, input=f"{split} {i}", split=split) for split in SPLITS for i in range(5)]
    experiment = components.ComponentExperiment(framework, joint_model(task), task, cases, tmp_path)
    experiment.max_pair_trials = 1
    verified, rows = experiment.measure()
    assert verified
    trials = json.loads((tmp_path / "search.json").read_text())["trials"]
    assert [t["score"] for t in trials] == [0] * (len(trials) - 1) + [1]
    assert set(trials[-1]["config"]) == settings
    assert all(row["correct"] == (row["arm"] == "challenger") for row in rows)
    assert summarise(rows, verified, "full")["decision"] == "promote"


def test_joint_cli_uses_shared_measurements_and_requires_both_controls(
    framework, monkeypatch, tmp_path
):
    graph_cases(monkeypatch)
    model = JointSelector()
    monkeypatch.setattr(cli, "Ollama", lambda *args: model)
    output = tmp_path / "joint"
    cmd = [
        "run",
        "--framework",
        framework,
        "--study",
        "joint",
        "--shape",
        "graph",
        "--check-previous-router",
        "--mode",
        "full",
        "--output",
        str(output),
        "--max-calls",
    ]
    monkeypatch.setattr(sys, "argv", [*cmd, "159"])
    with pytest.raises(SystemExit, match="160 model calls"):
        cli.main()
    assert not output.exists()
    monkeypatch.setattr(sys, "argv", [*cmd, "160"])
    cli.main()
    graph = output / "graph"
    assert json.loads((output / "manifest.json").read_text())["model_calls"] == 136
    search = json.loads((graph / "search.json").read_text())
    assert search["best_config"] == {
        "router.clarify_request": True,
        "router.restrict_choices": True,
    }
    assert [t["accepted"] for t in search["trials"]] == [False, False, False, True]
    rows = read_rows(graph / "trials.jsonl")
    assert sum(row["reused"] for row in rows) == 56
    result = json.loads((graph / "summary.json").read_text())
    assert result["single_changes"]["test"]["paired"]["n_better"] == 8
    assert result["previous_router"]["test"]["paired"]["n_better"] == 0
    assert result["decision"] == "keep"
    assert "no significant gain against previous router on test" in result["reasons"]
