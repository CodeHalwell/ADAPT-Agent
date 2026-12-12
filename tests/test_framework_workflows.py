"""Tuning and replay across seven SDKs and five topologies without model APIs."""

from importlib import import_module

import pytest

from adapt_agent.optimization import (
    AgentWorkflow,
    CandidateProposer,
    ComponentOptimizer,
    EvaluationHarness,
    GoldenDataset,
    GridSearchOptimizer,
    OptimizableAgent,
    exact_match,
    extract_output_text,
    field_match,
    load_tuned_config,
)

FRAMEWORKS = {
    "microsoft_agent_framework": "agent_framework",
    "openai_agents": "agents.testing",
    "pydantic_ai": "pydantic_ai",
    "google_adk": "google.adk",
    "crewai": "crewai",
    "claude_agent": "claude_agent_sdk",
    "langgraph": "langgraph",
}


def build(module, shape):
    writer, run, suffix = module.build()
    if shape == "single":
        target = OptimizableAgent.from_components({"writer": writer}, runner=run)
    else:
        reader, read, _ = module.build()
        runners = {"writer": run, "reader": read}
        flow = AgentWorkflow(
            {"writer": writer, "reader": reader},
            runners={key: step for key, step in runners.items() if step is not None},
        )
        target = compose(flow, shape)
    (prompt,) = [
        p for p in target.parameters if p.name.startswith("writer.") and p.name.endswith(suffix)
    ]
    assert prompt.read() == "draft"
    for param in target.parameters:
        param.mutable = param is prompt
    prompt.candidates = ["draft", "final"]
    return target, prompt.name


def compose(flow, shape):
    if shape == "sequence":
        return flow.sequence("reader", "writer")
    if shape == "fan_out":
        return flow.fan_out("writer", "reader", join=merge)
    if shape == "group_chat":
        return flow.group_chat("reader", "writer", max_turns=2)
    return flow.graph(
        "reader", lambda key, out: "writer" if key == "reader" and out == "draft" else None
    )


def merge(results):
    assert results["reader"] == "draft"
    return results["writer"]


def rows(split):
    return GoldenDataset.from_list(
        [{"input": f"{split} {i}", "expected": "final"} for i in range(5)]
    )


@pytest.mark.parametrize("framework", ["microsoft_agent_framework", "google_adk", "pydantic_ai"])
def test_one_trial_targets_the_failed_step_when_both_sdk_agents_are_named_editor(framework):
    pytest.importorskip(FRAMEWORKS[framework])
    module = import_module(f"tests.workflow_agents.{framework}")
    reader, _, suffix = module.build()
    writer, _, _ = module.build()
    agents = {"read": reader, "write": writer}
    target = AgentWorkflow(agents, trace=True).sequence("read", "write")
    native = OptimizableAgent.from_components(agents, runner=target.run)
    assert target.snapshot() == native.snapshot()
    for param in target.parameters:
        param.mutable = param.name.endswith(suffix)
        if param.mutable:
            param.candidates = ["final"]

    data = GoldenDataset.from_list(
        [
            {"input": f"row{i}", "expected": {"answer": "final"}, "stages": {"write": "final"}}
            for i in range(6)
        ]
    )
    search = ComponentOptimizer(
        EvaluationHarness(field_match("answer")),
        proposers=[CandidateProposer()],
        max_evals=1,
        repeats=1,
        allow_small_sample=False,
    )
    result = search.optimize(target, data)
    (winner,) = [
        p for p in native.parameters if p.name.startswith("write.") and p.name.endswith(suffix)
    ]
    assert winner.component == "editor"
    assert target.search_space[winner.name].component == "write"
    assert result.best_config == {winner.name: "final"}
    assert result.significant and result.best_score == 1
    assert target.run("fresh")["stages"] == {"read": "draft", "write": "final"}


@pytest.mark.parametrize("framework", FRAMEWORKS)
@pytest.mark.parametrize("shape", ["single", "sequence", "fan_out", "group_chat", "graph"])
def test_optimise_restore_and_replay(framework, shape, tmp_path, monkeypatch):
    monkeypatch.setenv("CREWAI_STORAGE_DIR", str(tmp_path))
    monkeypatch.setenv("CREWAI_DISABLE_TELEMETRY", "true")
    monkeypatch.setenv("OTEL_SDK_DISABLED", "true")
    pytest.importorskip(FRAMEWORKS[framework])
    module = import_module(f"tests.workflow_agents.{framework}")
    target, key = build(module, shape)
    original = target.snapshot()
    assert extract_output_text(target.run("before")) == "draft"
    harness = EvaluationHarness(exact_match(normalize=False), output_extractor=extract_output_text)
    search = GridSearchOptimizer(harness, max_evals=2, repeats=1, allow_small_sample=False)
    result = search.optimize(target, rows("train"), val_dataset=rows("validation"))
    assert result.verified and result.p_value == 1 / 32
    assert (result.validation_baseline_score, result.validation_score) == (0, 1)
    assert result.best_config == {key: "final"}
    assert extract_output_text(target.run("after")) == "final"
    if shape != "single":
        assert target.snapshot()[key.replace("writer.", "reader.", 1)] == "draft"
    target.restore(original)
    assert extract_output_text(target.run("restored")) == "draft"
    path = tmp_path / "candidate.json"
    result.to_config(path)
    fresh, _ = build(module, shape)
    fresh.apply(load_tuned_config(path, agent=fresh))
    assert extract_output_text(fresh.run("unseen")) == "final"
