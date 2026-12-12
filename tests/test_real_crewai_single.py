"""Exercise native CrewAI Agent.kickoff without a Crew or a model provider."""

import pytest

from adapt_agent.optimization import (
    EvaluationHarness,
    GoldenDataset,
    GridSearchOptimizer,
    OptimizableAgent,
    exact_match,
    extract_output_payload,
    extract_output_text,
    framework_runner,
)
from adapt_agent.optimization.introspection import detect


def test_standalone_agent_kickoff_uses_the_optimised_goal(tmp_path, monkeypatch):
    monkeypatch.setenv("CREWAI_STORAGE_DIR", str(tmp_path))
    from tests.workflow_agents.crewai import build_agent

    pytest.importorskip("crewai")
    agent = build_agent()
    assert detect(agent) == "crewai"
    target = OptimizableAgent.from_agent(agent)
    expected = {"role": "editor", "goal": "draft", "backstory": "Editor.", "model": "offline"}
    baseline = target.snapshot()
    assert {field: baseline[f"agent.editor.{field}"] for field in expected} == expected
    key = "agent.editor.goal"
    for param in target.parameters:
        param.mutable = param.name == key
        if param.mutable:
            param.candidates = ["draft", "final"]
    rows = GoldenDataset.from_list([{"input": f"row{i}", "expected": "final"} for i in range(5)])
    harness = EvaluationHarness(exact_match(), output_extractor=extract_output_text)
    result = GridSearchOptimizer(harness, repeats=1, max_evals=2).optimize(target, rows)
    assert (result.baseline_score, result.best_score) == (0.0, 1.0)
    assert result.best_config == {key: "final"}
    assert framework_runner(agent)("after") == "final"
    target.restore(result.baseline_config)
    assert extract_output_payload(agent.kickoff("restored")) == "draft"
