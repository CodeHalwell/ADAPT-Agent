"""Drive a native Agents SDK handoff and tune only its destination."""

import pytest

from adapt_agent.optimization import (
    EvaluationHarness,
    GoldenDataset,
    GridSearchOptimizer,
    OptimizableAgent,
    exact_match,
    load_tuned_config,
)

agents = pytest.importorskip("agents")
testing = pytest.importorskip("agents.testing")


def workflow(wrapped):
    from tests.workflow_agents.openai_agents import build

    editor, _, _ = build()
    router = testing.ScriptedModel()

    def delegate(call):
        router.enqueue(testing.ModelStep.respond(delegate))
        return [testing.function_call(call.handoffs[0].tool_name, {}, call_id="handoff")]

    router.enqueue(testing.ModelStep.respond(delegate))
    destination = agents.handoff(editor) if wrapped else editor
    root = agents.Agent(name="triage", instructions="route", model=router, handoffs=[destination])
    target = OptimizableAgent.from_agent(root)
    for param in target.parameters:
        param.mutable = param.name == "agent.editor.instructions"
        if param.mutable:
            param.candidates = ["draft", "final"]
    return target, editor


@pytest.mark.parametrize("wrapped", [False, True])
def test_tune_restore_and_replay_handoff_destination(tmp_path, wrapped):
    target, editor = workflow(wrapped)
    assert target.run("before") == "draft"
    rows = GoldenDataset.from_list([{"input": f"case {i}", "expected": "final"} for i in range(5)])
    search = GridSearchOptimizer(EvaluationHarness(exact_match()), repeats=1, max_evals=2)
    result = search.optimize(target, rows)
    assert (result.baseline_score, result.best_score) == (0.0, 1.0)
    assert result.best_config == {"agent.editor.instructions": "final"}
    assert target.run("after") == editor.model.last_call.system_instructions == "final"
    target.restore(result.baseline_config)
    assert target.run("restored") == editor.model.last_call.system_instructions == "draft"

    path = tmp_path / "winner.json"
    result.to_config(path)
    fresh, child = workflow(wrapped)
    fresh.apply(load_tuned_config(path, agent=fresh))
    assert fresh.run("unseen") == child.model.last_call.system_instructions == "final"
