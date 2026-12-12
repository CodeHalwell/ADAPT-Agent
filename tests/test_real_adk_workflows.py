"""Google ADK routes each child prompt to the correct local model."""

import pytest

from adapt_agent.optimization import (
    EvaluationHarness,
    GoldenDataset,
    GridSearchOptimizer,
    OptimizableAgent,
    exact_match,
    framework_runner,
)

adk = pytest.importorskip("google.adk.agents")


def workflow():
    from tests.workflow_agents.google_adk import EchoInstruction

    def agent(name, prompt):
        model = EchoInstruction(model="offline")
        return adk.LlmAgent(name=name, instruction=prompt, model=model)

    pair = [agent("reader", "notes"), agent("READER", "draft")]
    review = adk.ParallelAgent(name="review", sub_agents=pair)
    return adk.SequentialAgent(name="desk", sub_agents=[review, agent("editor", "summary")])


def replies(events):
    return {event.author: event.content.parts[0].text for event in events if event.content}


@pytest.mark.filterwarnings(
    "ignore:(SequentialAgent|ParallelAgent) is deprecated:DeprecationWarning"
)
def test_tuning_a_parallel_child_reaches_its_model_inside_a_sequence():
    root = workflow()
    run = framework_runner(root, output_extractor=replies)
    target = OptimizableAgent.from_agent(root, runner=run)
    key = "agent.desk.review.reader_2.instruction"
    prompt = next(p for p in target.parameters if p.name == key)
    prompt.candidates = ["draft", "final"]
    baseline = {"reader": "notes", "READER": "draft", "editor": "summary"}
    assert run("before") == baseline
    harness = EvaluationHarness(exact_match(), output_extractor=lambda by_agent: by_agent["READER"])
    data = GoldenDataset.from_list([{"input": f"row{i}", "expected": "final"} for i in range(6)])
    result = GridSearchOptimizer(harness, max_evals=2, repeats=1).optimize(target, data)
    assert (result.baseline_score, result.best_score) == (0.0, 1.0)
    assert result.best_config == {key: "final"}
    assert run("after") == {**baseline, "READER": "final"}
    target.restore(result.baseline_config)
    assert run("restored") == baseline


@pytest.mark.parametrize("prebuilt", [False, True])
def test_graph_and_prebuilt_runner_both_expose_the_live_editor(prebuilt):
    from google.adk.runners import InMemoryRunner
    from google.adk.workflow import Workflow

    from tests.workflow_agents.google_adk import build

    reader = build()[0]
    reader.name = "reader"
    editor = build()[0]
    graph = Workflow(name="desk", edges=[("START", reader), (reader, editor)])
    entry = InMemoryRunner(agent=graph, app_name="desk") if prebuilt else graph
    target = OptimizableAgent.from_agent(entry)
    assert target.run("before") == "draft"
    target.apply({"agent.desk.editor.instruction": "final"})
    assert target.run("after") == "final"
    live = {
        node.name: node.instruction for node in graph.graph.nodes if isinstance(node, adk.LlmAgent)
    }
    assert live == {"reader": "draft", "editor": "final"}
