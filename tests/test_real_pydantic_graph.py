"""Pydantic Graph drives two live Pydantic AI agents through typed steps."""

import asyncio

import pytest

from adapt_agent.optimization import (
    EvaluationHarness,
    Example,
    GoldenDataset,
    GridSearchOptimizer,
    exact_match,
    wrap,
)
from adapt_agent.optimization.evaluation import aresolve_runner

graph = pytest.importorskip("pydantic_graph")
pytest.importorskip("pydantic_ai")


def test_tune_writer_in_a_typed_graph():
    from tests.workflow_agents.pydantic_ai import build

    reader, writer = build()[0], build()[0]
    builder = graph.GraphBuilder(name="Review", input_type=str, output_type=str)

    @builder.step
    async def read(ctx: graph.StepContext[None, None, str]) -> str:
        return (await reader.run(ctx.inputs)).output

    @builder.step
    async def write(ctx: graph.StepContext[None, None, str]) -> str:
        assert ctx.inputs == "draft"
        return (await writer.run(ctx.inputs)).output

    builder.add_edge(builder.start_node, read)
    builder.add_edge(read, write)
    builder.add_edge(write, builder.end_node)
    workflow = builder.build()
    target = wrap(workflow, components={"reader": reader, "writer": writer})
    for param in target.parameters:
        param.mutable = param.name == "writer.agent.system_prompt"
        if param.mutable:
            param.candidates = ["draft", "final"]
    assert target.run("before") == "draft"
    search = GridSearchOptimizer(EvaluationHarness(exact_match()), repeats=1, max_evals=2)
    train = GoldenDataset(Example(f"train{i}", "final") for i in range(5))
    val = GoldenDataset(Example(f"val{i}", "final") for i in range(5))
    result = search.optimize(target, train, val_dataset=val)
    assert result.verified and result.best_config == {"writer.agent.system_prompt": "final"}
    assert asyncio.run(aresolve_runner(workflow)("after")) == "final"
    target.restore(result.baseline_config)
    assert target.run("restored") == "draft"
