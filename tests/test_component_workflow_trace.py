"""Trace real step results without changing what the next component receives."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from adapt_agent.optimization import (
    AgentWorkflow,
    CandidateProposer,
    ComponentOptimizer,
    EvaluationHarness,
    GoldenDataset,
    OptimizableAgent,
    Parameter,
    ParameterKind,
    field_match,
)


def test_sequence_preserves_structured_answers_and_snapshots_before_mutation():
    async def find(value):
        return {"answer": [value]}

    def edit(item):
        item["answer"].append(2)
        return item

    components = {"find": find, "edit": edit}
    assert AgentWorkflow(components).sequence("find", "edit").run(1) == {"answer": [1, 2]}
    traced = AgentWorkflow(components, trace=True).sequence("find", "edit").run(1)
    assert traced == {
        "answer": {"answer": [1, 2]},
        "stages": {"find": {"answer": [1]}, "edit": {"answer": [1, 2]}},
        "final_component": "edit",
    }


@pytest.mark.parametrize("named", [True, False])
def test_fan_out_isolates_concurrent_rows_and_records_branches_before_the_join(named):
    ready = Barrier(4, timeout=5)

    def branch(data, name):
        ready.wait()
        data.append(name)
        return data

    async def merge(outputs):
        outputs["right"].append("joined")
        return outputs["right"]

    components = {
        "left": lambda data: branch(data, "left"),
        "right": lambda data: branch(data, "right"),
        "merge": merge,
    }
    target = AgentWorkflow(components, trace=True).fan_out(
        "right", "left", join="merge" if named else merge
    )
    inputs = [["one"], ["two"]]
    with ThreadPoolExecutor(max_workers=2) as pool:
        traces = list(pool.map(target.run, inputs))
    assert inputs == [["one"], ["two"]]
    for row, trace in zip(("one", "two"), traces, strict=True):
        answer = [row, "right", "joined"]
        stages = {"right": [row, "right"], "left": [row, "left"]}
        if named:
            stages["merge"] = answer
        assert trace == {
            "answer": answer,
            "stages": stages,
            "final_component": "merge" if named else None,
        }
        assert list(trace["stages"]) == list(stages)


def test_graph_loop_retains_each_visit_and_resets_after_a_failed_row():
    def advance(values):
        values.append(len(values))
        return values

    def route(name, output):
        if name == "size":
            return None
        return "size" if len(output) == 2 else "advance"

    flow = AgentWorkflow({"advance": advance, "size": len}, trace=True)
    graph = flow.graph("advance", route, max_steps=3)
    with pytest.raises(RuntimeError, match="max_steps"):
        graph.run([0, 1])
    assert graph.run([]) == {
        "answer": 2,
        "stages": {"advance": [0, 1], "size": 2},
        "final_component": "size",
        "steps": [
            {"component": "advance", "output": [0]},
            {"component": "advance", "output": [0, 1]},
            {"component": "size", "output": 2},
        ],
    }
    assert "steps" not in graph.run([0])


def test_chat_records_only_the_speakers_before_the_stop_condition():
    flow = AgentWorkflow({"writer": str.upper, "editor": len, "unused": pytest.fail}, trace=True)
    chat = flow.group_chat(
        "writer", "editor", "unused", max_turns=5, until=lambda k, v: k == "editor"
    )
    expected = len("user: hello\nwriter: USER: HELLO")
    assert chat.run("hello") == {
        "answer": expected,
        "stages": {"writer": "USER: HELLO", "editor": expected},
        "final_component": "editor",
    }


def test_component_optimizer_follows_intermediate_labels_on_a_traced_workflow():
    def child():
        state = {"prompt": "draft"}
        prompt = Parameter(
            "prompt",
            ParameterKind.PROMPT,
            getter=lambda: state["prompt"],
            setter=lambda value: state.update(prompt=value),
            candidates=["final"],
        )
        return OptimizableAgent.from_callable(lambda text: state["prompt"], parameters=[prompt])

    flow = AgentWorkflow({"plan": child(), "write": child(), "publish": str.upper}, trace=True)
    target = flow.sequence("plan", "write", "publish")
    data = GoldenDataset.from_list(
        [
            {"input": f"row{i}", "expected": {"answer": "FINAL"}, "stages": {"write": "final"}}
            for i in range(6)
        ]
    )
    search = ComponentOptimizer(
        EvaluationHarness(field_match("answer")),
        proposers=[CandidateProposer()],
        max_evals=1,
        repeats=1,
    )
    result = search.optimize(target, data)
    assert result.best_config == {"write.prompt": "final"}
    assert result.significant and result.best_score == 1
    assert target.run("fresh")["stages"] == {"plan": "draft", "write": "final", "publish": "FINAL"}
