"""Control flow, state boundaries and replay for framework-neutral workflows."""

import asyncio
from contextvars import ContextVar
from threading import Barrier
from types import SimpleNamespace

import pytest

from adapt_agent.optimization import (
    AgentWorkflow,
    OptimizableAgent,
    Parameter,
    ParameterKind,
    wrap,
)


def test_sequence_awaits_runners_and_preserves_structured_results():
    async def lookup(item):
        return {"value": item * 2}

    flow = AgentWorkflow({"find": lookup, "read": lambda item: item["value"]})
    assert flow.sequence("find", "read").run(7) == 14


def test_parallel_branches_are_concurrent_ordered_and_isolated():
    ready = Barrier(2, timeout=3)
    request = ContextVar("request")
    request.set("trace")
    loops = []

    def inspect(value):
        loops.append(asyncio.get_event_loop())
        ready.wait()
        value["events"].append(request.get())
        return value

    async def combine(results):
        assert list(results) == ["right", "left"]
        return [value["events"] for value in results.values()]

    flow = AgentWorkflow({"left": inspect, "right": inspect, "merge": combine})
    data = {"events": []}
    assert flow.fan_out("right", "left", join="merge").run(data) == [["trace"], ["trace"]]
    assert data == {"events": []}
    assert len(loops) == 2 and all(loop.is_closed() for loop in loops)


def test_parallel_failure_never_calls_join():
    def broken(value):
        raise RuntimeError("branch failed")

    flow = AgentWorkflow({"ok": str, "broken": broken})
    with pytest.raises(RuntimeError, match="branch failed"):
        flow.fan_out("ok", "broken", join=lambda outputs: pytest.fail()).run("task")


def test_chat_passes_prior_turns_stops_early_and_starts_fresh():
    seen = []

    def reply(transcript):
        seen.append(transcript)
        return "done" if "writer: draft" in transcript else "draft"

    chat = AgentWorkflow({"writer": reply, "editor": reply}).group_chat(
        "writer", "editor", max_turns=6, until=lambda who, text: text == "done"
    )
    assert chat.run("one") == chat.run("two") == "done"
    assert seen == [
        "user: one",
        "user: one\nwriter: draft",
        "user: two",
        "user: two\nwriter: draft",
    ]


def test_graph_branches_loops_and_stops_at_the_limit():
    flow = AgentWorkflow({"next": lambda i: i + 1, "double": lambda i: i * 2})

    def route(node, value):
        if node == "double":
            return None
        return "next" if value < 3 else "double"

    graph = flow.graph("next", route, max_steps=4)
    assert graph.run(0) == 6 and graph.run(4) == 10
    with pytest.raises(RuntimeError, match="max_steps=4"):
        graph.run(-1)
    with pytest.raises(ValueError, match="unknown"):
        flow.graph("next", lambda node, output: "unknown").run(1)


def test_nested_targets_only_include_selected_components_and_keep_live_bindings():
    settings = {"prefix": "draft"}
    param = Parameter(
        "prefix",
        ParameterKind.PROMPT,
        getter=lambda: settings["prefix"],
        setter=lambda text: settings.update(prefix=text),
    )
    child = OptimizableAgent.from_callable(lambda x: settings["prefix"] + x, parameters=[param])
    sequence = AgentWorkflow({"writer": child, "unused": child}).sequence("writer")
    target = AgentWorkflow({"team": sequence, "check": str.upper}).sequence("team", "check")
    baseline = target.snapshot()
    assert baseline == {"team.writer.prefix": "draft"}
    target.apply({"team.writer.prefix": "final"})
    assert target.run("ing") == "FINALING" and param.read() == "final"
    target.restore(baseline)
    assert target.run("ing") == "DRAFTING"


def test_dotted_sibling_name_cannot_claim_an_sdk_agents_parameters():
    editor = SimpleNamespace(name="editor", instructions="draft", handoffs=[], tools=[])
    workflow = AgentWorkflow(
        {"write": editor, "write.editor": str.upper},
        runners={"write": lambda _: editor.instructions},
    )
    target = workflow.sequence("write", "write.editor")
    parameter = target.search_space["write.editor.instructions"]
    assert parameter.component == "write"
    target.apply({parameter.name: "final"})
    assert target.run("input") == "FINAL"


def test_wrap_preserves_non_callable_orchestrator_with_separate_components():
    class Orchestrator:
        def run(self, text):
            return text.upper()

    target = wrap(Orchestrator(), components={"child": str.lower})
    assert target.run("Hello") == "HELLO"


def test_invalid_steps_fail_before_execution():
    flow = AgentWorkflow({"writer": str})
    with pytest.raises(ValueError, match="at least one"):
        flow.sequence()
    with pytest.raises(ValueError, match="distinct"):
        flow.fan_out("writer", "writer", join=str)
    with pytest.raises(ValueError, match="Unknown"):
        flow.sequence("missing")
    with pytest.raises(ValueError, match="positive"):
        flow.group_chat("writer", max_turns=0)
    with pytest.raises(ValueError, match="known component"):
        AgentWorkflow({"writer": str}, runners={"typo": str})


class MessageGraph:
    def __init__(self):
        self.nodes = {}
        self.mode = "draft"

    def invoke(self, state):
        assert state["messages"][0]["role"] == "user"
        return {"messages": [{"role": "assistant", "content": self.mode}]}


def test_config_handles_native_graph_entry_and_separately_bound_settings(tmp_path, monkeypatch):
    import sys

    from adapt_agent.optimization.config import parse_training_config, run_training

    graph = MessageGraph()
    monkeypatch.setattr(sys.modules[__name__], "live_graph", graph, raising=False)
    data = tmp_path / "cases.jsonl"
    data.write_text("".join(f'{{"input":"q{i}","expected":"final"}}\n' for i in range(6)))
    config = parse_training_config(
        {
            "target": {
                "entrypoint": f"{__name__}:live_graph",
                "components": {"settings": f"{__name__}:live_graph"},
            },
            "dataset": {"path": str(data)},
            "metrics": ["exact_match"],
            "optimizer": {"type": "grid", "max_evals": 2},
            "parameters": [
                {
                    "name": "settings.choice",
                    "kind": "prompt",
                    "component": "settings",
                    "attr": "mode",
                    "candidates": ["draft", "final"],
                }
            ],
        }
    )
    result = run_training(config)
    assert result.best_config == {"settings.choice": "final"}
    assert result.best_score == 1 and graph.mode == "final"
