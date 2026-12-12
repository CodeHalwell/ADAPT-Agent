"""Offline optimisation through compiled LangGraph workflows."""

from types import SimpleNamespace

import pytest

from adapt_agent import optimization as opt
from adapt_agent.optimization.introspection import introspect

graph = pytest.importorskip("langgraph.graph")
messages = pytest.importorskip("langchain_core.messages")


class Editor:
    def __init__(self, name):
        self.name = name
        self.system_prompt = "draft"

    def __call__(self, state):
        return {"messages": [messages.AIMessage(content=f"{self.name} {self.system_prompt}")]}


def single(name, node, checkpointer=None):
    builder = graph.StateGraph(graph.MessagesState)
    builder.add_node(name, node)
    builder.add_edge(graph.START, name)
    builder.add_edge(name, graph.END)
    return builder.compile(checkpointer=checkpointer)


def routed(nested):
    builder = graph.StateGraph(graph.MessagesState)
    for name in ("desk", "review"):
        editor = Editor(name)
        builder.add_node(name, single("editor", editor) if nested else editor)
        builder.add_edge(name, graph.END)
    builder.add_conditional_edges(
        graph.START, lambda state: state["messages"][0].content.split()[0]
    )
    return builder.compile()


def optimise(target, rows):
    for prompt in target.parameters_of_kind(opt.ParameterKind.PROMPT):
        prompt.candidates = ["draft", "final"]
    harness = opt.EvaluationHarness(opt.exact_match(), output_extractor=opt.extract_output_text)
    search = opt.GridSearchOptimizer(harness, repeats=1)
    result = search.optimize(target, rows("train"), val_dataset=rows("validation"))
    assert result.verified and result.validation_baseline_score == 0
    assert result.validation_score == 1
    return result


@pytest.mark.parametrize("nested", [False, True])
def test_routed_edits_reach_both_branches_and_replay_on_new_graphs(nested, tmp_path):
    target = opt.OptimizableAgent.from_agent(routed(nested))
    suffix = "editor.system_prompt" if nested else "system_prompt"
    names = [f"agent.{branch}.{suffix}" for branch in ("desk", "review")]
    assert target.snapshot() == dict.fromkeys(names, "draft")

    def rows(split):
        return opt.GoldenDataset(
            opt.Example(f"{branch} {split} {i}", f"{branch} final")
            for branch in ("desk", "review")
            for i in range(5)
        )

    result = optimise(target, rows)
    assert result.best_config == dict.fromkeys(names, "final")
    path = tmp_path / "winner.json"
    result.to_config(path)
    replay = opt.OptimizableAgent.from_agent(routed(nested))
    replay.apply(opt.load_tuned_config(path, agent=replay))
    for branch in ("desk", "review"):
        assert opt.extract_output_text(replay.run(f"{branch} replay")) == f"{branch} final"


def test_fan_out_and_join_preserve_both_live_prompts():
    def join(state):
        text = " + ".join(sorted(m.content for m in state["messages"][1:]))
        return {"messages": [messages.AIMessage(content=text)]}

    builder = graph.StateGraph(graph.MessagesState)
    for name in ("left", "right"):
        builder.add_node(name, Editor(name))
        builder.add_edge(graph.START, name)
    builder.add_node("join", join)
    builder.add_edge(["left", "right"], "join")
    builder.add_edge("join", graph.END)
    target = opt.OptimizableAgent.from_agent(builder.compile())

    def rows(split):
        return opt.GoldenDataset(
            opt.Example(f"{split}{i}", "left final + right final") for i in range(5)
        )

    assert opt.extract_output_text(target.run("start")) == "left draft + right draft"
    optimise(target, rows)
    assert opt.extract_output_text(target.run("end")) == "left final + right final"


def test_shared_subgraph_and_back_edge_do_not_duplicate_bindings():
    child = single("editor", Editor("team"))
    root = SimpleNamespace(invoke=str, nodes={})
    root.nodes.update(first=child, second=child, back=root)
    (prompt,) = introspect(root)
    assert prompt.name == "first.editor.system_prompt"
    assert prompt.component == "first.editor"
    prompt.write("final")
    assert opt.framework_runner(child)("new") == "team final"


def test_checkpointer_isolates_rows_and_trials_and_preserves_the_live_thread():
    saver = pytest.importorskip("langgraph.checkpoint.memory").InMemorySaver()
    editor = single("editor", Editor("desk"), checkpointer=saver)
    live = {"configurable": {"thread_id": "live"}}
    editor.invoke(opt.langgraph_inputs("original"), config=live)
    previous = editor.get_state(live)
    assert opt.framework_runner(editor)("first") == "desk draft"
    target = opt.OptimizableAgent.from_agent(editor.with_config(live))

    def rows(split):
        return opt.GoldenDataset(opt.Example(f"{split}{i}", "desk final") for i in range(5))

    result = optimise(target, rows)
    assert [m.content for m in target.run("last")["messages"]] == ["last", "desk final"]
    assert editor.get_state(live) == previous
    ids = {entry.config["configurable"]["thread_id"] for entry in saver.list(None)}
    assert len(ids - {"live"}) == result.agent_calls + 2


def test_custom_runner_can_continue_an_existing_thread():
    saver = pytest.importorskip("langgraph.checkpoint.memory").InMemorySaver()
    editor = single("editor", Editor("desk"), checkpointer=saver)
    config = {"configurable": {"thread_id": "existing"}}

    def resume(text):
        return editor.invoke(opt.langgraph_inputs(text), config=config)

    target = opt.OptimizableAgent.from_agent(editor, runner=resume)
    target.run("first")
    assert [m.content for m in target.run("second")["messages"][::2]] == ["first", "second"]
