"""Native Microsoft workflows with local chat clients and no external calls."""

import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from adapt_agent.optimization import (
    EvaluationHarness,
    GoldenDataset,
    GridSearchOptimizer,
    OptimizableAgent,
    ParameterKind,
    exact_match,
    extract_output_text,
    framework_runner,
    load_tuned_config,
)
from adapt_agent.optimization.introspection import detect, introspect
from examples.microsoft_agent_framework._offline import offline_client, run_sync

af = pytest.importorskip("agent_framework")


def agent(name, instruction):
    client = offline_client(lambda messages, options: options["instructions"])
    return af.Agent(client, instructions=instruction, name=name, description=name)


def manage(messages, options):
    last = messages[-2]
    speaker = "research" if last.role == "user" else "editor" if last.text == "notes" else None
    return json.dumps(
        {
            "terminate": speaker is None,
            "next_speaker": speaker,
            "reason": "review",
            "final_message": last.text,
        }
    )


def build(kind):
    research = agent("research", "notes")
    editor = agent("editor", "draft")
    pair = [research, editor]
    if kind == "chain":
        builder = af.WorkflowBuilder(start_executor=research, output_from=[editor]).add_chain(pair)
    else:
        orch = pytest.importorskip("agent_framework_orchestrations")
        if kind == "group":
            manager = af.Agent(offline_client(manage), name="manager", instructions="coordinate")
            builder = orch.GroupChatBuilder(
                participants=pair, orchestrator_agent=manager, max_rounds=4
            )
        elif kind == "sequential":
            builder = orch.SequentialBuilder(participants=pair)
        else:
            builder = orch.ConcurrentBuilder(participants=pair)
    return builder.build(), editor


def reply(kind, editor_text):
    """What the workflow answers once the editor says ``editor_text``.

    A concurrent workflow answers with both agents' messages, and its text is
    ``AgentResponse.text``, which joins them: with nothing before
    agent-framework-core 1.28 and with a newline from then on. The installed
    release is asked rather than assumed.
    """
    if kind != "concurrent":
        return editor_text
    messages = [af.Message("assistant", [text]) for text in ("notes", editor_text)]
    return af.AgentResponse(messages=messages).text


@pytest.mark.parametrize("wrapped", [True, False])
@pytest.mark.parametrize("kind", ["chain", "group", "sequential", "concurrent"])
def test_workflow_changes_reach_the_model_and_replay_on_a_new_graph(kind, wrapped, tmp_path):
    workflow, editor = build(kind)
    obj = workflow.as_agent() if wrapped else workflow
    assert detect(obj) == "microsoft_agent_framework"
    target = OptimizableAgent.from_agent(obj)
    prompts = {p.component: p for p in target.parameters_of_kind(ParameterKind.PROMPT)}
    assert set(prompts) == (
        {"research", "editor", "manager"} if kind == "group" else {"research", "editor"}
    )
    prompt = prompts["editor"]
    prompt.candidates = ["draft", "final"]
    baseline = target.snapshot()
    harness = EvaluationHarness(exact_match(), output_extractor=extract_output_text)
    rows = GoldenDataset.from_list(
        [{"input": f"row{i}", "expected": reply(kind, "final")} for i in range(6)]
    )
    result = GridSearchOptimizer(harness, max_evals=2, repeats=1).optimize(target, rows)
    assert result.best_config == {prompt.name: "final"}
    assert (result.baseline_score, result.best_score) == (0.0, 1.0)
    assert editor.default_options["instructions"] == "final"
    assert framework_runner(obj)("next") == reply(kind, "final")
    assert all(sum(m.role == "user" for m in call) == 1 for call in editor.client.calls)
    target.restore(baseline)
    assert framework_runner(obj)("restored") == reply(kind, "draft")
    path = tmp_path / "winner.json"
    result.to_config(path)
    fresh, _ = build(kind)
    replay = OptimizableAgent.from_agent(fresh.as_agent() if wrapped else fresh)
    replay.apply(load_tuned_config(path, agent=replay))
    assert extract_output_text(replay.run("replay")) == reply(kind, "final")


def test_parallel_rows_are_isolated_and_live_conversation_is_preserved():
    workflow, editor = build("chain")
    run = framework_runner(workflow)
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(run, ["a", "b"])) == ["draft", "draft"]
    assert sorted([m.text for m in call if m.role == "user"] for call in editor.client.calls) == [
        ["a"],
        ["b"],
    ]
    run_sync(workflow.run("live"))
    with pytest.raises(ValueError, match="fresh"):
        run("evaluation")
    run_sync(workflow.run("next"))
    assert [m.text for m in editor.client.calls[-1] if m.role == "user"] == ["live", "next"]


@pytest.mark.parametrize("build_target", [framework_runner, OptimizableAgent.from_agent])
def test_a_workflow_that_already_ran_is_refused_when_the_target_is_built(build_target):
    workflow, editor = build("chain")
    run_sync(workflow.run("live"))
    calls = len(editor.client.calls)
    with pytest.raises(ValueError, match="fresh, idle Microsoft workflow"):
        build_target(workflow)
    assert len(editor.client.calls) == calls


@pytest.mark.parametrize("build_target", [framework_runner, OptimizableAgent.from_agent])
def test_a_workflow_that_cannot_be_copied_is_refused_when_the_target_is_built(build_target):
    import threading

    workflow, editor = build("chain")
    workflow.get_executors_list()[0].guard = threading.Lock()
    with pytest.raises(ValueError, match="Cannot isolate this Microsoft workflow"):
        build_target(workflow)
    assert not editor.client.calls


@pytest.mark.parametrize("stored", ["state", "service_session_id"])
def test_idle_workflow_with_an_existing_session_is_rejected_before_execution(stored):
    reader = agent("reader", "notes")
    session = reader.create_session()
    if stored == "state":
        session.state["history"] = ["private"]
    else:
        session.service_session_id = "existing-conversation"
    before = session.to_dict()
    start = af.AgentExecutor(reader, session=session)
    graph = (
        af.WorkflowBuilder(start_executor=start).add_edge(start, agent("editor", "draft")).build()
    )
    with pytest.raises(ValueError, match="fresh.*explicit runner"):
        framework_runner(graph.as_agent())("evaluation")
    assert session.to_dict() == before and not reader.client.calls


def test_parallel_rows_use_distinct_session_ids_without_touching_the_original(monkeypatch):
    graph, editor = build("chain")

    def session_ids(workflow, question):
        executors = workflow.get_executors_list()
        assert executors[-1].agent.client is editor.client
        return {executor._session.session_id for executor in executors}

    original = session_ids(graph, None)
    monkeypatch.setattr(type(graph), "run", session_ids)
    run = framework_runner(graph, output_extractor=None)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = pool.map(run, ["one", "two"])
    assert len(original | first | second) == 6
    assert session_ids(graph, None) == original and not editor.client.calls


def test_colliding_names_shared_clients_and_shared_agents_are_distinct_bindings():
    first, second = agent("Desk Lead", "first"), agent("desk_lead", "second")
    second.client = first.client
    first.client.model_id = "offline"
    chain = [af.AgentExecutor(a, id=str(i)) for i, a in enumerate([first, second, first])]
    workflow = af.WorkflowBuilder(start_executor=chain[0]).add_chain(chain).build()
    params = introspect(workflow)
    assert len([p for p in params if p.kind is ParameterKind.MODEL]) == 1
    prompts = [p for p in params if p.kind is ParameterKind.PROMPT]
    assert len(prompts) == len({p.name for p in prompts}) == 2
    prompts[1].write("tuned")
    assert [a.default_options["instructions"] for a in (first, second)] == ["first", "tuned"]
    assert [p.name for p in params] == [p.name for p in introspect(workflow.as_agent())]


def test_nested_workflow_reuses_the_same_child_binding_and_preserves_the_outer_agent():
    child, editor = build("chain")
    inner = child.as_agent(name="team")
    outer = agent("editor", "outer")
    graph = (
        af.WorkflowBuilder(start_executor=inner, output_from=[outer]).add_edge(inner, outer).build()
    )
    target = OptimizableAgent.from_agent(graph)
    target.apply({"agent.editor.instructions": "final"})
    assert extract_output_text(target.run("test")) == "outer"
    assert editor.default_options["instructions"] == "final"
    assert outer.client.calls[-1][-1].text == "final"
