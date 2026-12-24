"""What each step of a workflow did and cost counts once, however the steps hand it on.

The harness adds up what the steps' results show. A step that passes a result on,
or adds to the messages in it, shows once more what an earlier step's result showed.
"""

from __future__ import annotations

import dataclasses
from itertools import count
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from adapt_agent.harness import Agent, ScriptedProvider, tool
from adapt_agent.harness.testing import tool_calls
from adapt_agent.optimization import (
    AgentWorkflow,
    EvaluationHarness,
    GoldenDataset,
    GridSearchOptimizer,
    OptimizableAgent,
    Parameter,
    ParameterKind,
    evaluate_agent,
    exact_match,
    no_forbidden_tools,
    tool_call_budget,
    tool_sequence,
)
from adapt_agent.optimization.trajectory import held

ONCE = {"input_tokens": 10.0, "cost_usd": 2.0}
TWICE = {key: 2 * value for key, value in ONCE.items()}
ROW = [{"input": "q", "expected": "x"}]
IDS = map(str, count())

plain_or_agent = pytest.mark.parametrize(
    "step", [lambda run: run, OptimizableAgent], ids=["a function", "an agent"]
)


def check(target, tools, usage, *, steps=None):
    """One run of ``target`` made just these calls, in this order, and used just this."""
    metrics = [tool_sequence(tools, mode="exact")]
    if steps is not None:
        metrics.append(tool_call_budget(max_steps=steps))
        fewer = evaluate_agent(target, ROW, metrics=[tool_call_budget(max_steps=steps - 1)])
        assert fewer.score == 0.0
    report = evaluate_agent(target, ROW, metrics=metrics)
    assert report.results[0].metric_errors == {}
    assert set(report.aggregate.values()) == {1.0}
    assert report.usage == usage


# -- agents that say what they did, each in its own way -----------------------------


@dataclasses.dataclass
class Run:
    output: str
    tool_calls: list
    usage: dict


def lists_calls(question):
    return {"output": "x", "tool_calls": [{"name": "search"}], "usage": dict(ONCE)}


def typed(question):
    return Run(**lists_calls(question))


def reply(*tools):
    """A model's message in a state or stream, as LangChain has it."""
    calls = [{"name": tool, "args": {}, "id": next(IDS)} for tool in tools]
    return SimpleNamespace(type="ai", content="x", tool_calls=calls, usage_metadata=dict(ONCE))


def state(question):
    return {"messages": [SimpleNamespace(type="human", content="q"), reply("search")]}


def blocks(question):
    """Messages as Anthropic has them, with the calls among their content."""
    use = {"type": "tool_use", "id": next(IDS), "name": "search", "input": {}}
    said = {"role": "assistant", "content": [use], "usage_metadata": dict(ONCE)}
    return [{"role": "user", "content": "q"}, said]


class History(SimpleNamespace):
    """A result that keeps its messages behind a method, as Pydantic AI's does."""

    def all_messages(self):
        return list(self.kept)


def response(*tools):
    parts = [
        SimpleNamespace(part_kind="tool-call", tool_name=t, args={}, tool_call_id=next(IDS))
        for t in tools
    ]
    return SimpleNamespace(kind="response", parts=parts)


def history(question, before=(), tool="search"):
    return History(output="x", usage=SimpleNamespace(**ONCE), kept=[*before, response(tool)])


@plain_or_agent
@pytest.mark.parametrize(
    ("agent", "pass_on"),
    [
        pytest.param(lists_calls, lambda run: run, id="the result"),
        pytest.param(lists_calls, lambda run: {**run, "output": "y"}, id="with another text"),
        pytest.param(
            lists_calls,
            lambda run: {"tool_calls": list(run["tool_calls"]), "usage": run["usage"]},
            id="its calls in a new list",
        ),
        pytest.param(typed, lambda run: dataclasses.replace(run, output="y"), id="a dataclass"),
        pytest.param(state, lambda run: run, id="a state"),
        pytest.param(state, lambda run: {**run, "note": "y"}, id="a state with a note"),
        pytest.param(state, lambda run: run["messages"], id="its messages"),
        pytest.param(state, lambda run: run["messages"][1:], id="some of its messages"),
        pytest.param(state, lambda run: run["messages"][-1], id="its last message"),
        pytest.param(blocks, lambda run: run[-1], id="the last message of a list"),
        pytest.param(history, lambda run: run, id="a history"),
        pytest.param(history, lambda run: run.all_messages(), id="the messages of a history"),
    ],
)
def test_a_result_that_is_passed_on_is_counted_once(agent, pass_on, step):
    team = AgentWorkflow({"agent": agent, "log": step(pass_on)})
    check(team.sequence("agent", "log"), ["search"], ONCE)
    check(team.sequence("agent", "log", "agent"), ["search", "search"], TWICE)


@plain_or_agent
def test_a_workflow_inside_another_does_not_count_what_it_is_given(step):
    log = AgentWorkflow({"log": step(lambda run: run)}).sequence("log")
    check(AgentWorkflow({"a": lists_calls, "log": log}).sequence("a", "log"), ["search"], ONCE)


def test_a_run_of_the_librarys_own_harness_is_counted_once():
    @tool
    def search() -> str:
        """Search."""
        return "found"

    def model(request):
        return "x" if request.messages[-1].tool_results else tool_calls(("search", {}))

    agent = Agent(name="a", model=ScriptedProvider(model), tools=[search])
    alone = evaluate_agent(agent.run, ROW, metrics=[exact_match()]).usage
    team = AgentWorkflow({"a": agent, "log": lambda run: run}, runners={"a": agent.run})
    check(team.sequence("a", "log"), ["search"], alone, steps=2)


def test_functions_in_a_workflow_of_their_own_are_still_functions():
    """That workflow is no agent whose calls nobody knows."""
    clean = AgentWorkflow({"strip": str.strip, "lower": str.lower}).sequence("strip", "lower")
    team = AgentWorkflow({"clean": clean, "agent": lists_calls})
    check(team.sequence("clean", "agent"), ["search"], ONCE)
    check(team.fan_out("agent", join=clean_text), ["search"], ONCE)


def clean_text(answers):
    return AgentWorkflow({"strip": str.strip}).sequence("strip").run(answers["agent"]["output"])


def copies(run):
    return {**run, "messages": [*run["messages"], reply("write")]}


def appends(run):
    run["messages"].append(reply("write"))
    return run


@plain_or_agent
@pytest.mark.parametrize(
    "steps",
    [("copies", "copies"), ("appends", "appends"), ("copies", "appends"), ("appends", "copies")],
    ids="-".join,
)
def test_a_step_that_adds_to_a_state_counts_for_what_it_adds(steps, step):
    team = AgentWorkflow({"state": state, "copies": step(copies), "appends": step(appends)})
    three = {key: 3 * value for key, value in ONCE.items()}
    check(team.sequence("state", *steps), ["search", "write", "write"], three, steps=3)


@pytest.mark.parametrize("adds", [copies, appends])
def test_parallel_branches_do_not_count_the_state_they_are_given(adds):
    """Each branch gets a copy of it."""
    both = AgentWorkflow({"a": adds, "b": adds}).fan_out(
        "a", "b", join=lambda answers: answers["b"]
    )
    team = AgentWorkflow({"state": state, "both": both, "adds": adds})
    four = {key: 4 * value for key, value in ONCE.items()}
    tools = ["search", "write", "write", "write"]
    check(team.sequence("state", "both", "adds"), tools, four, steps=4)


def test_a_reply_added_to_what_a_workflow_returned_is_counted():
    def asks(run):
        return {"messages": [*run["messages"], SimpleNamespace(type="human", content="And?")]}

    inner = AgentWorkflow({"state": state, "ask": asks}).sequence("state", "ask")
    team = AgentWorkflow({"inner": inner, "appends": appends})
    check(team.sequence("inner", "appends"), ["search", "write"], TWICE, steps=2)


def test_an_agent_that_continues_a_history_counts_for_its_own_part():
    team = AgentWorkflow(
        {"first": history, "second": lambda run: history("", run.all_messages(), "write")}
    )
    check(team.sequence("first", "second"), ["search", "write"], TWICE, steps=2)


# -- functions beside the agents --------------------------------------------------


def pick(answers):
    return answers["a"]


def ask_again(answers):
    return {"output": "x", "tool_calls": [{"name": "delete_db"}], "usage": dict(ONCE)}


@pytest.mark.parametrize(
    ("join", "tools", "usage"),
    [(pick, ["search"], ONCE), (ask_again, ["search", "delete_db"], TWICE)],
)
def test_a_join_counts_the_same_as_a_function_and_as_a_step(join, tools, usage):
    team = AgentWorkflow({"a": lists_calls, "b": lambda question: "text", "join": join})
    for given in (join, OptimizableAgent(join), "join"):
        target = team.fan_out("a", "b", join=given)
        check(target, tools, usage)
        report = evaluate_agent(target, ROW, metrics=[no_forbidden_tools(["delete_*"])])
        assert report.score == float("delete_db" not in tools)


@pytest.mark.parametrize(
    ("says", "usage"),
    [
        ({"output": "x", "usage": dict(ONCE)}, TWICE),
        (
            SimpleNamespace(raw="x", tasks_output=[]),
            {"input_tokens": 10.0, "partial_cost_usd": 2.0},
        ),
    ],
    ids=["usage alone", "an answer that leaves its calls out"],
)
def test_a_function_that_ran_a_model_without_saying_what_it_called(says, usage):
    team = AgentWorkflow({"agent": lists_calls, "function": lambda run: says})
    for steps in (("agent", "function"), ("function", "agent")):
        report = evaluate_agent(team.sequence(*steps), ROW, metrics=[no_forbidden_tools(["x"])])
        assert report.unmeasured_metrics == ["no_forbidden_tools"]
        assert report.usage == usage


@pytest.mark.parametrize("given", ["text", {"topic": "x"}], ids=["text", "a dict"])
def test_an_agent_that_returns_what_it_was_given_says_nothing_of_its_calls(given):
    """Unless that is the result of an earlier step."""
    steps = {"start": lambda question: given, "agent": OptimizableAgent(lambda value: value)}
    target = AgentWorkflow({**steps, "a": lists_calls}).sequence("start", "agent", "a")
    report = evaluate_agent(target, ROW, metrics=[no_forbidden_tools(["x"])])
    assert report.unmeasured_metrics == ["no_forbidden_tools"]


def test_looking_through_an_input_does_not_ask_a_mock_for_ever_more():
    """It has a child for every name it is asked for."""
    assert len(held({"client": MagicMock()})) < 20
    loop = {"messages": []}
    loop["messages"].append(loop)
    assert len(held(loop)) == 2


class Unreadable:
    def __getattr__(self, name):
        raise RuntimeError(name)


@pytest.mark.parametrize(
    "odd",
    [[{"type": ["string", "null"]}], [{"role": {}}], {"messages": [None]}, Unreadable()],
    ids=["a schema", "a role that is no text", "no message", "an object that raises"],
)
def test_no_result_of_a_function_fails_its_row(odd):
    steps = {"agent": lambda run: lists_calls(""), "function": lambda run: odd}
    report = evaluate_agent(
        AgentWorkflow(steps).sequence("agent", "function", "agent"), ROW, metrics=[exact_match()]
    )
    assert (report.results[0].error, report.score) == (None, 1.0)


ASKED = {"role": "user", "content": "q"}
SAID = {"role": "assistant", "content": "x"}


@pytest.mark.parametrize(
    "prompt",
    [
        [SAID, ASKED],
        {"messages": [SAID, {"role": "system", "content": "Be brief."}]},
        [SimpleNamespace(type="ai", content="x"), SimpleNamespace(type="human", content="q")],
        [SAID, SimpleNamespace(role=SimpleNamespace(value="user"), content="q")],
    ],
    ids=["messages", "a state", "LangChain", "a role that is an enum"],
)
def test_a_prompt_that_a_function_writes_is_no_run(prompt):
    """The replies in it are examples, or the conversation so far."""
    told = {**lists_calls(""), "steps": 1}
    team = AgentWorkflow({"prompt": lambda question: prompt, "agent": lambda messages: told})
    check(team.sequence("prompt", "agent"), ["search"], ONCE, steps=1)


def test_a_prompt_does_not_hide_what_ran_to_write_it():
    inner = AgentWorkflow({"agent": lists_calls}).sequence("agent")

    def runs_an_agent(question):
        inner.run(question)
        return [SAID, ASKED]

    def runs_one_unseen(question):
        return [reply("delete_db"), SimpleNamespace(type="human", content="And now?")]

    team = AgentWorkflow({"seen": runs_an_agent, "unseen": runs_one_unseen, "agent": lists_calls})
    check(team.sequence("seen", "agent"), ["search", "search"], TWICE)
    check(team.sequence("unseen", "agent"), ["delete_db", "search"], TWICE)


# -- a cost of which only a part is known -------------------------------------------


def tunable_team(priced_rows=(), **settings):
    """A priced agent, and one whose price is known on ``priced_rows`` alone."""
    live = {"prompt": "a"}
    prompt = Parameter(
        "prompt",
        ParameterKind.PROMPT,
        candidates=["b", "c"],
        getter=lambda: live["prompt"],
        setter=lambda value: live.update(prompt=value),
    )

    def first(row):
        return {**lists_calls(row), "row": row}

    def second(run):
        cost = {"cost_usd": 1.0} if run["row"] in priced_rows else {}
        return {"output": "x", "tool_calls": [], "usage": {"input_tokens": 5.0, **cost}}

    team = AgentWorkflow({"a": OptimizableAgent(first, parameters=[prompt]), "b": second})
    rows = GoldenDataset.from_list([{"input": str(i), "expected": "x"} for i in range(4)])
    optimizer = GridSearchOptimizer(EvaluationHarness([exact_match()]), **settings)
    return optimizer.optimize(team.sequence("a", "b"), rows)


def test_the_known_part_of_a_cost_counts_towards_a_budget():
    result = tunable_team(max_cost=9.0)
    assert result.budget_exhausted.startswith("max_cost=9")
    assert result.usage["partial_cost_usd"] >= 8.0
    assert "cost_usd" not in result.usage


@pytest.mark.parametrize("priced_rows", ["", "012"], ids=["no row", "three of four rows"])
@pytest.mark.parametrize("measure", ["cost", "total_cost", "cost_usd"])
def test_the_known_part_of_a_cost_does_not_meet_a_constraint(measure, priced_rows):
    with pytest.raises(ValueError, match="only a part of what the baseline run cost is known"):
        tunable_team(priced_rows, constraints={measure: ("<=", 1.0)})
    known = tunable_team("0123", constraints={measure: ("<=", 1.0)})
    assert "partial_cost_usd" not in known.usage


def test_a_search_for_cost_wants_all_of_it():
    with pytest.raises(ValueError, match="1 of the baseline's 4 did not report one"):
        tunable_team("012", objective="cost")


# -- the real frameworks -----------------------------------------------------------


def test_langgraph_graphs_that_share_a_state():
    pytest.importorskip("langgraph")
    from langchain_core.messages import AIMessage, HumanMessage
    from langgraph.graph import START, MessagesState, StateGraph

    def graph(tool):
        used = {"input_tokens": 10, "output_tokens": 1, "total_tokens": 11}
        calls = [{"name": tool, "args": {}, "id": "call_0"}]

        def model(given):
            return {"messages": [AIMessage("x", tool_calls=calls, usage_metadata=used)]}

        builder = StateGraph(MessagesState)
        builder.add_node("model", model)
        builder.add_edge(START, "model")
        return builder.compile()

    def ask(given):
        return {"messages": [*given["messages"], HumanMessage("Now write it down.")]}

    find, write = graph("search"), graph("write")
    team = AgentWorkflow(
        {"find": find, "write": write, "ask": ask, "last": lambda given: given["messages"][-1]},
        runners={
            "find": lambda question: find.invoke({"messages": [("user", question)]}),
            "write": write.invoke,
        },
    )
    both = {"input_tokens": 20.0, "output_tokens": 2.0, "total_tokens": 22.0}
    for steps in (("find", "write"), ("find", "ask", "write", "last")):
        check(team.sequence(*steps), ["search", "write"], both, steps=2)


def test_pydantic_agents_that_share_a_history():
    pytest.importorskip("pydantic_ai")
    from pydantic_ai import Agent
    from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
    from pydantic_ai.models.function import FunctionModel

    def agent(tool):
        def model(messages, info):
            asked = any(part.part_kind == "user-prompt" for part in messages[-1].parts)
            return ModelResponse(parts=[ToolCallPart(tool, {}) if asked else TextPart("x")])

        made = Agent(FunctionModel(model))
        made.tool_plain(name=tool)(lambda: "done")
        return made

    find, write = agent("search"), agent("write")
    alone = evaluate_agent(find, ROW, metrics=[exact_match()]).usage
    team = AgentWorkflow(
        {"find": find, "write": write, "log": lambda run: run},
        runners={
            "find": find.run_sync,
            "write": lambda run: write.run_sync("Write.", message_history=run.all_messages()),
        },
    )
    own = write.run_sync("Write.", message_history=find.run_sync("q").all_messages())
    tokens = alone["input_tokens"] + own.usage.input_tokens
    metrics = [tool_sequence(["search", "write"], mode="exact"), tool_call_budget(max_steps=4)]
    report = evaluate_agent(team.sequence("find", "write", "log"), ROW, metrics=metrics)
    assert report.aggregate == {"tool_sequence": 1.0, "tool_call_budget": 1.0}
    assert report.usage["input_tokens"] == tokens
