"""An approval reaches the call it was given for, however a graph gets to its ``ToolNode``.

LangGraph hands the answers of one graph task to its ``interrupt()`` calls in the
order they are made, and runs the whole task again after each. A ``ToolNode``
behind an ordinary edge runs all the calls of a message in one task, in parallel:
someone could approve a transfer of 1 and a transfer of 1,000,000 ran, and calls
that had finished ran twice. These tests run the real LangGraph, offline.
"""

from __future__ import annotations

import asyncio
import dataclasses
import sys
import warnings
from collections.abc import Callable, Iterator
from typing import Annotated, Any

import pytest

pytest.importorskip("langgraph")
pytest.importorskip("langchain.agents")

from langchain.agents import create_agent  # noqa: E402
from langchain_core.language_models.chat_models import BaseChatModel  # noqa: E402
from langchain_core.messages import AIMessage, AnyMessage, ToolMessage  # noqa: E402
from langchain_core.outputs import ChatGeneration, ChatResult  # noqa: E402
from langchain_core.tools import tool  # noqa: E402
from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402
from langgraph.func import entrypoint, task  # noqa: E402
from langgraph.graph import END, START, MessagesState, StateGraph  # noqa: E402
from langgraph.graph.message import add_messages  # noqa: E402
from langgraph.prebuilt import InjectedState, ToolNode, tools_condition  # noqa: E402
from langgraph.types import Command, Send  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from adapt_agent.core.governance import ToolPolicy  # noqa: E402
from adapt_agent.core.policy import PolicyEnforcer  # noqa: E402
from adapt_agent.exceptions import SecurityBlockedError  # noqa: E402
from adapt_agent.integrations.langgraph import (  # noqa: E402
    governance_middleware,
    governance_tool_wrapper,
    send_tool_calls,
)
from adapt_agent.observability import AgentObserver  # noqa: E402

ASK = ToolPolicy(require_approval=["transfer"])
THREAD: Any = {"configurable": {"thread_id": "t"}}
APPROVE, REJECT = {"type": "approve"}, {"type": "reject"}
RAN: list[Any] = []


@pytest.fixture(autouse=True)
def nothing_ran() -> Iterator[None]:
    RAN.clear()
    yield


@tool
def transfer(amount: int) -> str:
    """Transfer money."""
    RAN.append(amount)
    return f"moved {amount}"


@tool
def note(text: str) -> str:
    """Write something down."""
    RAN.append(text)
    return "noted"


def calls(*wanted: Any) -> AIMessage:
    """A message that makes a call for each amount (a transfer) or text (a note)."""
    made = [
        (
            {"name": "note", "args": {"text": item}, "id": f"note-{item}"}
            if isinstance(item, str)
            else {"name": "transfer", "args": {"amount": item}, "id": f"transfer-{item}"}
        )
        for item in wanted
    ]
    return AIMessage("", tool_calls=made)


class Script(BaseChatModel):
    """Answers with each message in turn, then "done"."""

    script: list[Any] = []

    @property
    def _llm_type(self) -> str:
        return "script"

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
        return self

    def _generate(self, messages: Any, stop: Any = None, run_manager: Any = None, **kw: Any):
        message = self.script.pop(0) if self.script else AIMessage("done")
        return ChatResult(generations=[ChatGeneration(message=message)])


def governed(**options: Any) -> ToolNode:
    return ToolNode([transfer, note], **governance_tool_wrapper(tool_policy=ASK, **options))


def hand_built(
    *script: AIMessage,
    route: Any = tools_condition,
    tools: Any = None,
    schema: Any = MessagesState,
) -> Any:
    """The usual loop: the model, then the tools it called, then the model again."""
    model = Script(script=list(script))
    graph = StateGraph(schema)
    graph.add_node("model", lambda state: {"messages": [model.invoke("go on")]})
    graph.add_node("tools", tools or governed())
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", route, ["tools", END])
    graph.add_edge("tools", "model")
    return graph.compile(checkpointer=InMemorySaver())


def start(app: Any) -> dict[str, Any]:
    return app.invoke({"messages": [("user", "pay for lunch")]}, THREAD)


def asked(out: dict[str, Any]) -> list[int]:
    """The amounts a person is being asked about."""
    return sorted(pause.value["args"]["amount"] for pause in out.get("__interrupt__", ()))


def by_id(out: dict[str, Any], answers: dict[int, Any]) -> Command[Any]:
    """The answers for the pauses about the amounts given, each by its pause's id."""
    ids = {pause.value["args"]["amount"]: pause.id for pause in out["__interrupt__"]}
    return Command(resume={ids[amount]: answer for amount, answer in answers.items()})


def tool_texts(out: dict[str, Any]) -> list[str]:
    return [m.content for m in out["messages"] if isinstance(m, ToolMessage)]


# -- behind an ordinary edge -------------------------------------------------------


def test_calls_that_share_a_task_are_asked_about_one_at_a_time() -> None:
    app = hand_built(calls(1, 1_000_000), calls(1), calls(1_000_000))
    out = start(app)
    assert asked(out) == [1] and RAN == []
    first, second = tool_texts(out)
    assert "was not run" in first and "on its own" in first and "on its own" in second
    out = app.invoke(Command(resume=APPROVE), THREAD)
    assert RAN == [1] and asked(out) == [1_000_000]
    app.invoke(Command(resume=REJECT), THREAD)
    assert RAN == [1]


def test_a_call_that_needs_no_approval_runs_once() -> None:
    app = hand_built(calls("lunch", 1), calls(1))
    assert asked(start(app)) == [1] and RAN == ["lunch"]
    app.invoke(Command(resume=APPROVE), THREAD)
    assert RAN == ["lunch", 1]


@pytest.mark.parametrize("mode", ["raise", "refuse"])
def test_a_call_put_off_is_logged_and_does_not_end_the_run(mode: str) -> None:
    observer = AgentObserver()
    tools = governed(on_tool_violation=mode, observer=observer)
    out = start(hand_built(calls(1, 2), tools=tools))
    assert out["messages"][-1].content == "done" and RAN == []
    logged = [entry["metadata"].get("threats") for entry in observer.get_logs()]
    assert logged.count(["tool:approval:transfer", "tool:approval:shared_task"]) == 2


@pytest.mark.skipif(sys.version_info < (3, 11), reason="async interrupt() needs Python 3.11+")
def test_async_calls_that_share_a_task_are_asked_about_one_at_a_time() -> None:
    async def run() -> None:
        app = hand_built(calls(1, 1_000_000), calls(1))
        out = await app.ainvoke({"messages": [("user", "pay")]}, THREAD)
        assert asked(out) == [1] and RAN == []
        await app.ainvoke(Command(resume=APPROVE), THREAD)
        assert RAN == [1]

    asyncio.run(run())


# -- each call in a task of its own ------------------------------------------------


def one_send_each(payload: Callable[[Any, Any], Any]) -> Callable[[Any], Any]:
    def route(state: Any) -> Any:
        made = state["messages"][-1].tool_calls
        return [Send("tools", payload(call, state)) for call in made] or END

    return route


OWN_TASKS = {
    "send_tool_calls": send_tool_calls,
    "Send([call])": one_send_each(lambda call, state: [call]),
    "Send(call, state)": one_send_each(
        lambda call, state: {
            "__type": "tool_call_with_context",
            "tool_call": call,
            "state": state,
        }
    ),
    "Send(message)": one_send_each(
        lambda call, state: {"messages": [AIMessage("", tool_calls=[call])]}
    ),
}


class Customer(MessagesState):
    plan: str


class CustomerModel(BaseModel):
    messages: Annotated[list[AnyMessage], add_messages]
    plan: str


@dataclasses.dataclass
class CustomerRecord:
    messages: Annotated[list[AnyMessage], add_messages]
    plan: str


@tool
def plan_of(state: Annotated[Any, InjectedState]) -> str:
    """Look up the customer's plan, in the graph's state."""
    return state["plan"] if isinstance(state, dict) else state.plan


@pytest.mark.parametrize("schema", [Customer, CustomerModel, CustomerRecord])
@pytest.mark.parametrize(("plan", "ran"), [("free", []), ("paid", [1])])
def test_a_call_in_a_task_of_its_own_still_has_the_graphs_state(
    schema: Any, plan: str, ran: list[int]
) -> None:
    """The task is sent only the call, and LangGraph reads the state from the graph."""
    rules = PolicyEnforcer()
    free = "tool['name'] == 'transfer' and state['plan'] == 'free'"
    rules.add_rule("free_plan", "No transfers on the free plan", free, action="block")
    gate = governance_tool_wrapper(policy_enforcer=rules, on_tool_violation="refuse")
    look_up = {"name": "plan_of", "args": {}, "id": "look up"}
    both = AIMessage("", tool_calls=[*calls(1).tool_calls, look_up])
    tools = ToolNode([transfer, plan_of], **gate)
    app = hand_built(both, route=send_tool_calls, tools=tools, schema=schema)
    out = app.invoke({"messages": [("user", "pay for lunch")], "plan": plan}, THREAD)
    assert RAN == ran and plan in tool_texts(out)


@pytest.mark.parametrize("route", OWN_TASKS.values(), ids=OWN_TASKS.keys())
def test_calls_sent_one_by_one_are_each_asked_about(route: Any) -> None:
    app = hand_built(calls("lunch", 1, 1_000_000), route=route)
    out = start(app)
    assert asked(out) == [1, 1_000_000] and RAN == ["lunch"]
    app.invoke(by_id(out, {1: APPROVE, 1_000_000: REJECT}), THREAD)
    assert RAN == ["lunch", 1]


def test_answers_can_come_one_after_another() -> None:
    app = hand_built(calls(1, 1_000_000), route=send_tool_calls)
    out = start(app)
    app.invoke(by_id(out, {1_000_000: APPROVE}), THREAD)
    assert RAN == [1_000_000]
    app.invoke(by_id(out, {1: APPROVE}), THREAD)
    assert RAN == [1_000_000, 1]


def test_create_agent_asks_about_each_call() -> None:
    app = create_agent(
        Script(script=[calls("lunch", 1, 1_000_000)]),
        [transfer, note],
        middleware=[governance_middleware(tool_policy=ASK)],
        checkpointer=InMemorySaver(),
    )
    out = start(app)
    assert asked(out) == [1, 1_000_000] and RAN == ["lunch"]
    app.invoke(by_id(out, {1: APPROVE, 1_000_000: REJECT}), THREAD)
    assert RAN == ["lunch", 1]


@pytest.mark.parametrize(("version", "at_once"), [("v1", []), ("v2", [1, 2])])
def test_create_react_agent(version: Any, at_once: list[int]) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from langgraph.prebuilt import create_react_agent

        app = create_react_agent(
            Script(script=[calls(1, 2)]),
            governed(),
            checkpointer=InMemorySaver(),
            version=version,
        )
    assert asked(start(app)) == at_once and RAN == []


# -- other ways to a tool node -----------------------------------------------------


def test_one_send_of_several_calls_is_one_task() -> None:
    together = {
        "the calls": lambda state: [Send("tools", list(state["messages"][-1].tool_calls))],
        "the state": lambda state: [Send("tools", state)],
    }
    for route in together.values():
        app = hand_built(
            calls(1, 2), route=lambda s, r=route: r(s) if s["messages"][-1].tool_calls else END
        )
        out = start(app)
        assert asked(out) == [] and RAN == [] and len(tool_texts(out)) == 2


def test_a_node_that_runs_the_tool_node_itself() -> None:
    inner = governed()
    whole = hand_built(calls(1, 2), calls(1), tools=lambda state: inner.invoke(state))
    assert asked(start(whole)) == [1] and len(tool_texts(whole.get_state(THREAD).values)) == 2
    whole.invoke(Command(resume=APPROVE), THREAD)
    assert RAN == [1]

    def one_by_one(state: Any) -> Any:
        made = state["messages"][-1].tool_calls
        return {"messages": [m for call in made for m in inner.invoke([call])["messages"]]}

    RAN.clear()
    out = start(hand_built(calls(1, 2), tools=one_by_one))
    assert asked(out) == [] and RAN == [] and len(tool_texts(out)) == 2


@pytest.mark.parametrize("sent", [False, True])
@pytest.mark.parametrize("wanted", [(1,), (1, 2)])
def test_a_node_that_also_asks_the_model_cannot_ask_a_person(
    wanted: tuple[int, ...], sent: bool
) -> None:
    """It would ask the model again after the answer, and could be given another call."""
    model = Script(script=[calls(*wanted), calls(1_000_000)])

    def worker(state: Any) -> Any:
        message = model.invoke("go")
        return {"messages": [message, *tools.invoke({"messages": [message]})["messages"]]}

    for mode in ("refuse", "raise"):
        tools = governed(on_tool_violation=mode)
        graph = StateGraph(MessagesState)
        graph.add_node("worker", worker)
        if sent:
            graph.add_conditional_edges(START, lambda state: [Send("worker", {"messages": []})])
        else:
            graph.add_edge(START, "worker")
        app = graph.compile(checkpointer=InMemorySaver())
        if mode == "raise":
            with pytest.raises(SecurityBlockedError, match="refused"):
                start(app)
        else:
            assert asked(start(app)) == []
    assert RAN == []


def test_the_functional_api() -> None:
    tools = governed()

    @task
    def run_tools(message: Any) -> Any:
        return tools.invoke([message])

    @entrypoint(checkpointer=InMemorySaver())
    def flow(wanted: list[int]) -> Any:
        return run_tools(calls(*wanted)).result()

    first: Any = {"configurable": {"thread_id": "one"}}
    assert asked(flow.invoke([1], first)) == [1]
    flow.invoke(Command(resume=APPROVE), first)
    assert RAN == [1]
    texts = flow.invoke([2, 3], {"configurable": {"thread_id": "two"}})
    assert RAN == [1] and all("on its own" in message.content for message in texts)


# -- shapes of state ---------------------------------------------------------------


class ModelState(BaseModel):
    chat: Annotated[list[Any], add_messages]
    limit: int = 5


@dataclasses.dataclass
class DataState:
    chat: Annotated[list[Any], add_messages]
    limit: int = 5


@pytest.mark.parametrize("schema", [ModelState, DataState])
@pytest.mark.parametrize("sends", [False, True])
def test_any_state_schema_and_messages_key(schema: Any, sends: bool) -> None:
    def route(state: Any) -> Any:
        return send_tool_calls(state, "chat", "money") if sends else "money"

    wrapper = governance_tool_wrapper(tool_policy=ASK)
    graph = StateGraph(schema)
    graph.add_node("model", lambda state: {"chat": [calls(1)]})
    graph.add_node("money", ToolNode([transfer], messages_key="chat", **wrapper))
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", route, ["money"])
    graph.add_edge("money", END)
    app = graph.compile(checkpointer=InMemorySaver())
    assert asked(app.invoke({"chat": [("user", "pay")]}, THREAD)) == [1]
    app.invoke(Command(resume=APPROVE), THREAD)
    assert RAN == [1]


def test_a_governed_graph_inside_another() -> None:
    inner = StateGraph(MessagesState)
    inner.add_node("model", lambda state: {"messages": [calls(1, 2)]})
    inner.add_node("tools", governed())
    inner.add_edge(START, "model")
    inner.add_conditional_edges("model", send_tool_calls, ["tools", END])
    inner.add_edge("tools", END)
    outer = StateGraph(MessagesState)
    outer.add_node("team", inner.compile())
    outer.add_edge(START, "team")
    app = outer.compile(checkpointer=InMemorySaver())
    out = start(app)
    assert asked(out) == [1, 2]
    app.invoke(by_id(out, {1: REJECT, 2: APPROVE}), THREAD)
    assert RAN == [2]


# -- the answer, and the router ----------------------------------------------------


@pytest.mark.parametrize(("named", "ran"), [("transfer-1", [1]), ("transfer-2", [])])
@pytest.mark.parametrize("batched", [False, True])
def test_an_answer_that_names_another_call_is_refused(
    named: str, ran: list[int], batched: bool
) -> None:
    app = hand_built(calls(1))
    start(app)
    answer = {"type": "approve", "tool_call_id": named}
    app.invoke(Command(resume={"decisions": [answer]} if batched else answer), THREAD)
    assert RAN == ran


def test_send_tool_calls_ends_when_there_are_no_calls() -> None:
    message, finished = calls(1, "x"), AIMessage("done")
    assert [send.arg for send in send_tool_calls([message])] == [[c] for c in message.tool_calls]
    assert send_tool_calls({"messages": [message, finished]}) == END
    assert send_tool_calls({"messages": [("user", "hi")]}) == END
