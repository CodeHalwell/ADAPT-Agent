"""The LangGraph approval rule, without LangGraph installed.

A person is asked about a tool call only when its graph task was given that call
and no other. What a task was given is read as the real library keeps it;
``tests/test_real_langgraph_approvals.py`` runs the same rule on that library.
"""

from __future__ import annotations

import dataclasses
import sys
from types import SimpleNamespace
from typing import Any

import pytest

from adapt_agent.core.governance import GovernanceGate, ToolPolicy
from adapt_agent.exceptions import SecurityBlockedError
from adapt_agent.integrations import langgraph as lg
from adapt_agent.observability import AgentObserver

EDGE = ("__pregel_pull", "tools")
SEND = ("__pregel_push", 1, False)
FUNCTIONAL = ("__pregel_push", ("__pregel_pull", "flow"), 0, True)


def call(name: str) -> dict[str, Any]:
    return {"name": "transfer", "args": {"to": name}, "id": name, "type": "tool_call"}


def message(*names: str) -> Any:
    return SimpleNamespace(tool_calls=[call(name) for name in names])


@dataclasses.dataclass
class Request:
    """The shape of a LangGraph ``ToolCallRequest``."""

    tool_call: dict[str, Any]
    state: Any
    runtime: Any = None

    def override(self, **changes: Any) -> Request:
        return dataclasses.replace(self, **changes)


def config(path: Any, **channels: Any) -> dict[str, Any]:
    """The parts of a task's config that say what the task was given."""
    configurable = {"__pregel_read": channels.__getitem__, "__pregel_checkpointer": object()}
    return {"metadata": {"langgraph_path": path}, "configurable": configurable}


def sent(payload: Any, **channels: Any) -> dict[str, Any]:
    """A task started by the second ``Send`` of its step."""
    packets = [SimpleNamespace(arg="another task's"), SimpleNamespace(arg=payload)]
    return config(SEND, __pregel_tasks=packets, **channels)


def ids(state: Any, conf: Any) -> list[str] | None:
    """The ids of the calls the task of call ``a`` was given."""
    found = lg.calls_of_task(Request(call("a"), state), conf)
    return None if found is None else [item["id"] for item in found]


# -- what a task was given ---------------------------------------------------------


@pytest.mark.parametrize("names", [("a",), ("a", "b"), ("b", "a")])
def test_behind_an_edge_a_task_is_given_the_calls_of_the_last_message(names: Any) -> None:
    history = [message("a", "z"), "a question", message(*names), "a result"]
    assert ids({"messages": history}, config(EDGE, messages=history)) == list(names)
    assert ids({"chat": history, "limit": 5}, config(EDGE, chat=history, limit=5)) == list(names)


def test_a_call_that_the_graphs_state_does_not_hold_was_made_in_the_task() -> None:
    made = {"messages": [message("a")]}
    assert ids(made, config(EDGE, messages=["a question"])) is None
    assert ids(made, config(EDGE, messages=[message("b")])) is None
    assert ids(made, config(EDGE, messages=[])) is None
    assert ids(made, config(EDGE)) is None  # no such key
    assert ids(made, sent({"messages": []}, messages=[message("b")])) is None


def test_a_node_may_pass_the_tool_node_bare_messages() -> None:
    state = [message("a")]
    assert ids(state, config(EDGE, messages=state)) == ["a"]
    assert ids(state, config(EDGE, __root__=state)) == ["a"]
    assert ids(state, config(EDGE, other=state)) is None


def test_a_send_gives_what_it_sent_whatever_the_state_holds() -> None:
    state = {"messages": [message("a", "b")]}
    alone = {"__type": "tool_call_with_context", "tool_call": call("a"), "state": state}
    for payload in ([call("a")], alone, {"messages": [message("a")]}, [message("a")]):
        assert ids(state, sent(payload, **state)) == ["a"]
    for payload in ([call("a"), call("b")], state, state["messages"]):
        assert ids(state, sent(payload, **state)) == ["a", "b"]
    assert ids(state, sent([call("b")], **state)) is None


def test_a_functional_task_is_read_from_the_tool_nodes_input() -> None:
    assert ids([message("a")], config(FUNCTIONAL)) == ["a"]
    assert ids([message("a", "b")], config(FUNCTIONAL)) == ["a", "b"]
    assert ids({}, config(FUNCTIONAL)) is None


@pytest.mark.parametrize(
    "conf",
    [
        {},
        {"metadata": {}, "configurable": {}},
        {"metadata": {"langgraph_path": EDGE}, "configurable": {}},
        {"metadata": {"langgraph_path": ()}, "configurable": {"__pregel_read": lambda name: []}},
        config(SEND, __pregel_tasks=[]),
        config(SEND, __pregel_tasks=None),
    ],
)
def test_a_config_that_does_not_say_is_no_answer(conf: Any) -> None:
    assert ids({"messages": [message("a")]}, conf) is None


# -- what the binding does with it -------------------------------------------------


@pytest.fixture
def people(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Stands in for LangGraph's pause: notes what a person was asked and gives ``answer``."""
    asked: list[Any] = []
    person = SimpleNamespace(asked=asked, answer={"type": "approve"})

    def interrupt(value: Any, response_schema: Any = None) -> Any:
        asked.append(value["tool_call_id"])
        return person.answer

    send = SimpleNamespace
    types = SimpleNamespace(interrupt=interrupt, Send=lambda node, arg: send(node=node, arg=arg))
    monkeypatch.setitem(sys.modules, "langgraph.types", types)
    messages = SimpleNamespace(ToolMessage=lambda **fields: SimpleNamespace(**fields))
    monkeypatch.setitem(sys.modules, "langchain_core.messages", messages)
    return person


def run(monkeypatch: pytest.MonkeyPatch, conf: Any, *names: str, **options: Any) -> Any:
    """What comes of call ``a`` of a message that made the calls ``names``."""
    monkeypatch.setattr(lg, "task_config", lambda: conf)
    settings = {"on_tool_violation": "raise", "approvals": True, "approval_args": True}
    gate = GovernanceGate(tool_policy=ToolPolicy(require_approval=["transfer"]))
    governor = lg._ToolGovernor(gate, **{**settings, "observer": None, **options})
    request = Request(call("a"), {"messages": [message(*names)]})
    return governor.wrap(request, lambda allowed: f"ran {allowed.tool_call['id']}")


def test_a_call_alone_in_its_task_is_asked_about(people: Any, monkeypatch: Any) -> None:
    conf = config(EDGE, messages=[message("a")])
    assert run(monkeypatch, conf, "a") == "ran a" and people.asked == ["a"]
    assert run(monkeypatch, sent([call("a")]), "a", "b") == "ran a"


@pytest.mark.parametrize("mode", ["raise", "refuse"])
def test_a_call_that_shares_its_task_is_put_off(people: Any, monkeypatch: Any, mode: str) -> None:
    observer = AgentObserver()
    conf = config(EDGE, messages=[message("a", "b")])
    answer = run(monkeypatch, conf, "a", "b", on_tool_violation=mode, observer=observer)
    assert people.asked == [] and answer.status == "error" and answer.tool_call_id == "a"
    assert "was not run" in answer.content and "on its own" in answer.content
    (entry,) = [e for e in observer.get_logs() if e["metadata"].get("action") == "block"]
    assert entry["metadata"]["threats"][-1] == "tool:approval:shared_task"


def test_a_call_nobody_can_place_is_blocked(people: Any, monkeypatch: Any) -> None:
    conf = config(EDGE, messages=["a question"])
    with pytest.raises(SecurityBlockedError, match="refused"):
        run(monkeypatch, conf, "a")
    refusal = run(monkeypatch, conf, "a", on_tool_violation="refuse")
    assert refusal.status == "error" and people.asked == []


@pytest.mark.parametrize(("named", "ran"), [("a", True), ("b", False)])
def test_an_answer_can_say_which_call_it_is_for(
    people: Any, monkeypatch: Any, named: str, ran: bool
) -> None:
    people.answer = {"type": "approve", "tool_call_id": named}
    outcome = run(monkeypatch, config(EDGE, messages=[message("a")]), "a")
    assert (outcome == "ran a") is ran


def test_send_tool_calls_gives_each_call_a_task(people: Any) -> None:
    state = {"messages": ["a question", message("a", "b")]}
    routes = lg.send_tool_calls(state)
    assert [(route.node, route.arg) for route in routes] == [
        ("tools", [call("a")]),
        ("tools", [call("b")]),
    ]
    chat = SimpleNamespace(chat=[message("a")])
    (route,) = lg.send_tool_calls(chat, "chat", "money")
    assert (route.node, route.arg) == ("money", [call("a")])
    assert lg.send_tool_calls([message("a"), "an answer"]) == "__end__"
