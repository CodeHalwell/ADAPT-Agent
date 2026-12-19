"""Run the benchmark on a native LangGraph with live, tunable node prompts."""

from functools import partial
from itertools import pairwise
from operator import or_
from typing import Annotated, NotRequired

from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict

from adapt_agent.optimization import OptimizableAgent


class State(TypedDict):
    question: str
    answers: Annotated[dict[str, str], or_]
    result: NotRequired[str]


class ModelNode:
    def __init__(self, task, role, call):
        self.role = role
        self.system_prompt = task.prompts[role]
        self.message = task.message
        self.call = call

    def __call__(self, state: State):
        user = self.message(self.role, state["question"], dict(state["answers"]))
        answer = self.call(self.role, self.system_prompt, user)
        return {"answers": {self.role: answer}}


def dispatch(graph, task, first, branches):
    def tool(state: State, *, name):
        return {"answers": {name: task.tool(name, state["question"])}}

    graph.add_edge(START, first)
    routes = {"invalid": "finish"}
    for name in branches:
        if task.shape == "graph":
            graph.add_node(name, partial(tool, name=name))
        routes[name] = name
        graph.add_edge(name, "finish")
    graph.add_conditional_edges(first, lambda state: task.route(state["answers"]), routes)


def build(task, call) -> OptimizableAgent:
    graph = StateGraph(State)
    roles = list(task.prompts)
    for role in roles:
        graph.add_node(role, ModelNode(task, role, call))
    graph.add_node("finish", lambda state: {"result": task.finish(state["answers"])})
    graph.add_edge("finish", END)
    if task.shape in ("single", "sequence", "group_chat"):
        for source, dest in pairwise([START, *roles, "finish"]):
            graph.add_edge(source, dest)
    elif task.shape == "fan_out":
        for role in roles:
            graph.add_edge(START, role)
        graph.add_edge(roles, "finish")
    elif task.shape == "graph":
        dispatch(graph, task, "router", ("orders", "accounts"))
    elif task.shape == "hierarchy":
        dispatch(graph, task, "manager", ("refunds", "shipping"))
    else:
        raise ValueError(f"Unknown benchmark shape {task.shape!r}")
    compiled = graph.compile()

    def run(question: str) -> str:
        return compiled.invoke({"question": question, "answers": {}})["result"]

    return OptimizableAgent.from_agent(compiled, runner=run, name=task.shape)
