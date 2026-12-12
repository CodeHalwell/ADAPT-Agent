"""Real LangGraph scheduling with a local model double."""

import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from adapt_agent import optimization as opt

pytest.importorskip("langgraph.graph")
from examples.live_benchmark.langgraph_adapter import build  # noqa: E402

ROLES = {
    "single": ("triage",),
    "sequence": ("extract", "verify"),
    "group_chat": ("researcher", "critic", "editor"),
    "fan_out": ("currency", "terms"),
    "graph": ("router",),
    "hierarchy": ("manager", "refunds", "shipping"),
}


class Task:
    def __init__(self, shape):
        self.shape = shape
        self.prompts = {role: f"draft {role}" for role in ROLES[shape]}
        self.tools = []

    def message(self, role, question, answers):
        return json.dumps([role, question, answers])

    def route(self, answers):
        return answers[ROLES[self.shape][0]]

    def tool(self, name, question):
        self.tools.append((name, question))
        return f"tool {name}"

    def finish(self, answers):
        return json.dumps(answers)


@pytest.mark.parametrize("shape", ROLES)
def test_every_model_prompt_is_bound_to_a_real_node(shape):
    task = Task(shape)
    target = build(task, lambda role, system, user: system)
    prompts = target.parameters_of_kind(opt.ParameterKind.PROMPT)
    assert {p.component: p.read() for p in prompts} == task.prompts
    assert len(target.parameters) == len(task.prompts)


@pytest.mark.parametrize("shape", ["single", "sequence", "group_chat"])
def test_ordered_turns_and_isolated_transcripts(shape):
    roles = ROLES[shape]

    def call(role, system, user):
        speaker, question, prior = json.loads(user)
        assert speaker == role
        assert prior == {r: f"{question} draft {r}" for r in roles[: roles.index(role)]}
        return f"{question} {system}"

    target = build(Task(shape), call)
    final = next(p for p in target.parameters if p.component == roles[-1])
    final.write("tuned")
    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = pool.map(target.run, ["first", "second"])
    assert json.loads(first)[roles[-1]] == "first tuned"
    assert json.loads(second)[roles[-1]] == "second tuned"


def test_parallel_nodes_see_only_the_question_and_join_once():
    both_running = Barrier(2, timeout=3)

    def call(role, system, user):
        assert json.loads(user) == [role, "invoice", {}]
        both_running.wait()
        return system

    task = Task("fan_out")
    assert json.loads(build(task, call).run("invoice")) == task.prompts


@pytest.mark.parametrize(
    "shape,branch",
    [
        ("graph", "orders"),
        ("graph", "accounts"),
        ("hierarchy", "refunds"),
        ("hierarchy", "shipping"),
    ],
)
def test_dispatch_executes_only_the_selected_branch(shape, branch):
    task = Task(shape)
    first = ROLES[shape][0]
    calls = []

    def call(role, system, user):
        speaker, question, prior = json.loads(user)
        calls.append(role)
        assert speaker == role and prior == ({} if role == first else {first: branch})
        return question if role == first else system

    target = build(task, call)
    answers = json.loads(target.run(branch))
    if shape == "graph":
        assert calls == [first] and task.tools == [(branch, branch)]
        assert answers == {first: branch, branch: f"tool {branch}"}
    else:
        assert calls == [first, branch] and not task.tools
        assert answers == {first: branch, branch: task.prompts[branch]}
    calls.clear()
    task.tools.clear()
    assert json.loads(target.run("invalid")) == {first: "invalid"}
    assert calls == [first] and not task.tools
