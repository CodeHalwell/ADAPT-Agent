"""Exercise Microsoft workflow scheduling with local model responses."""

import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from adapt_agent.optimization import ParameterKind

af = pytest.importorskip("agent_framework")
from examples.live_benchmark.microsoft import build  # noqa: E402


class Task:
    def __init__(self, shape, *roles):
        self.shape = shape
        self.prompts = {name: f"draft {name}" for name in roles}
        self.tools = []
        self.results = []

    def message(self, role, question, answers):
        return json.dumps([role, question, answers])

    def route(self, answers):
        (choice,) = answers.values()
        return choice

    def tool(self, name, question):
        self.tools.append((name, question))
        return f"found {name}"

    def finish(self, answers):
        self.results.append(answers)
        return json.dumps(answers)


@pytest.mark.parametrize(
    "shape,roles",
    [
        ("single", ("triage",)),
        ("sequence", ("extract", "verify")),
        ("group_chat", ("researcher", "critic", "editor")),
    ],
)
def test_live_agents_share_only_the_transcript_for_the_current_row(shape, roles):
    task = Task(shape, *roles)

    def call(role, system, user):
        speaker, question, transcript = json.loads(user)
        assert speaker == role
        assert transcript == {r: f"{question} draft {r}" for r in roles[: roles.index(role)]}
        return f"{question} {system}"

    target = build(task, call)
    assert all(isinstance(agent, af.Agent) for agent in target.components.values())
    prompts = {p.component: p for p in target.parameters_of_kind(ParameterKind.PROMPT)}
    assert {name: p.read() for name, p in prompts.items()} == task.prompts
    baseline = target.snapshot()
    last = roles[-1]
    target.apply({prompts[last].name: "final"})
    with ThreadPoolExecutor(max_workers=2) as pool:
        outputs = list(pool.map(target.run, ["one", "two"]))
    assert [json.loads(text)[last] for text in outputs] == ["one final", "two final"]
    target.restore(baseline)
    assert json.loads(target.run("three"))[last] == f"three draft {last}"


def test_parallel_branches_overlap_and_join_once_in_role_order():
    task = Task("fan_out", "currency", "terms")
    barrier = Barrier(2, timeout=3)

    def call(role, system, user):
        assert json.loads(user) == [role, "invoice", {}]
        barrier.wait()
        return system

    assert build(task, call).run("invoice") == json.dumps(task.prompts)
    assert task.results == [task.prompts]


@pytest.mark.parametrize(
    "shape,roles,branches",
    [
        ("graph", ("router",), ("orders", "accounts")),
        ("hierarchy", ("manager", "refunds", "shipping"), ("refunds", "shipping")),
    ],
)
def test_dispatch_selects_one_branch_and_rejects_invalid_routes(shape, roles, branches):
    task = Task(shape, *roles)
    first = roles[0]
    calls = []

    def call(role, system, user):
        calls.append(role)
        speaker, question, transcript = json.loads(user)
        assert speaker == role
        assert transcript == ({} if role == first else {first: role})
        return question if role == first else system

    target = build(task, call)
    prompts = {p.component: p for p in target.parameters_of_kind(ParameterKind.PROMPT)}
    assert set(prompts) == set(roles)
    for name in branches:
        if shape == "hierarchy":
            prompts[name].write(f"final {name}")
        expected = f"found {name}" if shape == "graph" else f"final {name}"
        assert json.loads(target.run(name)) == {first: name, name: expected}
    assert json.loads(target.run("invalid")) == {first: "invalid"}
    assert len(task.results) == 3
    if shape == "graph":
        assert calls == [first] * 3 and task.tools == [(name, name) for name in branches]
    else:
        assert calls == [first, branches[0], first, branches[1], first] and not task.tools
