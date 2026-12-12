"""Change and restore each live SDK instruction without contacting a model."""

from dataclasses import replace

import pytest

from adapt_agent.optimization import OptimizableAgent, Parameter, ParameterKind
from examples.live_benchmark.adapters import ADAPTERS, build
from examples.live_benchmark.bindings import prompt_parameters
from examples.live_benchmark.tasks import TASKS

MODULES = {
    "google-adk": "google.adk",
    "openai-agents": "agents",
    "microsoft": "agent_framework",
    "langgraph": "langgraph.graph",
    "crewai": "crewai",
    "pydantic-ai": "pydantic_ai",
    "claude-agent": "claude_agent_sdk",
}

SHARED = replace(TASKS["sequence"], prompts={"extract": "extract", "verify": "extract"})


@pytest.fixture(params=ADAPTERS)
def framework(request, monkeypatch, tmp_path):
    monkeypatch.setenv("CREWAI_STORAGE_DIR", str(tmp_path))
    monkeypatch.setenv("CREWAI_DISABLE_TELEMETRY", "true")
    monkeypatch.setenv("OTEL_SDK_DISABLED", "true")
    pytest.importorskip(MODULES[request.param])
    return request.param


@pytest.mark.parametrize("task", [*TASKS.values(), SHARED], ids=[*TASKS, "shared"])
def test_each_binding_changes_one_real_sdk_instruction_and_restores_it(framework, task):
    calls = []

    def call(role, system, user):
        calls.append((role, system))
        return user if role == "manager" else "orders"

    native = build(framework, task, call)
    bindings = prompt_parameters(native, task)
    assert list(bindings) == list(task.prompts)

    def check(prompts):
        calls.clear()
        expected = list(prompts.items())
        if task.shape == "hierarchy":
            native.run("refunds")
            native.run("shipping")
            expected.append(("manager", prompts["manager"]))
        else:
            native.run("R482")
        assert sorted(calls) == sorted(expected)

    for role, parameter in bindings.items():
        assert parameter is native.search_space[parameter.name]
        if framework == "crewai":
            assert parameter.name == f"{role}.goal"
        parameter.write("updated")
        check(task.prompts | {role: "updated"})
        parameter.write(task.prompts[role])
        check(task.prompts)


def instruction(name, component, live):
    return Parameter(
        name,
        ParameterKind.PROMPT,
        component=component,
        value="stale",
        getter=lambda: live.get(name, "extract"),
        setter=lambda text: live.update({name: text}),
    )


def test_matching_uses_live_value_and_rejects_ambiguous_or_missing_roles():
    live = {}
    extract = instruction("extract.agent.system_prompt", "agent", live)
    verify = instruction("verify.instructions", "verify", live)
    native = OptimizableAgent.from_callable(str, parameters=[verify, extract])
    assert prompt_parameters(native, SHARED) == {"extract": extract, "verify": verify}
    verify.write("wrong instruction")
    with pytest.raises(ValueError, match="Missing.*verify"):
        prompt_parameters(native, SHARED)
    verify.write("extract")
    native.add_parameter(instruction("verify.system_prompt", "verify", live))
    with pytest.raises(ValueError, match="Ambiguous.*verify"):
        prompt_parameters(native, SHARED)


def test_another_component_and_read_only_or_cached_values_cannot_fill_a_role():
    task = TASKS["single"]
    value = task.prompts["triage"]
    other = instruction("triage2.agent.system_prompt", "agent", {})
    other.write(value)
    readonly = Parameter(
        "triage.instructions", ParameterKind.PROMPT, component="triage", getter=lambda: value
    )
    cached = replace(
        readonly, name="triage.cached", getter=None, value=value, setter=lambda text: None
    )
    native = OptimizableAgent.from_callable(str, parameters=[other, readonly, cached])
    with pytest.raises(ValueError, match="Missing.*triage"):
        prompt_parameters(native, task)
