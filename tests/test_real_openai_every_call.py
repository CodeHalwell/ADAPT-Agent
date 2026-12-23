"""Every local tool call of a real OpenAI Agents run is judged before it runs, offline.

Two ways round the gate are closed here. A ``SandboxAgent`` builds its tools for
each run, so ``govern_tools`` never meets them. And the SDK stops asking a
tool's approval callbacks, which is where the gate decides for shell, patch and
custom tools, once a person has chosen "always approve".
"""

from __future__ import annotations

import asyncio
import json
import sys
import threading
from typing import Any

import pytest

agents = pytest.importorskip("agents")
pytest.importorskip("agents.testing")

from agents import (  # noqa: E402
    Agent,
    ApplyPatchTool,
    CustomTool,
    RunConfig,
    Runner,
    ShellTool,
)
from agents.testing import ScriptedModel, assistant_message, function_call  # noqa: E402
from openai.types.responses import (  # noqa: E402
    ResponseApplyPatchToolCall,
    ResponseCustomToolCall,
    ResponseFunctionShellToolCall,
)

from adapt_agent.core import GovernanceGate, PolicyEnforcer, ToolPolicy  # noqa: E402
from adapt_agent.exceptions import SecurityBlockedError  # noqa: E402
from adapt_agent.integrations import openai_agents as oa  # noqa: E402
from adapt_agent.security import Firewall  # noqa: E402


@pytest.fixture(autouse=True)
def offline_sdk(monkeypatch: pytest.MonkeyPatch) -> None:
    """No key exists, so without this the SDK logs that it cannot export its traces."""
    agents.set_tracing_disabled(True)
    monkeypatch.setenv("PYDANTIC_DISABLE_PLUGINS", "__all__")


def firewall() -> Firewall:
    firewall = Firewall()
    firewall.add_blocked_pattern("FORBIDDEN")
    return firewall


# -- shell, patch and custom tools -----------------------------------------------------


class Editor:
    """Where a patch tool writes, for the test: a list."""

    def __init__(self, ran: list[str]) -> None:
        self.ran = ran

    def create_file(self, operation: Any) -> str:
        self.ran.append(operation.diff)
        return "ok"

    update_file = delete_file = create_file


def shell_call(number: int, text: str) -> Any:
    action = {"commands": [text], "timeout_ms": None, "max_output_length": None}
    return ResponseFunctionShellToolCall.model_validate(
        {
            "type": "shell_call",
            "id": f"s{number}",
            "call_id": f"c{number}",
            "status": "completed",
            "action": action,
        }
    )


def patch_call(number: int, text: str) -> Any:
    operation = {"type": "create_file", "path": "a.txt", "diff": text}
    return ResponseApplyPatchToolCall.model_validate(
        {
            "type": "apply_patch_call",
            "id": f"p{number}",
            "call_id": f"c{number}",
            "status": "completed",
            "operation": operation,
        }
    )


def custom_call(number: int, text: str) -> Any:
    return ResponseCustomToolCall(
        type="custom_tool_call", name="note", call_id=f"c{number}", input=text
    )


def shell_tool(ran: list[str]) -> Any:
    return ShellTool(executor=lambda request: ran.append(request.data.action.commands[0]) or "ok")


def patch_tool(ran: list[str]) -> Any:
    return ApplyPatchTool(editor=Editor(ran))


def custom_tool(ran: list[str]) -> Any:
    async def invoke(context: Any, text: str) -> str:
        ran.append(text)
        return "ok"

    return CustomTool(name="note", description="Write a note.", on_invoke_tool=invoke)


KINDS = pytest.mark.parametrize(
    ("make", "call"),
    [(shell_tool, shell_call), (patch_tool, patch_call), (custom_tool, custom_call)],
    ids=["shell", "patch", "custom"],
)


def done() -> ScriptedModel:
    return ScriptedModel([[assistant_message("done")]])


def agent_with(tool: Any, *steps: Any) -> tuple[Any, ScriptedModel]:
    model = ScriptedModel([*([step] for step in steps), [assistant_message("done")]])
    return Agent(name="a", instructions="x", tools=[tool], model=model), model


def always_approve(agent: Any, context: Any = None) -> int:
    """Run ``agent``, choosing "always approve" when asked; how often it asked."""

    async def go() -> int:
        asked = 0
        result = await Runner.run(agent, "hi", context=context)
        while result.interruptions:
            asked += 1
            state = result.to_state()
            state.approve(result.interruptions[0], always_approve=True)
            result = await Runner.run(agent, state)
        return asked

    return asyncio.run(go())


@KINDS
def test_always_approve_does_not_switch_the_gate_off(make: Any, call: Any) -> None:
    ran: list[str] = []
    agent, model = agent_with(make(ran), call(0, "one"), call(1, "FORBIDDEN"), call(2, "three"))
    policy = ToolPolicy(require_approval=[agent.tools[0].name])
    oa.govern_tools(agent, firewall=firewall(), tool_policy=policy)

    assert always_approve(agent) == 1  # asked once, as the person wished
    assert ran == ["one", "three"]
    told = json.dumps(model.calls[2].input[-1], default=str)
    assert "refused by ADAPT-Agent" in told and "firewall" in told


@KINDS
def test_in_raise_mode_a_call_blocked_after_always_approve_aborts_the_run(
    make: Any, call: Any
) -> None:
    ran: list[str] = []
    agent, model = agent_with(make(ran), call(0, "one"), call(1, "FORBIDDEN"), call(2, "three"))
    policy = ToolPolicy(require_approval=[agent.tools[0].name])
    oa.govern_tools(agent, firewall=firewall(), tool_policy=policy, on_tool_violation="raise")

    with pytest.raises(SecurityBlockedError) as blocked:
        always_approve(agent)
    assert "firewall" in blocked.value.threats
    assert ran == ["one"]


@KINDS
def test_a_call_is_judged_once_when_the_sdk_asks(make: Any, call: Any) -> None:
    """A rule that only records would otherwise record each call twice."""
    ran: list[str] = []
    agent, _ = agent_with(make(ran), call(0, "one"))
    rules = PolicyEnforcer()
    rules.add_rule("noted", "Every call is noted", "tool['name'] != ''", action="warn")
    oa.govern_tools(agent, policy_enforcer=rules)
    assert always_approve(agent) == 0 and ran == ["one"]
    # An older SDK does not tell an editor which call it works for, so a patch is judged again.
    tells = "call_id" in agents.editor.ApplyPatchOperation.__dataclass_fields__
    assert len(rules.get_violations()) == (1 if tells or call is not patch_call else 2)


@KINDS
def test_a_call_approved_in_another_process_runs(make: Any, call: Any) -> None:
    """The gate that asked is gone, so the call is judged again and the approval looked up."""
    policy = ToolPolicy(require_approval=["shell", "apply_patch", "note"])
    ran: list[str] = []
    first, _ = agent_with(make([]), call(0, "one"))
    paused = asyncio.run(Runner.run(oa.govern_tools(first, tool_policy=policy), "hi"))
    saved = paused.to_state().to_string()

    async def resume() -> Any:
        second = Agent(name="a", instructions="x", tools=[make(ran)], model=done())
        oa.govern_tools(second, tool_policy=policy)
        state = await agents.RunState.from_string(second, saved)
        state.approve(state.get_interruptions()[0])
        return await Runner.run(second, state)

    assert asyncio.run(resume()).final_output == "done" and ran == ["one"]


def test_a_patch_tool_is_judged_by_the_patch_not_by_the_run_context() -> None:
    """The operation holds the application's own context: not the model's words, nor copyable."""
    ran: list[str] = []
    agent, _ = agent_with(patch_tool(ran), patch_call(0, "one"))
    oa.govern_tools(agent, firewall=firewall())
    context = {"lock": threading.Lock(), "note": "FORBIDDEN"}
    assert always_approve(agent, context) == 0 and ran == ["one"]


# -- a sandbox agent's own tools ---------------------------------------------------------

sandbox_only = pytest.mark.skipif(sys.platform == "win32", reason="the local sandbox needs Unix")
PATCH = "*** Begin Patch\n*** Add File: note.txt\n+hello\n*** End Patch"
WRITES = [
    ResponseCustomToolCall(type="custom_tool_call", name="apply_patch", call_id="c1", input=PATCH),
    function_call("exec_command", {"cmd": "echo hello > note.txt"}, call_id="c1"),
]


def sandbox_run(agent: Any, approve: bool = False) -> Any:
    """Run ``agent`` in a local sandbox; the text of ``note.txt`` afterwards, if it is there."""
    from agents.sandbox import Manifest, SandboxRunConfig
    from agents.sandbox.sandboxes.unix_local import UnixLocalSandboxClient

    async def go() -> None:
        client = UnixLocalSandboxClient()
        session = await client.create(manifest=Manifest())
        try:
            async with session:
                config = RunConfig(sandbox=SandboxRunConfig(session=session))
                try:
                    result = await Runner.run(agent, "hi", run_config=config)
                    while approve and result.interruptions:
                        state = result.to_state()
                        state.approve(result.interruptions[0])
                        result = await Runner.run(agent, state, run_config=config)
                finally:
                    names = [str(entry.path) for entry in await session.ls(".")]
                    if any(name.endswith("note.txt") for name in names):
                        agent.wrote = (await session.read("note.txt")).read().decode().strip()
        finally:
            await client.delete(session)

    agent.wrote = None
    asyncio.run(go())
    return agent.wrote


def sandbox_agent(call: Any, **options: Any) -> tuple[Any, ScriptedModel]:
    from agents.sandbox import SandboxAgent

    model = ScriptedModel([[call], [assistant_message("done")]])
    return SandboxAgent(name="coder", instructions="x", model=model, **options), model


@sandbox_only
@pytest.mark.parametrize("call", WRITES, ids=["apply_patch", "exec_command"])
def test_a_sandbox_agents_own_tools_are_under_the_tool_policy(call: Any) -> None:
    allowed, _ = sandbox_agent(call)
    oa.govern_tools(allowed, tool_policy=ToolPolicy(allow=[call.name]))
    assert sandbox_run(allowed) == "hello"

    denied, model = sandbox_agent(call)
    oa.govern_tools(denied, tool_policy=ToolPolicy(deny=["*"]))
    with pytest.raises(Exception) as stopped:
        sandbox_run(denied)
    block = oa.find_security_block(stopped.value)
    assert block is not None and block.threats == [f"tool:denied:{call.name}"]
    assert denied.wrote is None and len(model.calls) == 1


@sandbox_only
def test_a_rule_can_read_the_path_of_a_sandbox_patch() -> None:
    def governed(path: str) -> Any:
        rules = PolicyEnforcer()
        condition = f"tool['name'] == 'apply_patch' and tool['arguments']['path'] == {path!r}"
        rules.add_rule("kept", "Leave this file alone", condition, action="block")
        agent, _ = sandbox_agent(WRITES[0])
        return oa.govern_tools(agent, policy_enforcer=rules)

    assert sandbox_run(governed("other.txt")) == "hello"
    with pytest.raises(SecurityBlockedError, match="kept"):
        sandbox_run(governed("note.txt"))


def governed_where_configured(call: Any, gate: GovernanceGate) -> tuple[Any, ScriptedModel]:
    """A sandbox agent whose two writing tools are governed in their capabilities, as the guide says."""
    from agents.sandbox.capabilities import Filesystem, Shell

    capabilities = [
        Filesystem(configure_tools=lambda tools: oa.govern_tools(tools.apply_patch, gate=gate)),
        Shell(configure_tools=lambda tools: oa.govern_tools(tools.exec_command, gate=gate)),
    ]
    agent, model = sandbox_agent(call, capabilities=capabilities)
    return oa.govern_tools(agent, gate=gate), model


@sandbox_only
@pytest.mark.parametrize("call", WRITES, ids=["apply_patch", "exec_command"])
@pytest.mark.parametrize("policy", ["deny", "require_approval"])
def test_a_sandbox_tool_governed_where_it_is_configured_refuses_or_asks(
    policy: str, call: Any
) -> None:
    """The way to have the model told, or a person asked, instead of the run ending."""
    gate = GovernanceGate(tool_policy=ToolPolicy(**{policy: [call.name]}))
    agent, model = governed_where_configured(call, gate)

    wrote = sandbox_run(agent, approve=True)

    if policy == "deny":
        assert wrote is None
        assert "refused by ADAPT-Agent" in json.dumps(model.calls[1].input[-1], default=str)
    else:
        assert wrote == "hello"


@sandbox_only
def test_approving_the_first_file_of_a_patch_does_not_approve_a_blocked_one() -> None:
    """The SDK asks about a patch until one operation needs approval, and no further."""
    rules = PolicyEnforcer()
    condition = "tool['name'] == 'apply_patch' and tool['arguments']['path'] == "
    rules.add_rule("ask", "A person looks", f"{condition}'note.txt'", action="require_approval")
    rules.add_rule("kept", "Leave this alone", f"{condition}'kept.txt'", action="block")
    two = "*** Begin Patch\n*** Add File: note.txt\n+a\n*** Add File: kept.txt\n+b\n*** End Patch"
    call = ResponseCustomToolCall(
        type="custom_tool_call", name="apply_patch", call_id="c1", input=two
    )
    agent, model = governed_where_configured(call, GovernanceGate(policy_enforcer=rules))

    assert sandbox_run(agent, approve=True) is None  # not even the file that was approved
    assert "policy:kept" in json.dumps(model.calls[1].input[-1], default=str)
