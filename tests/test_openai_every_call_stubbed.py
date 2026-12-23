"""Which calls the OpenAI Agents binding judges, exercised without the SDK installed.

``tests/test_real_openai_every_call.py`` drives the real SDK. This file has only
the names the binding uses, and asserts on what our callbacks decide where a
tool runs and in the agent's tool hook.
"""

from __future__ import annotations

import asyncio
import copy
import dataclasses
import sys
import threading
import types
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import pytest

from adapt_agent.core import PolicyEnforcer, ToolPolicy
from adapt_agent.exceptions import SecurityBlockedError
from adapt_agent.security import Firewall


class _Tool:
    """A tool of the stand-in SDK: whatever attributes it is given."""

    needs_approval: Any = False
    on_approval: Any = None

    def __init__(self, name: str, **parts: Any) -> None:
        self.name = name
        self.__dict__.update(parts)


KINDS = ("FunctionTool", "ShellTool", "ApplyPatchTool", "CustomTool", "HostedMCPTool")


class _Agent:
    def __init__(self, *tools: Any) -> None:
        self.tools, self.handoffs, self.mcp_servers, self.hooks = list(tools), [], [], None


class _Context:
    """The run's context, with what the SDK adds for one tool call."""

    def __init__(self, arguments: Any = None, approved: bool | None = None, **context: Any):
        self.tool_arguments, self.tool_call_id, self.context = arguments, "c1", context
        self.approved = approved

    def is_tool_approved(self, tool_name: str, call_id: str) -> bool | None:
        return self.approved if call_id == "c1" else None


@dataclasses.dataclass
class _Patch:
    path: str
    diff: str
    ctx_wrapper: Any = None
    call_id: str = "c1"


@pytest.fixture
def oa(monkeypatch: pytest.MonkeyPatch) -> Any:
    """The integration module, with a stand-in ``agents`` SDK importable."""
    stub: Any = types.ModuleType("agents")
    for kind in KINDS:
        setattr(stub, kind, type(kind, (_Tool,), {}))
    stub.Agent, stub.Handoff = _Agent, type("Handoff", (), {})
    stub.AgentHooks = stub.RunHooks = type("Hooks", (), {})
    stub.ToolInputGuardrail = lambda fn, name: SimpleNamespace(guardrail_function=fn, name=name)
    stub.ToolOutputGuardrail = stub.ToolInputGuardrail
    monkeypatch.setitem(sys.modules, "agents", stub)
    from adapt_agent.integrations import openai_agents

    monkeypatch.setattr(openai_agents, "stub", stub, raising=False)
    return openai_agents


def firewall() -> Firewall:
    firewall = Firewall()
    firewall.add_blocked_pattern("FORBIDDEN")
    return firewall


# -- where a tool runs --------------------------------------------------------------------


@dataclasses.dataclass
class Kind:
    """One kind of tool: how to build it, call it, and what its ``needs_approval`` is given."""

    build: Callable[[Any, list[str]], Any]
    call: Callable[[Any, Any, str], Any]
    payload: Callable[[Any, str], Any]


@dataclasses.dataclass
class _Action:
    commands: list[str]


def shell_request(context: Any, text: str) -> Any:
    data = SimpleNamespace(call_id=context.tool_call_id, action=_Action([text]))
    return SimpleNamespace(ctx_wrapper=context, data=data)


def patch_operation(context: Any, text: str) -> _Patch:
    return _Patch("a.txt", text, context, context.tool_call_id)


def build_patch_tool(oa: Any, ran: list[str]) -> Any:
    def edit(operation: Any) -> str:
        ran.append(operation.diff)
        return "ok"

    editor = SimpleNamespace(create_file=edit, update_file=edit, delete_file=edit, root="/work")
    return oa.stub.ApplyPatchTool("apply_patch", editor=editor)


def build_shell_tool(oa: Any, ran: list[str]) -> Any:
    def execute(request: Any) -> str:
        ran.append(request.data.action.commands[0])
        return "ok"

    return oa.stub.ShellTool("shell", executor=execute)


def build_custom_tool(oa: Any, ran: list[str]) -> Any:
    async def invoke(context: Any, text: str) -> str:
        ran.append(text)
        return "ok"

    return oa.stub.CustomTool("note", on_invoke_tool=invoke)


SHELL = Kind(
    build_shell_tool,
    lambda tool, context, text: tool.executor(shell_request(context, text)),
    lambda context, text: _Action([text]),
)
PATCH = Kind(
    build_patch_tool,
    lambda tool, context, text: tool.editor.create_file(patch_operation(context, text)),
    patch_operation,
)
CUSTOM = Kind(
    build_custom_tool,
    lambda tool, context, text: tool.on_invoke_tool(context, text),
    lambda context, text: text,
)
EACH = pytest.mark.parametrize("kind", [SHELL, PATCH, CUSTOM], ids=["shell", "patch", "custom"])


@EACH
def test_a_call_the_sdk_did_not_ask_about_is_judged_where_it_runs(oa: Any, kind: Kind) -> None:
    ran: list[str] = []
    tool = kind.build(oa, ran)
    policy = ToolPolicy(require_approval=[tool.name])
    oa.govern_tools(tool, firewall=firewall(), tool_policy=policy, agent_id="ops")

    always = _Context(approved=True)
    assert asyncio.run(kind.call(tool, always, "one")) == "ok"
    with pytest.raises(SecurityBlockedError, match="ops") as blocked:
        asyncio.run(kind.call(tool, always, "FORBIDDEN"))
    assert "firewall" in blocked.value.threats and "FORBIDDEN" not in str(blocked.value)
    assert ran == ["one"]


@EACH
@pytest.mark.parametrize(("approvals", "approved"), [(True, None), (False, True)])
def test_an_ask_there_is_a_refusal_unless_it_was_answered(
    oa: Any, kind: Kind, approvals: bool, approved: bool | None
) -> None:
    ran: list[str] = []
    tool = kind.build(oa, ran)
    policy = ToolPolicy(require_approval=[tool.name])
    oa.govern_tools(tool, tool_policy=policy, approvals=approvals)
    with pytest.raises(SecurityBlockedError):
        asyncio.run(kind.call(tool, _Context(approved=approved), "one"))
    assert ran == []


def test_a_patch_from_an_sdk_that_does_not_name_the_call_still_runs(oa: Any) -> None:
    """There is no approval to look up, and the SDK runs no patch that is waiting for one."""
    ran: list[str] = []
    tool = build_patch_tool(oa, ran)
    oa.govern_tools(tool, tool_policy=ToolPolicy(require_approval=["apply_patch"]))
    operation = SimpleNamespace(path="a.txt", diff="one", ctx_wrapper=_Context())
    assert asyncio.run(tool.editor.create_file(operation)) == "ok"


@EACH
def test_a_call_is_judged_once_unless_the_state_changed(oa: Any, kind: Kind) -> None:
    rules = PolicyEnforcer()
    rules.add_rule("low", "Not when trust is low", "tool['name'] and state['trust'] < 1", "block")
    rules.add_rule("noted", "Every call is noted", "tool['name'] != ''", "warn")
    ran: list[str] = []
    tool = kind.build(oa, ran)
    oa.govern_tools(tool, policy_enforcer=rules)

    async def call(text: str, asked: Any, running: Any) -> Any:
        assert await tool.needs_approval(asked, kind.payload(asked, text), "c1") is False
        return await kind.call(tool, running, text)

    trusted = _Context(trust=1)
    assert asyncio.run(call("one", trusted, trusted)) == "ok"
    assert [seen["rule_name"] for seen in rules.get_violations()] == ["noted"]
    with pytest.raises(SecurityBlockedError):
        asyncio.run(call("two", trusted, _Context(trust=0)))
    assert ran == ["one"]


@EACH
def test_governing_a_tool_twice_does_not_wrap_it_twice(oa: Any, kind: Kind) -> None:
    ran: list[str] = []
    tool = kind.build(oa, ran)
    oa.govern_tools(tool, tool_policy=ToolPolicy(deny=[tool.name]))
    with pytest.warns(RuntimeWarning, match="different controls"):
        oa.govern_tools(tool, tool_policy=ToolPolicy(allow=[tool.name]))
    assert asyncio.run(kind.call(tool, _Context(), "one")) == "ok"  # the first gate is gone
    assert ran == ["one"]


def test_nothing_of_a_sandbox_patch_is_done_if_one_file_is_refused(oa: Any) -> None:
    ran: list[str] = []
    tool = build_custom_tool(oa, ran)
    tool.parse_custom_input = lambda text: [_Patch(path, "+x") for path in text.split()]
    rules = PolicyEnforcer()
    rules.add_rule("kept", "Leave it", "tool['arguments']['path'] == 'b.txt'", "block")
    oa.govern_tools(tool, policy_enforcer=rules)
    with pytest.raises(SecurityBlockedError):
        asyncio.run(tool.on_invoke_tool(_Context(), "a.txt b.txt"))
    assert ran == []
    assert asyncio.run(tool.on_invoke_tool(_Context(), "a.txt c.txt")) == "ok"


def test_a_patch_is_judged_without_the_run_context_it_carries(oa: Any) -> None:
    ran: list[str] = []
    tool = build_patch_tool(oa, ran)
    oa.govern_tools(tool, firewall=firewall())
    context = _Context(lock=threading.Lock(), note="FORBIDDEN")
    assert asyncio.run(PATCH.call(tool, context, "one")) == "ok"
    assert tool.editor.root == "/work"  # the rest of the application's editor is still there
    assert copy.copy(tool.editor).root == "/work"


def test_in_raise_mode_the_agents_hook_ends_the_run(oa: Any) -> None:
    """The SDK turns an executor's exception into an error for the model, so a hook has to."""
    ran: list[str] = []
    agent, context = _Agent(build_shell_tool(oa, ran)), _Context()
    oa.govern_tools(agent, firewall=firewall(), on_tool_violation="raise")
    with pytest.raises(SecurityBlockedError):
        asyncio.run(SHELL.call(agent.tools[0], context, "FORBIDDEN"))
    with pytest.raises(SecurityBlockedError) as blocked:
        asyncio.run(agent.hooks.on_tool_end(context, agent, agent.tools[0], "error"))
    assert blocked.value.threats == ["firewall"] and ran == []
    asyncio.run(agent.hooks.on_tool_end(_Context(), agent, agent.tools[0], "ok"))  # another run


# -- a tool that arrives without our callbacks -------------------------------------------


@pytest.mark.parametrize("kind", [*KINDS[:4], "ComputerTool"])
def test_a_tool_of_any_type_is_judged_as_it_starts(oa: Any, kind: str) -> None:
    """A ``SandboxAgent`` makes tools for each run, which ``govern_tools`` never meets."""
    tool = type(kind, (getattr(oa.stub, kind, _Tool),), {})("late")
    agent = _Agent()
    oa.govern_tools(agent, firewall=firewall(), tool_policy=ToolPolicy(deny=["late"]))
    with pytest.raises(SecurityBlockedError) as blocked:
        asyncio.run(agent.hooks.on_tool_start(_Context("{}"), agent, tool))
    assert blocked.value.threats == ["tool:denied:late"]

    tool.name = "other"
    asyncio.run(agent.hooks.on_tool_start(_Context('"fine"'), agent, tool))
    with pytest.raises(SecurityBlockedError):
        asyncio.run(agent.hooks.on_tool_start(_Context('"FORBIDDEN"'), agent, tool))


def test_the_first_gate_of_a_shared_tool_still_counts_for_its_agent(oa: Any) -> None:
    tool = build_custom_tool(oa, [])
    first, second = _Agent(tool), _Agent(tool)
    oa.govern_tools(first, tool_policy=ToolPolicy(deny=["note"]))
    with pytest.warns(RuntimeWarning, match="different controls"):
        oa.govern_tools(second, tool_policy=ToolPolicy(allow=["note"]))
    asyncio.run(second.hooks.on_tool_start(_Context("x"), second, tool))
    with pytest.raises(SecurityBlockedError):
        asyncio.run(first.hooks.on_tool_start(_Context("x"), first, tool))


@pytest.mark.parametrize("seam", ["govern_tools", "governance_run_hooks"])
def test_a_rule_reads_each_operation_of_a_sandbox_patch(oa: Any, seam: str) -> None:
    def parse(text: str) -> list[_Patch]:
        if not text.startswith("*** Begin Patch"):
            raise ValueError("not a patch")
        return [_Patch(path, "+x") for path in text.split()[3:]]

    tool = oa.stub.CustomTool("apply_patch", parse_custom_input=parse)
    rules = PolicyEnforcer()
    condition = "tool['name'] == 'apply_patch' and tool['arguments']['path'] == '/etc/hosts'"
    rules.add_rule("hosts", "Leave it alone", condition, "block")
    agent = _Agent()
    hooks = oa.governance_run_hooks(policy_enforcer=rules)
    if seam == "govern_tools":
        hooks = oa.govern_tools(agent, policy_enforcer=rules).hooks

    asyncio.run(hooks.on_tool_start(_Context("*** Begin Patch a.txt"), agent, tool))
    with pytest.raises(SecurityBlockedError) as blocked:
        asyncio.run(hooks.on_tool_start(_Context("*** Begin Patch a /etc/hosts"), agent, tool))
    assert blocked.value.threats == ["policy:hosts"]
    # Not a patch: there is no path to judge, and the tool itself will refuse it.
    asyncio.run(hooks.on_tool_start(_Context("something else"), agent, tool))
