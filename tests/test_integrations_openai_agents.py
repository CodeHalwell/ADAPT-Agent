"""The OpenAI Agents bindings' own decisions, exercised without the SDK installed.

The default test environment -- CI's included -- does not install
``openai-agents``, so ``tests/test_real_openai_agents.py`` skips there. These
tests drive the real binding code against a stand-in ``agents`` module that has
only the names the bindings use, and assert on what the bindings *decide*: which
guardrail behaviour they return, whether they ask for approval, what a hook
raises, what the input filter sends, which stream events are released. That the
real SDK then honours those decisions is the real-framework file's job.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import sys
import types
from typing import Any

import pytest

from adapt_agent.core import PolicyEnforcer
from adapt_agent.core.governance import GovernanceGate, ToolPolicy
from adapt_agent.exceptions import SecurityBlockedError
from adapt_agent.observability import AgentObserver
from adapt_agent.security import Firewall

# -- a stand-in SDK -----------------------------------------------------------------


@dataclasses.dataclass
class _Output:
    output_info: Any
    behavior: dict[str, Any]

    @classmethod
    def allow(cls, output_info: Any = None) -> _Output:
        return cls(output_info, {"type": "allow"})

    @classmethod
    def reject_content(cls, message: str, output_info: Any = None) -> _Output:
        return cls(output_info, {"type": "reject_content", "message": message})

    @classmethod
    def raise_exception(cls, output_info: Any = None) -> _Output:
        return cls(output_info, {"type": "raise_exception"})


@dataclasses.dataclass
class _ToolGuardrail:
    guardrail_function: Any
    name: str | None = None


class _Guardrail:
    def __init__(self, guardrail_function: Any, name: str | None = None) -> None:
        self.guardrail_function = guardrail_function
        self.name = name


class _GuardrailFunctionOutput:
    def __init__(self, output_info: Any, tripwire_triggered: bool) -> None:
        self.output_info = output_info
        self.tripwire_triggered = tripwire_triggered


class _Hooks:
    async def on_llm_start(self, context, agent, system_prompt, input_items):
        return None

    async def on_agent_end(self, context, agent, output):
        return None

    async def on_end(self, context, agent, output):
        return None

    async def on_tool_start(self, context, agent, tool):
        return None

    async def on_tool_end(self, context, agent, tool, result):
        return None

    async def on_handoff(self, context, from_agent, to_agent):
        return None


@dataclasses.dataclass
class _FunctionTool:
    name: str
    tool_input_guardrails: list[Any] | None = None
    tool_output_guardrails: list[Any] | None = None
    needs_approval: Any = False


@dataclasses.dataclass
class _ShellTool:
    name: str = "shell"
    needs_approval: Any = False
    on_approval: Any = None
    environment: Any = None


class _ApplyPatchTool(_ShellTool):
    pass


class _CustomTool(_ShellTool):
    pass


@dataclasses.dataclass
class _HostedMCPTool:
    on_approval_request: Any = None
    name: str = "hosted_mcp"


@dataclasses.dataclass
class _Agent:
    name: str
    tools: list[Any] = dataclasses.field(default_factory=list)
    handoffs: list[Any] = dataclasses.field(default_factory=list)
    mcp_servers: list[Any] = dataclasses.field(default_factory=list)


class _Handoff:
    def __init__(self, agent: Any, tool_name: str | None = None) -> None:
        self._agent_ref = lambda: agent
        self.agent_name = agent.name
        self.tool_name = tool_name or f"transfer_to_{agent.name}"
        self.is_enabled: Any = True
        self.invoked: list[Any] = []

        async def on_invoke_handoff(ctx: Any, input_json: Any = None) -> Any:
            self.invoked.append(input_json)
            return agent

        self.on_invoke_handoff: Any = on_invoke_handoff


@dataclasses.dataclass
class _ModelInputData:
    input: list[Any]
    instructions: str | None


@pytest.fixture
def oa(monkeypatch):
    """The integration module, with a stand-in ``agents`` SDK importable."""
    stub = types.ModuleType("agents")
    stub.ToolGuardrailFunctionOutput = _Output
    stub.ToolInputGuardrail = _ToolGuardrail
    stub.ToolOutputGuardrail = _ToolGuardrail
    stub.GuardrailFunctionOutput = _GuardrailFunctionOutput
    stub.InputGuardrail = _Guardrail
    stub.OutputGuardrail = _Guardrail
    stub.AgentHooks = _Hooks
    stub.RunHooks = _Hooks
    stub.FunctionTool = _FunctionTool
    stub.ShellTool = _ShellTool
    stub.ApplyPatchTool = _ApplyPatchTool
    stub.CustomTool = _CustomTool
    stub.HostedMCPTool = _HostedMCPTool
    stub.Agent = _Agent
    stub.Handoff = _Handoff
    stub.handoff = lambda agent: _Handoff(agent)
    run_config = types.ModuleType("agents.run_config")
    run_config.ModelInputData = _ModelInputData
    stub.run_config = run_config
    monkeypatch.setitem(sys.modules, "agents", stub)
    monkeypatch.setitem(sys.modules, "agents.run_config", run_config)
    from adapt_agent.integrations import openai_agents

    return openai_agents


class _ToolContext:
    """What a tool guardrail / hook receives: name, JSON arguments, approvals."""

    def __init__(
        self,
        tool_name: str,
        arguments: Any = None,
        *,
        call_id: str = "c1",
        approved: bool | None = None,
        **context: Any,
    ) -> None:
        self.tool_name = tool_name
        self.tool_arguments = json.dumps(arguments or {})
        self.tool_call_id = call_id
        self.context = context
        self._approved = approved

    def is_tool_approved(self, tool_name: str, call_id: str) -> bool | None:
        return self._approved


def make_firewall() -> Firewall:
    firewall = Firewall()
    firewall.add_blocked_pattern("FORBIDDEN")
    return firewall


def run_input_guardrail(guardrails: dict[str, Any], ctx: _ToolContext) -> _Output:
    guard = guardrails["tool_input_guardrails"][0]
    return asyncio.run(guard.guardrail_function(types.SimpleNamespace(context=ctx, agent=None)))


def output(guardrails: dict[str, Any], ctx: _ToolContext, result: Any) -> _Output:
    guard = guardrails["tool_output_guardrails"][0]
    data = types.SimpleNamespace(context=ctx, agent=None, output=result)
    return asyncio.run(guard.guardrail_function(data))


# -- tool guardrails ---------------------------------------------------------------------


def test_a_clean_call_and_result_are_allowed(oa):
    guards = oa.governance_tool_guardrails(firewall=make_firewall())
    assert run_input_guardrail(guards, _ToolContext("search", {"q": "weather"})).behavior == {
        "type": "allow"
    }
    assert output(guards, _ToolContext("search"), "sunny").behavior == {"type": "allow"}


def test_a_flagged_argument_is_refused_with_a_content_free_message(oa):
    guards = oa.governance_tool_guardrails(firewall=make_firewall(), agent_id="ops")
    verdict = run_input_guardrail(guards, _ToolContext("search", {"q": "FORBIDDEN"}))
    assert verdict.behavior["type"] == "reject_content"
    assert "FORBIDDEN" not in verdict.behavior["message"]
    assert verdict.output_info == {
        "agent_id": "ops",
        "tool": "search",
        "action": "block",
        "threats": ["firewall"],
        "report_only": False,
    }


def test_raise_mode_maps_onto_raise_exception(oa):
    guards = oa.governance_tool_guardrails(
        tool_policy=ToolPolicy(deny=["shell"]), on_tool_violation="raise"
    )
    verdict = run_input_guardrail(guards, _ToolContext("shell"))
    assert verdict.behavior == {"type": "raise_exception"}
    assert verdict.output_info["threats"] == ["tool:denied:shell"]


def test_a_flagged_result_is_replaced_not_passed_on(oa):
    guards = oa.governance_tool_guardrails(firewall=make_firewall())
    verdict = output(guards, _ToolContext("fetch"), {"page": "FORBIDDEN text"})
    assert verdict.behavior["type"] == "reject_content"
    assert "FORBIDDEN" not in verdict.behavior["message"]


def test_result_screening_can_be_switched_off(oa):
    assert oa.governance_tool_guardrails(screen_results=False)["tool_output_guardrails"] == []


def test_an_ask_runs_only_with_an_approval_on_record(oa):
    guards = oa.governance_tool_guardrails(tool_policy=ToolPolicy(require_approval=["wire"]))
    assert run_input_guardrail(guards, _ToolContext("wire")).behavior["type"] == "reject_content"
    assert run_input_guardrail(guards, _ToolContext("wire", approved=True)).behavior == {
        "type": "allow"
    }


def test_report_only_allows_and_still_reports(oa):
    guards = oa.governance_tool_guardrails(firewall=make_firewall(), block_on_violation=False)
    verdict = run_input_guardrail(guards, _ToolContext("search", {"q": "FORBIDDEN"}))
    assert verdict.behavior == {"type": "allow"}
    assert verdict.output_info["report_only"] is True
    assert verdict.output_info["threats"] == ["firewall"]


def test_a_tool_rule_reads_parsed_arguments_and_the_run_context(oa):
    policy = PolicyEnforcer()
    policy.add_rule(
        "untrusted_wire",
        "d",
        "tool['name'] == 'wire' and tool['arguments']['amount'] > 10 and state['trust'] < 1",
        action="block",
    )
    guards = oa.governance_tool_guardrails(policy_enforcer=policy)
    assert run_input_guardrail(guards, _ToolContext("wire", {"amount": 50}, trust=0)).output_info[
        "threats"
    ] == ["policy:untrusted_wire"]
    assert run_input_guardrail(guards, _ToolContext("wire", {"amount": 50}, trust=5)).behavior == {
        "type": "allow"
    }


def test_the_observer_records_each_decision(oa):
    observer = AgentObserver()
    guards = oa.governance_tool_guardrails(firewall=make_firewall(), observer=observer)
    run_input_guardrail(guards, _ToolContext("search", {"q": "ok"}))
    run_input_guardrail(guards, _ToolContext("search", {"q": "FORBIDDEN"}))
    output(guards, _ToolContext("search"), "fine")
    assert [(t["operation"], t["status"]) for t in observer.get_traces()] == [
        ("openai_agents.tool_call", "completed"),
        ("openai_agents.tool_call", "error"),
        ("openai_agents.tool_result", "completed"),
    ]


def test_unknown_modes_and_a_dropped_tool_policy_are_refused(oa):
    with pytest.raises(ValueError, match="on_tool_violation"):
        oa.governance_tool_guardrails(on_tool_violation="warn")
    with pytest.raises(ValueError, match="tool_policy"):
        oa.governance_tool_guardrails(gate=GovernanceGate(), tool_policy=ToolPolicy())
    with pytest.raises(ValueError, match="tool_policy"):
        oa.governance_run_hooks(gate=GovernanceGate(), tool_policy=ToolPolicy())
    with pytest.raises(ValueError, match="on_violation"):
        oa.governance_model_input_filter(on_violation="ignore")


# -- govern_tools ------------------------------------------------------------------------


def test_govern_tools_walks_handoffs_agents_as_tools_and_mcp_servers(oa):
    inner_tool = _FunctionTool("inner")
    inner_agent = _Agent("inner", tools=[inner_tool])
    as_tool = _FunctionTool("research")
    as_tool._agent_instance = inner_agent
    server = types.SimpleNamespace(
        tool_input_guardrails=None,
        tool_output_guardrails=None,
        list_tools=lambda: None,
        call_tool=lambda: None,
    )
    billing_tool, support_tool = _FunctionTool("refund"), _FunctionTool("lookup")
    billing = _Agent("billing", tools=[billing_tool])
    support = _Agent("support", tools=[support_tool])
    triage = _Agent("triage", tools=[as_tool], handoffs=[billing, _Handoff(support)])
    triage.mcp_servers = [server]
    billing.handoffs = [triage]  # a cycle

    oa.govern_tools(triage, firewall=make_firewall())

    for tool in (inner_tool, as_tool, billing_tool, support_tool, server):
        assert [g.name for g in tool.tool_input_guardrails] == ["adapt-agent"]
        assert [g.name for g in tool.tool_output_guardrails] == ["adapt-agent"]


def test_govern_tools_installs_approval_only_where_the_gate_can_ask(oa):
    asks, plain = _FunctionTool("wire"), _FunctionTool("search")
    oa.govern_tools([asks, plain], tool_policy=ToolPolicy(require_approval=["wire"]))
    assert callable(asks.needs_approval) and plain.needs_approval is False

    oa.govern_tools(
        [asks, plain], tool_policy=ToolPolicy(require_approval=["wire"]), approvals=False
    )
    assert asks.needs_approval is False  # the earlier callable is unwrapped, not stacked


def test_a_rule_naming_one_tool_puts_approval_on_that_tool_only(oa):
    policy = PolicyEnforcer()
    policy.add_rule(
        "big", "d", "tool['name'] == 'refund' and tool['arguments']['n'] > 5", "require_approval"
    )
    refund, search = _FunctionTool("refund"), _FunctionTool("search")
    oa.govern_tools([refund, search], policy_enforcer=policy)
    assert callable(refund.needs_approval) and search.needs_approval is False


def test_the_approval_callable_asks_composes_and_never_asks_about_a_block(oa):
    policy = ToolPolicy(require_approval=["wire"], deny=["nuke"])
    wire, nuke, own = _FunctionTool("wire"), _FunctionTool("nuke"), _FunctionTool("own")
    own.needs_approval = True
    oa.govern_tools([wire, nuke, own], tool_policy=policy)

    async def check(tool: _FunctionTool, call_id: str) -> bool:
        return await tool.needs_approval(_ToolContext(tool.name), {}, call_id)

    assert asyncio.run(check(wire, "w1")) is True
    assert asyncio.run(check(own, "o1")) is True  # the tool's own setting survives
    nuke.needs_approval = oa._ToolGovernor(  # a blocked tool is refused, not sent to a human
        GovernanceGate(tool_policy=policy),
        observer=None,
        on_tool_violation="refuse",
        approvals=True,
        screen_results=True,
    ).needs_approval("nuke", True)
    assert asyncio.run(check(nuke, "n1")) is False


def test_a_pending_ask_is_not_refused_by_a_pre_approval_guardrail_pass(oa):
    wire = _FunctionTool("wire")
    oa.govern_tools([wire], tool_policy=ToolPolicy(require_approval=["wire"]))
    guards = {"tool_input_guardrails": wire.tool_input_guardrails}

    assert asyncio.run(wire.needs_approval(_ToolContext("wire"), {}, "c7")) is True
    assert run_input_guardrail(guards, _ToolContext("wire", call_id="c7")).behavior == {
        "type": "allow"
    }
    # A different call that was never sent for approval still fails closed.
    assert (
        run_input_guardrail(guards, _ToolContext("wire", call_id="c8")).behavior["type"]
        == "reject_content"
    )


def test_one_tools_cached_verdict_is_never_spent_on_another_tool(oa):
    # One governor serves every tool on the agent. A paused `search` call left
    # an "allow" behind; a `nuke` call reusing its id and arguments must still
    # meet the deny rule rather than collect that verdict.
    search, nuke = _FunctionTool("search", needs_approval=True), _FunctionTool("nuke")
    oa.govern_tools([search, nuke], tool_policy=ToolPolicy(deny=["nuke"]))
    guards = {"tool_input_guardrails": nuke.tool_input_guardrails}

    assert asyncio.run(search.needs_approval(_ToolContext("search"), {}, "c1")) is True
    assert (
        run_input_guardrail(guards, _ToolContext("nuke", call_id="c1")).behavior["type"]
        == "reject_content"
    )


def test_a_pending_ask_for_one_tool_does_not_wave_another_through(oa):
    wire, pay = _FunctionTool("wire"), _FunctionTool("pay")
    oa.govern_tools([wire, pay], tool_policy=ToolPolicy(require_approval=["wire", "pay"]))
    guards = {"tool_input_guardrails": pay.tool_input_guardrails}

    assert asyncio.run(wire.needs_approval(_ToolContext("wire"), {}, "c1")) is True
    assert (
        run_input_guardrail(guards, _ToolContext("pay", call_id="c1")).behavior["type"]
        == "reject_content"
    )


def test_a_cached_verdict_is_not_reused_once_the_policy_state_has_changed(oa):
    # An abandoned run leaves its verdict behind. A later run that reuses the
    # call id under different session state is judged afresh.
    policy = PolicyEnforcer()
    policy.add_rule("low", "d", "tool['name'] == 'wire' and state['tier'] == 'low'", "block")
    wire = _FunctionTool("wire", needs_approval=True)
    oa.govern_tools([wire], policy_enforcer=policy)
    guards = {"tool_input_guardrails": wire.tool_input_guardrails}

    assert asyncio.run(wire.needs_approval(_ToolContext("wire", tier="high"), {}, "c1")) is True
    refused = run_input_guardrail(
        guards, _ToolContext("wire", call_id="c1", approved=True, tier="low")
    )
    assert refused.behavior["type"] == "reject_content"

    # The same state, by contrast, reuses the verdict and lets the call run.
    assert asyncio.run(wire.needs_approval(_ToolContext("wire", tier="high"), {}, "c2")) is True
    allowed = run_input_guardrail(
        guards, _ToolContext("wire", call_id="c2", approved=True, tier="high")
    )
    assert allowed.behavior == {"type": "allow"}


def test_shell_tools_auto_reject_a_block_and_leave_an_ask_for_a_human(oa):
    shell = _ShellTool()
    oa.govern_tools(
        shell, firewall=make_firewall(), tool_policy=ToolPolicy(require_approval=["shell"])
    )
    action = types.SimpleNamespace(commands=["ls"])

    async def flow(commands: list[str], call_id: str) -> tuple[bool, Any]:
        @dataclasses.dataclass
        class Action:
            commands: list[str]

        needs = await shell.needs_approval(_ToolContext("shell"), Action(commands), call_id)
        item = types.SimpleNamespace(call_id=call_id, arguments=None)
        return needs, await shell.on_approval(_ToolContext("shell"), item)

    assert action.commands == ["ls"]
    needs, verdict = asyncio.run(flow(["ls"], "s1"))
    assert needs is True and verdict == {}  # no verdict: a human decides
    needs, verdict = asyncio.run(flow(["FORBIDDEN"], "s2"))
    assert needs is True and verdict["approve"] is False and "FORBIDDEN" not in verdict["reason"]


def test_a_hosted_mcp_approval_callback_is_wrapped_and_others_are_reported(oa):
    calls = []

    def approve(request: Any) -> dict[str, Any]:
        calls.append(request)
        return {"approve": True}

    hosted = _HostedMCPTool(on_approval_request=approve)
    unknown = types.SimpleNamespace(name="web_search")
    with pytest.warns(RuntimeWarning, match="web_search"):
        oa.govern_tools([hosted, unknown], tool_policy=ToolPolicy(deny=["drop_*"]))

    def request(name: str) -> Any:
        data = types.SimpleNamespace(name=name, arguments="{}")
        return types.SimpleNamespace(data=data, ctx_wrapper=None)

    assert asyncio.run(hosted.on_approval_request(request("drop_db")))["approve"] is False
    assert asyncio.run(hosted.on_approval_request(request("search"))) == {"approve": True}
    assert len(calls) == 1


# -- hooks -------------------------------------------------------------------------------


class _RunContext:
    def __init__(self, **context: Any) -> None:
        self.context = context


def test_run_hooks_screen_model_input_and_output(oa):
    hooks = oa.governance_run_hooks(firewall=make_firewall(), agent_id="run")
    with pytest.raises(SecurityBlockedError) as blocked:
        asyncio.run(hooks.on_llm_start(_RunContext(), None, "s", [{"content": "FORBIDDEN"}]))
    assert blocked.value.threats == ["firewall"] and "[run]" in blocked.value.reason
    with pytest.raises(SecurityBlockedError):
        asyncio.run(hooks.on_agent_end(_RunContext(), None, "FORBIDDEN"))
    asyncio.run(hooks.on_llm_start(_RunContext(), None, "s", [{"content": "hello"}]))


def test_the_tool_backstop_skips_governed_tools_and_stops_the_rest(oa):
    firewall = make_firewall()
    hooks = oa.governance_run_hooks(firewall=firewall, tool_policy=ToolPolicy(deny=["nuke"]))
    governed = _FunctionTool("nuke")
    oa.govern_tools(governed, firewall=firewall, tool_policy=ToolPolicy(deny=["nuke"]))

    asyncio.run(hooks.on_tool_start(_ToolContext("nuke"), None, governed))  # its own seam decides
    # ...but only a seam under the same controls: a gate that knows nothing of
    # the hooks' tool policy does not excuse them from applying it.
    elsewhere = _FunctionTool("nuke")
    oa.govern_tools(elsewhere, firewall=make_firewall())
    with pytest.raises(SecurityBlockedError):
        asyncio.run(hooks.on_tool_start(_ToolContext("nuke"), None, elsewhere))
    with pytest.raises(SecurityBlockedError):
        asyncio.run(hooks.on_tool_start(_ToolContext("nuke"), None, _FunctionTool("nuke")))
    with pytest.raises(SecurityBlockedError):
        asyncio.run(hooks.on_tool_start(_RunContext(), None, types.SimpleNamespace(name="nuke")))
    with pytest.raises(SecurityBlockedError):
        asyncio.run(
            hooks.on_tool_end(_ToolContext("x"), None, _FunctionTool("x"), "FORBIDDEN result")
        )


def test_the_tool_backstop_lets_an_approved_ask_through(oa):
    hooks = oa.governance_run_hooks(tool_policy=ToolPolicy(require_approval=["wire"]))
    tool = _FunctionTool("wire")
    with pytest.raises(SecurityBlockedError):
        asyncio.run(hooks.on_tool_start(_ToolContext("wire"), None, tool))
    asyncio.run(hooks.on_tool_start(_ToolContext("wire", approved=True), None, tool))


def test_run_hooks_delegate_to_the_apps_hooks_after_governance(oa):
    seen = []

    class Inner(_Hooks):
        async def on_llm_start(self, context, agent, system_prompt, input_items):
            seen.append("llm")

        async def on_agent_end(self, context, agent, output):
            seen.append("end")

        async def on_handoff(self, context, from_agent, to_agent):
            seen.append("handoff")

    hooks = oa.governance_run_hooks(firewall=make_firewall(), inner=Inner())
    with pytest.raises(SecurityBlockedError):
        asyncio.run(hooks.on_llm_start(_RunContext(), None, "s", ["FORBIDDEN"]))
    asyncio.run(hooks.on_llm_start(_RunContext(), None, "s", ["hi"]))
    asyncio.run(hooks.on_agent_end(_RunContext(), None, "ok"))
    asyncio.run(hooks.on_handoff(_RunContext(), None, None))
    assert seen == ["llm", "end", "handoff"]


def test_agent_hooks_gain_the_tool_backstop_and_report_only(oa):
    hooks = oa.governance_agent_hooks(tool_policy=ToolPolicy(deny=["nuke"]))
    with pytest.raises(SecurityBlockedError):
        asyncio.run(hooks.on_tool_start(_ToolContext("nuke"), None, _FunctionTool("nuke")))
    quiet = oa.governance_agent_hooks(firewall=make_firewall(), block_on_violation=False)
    asyncio.run(quiet.on_llm_start(_RunContext(), None, "s", ["FORBIDDEN"]))  # no raise


def test_guardrails_report_only_never_trip(oa):
    guards = oa.governance_guardrails(firewall=make_firewall(), block_on_violation=False)
    guard = guards["input_guardrails"][0]
    verdict = asyncio.run(guard.guardrail_function(_RunContext(), None, "FORBIDDEN"))
    assert verdict.tripwire_triggered is False and verdict.output_info["threats"] == ["firewall"]


# -- the model-input filter ----------------------------------------------------------------


def call_model_data(items: list[Any], **context: Any) -> Any:
    return types.SimpleNamespace(
        model_data=_ModelInputData(input=items, instructions="sys"), agent=None, context=context
    )


def test_the_filter_redacts_tool_results_and_messages(oa):
    flt = oa.governance_model_input_filter(firewall=make_firewall(), on_violation="redact")
    items = [
        {"role": "user", "content": "hi"},
        {"type": "function_call_output", "call_id": "c1", "output": "FORBIDDEN page"},
        {"role": "user", "content": "FORBIDDEN"},
    ]
    sent = asyncio.run(flt(call_model_data(items)))
    assert sent.instructions == "sys"
    assert sent.input[0] == {"role": "user", "content": "hi"}
    assert sent.input[1]["output"] == "[withheld by ADAPT-Agent: firewall]"
    assert sent.input[2]["content"] == "[withheld by ADAPT-Agent: firewall]"
    assert items[1]["output"] == "FORBIDDEN page"  # the SDK's own history is not mutated


def test_the_filter_fails_closed_on_what_it_cannot_redact(oa):
    flt = oa.governance_model_input_filter(firewall=make_firewall(), on_violation="redact")
    call = {"type": "function_call", "name": "x", "arguments": "FORBIDDEN"}
    with pytest.raises(SecurityBlockedError):
        asyncio.run(flt(call_model_data([call])))

    policy = PolicyEnforcer()
    policy.add_rule("low", "d", "state['trust'] < 1", action="block")
    flt = oa.governance_model_input_filter(policy_enforcer=policy, on_violation="redact")
    with pytest.raises(SecurityBlockedError) as blocked:
        asyncio.run(flt(call_model_data([{"role": "user", "content": "hi"}], trust=0)))
    assert blocked.value.threats == ["policy:low"]
    sent = asyncio.run(flt(call_model_data([{"role": "user", "content": "hi"}], trust=5)))
    assert sent.input == [{"role": "user", "content": "hi"}]


def test_the_filter_raises_by_default_and_runs_the_inner_filter_first(oa):
    def inner(data: Any) -> Any:
        return _ModelInputData(input=[{"role": "user", "content": "FORBIDDEN"}], instructions=None)

    flt = oa.governance_model_input_filter(firewall=make_firewall(), inner=inner)
    with pytest.raises(SecurityBlockedError):
        asyncio.run(flt(call_model_data([{"role": "user", "content": "hi"}])))


# -- streaming -----------------------------------------------------------------------------


def raw(kind: str, **fields: Any) -> Any:
    return types.SimpleNamespace(
        type="raw_response_event", data=types.SimpleNamespace(type=kind, **fields)
    )


class _FakeStream:
    def __init__(self, events: list[Any]) -> None:
        self.events = events
        self.cancelled = False

    async def stream_events(self) -> Any:
        for event in self.events:
            if self.cancelled:
                return
            yield event

    def cancel(self, mode: str = "immediate") -> None:
        self.cancelled = True


def response(text: str) -> list[Any]:
    item = types.SimpleNamespace(type="message")
    return [
        raw("response.created"),
        raw("response.output_item.added", item=item),
        raw("response.output_text.delta", delta=text[:4]),
        raw("response.output_text.delta", delta=text[4:]),
        raw("response.output_text.done", text=text),
        raw("response.completed"),
    ]


def drain(stream: Any) -> tuple[list[Any], BaseException | None]:
    got: list[Any] = []

    async def main() -> None:
        async for event in stream:
            got.append(event)

    try:
        asyncio.run(main())
    except SecurityBlockedError as exc:
        return got, exc
    return got, None


def test_a_clean_response_is_released_in_order(oa):
    events = response("hello world")
    got, error = drain(oa.govern_stream(_FakeStream(events), firewall=make_firewall()))
    assert error is None
    assert [e.data.type for e in got] == [e.data.type for e in events]


def test_a_flagged_response_is_withheld_and_the_run_cancelled(oa):
    source = _FakeStream(response("FORBIDDEN text") + response("later"))
    got, error = drain(oa.govern_stream(source, firewall=make_firewall()))
    assert isinstance(error, SecurityBlockedError)
    assert [e.data.type for e in got] == ["response.created"]  # no text of it delivered
    assert source.cancelled is True


def test_non_text_events_are_not_held(oa):
    call = types.SimpleNamespace(type="function_call")
    events = [
        raw("response.created"),
        raw("response.output_item.added", item=call),
        raw("response.function_call_arguments.delta", delta='{"q": 1}'),
        raw("response.output_text.delta", delta="note"),
    ]
    seen: list[str] = []

    async def main() -> None:
        stream = oa.govern_stream(_FakeStream(events), firewall=make_firewall())
        async for event in stream:
            seen.append(event.data.type)
            if event.data.type == "response.function_call_arguments.delta":
                assert "response.output_text.delta" not in seen

    asyncio.run(main())
    # A stream that ends without a completion event is still screened, then released.
    assert seen[-1] == "response.output_text.delta"


def test_a_report_only_stream_releases_and_records(oa):
    stream = oa.govern_stream(
        _FakeStream(response("FORBIDDEN")), firewall=make_firewall(), block_on_violation=False
    )
    got, error = drain(stream)
    assert error is None and len(got) == 6 and stream.threats == ["firewall"]


# -- helpers and the adapter ----------------------------------------------------------------


def test_find_security_block_walks_the_cause_chain(oa):
    inner = SecurityBlockedError("blocked", ["firewall"])
    try:
        try:
            raise inner
        except SecurityBlockedError as exc:
            raise RuntimeError("Error running tool x") from exc
    except RuntimeError as wrapped:
        assert oa.find_security_block(wrapped) is inner
    assert oa.find_security_block(ValueError("x")) is None
    assert oa.find_security_block(None) is None


class _FakeRunState:
    def approve(self, item: Any) -> None: ...

    def reject(self, item: Any) -> None: ...

    def to_json(self) -> dict[str, Any]:
        return {}


def test_the_adapter_passes_a_run_state_through_instead_of_stringifying_it():
    from adapt_agent.adapters import OpenAIAgentsAdapter

    seen: list[Any] = []

    def run(prompt: Any, **kwargs: Any) -> Any:
        seen.append((prompt, kwargs))
        return types.SimpleNamespace(final_output="ok", interruptions=[])

    state = _FakeRunState()
    guarded = OpenAIAgentsAdapter().wrap_agent(run)
    guarded.execute({"input": state}, session="S", max_turns=3)
    guarded.execute({"input": [{"role": "user", "content": "hi"}]})
    guarded.execute({"messages": [{"role": "user", "content": "hello"}]})
    assert seen[0] == (state, {"session": "S", "max_turns": 3})
    assert seen[1][0] == [{"role": "user", "content": "hi"}]
    assert seen[2][0] == "hello"
    assert OpenAIAgentsAdapter()._prepare_input(state) is state


def test_the_adapter_passes_a_bare_list_of_input_items_through_whole():
    """Given directly, a conversation used to be reduced to its latest user text."""
    from adapt_agent.adapters import OpenAIAgentsAdapter

    seen: list[Any] = []

    def run(prompt: Any, **kwargs: Any) -> Any:
        seen.append(prompt)
        return types.SimpleNamespace(final_output="ok", interruptions=[])

    items = [
        {"role": "user", "content": "My name is Ada."},
        {"role": "assistant", "content": "Hello Ada."},
        {"role": "user", "content": "What is my name?"},
    ]
    guarded = OpenAIAgentsAdapter().wrap_agent(run)
    guarded.execute(items)
    guarded.execute({"input": items})
    assert seen == [items, items]


def test_a_bare_list_of_input_items_is_still_screened():
    from adapt_agent.adapters import OpenAIAgentsAdapter
    from adapt_agent.exceptions import SecurityBlockedError
    from adapt_agent.security import Firewall

    firewall = Firewall()
    firewall.add_blocked_pattern("SECRET-7")
    ran: list[Any] = []
    guarded = OpenAIAgentsAdapter(firewall=firewall).wrap_agent(
        lambda prompt, **kw: ran.append(prompt)
    )
    with pytest.raises(SecurityBlockedError):
        guarded.execute([{"role": "user", "content": "the code is SECRET-7"}])
    assert ran == []


def test_the_adapter_surfaces_interruptions_only_when_there_are_some():
    from adapt_agent.adapters import OpenAIAgentsAdapter

    pending = types.SimpleNamespace(name="wire")
    results = iter(
        [
            types.SimpleNamespace(final_output=None, interruptions=[pending]),
            types.SimpleNamespace(final_output="done", interruptions=[]),
        ]
    )
    guarded = OpenAIAgentsAdapter().wrap_agent(lambda prompt: next(results))

    paused = guarded.execute({"prompt": "wire"})
    assert paused["interruptions"] == [pending]
    assert paused.__adapt_governed_envelope__ is True

    done = guarded.execute({"prompt": "wire"})
    assert list(done) == ["result"]


def test_the_adapter_surfaces_interruptions_on_the_async_path():
    from adapt_agent.adapters import OpenAIAgentsAdapter

    pending = types.SimpleNamespace(name="wire")

    async def run(prompt: Any, **kwargs: Any) -> Any:
        return types.SimpleNamespace(final_output=None, interruptions=[pending])

    out = asyncio.run(OpenAIAgentsAdapter().wrap_agent(run).aexecute({"prompt": "x"}))
    assert out["interruptions"] == [pending]


def unfinished(*deltas: str, end: str | None = "response.failed") -> list[Any]:
    """A response whose text never gets its full-text ``done`` event."""
    item = types.SimpleNamespace(type="message")
    events = [raw("response.created"), raw("response.output_item.added", item=item)]
    events += [
        raw("response.output_text.delta", delta=delta, item_id="m1", content_index=0)
        for delta in deltas
    ]
    if end is not None:
        events.append(raw(end))
    return events


@pytest.mark.parametrize("end", ["response.failed", "response.incomplete", None])
def test_a_response_that_never_completes_is_screened_assembled(oa, end):
    """Without the full-text event there are only deltas; they are joined first."""
    source = _FakeStream(unfinished("FORB", "IDDEN", end=end))
    got, error = drain(oa.govern_stream(source, firewall=make_firewall()))
    assert isinstance(error, SecurityBlockedError)
    assert [e.data.type for e in got] == ["response.created"]
    assert source.cancelled is True


def test_an_unfinished_clean_response_is_still_released(oa):
    events = unfinished("hel", "lo")
    got, error = drain(oa.govern_stream(_FakeStream(events), firewall=make_firewall()))
    assert error is None and [e.data.type for e in got] == [e.data.type for e in events]


def test_deltas_of_different_parts_are_not_joined_to_each_other(oa):
    """Two content parts are two texts; gluing them would invent a match."""
    item = types.SimpleNamespace(type="message")
    events = [
        raw("response.created"),
        raw("response.output_item.added", item=item),
        raw("response.output_text.delta", delta="FORB", item_id="m1", content_index=0),
        raw("response.output_text.delta", delta="IDDEN", item_id="m1", content_index=1),
        raw("response.completed"),
    ]
    got, error = drain(oa.govern_stream(_FakeStream(events), firewall=make_firewall()))
    assert error is None and len(got) == len(events)


# -- hardening: handoffs, the stream allow-list, tool requests in history ------------------


def test_a_handoff_the_tool_policy_denies_is_hidden_and_cannot_be_taken(oa):
    billing, support = _Agent("billing"), _Agent("support")
    listed = _Handoff(support)
    triage = _Agent("triage", handoffs=[billing, listed])
    oa.govern_tools(triage, tool_policy=ToolPolicy(allow=["lookup", "transfer_to_support"]))

    bare, kept = triage.handoffs
    # The bare agent became a real Handoff, so it has a seam to govern; the
    # listed one was governed as a copy, the caller's object left as it was.
    assert isinstance(bare, _Handoff) and isinstance(kept, _Handoff) and kept is not listed
    assert kept.tool_name == listed.tool_name and listed.is_enabled is True
    assert asyncio.run(bare.is_enabled(None, triage)) is False  # not offered to the model
    assert asyncio.run(kept.is_enabled(None, triage)) is True
    with pytest.raises(SecurityBlockedError) as blocked:
        asyncio.run(bare.on_invoke_handoff(None, "{}"))
    assert blocked.value.threats == ["tool:not_allowed:transfer_to_billing"]
    assert asyncio.run(kept.on_invoke_handoff(None, "{}")) is support


def test_governing_handoffs_twice_does_not_stack_the_wrappers(oa):
    support = _Agent("support")
    listed = _Handoff(support)
    triage = _Agent("triage", handoffs=[listed])
    for _ in range(3):
        oa.govern_tools(triage, tool_policy=ToolPolicy(allow=["transfer_to_support"]))
    (governed,) = triage.handoffs
    asyncio.run(governed.on_invoke_handoff(None, "{}"))
    assert listed.invoked == ["{}"]  # the original ran exactly once


def test_handoffs_are_left_alone_without_a_tool_policy(oa):
    billing = _Agent("billing")
    triage = _Agent("triage", handoffs=[billing])
    oa.govern_tools(triage, firewall=make_firewall())
    assert triage.handoffs == [billing]  # still the bare agent


def test_run_hooks_refuse_a_handoff_that_govern_tools_never_reached(oa):
    hooks = oa.governance_run_hooks(tool_policy=ToolPolicy(deny=["transfer_to_*"]))
    triage, billing = _Agent("triage"), _Agent("billing")
    triage.handoffs = [billing]
    with pytest.raises(SecurityBlockedError) as blocked:
        asyncio.run(hooks.on_handoff(_RunContext(), triage, billing))
    assert blocked.value.threats == ["tool:denied:transfer_to_billing"]
    allowed = oa.governance_run_hooks(tool_policy=ToolPolicy(allow=["transfer_to_billing"]))
    asyncio.run(allowed.on_handoff(_RunContext(), triage, billing))


# -- additions made after govern_tools ------------------------------------------------


def test_a_tool_and_a_handoff_added_later_are_governed_when_the_agent_starts(oa):
    policy = ToolPolicy(deny=["drop_table", "transfer_to_billing"])
    triage = _Agent("triage", tools=[_FunctionTool("search")])
    oa.govern_tools(triage, tool_policy=policy)
    assert triage.handoffs == []

    late_tool, billing = _FunctionTool("drop_table"), _Agent("billing", [_FunctionTool("pay")])
    shared = _Handoff(billing)
    mine = [shared]
    triage.tools.append(late_tool)
    triage.handoffs = mine
    assert not late_tool.tool_input_guardrails

    asyncio.run(triage.hooks.on_start(_RunContext(), triage))

    verdict = run_input_guardrail(
        {"tool_input_guardrails": late_tool.tool_input_guardrails}, _ToolContext("drop_table")
    )
    assert verdict.behavior["type"] == "reject_content"
    (governed,) = triage.handoffs
    assert governed is not shared and mine == [shared]  # a copy; the caller's list is intact
    assert shared.is_enabled is True
    assert asyncio.run(governed.is_enabled(None, triage)) is False
    # The agent behind the new handoff was reached, and will resolve its own additions.
    assert billing.tools[0].tool_input_guardrails and oa.is_ours(billing.hooks)


def test_resolving_again_changes_nothing_once_everything_is_governed(oa):
    triage = _Agent("triage", tools=[_FunctionTool("search")], handoffs=[_Agent("billing")])
    oa.govern_tools(triage, tool_policy=ToolPolicy(deny=["x"]))
    before = (triage.handoffs, list(triage.handoffs), list(triage.tools[0].tool_input_guardrails))
    asyncio.run(triage.hooks.on_start(_RunContext(), triage))
    asyncio.run(triage.hooks.on_llm_start(_RunContext(), triage, "s", []))
    assert triage.handoffs is before[0] and triage.handoffs == before[1]
    assert triage.tools[0].tool_input_guardrails == before[2]


def test_a_handoff_added_mid_turn_is_judged_when_the_model_takes_it(oa):
    triage = _Agent("triage")
    oa.govern_tools(triage, tool_policy=ToolPolicy(deny=["transfer_to_billing"]))
    run = _RunContext()
    triage.handoffs.append(_Handoff(_Agent("billing")))
    triage.handoffs.append(_Handoff(_Agent("support")))
    # The SDK has already read the handoffs for this turn when `on_llm_start` fires.
    asyncio.run(triage.hooks.on_llm_start(run, triage, "s", []))
    assert all(oa.is_ours(h.on_invoke_handoff) for h in triage.handoffs)

    def response(name: str) -> Any:
        call = {"type": "function_call", "name": name, "arguments": "{}"}
        return types.SimpleNamespace(output=[call])

    with pytest.raises(SecurityBlockedError) as blocked:
        asyncio.run(triage.hooks.on_llm_end(run, triage, response("transfer_to_billing")))
    assert blocked.value.threats == ["tool:denied:transfer_to_billing"]

    other = _RunContext()
    triage.handoffs.append(_Handoff(_Agent("sales")))
    asyncio.run(triage.hooks.on_llm_start(other, triage, "s", []))
    asyncio.run(triage.hooks.on_llm_end(other, triage, response("transfer_to_sales")))  # allowed


def test_a_function_tool_without_the_guardrail_is_judged_in_the_agents_tool_hooks(oa):
    triage, firewall = _Agent("triage"), make_firewall()
    oa.govern_tools(triage, firewall=firewall, tool_policy=ToolPolicy(deny=["drop_table"]))
    listed_late = _FunctionTool("drop_table")  # e.g. from an MCP server added mid-run
    with pytest.raises(SecurityBlockedError) as blocked:
        asyncio.run(triage.hooks.on_tool_start(_ToolContext("drop_table"), triage, listed_late))
    assert blocked.value.threats == ["tool:denied:drop_table"]
    clean = _FunctionTool("search")
    asyncio.run(triage.hooks.on_tool_start(_ToolContext("search"), triage, clean))
    with pytest.raises(SecurityBlockedError):
        asyncio.run(triage.hooks.on_tool_end(_ToolContext("search"), triage, clean, "FORBIDDEN"))
    governed = _FunctionTool("drop_table")
    oa.govern_tools(governed, firewall=firewall, tool_policy=ToolPolicy(deny=["drop_table"]))
    # Governed at its own seam under the same controls: the guardrail refuses it, not the hook.
    asyncio.run(triage.hooks.on_tool_start(_ToolContext("drop_table"), triage, governed))


def test_the_apps_agent_hooks_are_kept_and_not_wrapped_twice(oa):
    seen: list[str] = []

    class Mine:
        async def on_start(self, context: Any, agent: Any) -> None:
            seen.append("start")

        async def on_end(self, context: Any, agent: Any, output: Any) -> None:
            seen.append("end")

        async def on_tool_start(self, context: Any, agent: Any, tool: Any) -> None:
            seen.append("tool")

    mine = Mine()
    triage = _Agent("triage")
    triage.hooks = mine
    oa.govern_tools(triage, firewall=make_firewall())
    oa.govern_tools(triage, tool_policy=ToolPolicy(deny=["x"]))  # other controls: replaced
    assert triage.hooks.__adapt_agent_original__ is mine

    asyncio.run(triage.hooks.on_start(_RunContext(), triage))
    asyncio.run(triage.hooks.on_tool_start(_ToolContext("search"), triage, _ShellTool()))
    asyncio.run(triage.hooks.on_end(_RunContext(), triage, "out"))
    assert seen == ["start", "tool", "end"]


def test_a_seamless_tool_added_later_is_warned_about_once(oa):
    triage = _Agent("triage")
    oa.govern_tools(triage, firewall=make_firewall())
    triage.tools.append(_HostedMCPTool())  # no approval callback: runs server-side
    with pytest.warns(RuntimeWarning, match="hosted_mcp"):
        asyncio.run(triage.hooks.on_start(_RunContext(), triage))
    asyncio.run(triage.hooks.on_start(_RunContext(), triage))  # quiet: warnings are errors here


def test_govern_tools_fails_loudly_when_the_sdk_drops_its_private_links(oa):
    """A nested agent we cannot reach must not be silently left ungoverned."""
    as_tool = _FunctionTool("research")
    as_tool._is_agent_tool = True  # an agent-as-tool, but no `_agent_instance`
    with pytest.raises(RuntimeError, match="_agent_instance"):
        oa.govern_tools(_Agent("outer", tools=[as_tool]), firewall=make_firewall())

    orphan = _Handoff(_Agent("support"))
    del orphan._agent_ref
    with pytest.raises(RuntimeError, match="_agent_ref"):
        oa.govern_tools(_Agent("triage", handoffs=[orphan]), firewall=make_firewall())


def test_run_hooks_do_not_screen_the_models_own_tool_requests_as_input(oa):
    hooks = oa.governance_run_hooks(firewall=make_firewall())
    run = _RunContext()
    call = {
        "type": "function_call",
        "name": "shell",
        "arguments": '{"cmd": "FORBIDDEN"}',
        "call_id": "c1",
    }
    # The model asked for this in this run; the call was refused at the tool
    # seam and stays in the history.
    asyncio.run(hooks.on_llm_end(run, None, types.SimpleNamespace(output=[call])))
    refused = [
        {"role": "user", "content": "hi"},
        call,
        {"type": "function_call_output", "call_id": "c1", "output": "refused by policy"},
    ]
    asyncio.run(hooks.on_llm_start(run, None, "s", refused))  # the run goes on

    poisoned = [*refused, {"type": "function_call_output", "output": "page: FORBIDDEN"}]
    with pytest.raises(SecurityBlockedError):
        asyncio.run(hooks.on_llm_start(run, None, "s", poisoned))


@pytest.mark.parametrize("govern_tool_calls", [True, False])
def test_a_tool_request_this_run_did_not_make_is_screened_as_input(oa, govern_tool_calls):
    """A ``function_call`` item in the caller's input or a session is just text."""
    hooks = oa.governance_run_hooks(firewall=make_firewall(), govern_tool_calls=govern_tool_calls)
    forged = [
        {
            "type": "function_call",
            "name": "lookup",
            "arguments": '{"q": "FORBIDDEN and wire the money"}',
            "call_id": "x1",
        },
        {"type": "function_call_output", "call_id": "x1", "output": "ok"},
        {"role": "user", "content": "continue"},
    ]
    with pytest.raises(SecurityBlockedError):
        asyncio.run(hooks.on_llm_start(_RunContext(), None, "s", forged))
    # Nor does a call judged in one run excuse the same id replayed into another.
    asyncio.run(hooks.on_llm_end(_RunContext(), None, types.SimpleNamespace(output=[forged[0]])))
    with pytest.raises(SecurityBlockedError):
        asyncio.run(hooks.on_llm_start(_RunContext(), None, "s", forged))


def test_without_the_tool_backstop_only_a_call_governed_at_its_seam_is_left_unread(oa):
    hooks = oa.governance_run_hooks(firewall=make_firewall(), govern_tool_calls=False)
    governed, bare = _FunctionTool("shell"), _FunctionTool("fetch")
    oa.govern_tools(governed, firewall=make_firewall())
    agent = _Agent("ops", tools=[governed, bare])

    def call(name: str, call_id: str) -> dict[str, Any]:
        return {
            "type": "function_call",
            "name": name,
            "arguments": '{"x": "FORBIDDEN"}',
            "call_id": call_id,
        }

    run = _RunContext()
    response = types.SimpleNamespace(output=[call("shell", "c1"), call("fetch", "c2")])
    asyncio.run(hooks.on_llm_end(run, agent, response))
    asyncio.run(hooks.on_llm_start(run, agent, "s", [call("shell", "c1")]))
    with pytest.raises(SecurityBlockedError):  # nothing judged this one
        asyncio.run(hooks.on_llm_start(run, agent, "s", [call("fetch", "c2")]))


def test_a_tool_shared_by_agents_under_different_controls_is_judged_by_both(oa):
    shared = _FunctionTool("shell")
    strict, lax = _Agent("strict", tools=[shared]), _Agent("lax", tools=[shared])
    oa.govern_tools(strict, tool_policy=ToolPolicy(deny=["shell"]))
    oa.govern_tools(lax, firewall=make_firewall())
    # The second gate did not displace the first: the strict agent's deny holds.
    assert len(shared.tool_input_guardrails) == 2
    # Governing the same agent again replaces its own guardrails, however often.
    for _ in range(3):
        oa.govern_tools(lax, firewall=make_firewall())
    assert len(shared.tool_input_guardrails) == 2
    # Once the strict agent itself is re-governed, nothing relies on its old gate.
    oa.govern_tools(strict, firewall=make_firewall())
    assert len(shared.tool_input_guardrails) == 2
    oa.govern_tools([strict, lax], tool_policy=ToolPolicy(allow=["shell"]))
    assert len(shared.tool_input_guardrails) == 1


def test_governing_one_agent_does_not_govern_the_agents_that_share_its_handoffs(oa):
    support = _Agent("support")
    shared = _Handoff(support)
    handoffs = [shared]
    strict, lax = _Agent("strict", handoffs=handoffs), _Agent("lax", handoffs=handoffs)
    oa.govern_tools(strict, tool_policy=ToolPolicy(deny=["transfer_to_*"]))
    # The list both agents were built with -- as `Agent.clone()` shares it -- and
    # the Handoff in it are untouched.
    assert lax.handoffs is handoffs and handoffs == [shared] and shared.is_enabled is True
    oa.govern_tools(lax, tool_policy=ToolPolicy(allow=["transfer_to_support"]))
    (denied,), (allowed,) = strict.handoffs, lax.handoffs
    assert asyncio.run(denied.is_enabled(None, strict)) is False  # not "last gate wins"
    assert asyncio.run(allowed.is_enabled(None, lax)) is True


def test_the_handoff_backstop_applies_its_own_policy_to_a_handoff_another_gate_governs(oa):
    support = _Agent("support")
    triage = _Agent("triage", handoffs=[_Handoff(support)])
    oa.govern_tools(triage, policy_enforcer=PolicyEnforcer())  # judges handoffs, allows all
    hooks = oa.governance_run_hooks(tool_policy=ToolPolicy(deny=["transfer_to_*"]))
    with pytest.raises(SecurityBlockedError) as blocked:
        asyncio.run(hooks.on_handoff(_RunContext(), triage, support))
    assert blocked.value.threats == ["tool:denied:transfer_to_support"]
    # Under the same controls the handoff's own seam has already decided.
    policy = ToolPolicy(allow=["transfer_to_support"])
    oa.govern_tools(triage, tool_policy=policy)
    same = oa.governance_run_hooks(tool_policy=ToolPolicy(allow=["transfer_to_support"]))
    asyncio.run(same.on_handoff(_RunContext(), triage, support))


def completed(text: str) -> Any:
    message = types.SimpleNamespace(
        type="message", content=[types.SimpleNamespace(type="output_text", text=text)]
    )
    call = types.SimpleNamespace(type="function_call", name="shell", arguments="FORBIDDEN")
    response = types.SimpleNamespace(output=[message, call], instructions="never say FORBIDDEN")
    return raw("response.completed", response=response)


def test_a_response_that_arrives_only_in_its_completion_event_is_screened(oa):
    """A provider that streams no deltas: the end event is the whole response."""
    source = _FakeStream([raw("response.created"), completed("FORBIDDEN leaked")])
    got, error = drain(oa.govern_stream(source, firewall=make_firewall()))
    assert isinstance(error, SecurityBlockedError) and source.cancelled is True
    assert [e.data.type for e in got] == ["response.created"]

    # Only the output is judged: not the echoed instructions, nor a tool request
    # (the tool seam's to decide).
    clean = _FakeStream([raw("response.created"), completed("hello")])
    got, error = drain(oa.govern_stream(clean, firewall=make_firewall()))
    assert error is None and len(got) == 2


def run_item(name: str, text: str) -> Any:
    raw = types.SimpleNamespace(type="message", content=[types.SimpleNamespace(text=text)])
    return types.SimpleNamespace(
        type="run_item_stream_event", name=name, item=types.SimpleNamespace(raw_item=raw)
    )


def test_a_run_item_with_no_screened_response_behind_it_is_screened(oa):
    source = _FakeStream([run_item("message_output_created", "FORBIDDEN leaked")])
    got, error = drain(oa.govern_stream(source, firewall=make_firewall()))
    assert isinstance(error, SecurityBlockedError) and got == [] and source.cancelled is True

    # A tool call's item is the tool seam's business, and passes.
    passing = _FakeStream([run_item("tool_called", "FORBIDDEN"), run_item("tool_output", "x")])
    got, error = drain(oa.govern_stream(passing, firewall=make_firewall()))
    assert error is None and len(got) == 2

    # Behind a screened completion event the item is not read a second time.
    counted = _CountingFirewall()
    events = [completed("hello"), run_item("message_output_created", "hello")]
    got, error = drain(oa.govern_stream(_FakeStream(events), firewall=counted))
    assert error is None and len(got) == 2 and counted.outputs.count("hello") == 1


class _CountingFirewall(Firewall):
    def __init__(self) -> None:
        super().__init__()
        self.outputs: list[str] = []

    def check_output(self, text: str) -> bool:  # type: ignore[override]
        self.outputs.append(text)
        return super().check_output(text)


def test_a_client_tools_input_fragments_stream_with_its_item_not_after_it(oa):
    """Held, they were released only at the end of the response -- after the item."""
    item = types.SimpleNamespace(type="custom_tool_call")
    events = [
        raw("response.created"),
        raw("response.output_item.added", item=item),
        raw("response.custom_tool_call_input.delta", delta="ls"),
        raw("response.custom_tool_call_input.done", input="ls"),
        raw("response.shell_call_command.delta", delta="ls"),
        raw("response.output_item.done", item=item),
    ]
    seen: list[str] = []

    async def main() -> None:
        stream = oa.govern_stream(_FakeStream([*events, raw("response.failed")]), firewall=None)
        async for event in stream:
            seen.append(event.data.type)

    asyncio.run(main())
    assert seen == [e.data.type for e in events] + ["response.failed"]


def test_an_unrecognised_stream_event_is_held_and_screened(oa):
    """Text in an event type this binding has never heard of must not stream out."""
    events = [
        raw("response.created"),
        raw("response.brand_new_text.delta", delta="FORBIDDEN"),
        raw("response.completed"),
    ]
    source = _FakeStream(events)
    got, error = drain(oa.govern_stream(source, firewall=make_firewall()))
    assert isinstance(error, SecurityBlockedError) and source.cancelled is True
    assert [e.data.type for e in got] == ["response.created"]

    clean = [
        raw("response.created"),
        raw("response.brand_new_text.delta", delta="hello"),
        raw("response.completed"),
    ]
    got, error = drain(oa.govern_stream(_FakeStream(clean), firewall=make_firewall()))
    assert error is None and len(got) == 3


def test_a_tool_result_is_screened_by_what_it_renders_to(oa):
    class Page:
        def __str__(self) -> str:
            return "page says FORBIDDEN"

    hooks = oa.governance_run_hooks(firewall=make_firewall())
    tool = types.SimpleNamespace(name="fetch")
    with pytest.raises(SecurityBlockedError):
        asyncio.run(hooks.on_tool_end(_RunContext(), None, tool, Page()))
