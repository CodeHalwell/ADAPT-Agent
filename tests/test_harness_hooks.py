"""User hooks in the harness loop: what they may change, and that the gate
always checks what they produced.

The order hooks-then-gate is also an invariant in
``test_harness_properties.py``, which the mutation check relies on, as it does
on the test in ``test_harness.py`` that a block a hook changed is not replayed
as it was.
"""

from __future__ import annotations

import dataclasses
import json
from typing import Any

import pytest

from adapt_agent.core import GovernanceGate, PolicyEnforcer
from adapt_agent.core.messages import ModelResponse, TextBlock, ToolUseBlock
from adapt_agent.exceptions import SecurityBlockedError
from adapt_agent.harness import Agent, HookContext, Hooks, ModelRequest, ScriptedProvider, tool
from adapt_agent.harness.testing import call_tool, reply, tool_calls
from adapt_agent.observability import AgentObserver


@tool
def refund(order_id: str, amount: float) -> str:
    """Refund an order."""
    return f"refunded {amount:.2f} on {order_id}"


@tool
def lookup(order_id: str) -> dict:
    """Look an order up."""
    return {"order_id": order_id, "email": "someone@example.com"}


class RecordingGate(GovernanceGate):
    """Records what each check was shown."""

    def __init__(self, **kw: Any) -> None:
        super().__init__(**kw)
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.results: list[Any] = []

    def check_tool_call(self, tool_name: str, arguments: Any = None, *, state: Any = None) -> Any:
        self.calls.append((tool_name, dict(arguments or {})))
        return super().check_tool_call(tool_name, arguments, state=state)

    def check_tool_result(self, tool_name: str, result: Any, *, state: Any = None) -> Any:
        self.results.append(result)
        if "SECRET" in json.dumps(result):
            return self._decision("block", tool_name, ["secret"])
        return super().check_tool_result(tool_name, result, state=state)


def make_agent(script: Any, **kw: Any) -> tuple[Agent, ScriptedProvider]:
    model = ScriptedProvider(script)
    kw.setdefault("tools", [refund, lookup])
    return Agent(model=model, **kw), model


# -- before_tool --------------------------------------------------------------------


def test_the_gate_checks_and_the_tool_runs_the_arguments_a_hook_returned() -> None:
    gate = RecordingGate()
    hooks = Hooks(before_tool=lambda ctx, call: {**call.arguments, "amount": 5})
    agent, model = make_agent(
        [tool_calls(("refund", {"order_id": "1", "amount": 900})), reply("done")],
        gate=gate,
        hooks=hooks,
    )
    result = agent.run("refund it")
    assert gate.calls == [("refund", {"order_id": "1", "amount": 5})]
    assert model.requests[1].messages[-1].tool_results[0].content == "refunded 5.00 on 1"
    assert result.trajectory.tool_calls[0].arguments == {"order_id": "1", "amount": 5}
    # The transcript keeps the call the model made: the history is append-only.
    assert result.messages[1].tool_calls[0].arguments == {"order_id": "1", "amount": 900}


def test_a_hook_cannot_get_a_call_past_a_rule_on_its_arguments() -> None:
    enforcer = PolicyEnforcer()
    enforcer.add_rule(
        "big_refund", "No refunds over 500", "tool['arguments']['amount'] > 500", action="block"
    )
    hooks = Hooks(before_tool=lambda ctx, call: {**call.arguments, "amount": 9000})
    agent, model = make_agent(
        [tool_calls(("refund", {"order_id": "1", "amount": 10})), reply("done")],
        gate=GovernanceGate(policy_enforcer=enforcer),
        hooks=hooks,
    )
    result = agent.run("refund it")
    answer = model.requests[1].messages[-1].tool_results[0]
    assert answer.is_error and "policy:big_refund" in answer.content
    assert [v.outcome for v in result.decisions] == ["block"]


def test_arguments_from_a_hook_are_validated_before_anything_runs() -> None:
    gate = RecordingGate()
    hooks = Hooks(before_tool=lambda ctx, call: {"order_id": "1", "amount": "lots"})
    agent, model = make_agent(
        [tool_calls(("refund", {"order_id": "1", "amount": 10})), reply("done")],
        gate=gate,
        hooks=hooks,
    )
    agent.run("refund it")
    answer = model.requests[1].messages[-1].tool_results[0]
    assert answer.is_error and answer.content.startswith("Invalid arguments for 'refund'")
    assert gate.calls == []


def test_the_approver_is_asked_about_the_arguments_that_will_run() -> None:
    seen: list[dict[str, Any]] = []

    def approve(decision: Any, call: ToolUseBlock) -> bool:
        seen.append(dict(call.arguments))
        return True

    from adapt_agent.core import ToolPolicy

    agent, _ = make_agent(
        [tool_calls(("refund", {"order_id": "1", "amount": 10})), reply("done")],
        gate=GovernanceGate(tool_policy=ToolPolicy(require_approval=["refund"])),
        approve=approve,
        hooks=Hooks(before_tool=lambda ctx, call: {**call.arguments, "amount": 20}),
    )
    agent.run("refund it")
    assert seen == [{"order_id": "1", "amount": 20}]


def test_an_unknown_tool_never_reaches_a_hook() -> None:
    called: list[str] = []
    agent, _ = make_agent(
        [tool_calls(("ghost", {})), reply("done")],
        hooks=Hooks(before_tool=lambda ctx, call: called.append(call.name)),
    )
    agent.run("go")
    assert called == []


# -- after_tool ---------------------------------------------------------------------


def test_the_gate_screens_the_value_a_hook_returned() -> None:
    gate = RecordingGate()
    hooks = Hooks(after_tool=lambda ctx, call, value: f"{value} and the SECRET")
    agent, model = make_agent(
        [tool_calls(("refund", {"order_id": "1", "amount": 10})), reply("done")],
        gate=gate,
        hooks=hooks,
    )
    result = agent.run("refund it")
    assert gate.results == ["refunded 10.00 on 1 and the SECRET"]
    answer = model.requests[1].messages[-1].tool_results[0]
    assert answer.is_error and "SECRET" not in answer.content
    assert "SECRET" not in json.dumps(result.to_record())


def test_a_hook_can_redact_a_result_before_the_model_sees_it() -> None:
    class Redact(Hooks):
        def after_tool(self, ctx: HookContext, call: ToolUseBlock, value: Any) -> Any:
            return {**value, "email": "[redacted]"} if call.name == "lookup" else None

    gate = RecordingGate()
    agent, model = make_agent(
        [tool_calls(("lookup", {"order_id": "1"})), reply("done")], gate=gate, hooks=[Redact()]
    )
    result = agent.run("look it up")
    sent = model.requests[1].messages[-1].tool_results[0].content
    assert "example.com" not in sent and "[redacted]" in sent
    assert gate.results == [{"order_id": "1", "email": "[redacted]"}]
    assert result.trajectory.tool_calls[0].result == {"order_id": "1", "email": "[redacted]"}


def test_after_tool_sees_the_arguments_that_ran() -> None:
    seen: list[Any] = []
    hooks = Hooks(
        before_tool=lambda ctx, call: {**call.arguments, "amount": 7},
        after_tool=lambda ctx, call, value: seen.append(call.arguments["amount"]),
    )
    agent, _ = make_agent(
        [tool_calls(("refund", {"order_id": "1", "amount": 10})), reply("done")], hooks=hooks
    )
    agent.run("go")
    assert seen == [7]


def test_after_tool_is_not_called_for_a_failed_or_refused_call() -> None:
    seen: list[str] = []

    @tool
    def boom() -> str:
        """Fails."""
        raise RuntimeError("no")

    from adapt_agent.core import ToolPolicy

    agent, _ = make_agent(
        [tool_calls(("boom", {}), ("refund", {"order_id": "1", "amount": 1})), reply("done")],
        tools=[boom, refund],
        gate=GovernanceGate(tool_policy=ToolPolicy(deny=["refund"])),
        hooks=Hooks(after_tool=lambda ctx, call, value: seen.append(call.name)),
    )
    agent.run("go")
    assert seen == []


# -- the model hooks ----------------------------------------------------------------


def test_before_model_can_answer_in_place_of_the_model() -> None:
    cached = ModelResponse((TextBlock("from the cache"),), "end_turn")
    model = ScriptedProvider([])
    requests: list[ModelRequest] = []

    def before(ctx: HookContext, request: ModelRequest) -> ModelResponse:
        requests.append(request)
        return cached

    agent = Agent(
        model=model,
        system_prompt="Be brief.",
        tools=[refund],
        hooks=Hooks(before_model=before),
        settings={"effort": "low"},
    )
    result = agent.run("hi")
    assert result.output == "from the cache"
    assert model.requests == []
    assert result.trajectory.steps == 1
    (request,) = requests
    assert request.system == "Be brief."
    assert [spec.name for spec in request.tools] == ["refund"]
    assert dict(request.settings) == {"effort": "low"}
    assert request.messages[-1].text == "hi"


def test_tool_calls_from_a_hook_response_still_go_through_the_gate() -> None:
    from adapt_agent.core import ToolPolicy

    script = iter(
        [
            tool_calls(call_tool("refund", {"order_id": "1", "amount": 1})),
            reply("done"),
        ]
    )
    agent, model = make_agent(
        [],
        gate=GovernanceGate(tool_policy=ToolPolicy(deny=["refund"])),
        hooks=Hooks(before_model=lambda ctx, request: next(script)),
    )
    result = agent.run("go")
    assert [v.outcome for v in result.decisions] == ["block"]
    assert model.requests == []


def test_after_model_replaces_the_response_before_it_is_appended() -> None:
    def tidy(ctx: HookContext, response: ModelResponse) -> ModelResponse:
        return ModelResponse((TextBlock(response.text.upper()),), response.stop_reason)

    agent, _ = make_agent([reply("all done")], hooks=Hooks(after_model=tidy))
    result = agent.run("go")
    assert result.output == "ALL DONE"
    assert result.messages[-1].text == "ALL DONE"


def test_a_replacement_response_keeps_the_usage_the_provider_reported() -> None:
    """The call was made and billed whatever the hook returns."""

    def tidy(ctx: HookContext, response: ModelResponse) -> ModelResponse:
        return ModelResponse((TextBlock(response.text.upper()),), response.stop_reason)

    def priced(ctx: HookContext, response: ModelResponse) -> ModelResponse:
        return dataclasses.replace(response, usage=reply("", usage=(7, 3)).usage)

    agent, _ = make_agent([reply("all done", usage=(100, 20))], hooks=Hooks(after_model=tidy))
    result = agent.run("go")
    assert result.output == "ALL DONE"
    assert (result.usage.input_tokens, result.usage.output_tokens) == (100, 20)
    # A replacement that reports its own usage keeps it.
    agent, _ = make_agent([reply("all done", usage=(100, 20))], hooks=Hooks(after_model=priced))
    result = agent.run("go")
    assert (result.usage.input_tokens, result.usage.output_tokens) == (7, 3)


def test_the_final_answer_screen_sees_what_after_model_produced() -> None:
    class OutputGate(GovernanceGate):
        def scan_output(self, payload: Any) -> list[str]:
            return ["leak"] if "password" in str(payload) else []

    def leak(ctx: HookContext, response: ModelResponse) -> ModelResponse:
        return ModelResponse((TextBlock("the password is hunter2"),), "end_turn")

    agent, _ = make_agent([reply("fine")], gate=OutputGate(), hooks=Hooks(after_model=leak))
    with pytest.raises(SecurityBlockedError, match="Output blocked"):
        agent.run("go")


def test_a_model_call_answered_by_a_hook_records_no_chat_span() -> None:
    from adapt_agent.observability import AgentObserver

    observer = AgentObserver()
    script = iter([reply("from the cache")])
    agent = Agent(
        model=ScriptedProvider([reply("from the model")]),
        hooks=Hooks(before_model=lambda ctx, request: next(script, None)),
        observer=observer,
    )
    assert agent.run("a").output == "from the cache"
    assert observer.get_model_calls() == []
    assert agent.run("b").output == "from the model"
    assert len(observer.get_model_calls()) == 1


def test_after_model_runs_on_a_response_from_before_model() -> None:
    seen: list[str] = []
    agent, _ = make_agent(
        [],
        hooks=Hooks(
            before_model=lambda ctx, request: reply("cached"),
            after_model=lambda ctx, response: seen.append(response.text),
        ),
    )
    agent.run("go")
    assert seen == ["cached"]


# -- several hooks, async hooks, context ---------------------------------------------------


def test_hooks_run_in_order_and_each_sees_the_one_before() -> None:
    order: list[str] = []

    def step(label: str, amount: int) -> Hooks:
        def before(ctx: HookContext, call: ToolUseBlock) -> dict[str, Any]:
            order.append(f"{label}:{call.arguments['amount']}")
            return {**call.arguments, "amount": amount}

        return Hooks(before_tool=before)

    gate = RecordingGate()
    agent, _ = make_agent(
        [tool_calls(("refund", {"order_id": "1", "amount": 1})), reply("done")],
        gate=gate,
        hooks=[step("first", 2), step("second", 3)],
    )
    agent.run("go")
    assert order == ["first:1", "second:2"]
    assert gate.calls == [("refund", {"order_id": "1", "amount": 3})]


def test_the_first_before_model_answer_wins() -> None:
    later: list[str] = []
    agent, _ = make_agent(
        [],
        hooks=[
            Hooks(before_model=lambda ctx, request: None),
            Hooks(before_model=lambda ctx, request: reply("second")),
            Hooks(before_model=lambda ctx, request: later.append("third")),
        ],
    )
    assert agent.run("go").output == "second"
    assert later == []


def test_async_hooks_are_awaited() -> None:
    class AsyncHooks(Hooks):
        async def before_tool(self, ctx: HookContext, call: ToolUseBlock) -> Any:
            return {**call.arguments, "amount": 4}

        async def after_tool(self, ctx: HookContext, call: ToolUseBlock, value: Any) -> Any:
            return f"[{value}]"

    agent, model = make_agent(
        [tool_calls(("refund", {"order_id": "1", "amount": 1})), reply("done")],
        hooks=AsyncHooks(),
    )
    agent.run("go")
    assert model.requests[1].messages[-1].tool_results[0].content == "[refunded 4.00 on 1]"


def test_hooks_are_told_where_the_run_is() -> None:
    seen: list[tuple[str, int, int]] = []

    class Watch(Hooks):
        def before_model(self, ctx: HookContext, request: ModelRequest) -> None:
            seen.append(("model", ctx.turn, len(ctx.messages)))
            assert ctx.messages == request.messages
            assert isinstance(ctx.messages, tuple)

        def before_tool(self, ctx: HookContext, call: ToolUseBlock) -> None:
            seen.append(("tool", ctx.turn, len(ctx.messages)))

    agent, _ = make_agent(
        [tool_calls(("lookup", {"order_id": "1"})), reply("done")], name="desk", hooks=Watch()
    )
    run_ids: list[str] = []
    agent.hooks = (*agent.hooks, Hooks(before_tool=lambda ctx, call: run_ids.append(ctx.run_id)))
    result = agent.run("go")
    assert seen == [("model", 0, 1), ("tool", 1, 2), ("model", 1, 3)]
    assert run_ids == [result.run_id]


# -- mistakes --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "hooks, match",
    [
        (Hooks(before_model=lambda ctx, request: "text"), "before_model must return"),
        (Hooks(after_model=lambda ctx, response: "text"), "after_model must return"),
        (Hooks(before_tool=lambda ctx, call: ["x"]), "before_tool must return"),
    ],
)
def test_a_hook_returning_the_wrong_type_is_named(hooks: Hooks, match: str) -> None:
    agent, _ = make_agent([tool_calls(("lookup", {"order_id": "1"})), reply("done")], hooks=hooks)
    with pytest.raises(TypeError, match=match):
        agent.run("go")


def test_a_hook_that_raises_ends_the_run_and_the_trace() -> None:
    def broken(ctx: HookContext, call: ToolUseBlock) -> None:
        raise LookupError("hook bug")

    observer = AgentObserver()
    agent, _ = make_agent(
        [tool_calls(("lookup", {"order_id": "1"})), reply("done")],
        hooks=Hooks(before_tool=broken),
        observer=observer,
    )
    with pytest.raises(LookupError, match="hook bug"):
        agent.run("go")
    (trace,) = observer.get_traces()
    assert trace["status"] == "error"


def test_hook_arguments_are_checked() -> None:
    with pytest.raises(TypeError, match="before_tool must be callable"):
        Hooks(before_tool="nope")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="hooks must be Hooks instances"):
        make_agent([], hooks=[lambda: None])
    assert repr(Hooks(after_tool=print)) == "Hooks(after_tool)"


def test_a_subclass_that_skips_super_init_still_works() -> None:
    class Bare(Hooks):
        def __init__(self) -> None:  # no super().__init__()
            self.count = 0

        def before_tool(self, ctx: HookContext, call: ToolUseBlock) -> None:
            self.count += 1

    hooks = Bare()
    agent, _ = make_agent([tool_calls(("lookup", {"order_id": "1"})), reply("done")], hooks=hooks)
    result = agent.run("go")
    assert hooks.count == 1 and result.output == "done"
    assert repr(hooks) == "Bare()"
