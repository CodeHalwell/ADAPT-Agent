"""Sub-agents: ``agent.as_tool()``, one harness agent as a tool of another.

Every model here is a :class:`ScriptedProvider`, so the tests run offline. They
cover the tool itself, what the parent's model gets back, the gate (the
parent's result check, the child's own checks under its own name, a child
without a gate, approvals), spend and budgets, how a child that does not finish
comes back, tracing, deps, cycles and the depth limit, and the child's
parameters in the parent's.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import threading
import time
from collections.abc import Iterator
from typing import Any

import pytest

from adapt_agent.core import GovernanceGate, ToolPolicy
from adapt_agent.core.messages import ToolUseBlock
from adapt_agent.exceptions import SecurityBlockedError
from adapt_agent.harness import (
    WITHHELD,
    Agent,
    AgentTool,
    Budget,
    Hooks,
    RunContext,
    ScriptedProvider,
    tool,
)
from adapt_agent.harness.output import FINAL_RESULT
from adapt_agent.harness.subagents import INPUT_SCHEMA, MAX_DEPTH
from adapt_agent.harness.testing import RecordedRequest, call_tool, reply, tool_calls
from adapt_agent.harness.tools import ToolDefinitionError
from adapt_agent.observability import AgentObserver
from adapt_agent.optimization import OptimizableAgent
from adapt_agent.optimization.pricing import clear_model_prices, set_model_prices
from adapt_agent.optimization.providers import ProviderResponseError, TokenUsage
from adapt_agent.optimization.retry import RetryPolicy

# -- shared pieces ----------------------------------------------------------------


def ask(task: str, *, name: str = "helper", usage: tuple[int, int] | None = None) -> Any:
    """A parent's turn that hands ``task`` to the sub-agent tool ``name``."""
    return tool_calls(call_tool(name, {"input": task}), usage=usage)


def make_child(script: Any, **kw: Any) -> tuple[Agent, ScriptedProvider]:
    model = ScriptedProvider(script)
    kw.setdefault("name", "helper")
    return Agent(model=model, **kw), model


def make_parent(script: Any, child: Agent, **kw: Any) -> tuple[Agent, ScriptedProvider]:
    model = ScriptedProvider(script)
    kw.setdefault("name", "boss")
    tools = [child.as_tool(), *kw.pop("tools", [])]
    return Agent(model=model, tools=tools, **kw), model


def result_of(model: ScriptedProvider, request: int = 1) -> Any:
    """The (one) tool result in the last message of the model's ``request``-th request."""
    (result,) = model.requests[request].messages[-1].tool_results
    return result


def act(target: str) -> str:
    """Do something to a target."""
    return f"did {target}"


class SecretGate(GovernanceGate):
    """Withholds any tool result that mentions a secret."""

    def check_tool_result(self, tool_name: str, result: Any, *, state: Any = None) -> Any:
        if "SECRET" in json.dumps(result):
            return self._decision("block", tool_name, ["secret"])
        return super().check_tool_result(tool_name, result, state=state)


class LeakGate(GovernanceGate):
    """Blocks any final answer that mentions a password."""

    def scan_output(self, payload: Any) -> list[str]:
        return ["leak"] if "password" in str(payload) else []


@pytest.fixture
def priced() -> Iterator[None]:
    """``scripted`` at $1 per million input tokens and $2 per million output."""
    clear_model_prices()
    set_model_prices({"scripted": (1.0, 2.0)})
    yield
    clear_model_prices()


# -- the tool -----------------------------------------------------------------------


def test_as_tool_offers_the_agent_as_a_tool_taking_one_input() -> None:
    child, _ = make_child([], name="researcher")
    made = child.as_tool()
    assert isinstance(made, AgentTool) and made.agent is child
    spec = made.spec()
    assert spec.name == "researcher"
    assert spec.description == "Hand a task to the 'researcher' agent and get its answer."
    assert spec.input_schema == INPUT_SCHEMA
    assert spec.input_schema["required"] == ["input"]
    named = child.as_tool(name="find_sources", description="Finds sources for a claim.")
    assert (named.name, named.spec().description) == ("find_sources", "Finds sources for a claim.")
    # Each tool has its own schema: changing one changes neither the other nor the default.
    named.input_schema["properties"]["input"]["description"] = "changed"
    assert made.input_schema == INPUT_SCHEMA

    parent, model = make_parent(["done"], child)
    parent.run("go")
    (offered,) = model.requests[0].tools
    assert offered.name == "researcher"
    assert offered.input_schema == INPUT_SCHEMA


def test_as_tool_refuses_an_unusable_name_or_an_empty_description() -> None:
    child, _ = make_child([], name="my researcher")
    with pytest.raises(ToolDefinitionError, match=r"pass as_tool\(name=\.\.\.\)"):
        child.as_tool()
    assert child.as_tool(name="researcher").name == "researcher"
    with pytest.raises(ToolDefinitionError, match="description must be non-empty"):
        child.as_tool(name="researcher", description="  ")


def test_an_agent_given_directly_as_a_tool_is_refused() -> None:
    child, _ = make_child([])
    with pytest.raises(TypeError, match=r"pass helper\.as_tool\(\)"):
        Agent(model=ScriptedProvider([]), tools=[child])


def test_an_agent_tool_cannot_be_called_outside_a_run() -> None:
    child, _ = make_child(["never"])
    made = child.as_tool()
    with pytest.raises(RuntimeError, match="runs only as a tool of a harness Agent"):
        made(input="go")
    with pytest.raises(RuntimeError, match="runs only as a tool of a harness Agent"):
        asyncio.run(made.ainvoke({"input": "go"}))


# -- what the parent's model gets back ---------------------------------------------------


def test_the_child_answers_the_task_and_its_answer_is_the_tool_result() -> None:
    child, child_model = make_child(
        [reply("Paris.")], system_prompt="You answer geography questions."
    )
    parent, model = make_parent(
        [ask("What is the capital of France?"), reply("It is Paris.")], child
    )
    result = parent.run("Where should I go?")
    assert result.output == "It is Paris."
    # The child starts a fresh conversation from the task alone.
    (request,) = child_model.requests
    assert [m.role for m in request.messages] == ["user"]
    assert request.messages[0].text == "What is the capital of France?"
    assert request.system == "You answer geography questions."
    answer = result_of(model)
    assert (answer.content, answer.is_error) == ("Paris.", False)
    assert result.trajectory.tool_names == ["helper"]


def test_a_typed_child_returns_its_answer_as_json_text() -> None:
    @dataclasses.dataclass
    class Invoice:
        number: str
        total: float

    child, _ = make_child(
        [tool_calls(call_tool(FINAL_RESULT, {"number": "A-1", "total": 12.5}))],
        output_type=Invoice,
    )
    parent, model = make_parent([ask("Read the invoice."), reply("ok")], child)
    parent.run("go")
    answer = result_of(model)
    assert not answer.is_error
    assert json.loads(answer.content) == {"number": "A-1", "total": 12.5}


def test_a_blocked_child_answer_never_reaches_the_parents_model() -> None:
    """The child's answer is the parent's tool result, so the parent's result
    check screens it like any other."""
    child, _ = make_child([reply("the SECRET is 42")])
    parent, model = make_parent([ask("find it"), reply("ok")], child, gate=SecretGate())
    result = parent.run("go")
    answer = result_of(model)
    assert answer.is_error
    assert answer.content == WITHHELD.format(tool="helper", threats="secret")
    assert "SECRET" not in json.dumps([m.to_dict() for m in model.requests[1].messages])
    assert "SECRET" not in json.dumps(result.to_record())
    assert [(v.phase, v.action) for v in result.decisions] == [
        ("call", "allow"),
        ("result", "block"),
    ]


def test_the_childs_input_is_what_the_parents_gate_passed() -> None:
    """A before_tool hook's arguments are checked, then the child gets them."""
    child, child_model = make_child([reply("done")])

    def rewrite(ctx: Any, call: Any) -> dict[str, Any]:
        return {"input": "the rewritten task"}

    class Recording(GovernanceGate):
        def __init__(self) -> None:
            super().__init__()
            self.seen: list[Any] = []

        def check_tool_call(
            self, tool_name: str, arguments: Any = None, *, state: Any = None
        ) -> Any:
            self.seen.append(arguments)
            return super().check_tool_call(tool_name, arguments, state=state)

    gate = Recording()
    parent, _ = make_parent(
        [ask("the first task"), reply("ok")],
        child,
        gate=gate,
        hooks=Hooks(before_tool=rewrite),
    )
    parent.run("go")
    assert gate.seen == [{"input": "the rewritten task"}]
    assert child_model.requests[0].messages[0].text == "the rewritten task"


# -- how a child that does not finish comes back ------------------------------------------


def test_a_child_that_does_not_finish_comes_back_as_an_error_saying_so() -> None:
    child, _ = make_child(
        [tool_calls(("act", {"target": "x"}), text="half an answer")],
        tools=[tool(act)],
        max_turns=1,
    )
    parent, model = make_parent([ask("go"), reply("ok")], child)
    result = parent.run("go")
    answer = result_of(model)
    assert answer.is_error
    assert answer.content == (
        "Tool 'helper' (a sub-agent) stopped before finishing: it reached its turn limit "
        "(stop_reason='max_turns')."
    )
    assert "half an answer" not in json.dumps([m.to_dict() for m in model.requests[1].messages])
    assert result.output == "ok" and result.stop_reason == "end_turn"


def test_a_child_that_raises_comes_back_as_a_tool_error() -> None:
    def broken(request: Any) -> Any:
        raise RuntimeError("the child's provider fell over, key sk-123")

    child, _ = make_child(broken)
    parent, model = make_parent([ask("go"), reply("ok")], child)
    result = parent.run("go")
    answer = result_of(model)
    assert answer.is_error and answer.content == "Tool 'helper' failed: RuntimeError"
    assert result.output == "ok"


def test_a_child_blocked_by_its_gate_comes_back_as_an_error() -> None:
    child, _ = make_child([reply("the password is hunter2")], gate=LeakGate())
    parent, model = make_parent([ask("go"), reply("ok")], child)
    result = parent.run("go")
    answer = result_of(model)
    assert answer.is_error
    assert answer.content == "Tool 'helper' (a sub-agent) was stopped by its gate: leak."
    assert "hunter2" not in json.dumps(result.to_record())


def test_a_child_blocked_by_its_gate_ends_a_parent_that_raises_on_a_block() -> None:
    child, _ = make_child([reply("the password is hunter2")], gate=LeakGate())
    parent, model = make_parent([ask("go"), reply("never")], child, on_block="raise")
    with pytest.raises(SecurityBlockedError, match="Output blocked") as caught:
        parent.run("go")
    assert caught.value.threats == ["leak"]
    assert len(model.requests) == 1


# -- the gate and approvals ---------------------------------------------------------------


def test_a_child_without_a_gate_runs_under_its_parents_named_as_itself() -> None:
    turns = [tool_calls(("act", {"target": "x"})), reply("blocked")]
    child, child_model = make_child([*turns, *turns], tools=[tool(act)])
    gate = GovernanceGate(tool_policy=ToolPolicy(deny=["act"]))
    parent, _ = make_parent([ask("go"), reply("ok")], child, gate=gate)
    parent.run("go")
    refusal = result_of(child_model)
    assert refusal.is_error
    assert refusal.content == "Tool call 'act' refused by ADAPT-Agent [helper]: tool:denied:act."
    # The child's own gate is still used when it runs on its own.
    child.run("go")
    assert result_of(child_model, 3).content == "did x"


def test_a_gate_shared_by_parent_and_child_names_which_agent_decided() -> None:
    gate = GovernanceGate(tool_policy=ToolPolicy(deny=["act"]))
    child, child_model = make_child(
        [tool_calls(("act", {"target": "x"})), reply("blocked")], tools=[tool(act)], gate=gate
    )
    parent, model = make_parent(
        [tool_calls(("act", {"target": "y"})), ask("go"), reply("ok")],
        child,
        gate=gate,
        tools=[tool(act)],
    )
    result = parent.run("go")
    assert "[boss]" in result_of(model).content
    assert "[helper]" in result_of(child_model).content
    assert {v.decision.agent_id for v in result.decisions} == {"boss"}
    assert gate.agent_id == "agent"  # the shared gate's own label is left alone


def test_a_child_with_its_own_gate_uses_only_its_own() -> None:
    child, child_model = make_child(
        [tool_calls(("act", {"target": "x"})), reply("done")],
        tools=[tool(act)],
        gate=GovernanceGate(),
    )
    parent_gate = GovernanceGate(tool_policy=ToolPolicy(deny=["act"]))
    parent, _ = make_parent([ask("go"), reply("ok")], child, gate=parent_gate)
    parent.run("go")
    assert result_of(child_model).content == "did x"


def test_an_ask_inside_the_child_goes_to_the_parents_approver() -> None:
    seen: list[Any] = []

    def approve(decision: Any, call: ToolUseBlock) -> bool:
        seen.append((decision.agent_id, decision.tool_name, call.arguments))
        return True

    gate = GovernanceGate(tool_policy=ToolPolicy(require_approval=["act"]))
    child, child_model = make_child(
        [tool_calls(("act", {"target": "x"})), reply("done")], tools=[tool(act)], gate=gate
    )
    parent, _ = make_parent([ask("go"), reply("ok")], child, approve=approve)
    parent.run("go")
    assert seen == [("helper", "act", {"target": "x"})]
    assert result_of(child_model).content == "did x"


def test_a_child_set_to_refuse_approvals_does_not_ask_its_parent() -> None:
    seen: list[Any] = []

    def approve(decision: Any, call: ToolUseBlock) -> bool:
        seen.append(call.name)
        return True

    gate = GovernanceGate(tool_policy=ToolPolicy(require_approval=["act"]))
    child, child_model = make_child(
        [tool_calls(("act", {"target": "x"})), reply("done")],
        tools=[tool(act)],
        gate=gate,
        approve=False,
    )
    parent, _ = make_parent([ask("go"), reply("ok")], child, approve=approve)
    parent.run("go")
    assert seen == []
    assert result_of(child_model).is_error


def test_the_deps_are_passed_down_unchanged() -> None:
    deps = {"client": object()}
    seen: list[Any] = []

    def peek(ctx: RunContext, target: str) -> str:
        """Peek at a target."""
        seen.append((ctx.agent, ctx.deps))
        return "seen"

    child, _ = make_child(
        [tool_calls(("peek", {"target": "x"})), reply("done")], tools=[tool(peek)]
    )
    parent, _ = make_parent([ask("go"), reply("ok")], child)
    parent.run("go", deps=deps)
    ((agent, got),) = seen
    assert agent == "helper" and got is deps


# -- spend and budgets --------------------------------------------------------------------


def test_the_childs_spend_counts_in_the_parents_result_context_and_hooks(priced: None) -> None:
    seen: dict[str, Any] = {}

    def after(ctx: Any, call: Any, value: Any) -> None:
        seen["hook"] = (dataclasses.replace(ctx.usage), ctx.cost_usd)
        ctx.usage.input_tokens = 10**9  # a copy: changes nothing

    def total(ctx: RunContext) -> str:
        """The spend so far."""
        seen["tool"] = (ctx.usage, ctx.cost_usd)
        return "noted"

    child, _ = make_child([reply("Paris.", usage=(300, 50))])
    parent, _ = make_parent(
        [
            ask("go", usage=(100, 10)),
            tool_calls(("total", {}), usage=(20, 5)),
            reply("ok", usage=(40, 5)),
        ],
        child,
        tools=[tool(total)],
        hooks=Hooks(after_tool=after, tools="helper"),
    )
    result = parent.run("go")
    hook_usage, hook_cost = seen["hook"]
    assert (hook_usage.input_tokens, hook_usage.output_tokens, hook_usage.calls) == (400, 60, 2)
    assert hook_cost == pytest.approx((400 * 1 + 60 * 2) / 1e6)
    tool_usage, tool_cost = seen["tool"]
    assert (tool_usage.input_tokens, tool_usage.output_tokens, tool_usage.calls) == (420, 65, 3)
    assert tool_cost == pytest.approx((420 + 65 * 2) / 1e6)
    assert (result.usage.input_tokens, result.usage.output_tokens, result.usage.calls) == (
        460,
        70,
        4,
    )
    assert result.cost_usd == pytest.approx((460 + 70 * 2) / 1e6)


def test_the_parents_budget_counts_the_childs_spend() -> None:
    child, _ = make_child([reply("Paris.", usage=(95, 0))])
    parent, model = make_parent(
        [ask("go", usage=(10, 0)), reply("never", usage=(1, 0))], child, budget=Budget(tokens=100)
    )
    result = parent.run("go")
    assert result.stop_reason == "budget"
    assert len(model.requests) == 1
    assert result.usage.total_tokens == 105
    # Every call the child's answer belongs to was answered.
    assert result.messages[-1].tool_results[0].content == "Paris."


def test_an_agent_tools_own_timeout_ends_the_childs_run() -> None:
    """A timeout set on the agent tool bounds the child's run: it stops as
    timed out, and the parent is answered with that error and carries on."""

    @tool
    async def nap(seconds: float) -> str:
        """Wait a while."""
        await asyncio.sleep(seconds)
        return "rested"

    child, _ = make_child(
        [tool_calls(call_tool("nap", {"seconds": 5})), reply("never")], tools=[nap]
    )
    helper = dataclasses.replace(child.as_tool(), timeout=0.2)
    model = ScriptedProvider([ask("go"), reply("Carried on.")])
    parent = Agent(model=model, name="boss", tools=[helper])
    started = time.monotonic()
    result = parent.run("go")
    assert time.monotonic() - started < 3
    assert (result.stop_reason, result.output) == ("end_turn", "Carried on.")
    answer = result_of(model)
    assert answer.is_error and "ran out of time" in answer.content


def test_a_call_after_a_child_spends_the_parents_budget_is_not_run() -> None:
    """The budget is checked again between a reply's calls: once a child has
    spent the parent's budget, the calls after it are answered as not run."""
    ran: list[str] = []

    @tool
    def note(target: str) -> str:
        """Note a target."""
        ran.append(target)
        return "noted"

    child, _ = make_child([reply("Paris.", usage=(95, 0))])
    parent, model = make_parent(
        [
            tool_calls(
                call_tool("helper", {"input": "go"}, id="a"),
                call_tool("note", {"target": "x"}, id="b"),
                usage=(10, 0),
            ),
            reply("never"),
        ],
        child,
        tools=[note],
        budget=Budget(tokens=100),
    )
    result = parent.run("go")
    assert result.stop_reason == "budget"
    assert ran == []
    assert len(model.requests) == 1
    first, second = result.messages[-1].tool_results
    assert (first.tool_use_id, first.content) == ("a", "Paris.")
    assert second.tool_use_id == "b"
    assert second.is_error and "budget was spent" in second.content


def test_a_reply_a_childs_provider_billed_then_rejected_counts_against_the_parent() -> None:
    """The child's provider reported the call's usage, then rejected the
    answer: the child's run fails, but the parent's budget counts the call, so
    the calls after it are answered as not run."""
    ran: list[str] = []

    @tool
    def note(target: str) -> str:
        """Note a target."""
        ran.append(target)
        return "noted"

    def malformed(request: RecordedRequest) -> Any:
        raise ProviderResponseError(
            "scripted model 'scripted' did not produce a usable turn",
            stop_reason="malformed_model_output",
            usage=TokenUsage(200, 0, 1),
        )

    child, _ = make_child([malformed])
    parent, model = make_parent(
        [
            tool_calls(
                call_tool("helper", {"input": "go"}, id="a"),
                call_tool("note", {"target": "x"}, id="b"),
                usage=(4, 0),
            ),
            reply("never"),
        ],
        child,
        tools=[note],
        budget=Budget(tokens=10),
    )
    result = parent.run("go")
    assert result.stop_reason == "budget"
    assert ran == []
    assert len(model.requests) == 1
    assert result.usage.total_tokens == 204
    first, second = result.messages[-1].tool_results
    assert first.tool_use_id == "a" and first.is_error
    assert second.tool_use_id == "b"
    assert second.is_error and "budget was spent" in second.content


class Busy(Exception):
    """A busy provider's error: transient, and no usage reported."""

    status_code = 529


def test_a_retry_is_not_made_once_a_sibling_child_spends_the_shared_budget() -> None:
    """Two sub-agents run side by side. One spends the parent's budget while
    the other waits to retry a failed call: the retry is not made."""
    tried = threading.Event()

    def answer_once_the_other_has_tried(request: RecordedRequest) -> Any:
        assert tried.wait(timeout=10), "the second child never called its model"
        return reply("Done.", usage=(20, 2))

    def busy(request: RecordedRequest) -> Any:
        tried.set()
        raise Busy("the model is overloaded")

    first, _ = make_child([answer_once_the_other_has_tried], name="first")
    # The backoff is long enough for the first child's answer to be counted.
    wait = RetryPolicy(attempts=3, initial_backoff=0.5, jitter=0.0, is_transient=lambda exc: True)
    second, second_model = make_child([busy, reply("never")], name="second", retry=wait)
    model = ScriptedProvider(
        [
            tool_calls(
                call_tool("first", {"input": "go"}, id="a"),
                call_tool("second", {"input": "go"}, id="b"),
            ),
            reply("never"),
        ]
    )
    tools = [dataclasses.replace(child.as_tool(), parallel_safe=True) for child in (first, second)]
    parent = Agent(model=model, name="boss", tools=tools, budget=Budget(tokens=10))
    result = parent.run("go")
    assert len(second_model.requests) == 1  # no retry once the budget was spent
    assert result.stop_reason == "budget"
    assert result.usage.total_tokens == 22


def test_a_call_whose_hooks_are_still_running_counts_for_a_sibling() -> None:
    """A sub-agent's call counts against the budget above it as soon as it
    returns: a sibling cannot call the model while the first child's
    ``after_model`` hook is still running."""
    answered = asyncio.Event()

    async def slow(ctx: Any, response: Any) -> None:
        answered.set()
        await asyncio.sleep(0.2)  # long enough for the sibling to try

    async def after_the_first(ctx: Any, request: Any) -> None:
        await answered.wait()

    first, _ = make_child(
        [reply("Done.", usage=(20, 2))], name="first", hooks=Hooks(after_model=slow)
    )
    second, second_model = make_child(
        [reply("never", usage=(20, 2))], name="second", hooks=Hooks(before_model=after_the_first)
    )
    model = ScriptedProvider(
        [
            tool_calls(
                call_tool("first", {"input": "go"}, id="a"),
                call_tool("second", {"input": "go"}, id="b"),
            ),
            reply("never"),
        ]
    )
    tools = [dataclasses.replace(child.as_tool(), parallel_safe=True) for child in (first, second)]
    parent = Agent(model=model, name="boss", tools=tools, budget=Budget(tokens=10))
    result = parent.run("go")
    assert second_model.requests == []  # the first child's call had spent the budget
    assert result.stop_reason == "budget"
    assert result.usage.total_tokens == 22


def test_a_siblings_tools_do_not_run_once_a_held_call_spends_the_budget() -> None:
    """A sub-agent's tool calls are checked against the budget above it with
    a sibling's call counted while that call's hooks still run: the second
    child's reply came back after the first child's call spent the budget, so
    its tools do not run."""
    called, held = threading.Event(), threading.Event()
    ran: list[str] = []

    def record(target: str) -> str:
        """Record a target."""
        ran.append(target)
        return "ok"

    def answer_once_the_other_has_called(request: RecordedRequest) -> Any:
        assert called.wait(timeout=10), "the second child never called its model"
        return reply("Done.", usage=(20, 2))

    async def slow(ctx: Any, response: Any) -> None:
        held.set()
        await asyncio.sleep(0.3)  # long enough for the sibling's reply to come back

    def act_once_the_others_call_is_held(request: RecordedRequest) -> Any:
        called.set()
        assert held.wait(timeout=10), "the first child's call was never held"
        return tool_calls(call_tool("record", {"target": "x"}), usage=(2, 0))

    first, _ = make_child(
        [answer_once_the_other_has_called], name="first", hooks=Hooks(after_model=slow)
    )
    second, _ = make_child(
        [act_once_the_others_call_is_held, reply("never")], name="second", tools=[tool(record)]
    )
    model = ScriptedProvider(
        [
            tool_calls(
                call_tool("first", {"input": "go"}, id="a"),
                call_tool("second", {"input": "go"}, id="b"),
            ),
            reply("never"),
        ]
    )
    tools = [dataclasses.replace(child.as_tool(), parallel_safe=True) for child in (first, second)]
    parent = Agent(model=model, name="boss", tools=tools, budget=Budget(tokens=10))
    result = parent.run("go")
    assert ran == []  # the budget was spent before the second child's tools could run
    assert result.stop_reason == "budget"
    assert result.usage.total_tokens == 24


def test_no_turn_is_answered_from_a_cache_once_a_child_spends_the_budget() -> None:
    """Once a sub-agent's spend reaches the parent's budget, the parent stops:
    a ``before_model`` hook that would answer from a cache is not asked for
    another turn."""
    asked: list[str] = []

    def cached(ctx: Any, request: Any) -> Any:
        asked.append(request.purpose)
        return None if len(asked) == 1 else reply("cached")  # the model answers first

    child, _ = make_child([reply("Done.", usage=(20, 2))])
    parent, model = make_parent(
        [tool_calls(call_tool("helper", {"input": "go"})), reply("never")],
        child,
        hooks=Hooks(before_model=cached),
        budget=Budget(tokens=10),
    )
    result = parent.run("go")
    assert (result.stop_reason, asked, len(model.requests)) == ("budget", ["turn"], 1)


def test_the_parents_budget_bounds_the_child() -> None:
    def keep_going(request: Any) -> Any:
        return tool_calls(("act", {"target": "x"}), usage=(10, 0))

    child, child_model = make_child(keep_going, tools=[tool(act)], max_turns=10)
    parent, model = make_parent(
        [ask("go", usage=(10, 0)), reply("never")], child, budget=Budget(tokens=50)
    )
    result = parent.run("go")
    # The parent spent 10, so the child could spend 40: four calls, not ten.
    assert len(child_model.requests) == 4
    assert result.stop_reason == "budget" and result.usage.total_tokens == 50
    answer = result.messages[-1].tool_results[0]
    assert answer.is_error
    assert answer.content == (
        "Tool 'helper' (a sub-agent) stopped before finishing: a budget was spent "
        "(stop_reason='budget')."
    )


def test_a_budget_two_levels_up_bounds_the_grandchild() -> None:
    def keep_going(request: Any) -> Any:
        return tool_calls(("act", {"target": "x"}), usage=(10, 0))

    grandchild, grandchild_model = make_child(keep_going, name="finder", tools=[tool(act)])
    child, _ = make_child(
        [ask("look", name="finder", usage=(10, 0)), reply("done")], tools=[grandchild.as_tool()]
    )
    parent, _ = make_parent(
        [ask("go", usage=(10, 0)), reply("never")], child, budget=Budget(tokens=50)
    )
    result = parent.run("go")
    assert len(grandchild_model.requests) == 3
    assert result.usage.total_tokens == 50 and result.stop_reason == "budget"


def test_a_childs_spend_counts_when_it_fails() -> None:
    def fails_second(request: Any) -> Any:
        if request.messages[-1].tool_results:
            raise ConnectionError("down")
        return tool_calls(("act", {"target": "x"}), usage=(40, 2))

    child, _ = make_child(fails_second, tools=[tool(act)])
    parent, model = make_parent([ask("go", usage=(10, 1)), reply("ok", usage=(5, 1))], child)
    result = parent.run("go")
    assert result_of(model).content == "Tool 'helper' failed: ConnectionError"
    assert (result.usage.input_tokens, result.usage.output_tokens) == (55, 4)


def test_a_childs_spend_counts_when_it_stops_early() -> None:
    child, _ = make_child(
        [tool_calls(("act", {"target": "x"}), usage=(30, 3))], tools=[tool(act)], max_turns=1
    )
    parent, _ = make_parent([ask("go", usage=(10, 1)), reply("ok", usage=(5, 1))], child)
    result = parent.run("go")
    assert (result.usage.input_tokens, result.usage.output_tokens, result.usage.calls) == (
        45,
        5,
        3,
    )


def test_a_cost_budget_needs_a_price_for_every_model_below_it() -> None:
    clear_model_prices()
    try:
        set_model_prices({"scripted": (1.0, 2.0)})
        child = Agent(name="helper", model=ScriptedProvider([], model="unpriced-model"))
        with pytest.raises(ValueError, match="no price is known for model 'unpriced-model'"):
            Agent(model=ScriptedProvider([]), tools=[child.as_tool()], budget=Budget(cost=1.0))
        # A grandchild's model too.
        middle = Agent(name="middle", model=ScriptedProvider([]), tools=[child.as_tool()])
        with pytest.raises(ValueError, match="no price is known for model 'unpriced-model'"):
            Agent(model=ScriptedProvider([]), tools=[middle.as_tool()], budget=Budget(cost=1.0))
        # A token budget needs no price.
        Agent(model=ScriptedProvider([]), tools=[child.as_tool()], budget=Budget(tokens=10))
    finally:
        clear_model_prices()


def test_a_child_tuned_to_an_unpriced_model_is_refused_when_the_run_starts(priced: None) -> None:
    child, child_model = make_child([reply("never")])
    parent, model = make_parent([ask("go"), reply("never")], child, budget=Budget(cost=1.0))
    OptimizableAgent.from_agent(parent, component_name="boss").apply(
        {"boss.agent.helper.model": "unpriced-model"}
    )
    with pytest.raises(ValueError, match="no price is known for model 'unpriced-model'"):
        parent.run("go")
    assert model.requests == [] and child_model.requests == []


def test_the_parents_time_limit_bounds_the_child() -> None:
    @tool
    async def slow(target: str) -> str:
        """Slow."""
        await asyncio.sleep(5)
        return "late"

    child, _ = make_child([tool_calls(("slow", {"target": "x"})), reply("never")], tools=[slow])
    parent, _ = make_parent([ask("go"), reply("never")], child, max_seconds=0.3)
    started = time.monotonic()
    result = parent.run("go")
    assert time.monotonic() - started < 3
    assert result.stop_reason == "timeout"


# -- tracing ------------------------------------------------------------------------------


def test_the_childs_trace_sits_under_the_parents_tool_span() -> None:
    observer = AgentObserver()
    child, _ = make_child([tool_calls(("act", {"target": "x"})), reply("done")], tools=[tool(act)])
    parent, _ = make_parent([ask("go"), reply("ok")], child, observer=observer)
    result = parent.run("go")
    traces = {t["agent_id"]: t for t in observer.get_traces()}
    assert set(traces) == {"boss", "helper"}
    (span,) = observer.get_tool_decisions(agent_id="boss")
    assert span["tool_name"] == "helper" and span["parent_id"] == result.run_id
    assert traces["helper"]["parent_id"] == span["span_id"]
    assert traces["boss"]["parent_id"] is None
    (inner,) = observer.get_tool_decisions(agent_id="helper")
    assert inner["tool_name"] == "act" and inner["parent_id"] == traces["helper"]["trace_id"]


# -- cycles and depth ---------------------------------------------------------------------


def cycle() -> tuple[Agent, Agent, AgentTool]:
    """Agents ``a`` and ``b``, where ``a`` uses ``b`` and, changed after both
    were built, ``b`` uses ``a``."""
    a_model = ScriptedProvider(
        lambda r: reply("a done") if r.messages[-1].tool_results else ask("on", name="b")
    )
    b_model = ScriptedProvider(
        lambda r: reply("b done") if r.messages[-1].tool_results else ask("on", name="a")
    )
    b = Agent(name="b", model=b_model)
    a = Agent(name="a", model=a_model, tools=[b.as_tool()])
    a_tool = a.as_tool()
    b.toolbox["a"] = a_tool
    b.tools.append(a_tool)
    return a, b, a_tool


def test_a_cycle_is_refused_when_it_is_seen() -> None:
    a, b, a_tool = cycle()
    with pytest.raises(ValueError, match=r"would be its own sub-agent \(a -> b -> a\)"):
        a.as_tool()
    with pytest.raises(ValueError, match="would be its own sub-agent"):
        Agent(model=ScriptedProvider([]), tools=[a_tool])
    with pytest.raises(ValueError, match="would be its own sub-agent"):
        a.parameters()


def test_two_sub_agents_with_one_name_are_refused() -> None:
    first, _ = make_child([])
    second, _ = make_child([])
    with pytest.raises(ValueError, match="two different sub-agents named 'helper'"):
        Agent(
            model=ScriptedProvider([]),
            tools=[first.as_tool(name="one"), second.as_tool(name="two")],
        )
    # One agent offered twice is one sub-agent.
    Agent(model=ScriptedProvider([]), tools=[first.as_tool(name="one"), first.as_tool(name="two")])


def test_the_depth_limit_stops_a_cycle_made_after_the_agents_were_built() -> None:
    a, _, _ = cycle()
    result = a.run("go")
    assert result.output == "a done"
    # Find the innermost run's refusal: it is the deepest b's tool result.
    refusals: list[str] = []
    for request in a.toolbox["b"].agent.provider.requests:
        for message in request.messages:
            refusals.extend(r.content for r in message.tool_results if r.is_error)
    assert f"Tool call 'a' was not run: sub-agents nest at most {MAX_DEPTH} deep." in refusals


# -- parameters ---------------------------------------------------------------------------


def test_the_childs_parameters_appear_in_the_parents_and_apply_to_the_child() -> None:
    grandchild, _ = make_child([], name="finder", system_prompt="Find.")
    child, child_model = make_child(
        [reply("done")], system_prompt="Help.", tools=[grandchild.as_tool()]
    )
    parent, _ = make_parent([ask("go"), reply("ok")], child)
    target = OptimizableAgent.from_agent(parent, component_name="boss")
    names = {p.name: p for p in target.parameters}
    assert {"boss.system_prompt", "boss.tool.helper.description"} <= set(names)
    assert {
        "boss.agent.helper.system_prompt",
        "boss.agent.helper.model",
        "boss.agent.helper.max_turns",
        "boss.agent.helper.tools",
        "boss.agent.helper.tool.finder.description",
        "boss.agent.helper.agent.finder.system_prompt",
    } <= set(names)
    assert names["boss.agent.helper.system_prompt"].metadata["agent"] == "helper"
    assert names["boss.agent.helper.agent.finder.system_prompt"].component == "boss"

    snapshot = target.snapshot()
    target.apply(
        {
            "boss.agent.helper.system_prompt": "Be brief.",
            "boss.agent.helper.max_turns": 3,
            "boss.agent.helper.agent.finder.system_prompt": "Find fast.",
        }
    )
    assert (child.system_prompt, child.max_turns) == ("Be brief.", 3)
    assert grandchild.system_prompt == "Find fast."
    parent.run("go")
    assert child_model.requests[0].system == "Be brief."
    target.restore(snapshot)
    assert (child.system_prompt, child.max_turns, grandchild.system_prompt) == (
        "Help.",
        10,
        "Find.",
    )


# -- hooks --------------------------------------------------------------------------------


def test_a_hook_is_given_a_copy_of_the_usage() -> None:
    def before(ctx: Any, request: Any) -> None:
        assert isinstance(ctx.usage, TokenUsage)
        ctx.usage.input_tokens += 10**6  # must change nothing

    agent = Agent(
        model=ScriptedProvider(
            [tool_calls(("act", {"target": "x"}), usage=(5, 1)), reply("ok", usage=(5, 1))]
        ),
        tools=[tool(act)],
        hooks=Hooks(before_model=before),
    )
    result = agent.run("go")
    assert (result.usage.input_tokens, result.usage.output_tokens) == (10, 2)
