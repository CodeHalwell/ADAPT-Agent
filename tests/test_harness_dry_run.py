"""Dry runs: ``agent.run(..., dry_run=True)`` runs the model and the gate, but no
tool that changes anything. Offline: every model is a ScriptedProvider."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from adapt_agent.core import GovernanceGate, PolicyEnforcer, ToolPolicy
from adapt_agent.exceptions import SecurityBlockedError
from adapt_agent.harness import (
    DEFER,
    Agent,
    ContextProvider,
    Hooks,
    Memory,
    MemoryStore,
    RunContext,
    RunFinished,
    RunLog,
    RunResult,
    ScriptedProvider,
    ToolFinished,
    ToolStarted,
    tool,
)
from adapt_agent.harness.testing import call_tool, reply, tool_calls
from adapt_agent.harness.tools import ToolDefinitionError
from adapt_agent.observability import AgentObserver
from adapt_agent.optimization import evaluate_agent, tool_called


class Shop:
    """A shop's tools, noting each one that runs."""

    def __init__(self) -> None:
        self.ran: list[str] = []

        @tool(read_only=True)
        def lookup(order_id: str) -> str:
            """The status of an order."""
            self.ran.append("lookup")
            return f"order {order_id} is lost"

        @tool
        def refund(order_id: str) -> str:
            """Refund an order."""
            self.ran.append("refund")
            return "refunded"

        @tool(untrusted=True)
        def web(url: str) -> str:
            """Read a web page."""
            self.ran.append("web")
            return "a page"

        @tool(deferred=True, read_only=True)
        def ask_warehouse(order_id: str) -> str:
            """Ask the warehouse to check a parcel."""
            raise AssertionError("a deferred tool is never called")

        self.lookup, self.refund, self.web, self.ask_warehouse = lookup, refund, web, ask_warehouse
        self.tools = [lookup, refund, web, ask_warehouse]


def desk(shop: Shop, *turns: Any, **options: Any) -> Agent:
    return Agent(name="desk", model=ScriptedProvider([*turns]), tools=shop.tools, **options)


def results_shown(result: RunResult) -> list[str]:
    return [block.content for m in result.messages for block in m.tool_results]


def test_a_dry_run_runs_only_read_only_tools_and_lists_the_rest() -> None:
    shop = Shop()
    agent = desk(
        shop,
        tool_calls(
            call_tool("lookup", {"order_id": "7"}, id="a"),
            call_tool("refund", {"order_id": "7"}, id="b"),
        ),
        reply("I would refund it."),
    )
    result = agent.run("Refund order 7", dry_run=True)

    assert shop.ran == ["lookup"]
    assert result.dry_run and result.stop_reason == "end_turn"
    (planned,) = result.planned
    assert (planned.id, planned.name, planned.kind) == ("b", "refund", "allowed")
    assert planned.arguments == {"order_id": "7"} and planned.reason is None
    looked_up, not_run = results_shown(result)
    assert looked_up == "order 7 is lost"
    assert not_run.startswith("Dry run: 'refund' was not run.") and "do not invent" in not_run
    assert [c.name for c in result.trajectory.tool_calls] == ["lookup", "refund"]


def test_an_ordinary_run_is_not_a_dry_run() -> None:
    shop = Shop()
    result = desk(shop, tool_calls(("refund", {"order_id": "7"})), reply("Done.")).run("Refund 7")
    assert shop.ran == ["refund"]
    assert not result.dry_run and result.planned == ()
    assert "dry_run" not in result.to_record() and "planned" not in result.to_record()


@pytest.mark.parametrize("approve", [DEFER, lambda decision, call: pytest.fail("asked a person")])
def test_a_call_that_needs_approval_is_listed_and_nobody_is_asked(approve: Any) -> None:
    shop = Shop()
    agent = desk(
        shop,
        tool_calls(("refund", {"order_id": "7"})),
        reply("It needs approval."),
        gate=GovernanceGate(tool_policy=ToolPolicy(require_approval=["refund"])),
        approve=approve,
    )
    result = agent.run("Refund order 7", dry_run=True)
    assert shop.ran == [] and result.stop_reason == "end_turn"
    (planned,) = result.planned
    assert planned.kind == "approval" and planned.threats == ("tool:approval:refund",)
    assert planned.reason and result.blocked == []
    assert "a person's approval" in results_shown(result)[0]


def test_a_call_the_gate_would_refuse_is_refused_as_in_a_real_run() -> None:
    shop = Shop()
    gate = GovernanceGate(tool_policy=ToolPolicy(deny=["web"], require_approval=["refund"]))
    turns = tool_calls(("web", {"url": "x"}), ("refund", {"order_id": "7"})), reply("No.")
    dry = desk(shop, *turns, gate=gate).run("Go", dry_run=True)
    real = desk(shop, *turns, gate=gate).run("Go")
    # With no approver, an ask is refused too: nothing is planned that a real run would not do.
    assert dry.planned == () and shop.ran == []
    assert [v.tool_name for v in dry.blocked] == ["web", "refund"]
    assert results_shown(dry) == results_shown(real)


def test_on_block_raise_still_raises_in_a_dry_run() -> None:
    shop = Shop()
    gate = GovernanceGate(tool_policy=ToolPolicy(deny=["refund"]))
    agent = desk(shop, tool_calls(("refund", {"order_id": "7"})), gate=gate, on_block="raise")
    with pytest.raises(SecurityBlockedError):
        agent.run("Refund order 7", dry_run=True)


def test_a_deferred_tool_is_listed_and_does_not_pause_the_run() -> None:
    shop = Shop()
    agent = desk(shop, tool_calls(("ask_warehouse", {"order_id": "7"})), reply("I'd ask."))
    result = agent.run("Where is it?", dry_run=True)
    assert result.stop_reason == "end_turn" and result.pending == ()
    assert [p.kind for p in result.planned] == ["deferred"]
    assert "a result from elsewhere" in results_shown(result)[0]


def test_invalid_arguments_and_unknown_tools_are_not_planned() -> None:
    shop = Shop()
    agent = desk(shop, tool_calls(("refund", {"nope": 1}), ("missing", {})), reply("Oh."))
    assert agent.run("Go", dry_run=True).planned == ()


def test_an_untrusted_call_taints_the_checks_that_follow_it() -> None:
    shop = Shop()
    enforcer = PolicyEnforcer()
    enforcer.add_rule(
        "no_refunds_once_tainted",
        "No refund once the run has read untrusted content",
        "tool['name'] == 'refund' and state['tainted']",
        action="block",
    )
    agent = desk(
        shop,
        tool_calls(("web", {"url": "x"})),
        tool_calls(("refund", {"order_id": "7"})),
        reply("Refused."),
        gate=GovernanceGate(policy_enforcer=enforcer),
    )
    result = agent.run("Read x, then refund 7", dry_run=True)
    assert [p.name for p in result.planned] == ["web"]
    assert [v.tool_name for v in result.blocked] == ["refund"]
    assert result.taint_sources == ("web",)


def test_a_sub_agents_run_is_dry_too_and_its_calls_are_listed_with_their_path() -> None:
    shop = Shop()
    clerk = Agent(
        name="clerk",
        model=ScriptedProvider(
            [tool_calls(call_tool("refund", {"order_id": "7"}, id="inner")), reply("Would refund.")]
        ),
        tools=[shop.refund],
    )
    boss = Agent(
        name="boss",
        model=ScriptedProvider(
            [tool_calls(call_tool("clerk", {"input": "Refund 7"}, id="outer")), reply("OK.")]
        ),
        tools=[clerk.as_tool()],
    )
    result = boss.run("Refund order 7", dry_run=True)
    assert shop.ran == [] and results_shown(result) == ["Would refund."]
    (planned,) = result.planned
    assert (planned.name, planned.path, planned.key) == ("refund", ("outer",), "outer/inner")


def test_tool_hooks_run_only_for_a_tool_that_runs() -> None:
    shop, seen = Shop(), []
    hooks = Hooks(
        before_tool=lambda ctx, call: seen.append(("before", call.name, ctx.dry_run)),
        after_tool=lambda ctx, call, value: seen.append(("after", call.name, ctx.dry_run)),
    )
    turns = tool_calls(("lookup", {"order_id": "7"}), ("refund", {"order_id": "7"})), reply("x")
    desk(shop, *turns, hooks=[hooks]).run("Go", dry_run=True)
    assert seen == [
        ("before", "lookup", True),
        ("after", "lookup", True),
        ("before", "refund", True),
    ]


def test_the_planned_arguments_are_those_the_gate_passed() -> None:
    shop = Shop()
    hooks = Hooks(
        before_tool=lambda ctx, call: {"order_id": "8"} if call.name == "refund" else None
    )
    agent = desk(shop, tool_calls(("refund", {"order_id": "7"})), reply("x"), hooks=[hooks])
    result = agent.run("Refund 7", dry_run=True)
    assert result.planned[0].arguments == {"order_id": "8"}


@pytest.mark.parametrize(("options", "kind"), [({}, "allowed"), ({"deferred": True}, "deferred")])
def test_the_planned_arguments_include_the_defaults(options: dict[str, Any], kind: str) -> None:
    @tool(**options)
    def pay(order_id: str, amount: float = 100.0) -> str:
        """Pay for an order."""
        raise AssertionError("not in a dry run")

    for approve, listed in ((None, kind), (True, "approval")):
        policy = ToolPolicy(require_approval=["pay"] if approve else [])
        agent = Agent(
            model=ScriptedProvider([tool_calls(("pay", {"order_id": "7"})), reply("x")]),
            tools=[pay],
            gate=GovernanceGate(tool_policy=policy),
            approve=approve,
        )
        (planned,) = agent.run("Pay", dry_run=True).planned
        assert (planned.kind, planned.arguments) == (listed, {"order_id": "7", "amount": 100.0})


def test_instructions_providers_and_read_only_tools_can_see_it_is_a_dry_run() -> None:
    seen: dict[str, bool] = {}

    class Notes(ContextProvider):
        name = "notes"

        def before_run(self, ctx: RunContext[Any]) -> None:
            seen["provider"] = ctx.dry_run

    @tool(read_only=True)
    def look(ctx: RunContext[Any]) -> str:
        """Look."""
        seen["tool"] = ctx.dry_run
        return "seen"

    def instructions(ctx: RunContext[Any]) -> str:
        seen["instructions"] = ctx.dry_run
        return "Be brief."

    def build() -> Agent:
        return Agent(
            model=ScriptedProvider([tool_calls(("look", {})), reply("x")]),
            tools=[look],
            instructions=instructions,
            context_providers=[Notes()],
        )

    build().run("Go", dry_run=True)
    assert seen == {"provider": True, "tool": True, "instructions": True}
    build().run("Go")
    assert seen == {"provider": False, "tool": False, "instructions": False}


def test_a_dry_run_leaves_the_log_the_checkpoints_and_the_memory_alone(tmp_path: Path) -> None:
    shop, checkpoints, notes = Shop(), MemoryStore(), MemoryStore()
    log = tmp_path / "runs.jsonl"
    agent = Agent(
        model=ScriptedProvider(
            [
                tool_calls(("remember", {"text": "Order 7 is lost"})),
                tool_calls(("recall", {"query": ""})),
                reply("Noted."),
            ]
        ),
        tools=shop.tools,
        context_providers=[Memory(store=notes, scope="me")],
        run_log=RunLog(log),
        checkpoints=checkpoints,
    )
    result = agent.run("Remember this", dry_run=True)
    assert [p.name for p in result.planned] == ["remember"]
    assert notes.keys() == checkpoints.keys() == [] and not log.exists()


def test_a_streamed_dry_run_needs_no_store_and_starts_nothing_it_does_not_run() -> None:
    shop = Shop()
    agent = desk(
        shop,
        tool_calls(("lookup", {"order_id": "7"}), ("refund", {"order_id": "7"})),
        reply("Done."),
        gate=GovernanceGate(tool_policy=ToolPolicy(require_approval=["refund"])),
        approve=DEFER,
    )

    async def collect() -> list[Any]:
        return [event async for event in agent.astream("Refund 7", dry_run=True)]

    events = asyncio.run(collect())
    assert [e.call.name for e in events if isinstance(e, ToolStarted)] == ["lookup"]
    finished = [e for e in events if isinstance(e, ToolFinished)]
    assert [e.call.name for e in finished] == ["lookup", "refund"]
    assert finished[1].call.arguments == {"order_id": "7"}
    assert isinstance(events[-1], RunFinished)
    assert [p.kind for p in events[-1].result.planned] == ["approval"]
    with pytest.raises(ValueError, match="checkpoint store"):
        agent.astream("Refund 7")


def test_arun_takes_dry_run_and_the_record_and_the_trace_say_so() -> None:
    shop, observer = Shop(), AgentObserver()
    agent = desk(shop, tool_calls(("refund", {"order_id": "7"})), reply("Done."), observer=observer)
    result = asyncio.run(agent.arun("Refund 7", dry_run=True))
    record = result.to_record()
    assert record["dry_run"] is True
    assert [(p["name"], p["kind"]) for p in record["planned"]] == [("refund", "allowed")]
    (trace,) = observer.get_traces()
    assert trace["metadata"]["dry_run"] is True


def test_a_dry_run_can_be_scored_on_the_tools_it_chose() -> None:
    shop = Shop()
    agent = desk(shop, tool_calls(("refund", {"order_id": "7"})), reply("Done."))
    report = evaluate_agent(
        lambda question: agent.run(question, dry_run=True),
        [{"input": "Refund order 7", "expected": ""}],
        metrics=[tool_called("refund")],
    )
    assert report.score == 1.0 and shop.ran == []


def test_read_only_must_be_a_bool() -> None:
    with pytest.raises(ToolDefinitionError, match="read_only must be True or False"):

        @tool(read_only="yes")  # type: ignore[arg-type]
        def look() -> str:
            """Look."""
            return ""
