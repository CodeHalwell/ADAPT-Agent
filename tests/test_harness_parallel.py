"""Concurrent tool calls: consecutive ``parallel_safe`` calls run together.

The tools overlap; the checks do not. Each call's hooks, validation, gate
check and approval wait for the call before it, results and verdicts come
back in call order, and a raised block stops the group. The invariants over
random scripts (with two parallel-safe tools) are in
``test_harness_properties.py``, and the checks the mutation check relies on
-- a rule counting calls counts every call in a group, and a failure stops
the group -- are in ``test_harness.py``.
"""

from __future__ import annotations

import asyncio
import threading
import time
from typing import Any

import pytest

from adapt_agent.core import GovernanceGate, PolicyEnforcer, ToolPolicy
from adapt_agent.core.messages import ModelResponse, ToolUseBlock
from adapt_agent.exceptions import SecurityBlockedError
from adapt_agent.harness import Agent, ScriptedProvider, tool
from adapt_agent.harness.testing import reply, tool_calls
from adapt_agent.observability import AgentObserver


class Overlap:
    """Tools that record how many of them are running at once."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.running = 0
        self.most = 0
        self.order: list[str] = []

    def enter(self, label: str) -> None:
        with self.lock:
            self.running += 1
            self.most = max(self.most, self.running)
            self.order.append(f"start {label}")

    def leave(self, label: str) -> None:
        with self.lock:
            self.running -= 1
            self.order.append(f"end {label}")

    def tools(self, pause: float = 0.05) -> list[Any]:
        @tool(parallel_safe=True)
        def read(key: str) -> str:
            """Read a key."""
            self.enter(f"read {key}")
            time.sleep(pause)
            self.leave(f"read {key}")
            return f"value of {key}"

        @tool
        def write(key: str) -> str:
            """Write a key."""
            self.enter(f"write {key}")
            time.sleep(pause)
            self.leave(f"write {key}")
            return f"wrote {key}"

        return [read, write]


def make_agent(script: Any, **kw: Any) -> tuple[Agent, ScriptedProvider]:
    model = ScriptedProvider(script)
    return Agent(model=model, **kw), model


def reads(*keys: str) -> Any:
    return tool_calls(*(("read", {"key": k}) for k in keys))


def test_parallel_safe_calls_run_at_the_same_time() -> None:
    barrier = threading.Barrier(3, timeout=5)

    @tool(parallel_safe=True)
    def read(key: str) -> str:
        """Read a key."""
        barrier.wait()  # passes only if all three are running at once
        return f"value of {key}"

    agent, model = make_agent([reads("a", "b", "c"), reply("done")], tools=[read])
    result = agent.run("go")
    answers = model.requests[1].messages[-1].tool_results
    assert [a.content for a in answers] == ["value of a", "value of b", "value of c"]
    assert not any(a.is_error for a in answers)
    assert result.trajectory.tool_names == ["read", "read", "read"]


def test_a_tool_that_is_not_parallel_safe_runs_alone() -> None:
    overlap = Overlap()
    agent, model = make_agent(
        [
            tool_calls(
                ("read", {"key": "a"}),
                ("read", {"key": "b"}),
                ("write", {"key": "c"}),
                ("read", {"key": "d"}),
            ),
            reply("done"),
        ],
        tools=overlap.tools(),
    )
    agent.run("go")
    assert overlap.most == 2
    order = overlap.order
    # The write starts after both reads before it end, and ends before the
    # read after it starts.
    assert order.index("start write c") > max(order.index("end read a"), order.index("end read b"))
    assert order.index("start read d") > order.index("end write c")
    answers = model.requests[1].messages[-1].tool_results
    assert [a.content for a in answers] == [
        "value of a",
        "value of b",
        "wrote c",
        "value of d",
    ]


def test_results_and_verdicts_keep_call_order_when_later_calls_finish_first() -> None:
    @tool(parallel_safe=True)
    async def read(key: str, pause: float) -> str:
        """Read a key slowly."""
        await asyncio.sleep(pause)
        return f"value of {key}"

    observer = AgentObserver()
    agent, model = make_agent(
        [
            tool_calls(
                ("read", {"key": "slow", "pause": 0.1}), ("read", {"key": "fast", "pause": 0})
            ),
            reply("done"),
        ],
        tools=[read],
        observer=observer,
    )
    result = agent.run("go")
    ids = [c.id for c in result.messages[1].tool_calls]
    assert [r.tool_use_id for r in model.requests[1].messages[-1].tool_results] == ids
    assert [(v.phase, v.tool_use_id) for v in result.decisions] == [
        ("call", ids[0]),
        ("result", ids[0]),
        ("call", ids[1]),
        ("result", ids[1]),
    ]
    assert [c.id for c in result.trajectory.tool_calls] == ids
    spans = observer.get_tool_decisions()
    assert {d["tool_call_id"] for d in spans} == set(ids)


def test_verdicts_keep_call_order_when_calls_share_an_id() -> None:
    """Ids can repeat, or be empty, so the verdicts are kept with the call they
    concern, not with its id."""

    @tool(parallel_safe=True)
    async def slow() -> str:
        """Answer slowly."""
        await asyncio.sleep(0.1)
        return "slow"

    @tool(parallel_safe=True)
    async def fast() -> str:
        """Answer at once."""
        return "fast"

    same = ModelResponse((ToolUseBlock("", "slow", {}), ToolUseBlock("", "fast", {})), "tool_use")
    agent, _ = make_agent([same, reply("done")], tools=[slow, fast])
    result = agent.run("go")
    assert [(v.phase, v.tool_name) for v in result.decisions] == [
        ("call", "slow"),
        ("result", "slow"),
        ("call", "fast"),
        ("result", "fast"),
    ]


def test_the_approver_is_asked_in_call_order() -> None:
    asked: list[str] = []

    async def approve(decision: Any, call: ToolUseBlock) -> bool:
        asked.append(call.arguments["key"])
        await asyncio.sleep(0.02 if call.arguments["key"] == "a" else 0)
        return call.arguments["key"] != "b"

    overlap = Overlap()
    agent, model = make_agent(
        [reads("a", "b", "c"), reply("done")],
        tools=overlap.tools(),
        gate=GovernanceGate(tool_policy=ToolPolicy(require_approval=["read"])),
        approve=approve,
    )
    agent.run("go")
    assert asked == ["a", "b", "c"]
    answers = model.requests[1].messages[-1].tool_results
    assert [a.is_error for a in answers] == [False, True, False]


def test_a_security_block_inside_one_tool_cancels_its_siblings() -> None:
    finished: list[str] = []

    @tool(parallel_safe=True)
    async def read(key: str) -> str:
        """Read a key."""
        if key == "bad":
            await asyncio.sleep(0.01)
            raise SecurityBlockedError("nested gate refused", ["nested"])
        await asyncio.sleep(0.5)
        finished.append(key)
        return key

    agent, _ = make_agent([reads("slow", "bad"), reply("never")], tools=[read])
    with pytest.raises(SecurityBlockedError, match="nested gate refused"):
        agent.run("go")
    assert finished == []


def test_calls_that_share_an_id_are_each_counted_by_policy_rules() -> None:
    """A repeated (or missing) call id must not hide earlier calls in the group
    from a rule that counts them."""
    enforcer = PolicyEnforcer()
    enforcer.add_rule(
        "two_reads",
        "At most two reads",
        "tool['name'] == 'read' and state['tool_call_count'] >= 2",
        action="block",
    )
    same = ModelResponse(tuple(ToolUseBlock("", "read", {"key": k}) for k in "abc"), "tool_use")
    agent, _ = make_agent(
        [same, reply("done")],
        tools=Overlap().tools(pause=0),
        gate=GovernanceGate(policy_enforcer=enforcer),
    )
    result = agent.run("go")
    assert [v.outcome for v in result.decisions if v.phase == "call"] == [
        "allow",
        "allow",
        "block",
    ]


def test_the_tool_call_limit_cuts_a_group_short() -> None:
    overlap = Overlap()
    agent, model = make_agent(
        [reads("a", "b", "c"), reply("never")], tools=overlap.tools(), max_tool_calls=2
    )
    result = agent.run("go")
    assert result.stop_reason == "max_tool_calls"
    answers = result.messages[-1].tool_results
    assert [a.is_error for a in answers] == [False, False, True]
    assert "tool-call limit" in answers[2].content
    assert len(model.requests) == 1


def test_the_run_deadline_cuts_off_slow_calls_in_a_group() -> None:
    @tool(parallel_safe=True)
    async def read(key: str) -> str:
        """Read a key."""
        await asyncio.sleep(0 if key == "quick" else 5)
        return key

    agent, _ = make_agent([reads("quick", "slow"), reply("never")], tools=[read], max_seconds=0.3)
    started = time.monotonic()
    result = agent.run("go")
    assert time.monotonic() - started < 2
    assert result.stop_reason == "timeout"
    answers = result.messages[-1].tool_results
    assert answers[0].content == "quick" and not answers[0].is_error
    assert answers[1].is_error and "time limit" in answers[1].content


@pytest.mark.parametrize("keys", [("quick", "slow"), ("slow",)])
def test_the_deadline_cuts_off_calls_while_the_clock_still_reads_just_short_of_it(
    monkeypatch: pytest.MonkeyPatch, keys: tuple[str, ...]
) -> None:
    """asyncio runs a timer up to one clock tick early (about 16 ms on
    Windows), so the clock can still read just short of the deadline when the
    deadline has cut a call off. That is the deadline, not an error."""
    from adapt_agent.harness import loop as harness_loop

    monkeypatch.setattr(harness_loop._Run, "_expired", lambda self: False)

    @tool(parallel_safe=True)
    async def read(key: str) -> str:
        """Read a key."""
        await asyncio.sleep(0 if key == "quick" else 5)
        return key

    agent, _ = make_agent([reads(*keys), reply("never")], tools=[read], max_seconds=0.3)
    started = time.monotonic()
    result = agent.run("go")
    assert time.monotonic() - started < 2
    assert result.stop_reason == "timeout"
    answers = result.messages[-1].tool_results
    assert answers[-1].is_error and "time limit" in answers[-1].content


def test_a_single_parallel_safe_call_runs_like_any_other() -> None:
    overlap = Overlap()
    agent, model = make_agent([reads("a"), reply("done")], tools=overlap.tools())
    result = agent.run("go")
    assert model.requests[1].messages[-1].tool_results[0].content == "value of a"
    assert result.output == "done"
