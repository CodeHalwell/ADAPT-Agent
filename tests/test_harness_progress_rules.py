"""Policy rules that look at how far a harness run has come.

Only a rule that names ``tool`` is checked against a tool call. The guide's limit
on the number of calls did not, so it was checked against the run's input alone,
when no tool had been called yet, and never blocked anything.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

import pytest

from adapt_agent.core import GovernanceGate, PolicyEnforcer
from adapt_agent.harness import Agent, RunResult, ScriptedProvider, tool
from adapt_agent.harness.testing import reply, tool_calls

GUIDE = Path(__file__).parent.parent / "docs" / "harness.md"


def run(
    gate: GovernanceGate | None, n_calls: int = 2, **options: Any
) -> tuple[RunResult, list[int]]:
    """A run of ``n_calls`` tool calls, one a turn, and the pages that were read."""
    read: list[int] = []

    @tool(untrusted=True)
    def read_page(number: int) -> str:
        """A page of somebody else's text."""
        read.append(number)
        return "nothing much"

    turns = [tool_calls(("read_page", {"number": n})) for n in range(n_calls)]
    model = ScriptedProvider([*turns, reply("done")])
    agent = Agent(model=model, tools=[read_page], gate=gate, max_turns=n_calls + 1, **options)
    return agent.run("Read the pages."), read


def blocking(condition: str, name: str = "limit") -> PolicyEnforcer:
    enforcer = PolicyEnforcer()
    enforcer.add_rule(name, "A limit", condition, action="block")
    return enforcer


def warnings_in(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if "does not name `tool`" in r.getMessage()]


def test_the_guides_limit_blocks_the_eleventh_call(caplog: pytest.LogCaptureFixture) -> None:
    blocks = re.findall(r"^```python\n(.*?)^```", GUIDE.read_text(encoding="utf-8"), re.M | re.S)
    (example,) = [block for block in blocks if '"tool_budget"' in block]
    names: dict[str, Any] = {}
    exec(example, names)

    result, read = run(names["gate"], n_calls=13)

    assert read == list(range(10)) and len(result.blocked) == 3
    assert warnings_in(caplog) == []


#: A rule on each thing that changes as a run goes on, none of which names ``tool``.
UNSEEN = [
    "state['turn'] > 1",
    "state['tool_calls'] != []",
    "state['tool_call_count'] >= 1",
    "state['tainted']",
    "state['taint_level'] == 'HIGH'",
    "'read_page' in state['taint_sources'] or state['turn'] > 5",
]


@pytest.mark.parametrize("condition", UNSEEN)
def test_a_rule_that_never_sees_a_call_is_reported_with_one_that_does(
    condition: str, caplog: pytest.LogCaptureFixture
) -> None:
    _, read = run(GovernanceGate(policy_enforcer=blocking(condition)))
    assert read == [0, 1]
    (message,) = warnings_in(caplog)
    assert "'limit'" in message and condition.partition("state[")[2].split("]")[0] in message
    advice = message.rpartition("write its condition as: ")[2]

    caplog.clear()
    _, read = run(GovernanceGate(policy_enforcer=blocking(advice)))
    assert read == [0] and warnings_in(caplog) == []


def test_each_rule_is_reported_once(caplog: pytest.LogCaptureFixture) -> None:
    enforcer = blocking("state['turn'] > 1")
    for name in ("first", "second"):
        for _ in range(2):
            run(GovernanceGate(policy_enforcer=enforcer), name=name)
    assert len(warnings_in(caplog)) == 1

    enforcer.add_rule("limit", "A limit", "state['turn'] > 2", action="block")
    enforcer.add_rule("other", "Only noted", "state['tool_call_count'] > 2")
    run(GovernanceGate(policy_enforcer=enforcer))
    _, changed, other = warnings_in(caplog)
    assert "state['turn'] > 2" in changed and "'other'" in other


@pytest.mark.parametrize(
    "condition",
    [
        "tool['name'] == 'read_page' and state['tool_call_count'] >= 5",
        "tool and state['tainted'] and state['turn'] > 5",
        "state['session_state']['locked'] == True",
        "state['agent_id'] == 'turn'",
        "state['messages'] == 'tainted'",
        "state[state['agent_id']] == 1",
    ],
)
def test_a_rule_that_sees_what_it_reads_is_not_reported(
    condition: str, caplog: pytest.LogCaptureFixture
) -> None:
    _, read = run(GovernanceGate(policy_enforcer=blocking(condition)))
    assert read == [0, 1] and warnings_in(caplog) == []


def test_a_gate_without_rules_is_no_matter(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.WARNING)
    for gate in (None, GovernanceGate(), GovernanceGate(policy_enforcer=PolicyEnforcer())):
        run(gate)
    assert warnings_in(caplog) == []


def test_every_part_of_the_state_is_either_known_at_the_start_or_watched() -> None:
    """A new key in the run's state has to be put on one side or the other."""
    from adapt_agent.harness import loop

    seen: list[set[str]] = []

    class Watching(GovernanceGate):
        def check_tool_call(self, tool_name: str, arguments: Any = None, *, state: Any = None):
            seen.append(set(state))
            return super().check_tool_call(tool_name, arguments, state=state)

    run(Watching(), n_calls=1)
    assert seen == [loop._PROGRESS | {"agent_id", "messages", "session_state"}]
