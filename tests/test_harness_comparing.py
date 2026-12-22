"""Whether a trained agent is better: ``compare``.

What matters here: the verdict is a paired test over tasks and not a comparison
of two averages; a task one side could not be graded on is in neither; and the
summary shows what the reward does not see.
"""

from __future__ import annotations

from typing import Any

import pytest

from adapt_agent.core import GovernanceGate, ToolPolicy
from adapt_agent.harness import Agent, Reward, ScriptedPolicy, ScriptedProvider, compare, tool
from adapt_agent.harness.testing import RecordedRequest, tool_calls
from adapt_agent.optimization.dataset import Example

TASKS = [{"input": f"Task {n}", "expected": "Done.", "id": n} for n in range(20)]


@tool
def delete_order(order_id: str) -> str:
    """Delete an order."""
    return "deleted"


def number(request: RecordedRequest) -> int:
    return int(request.messages[0].text.split()[-1])


def solves(*tasks: int, model: Any = ScriptedProvider, blocked: bool = False) -> Agent:
    """An agent that does the given tasks, and may try something it is not allowed."""

    def turn(request: RecordedRequest) -> Any:
        if blocked and len(request.messages) == 1:
            return tool_calls(("delete_order", {"order_id": "7"}))
        return "Done." if number(request) in tasks else "No idea."

    gate = GovernanceGate(tool_policy=ToolPolicy(deny=["delete_order"]))
    return Agent(model=model(turn), tools=[delete_order], gate=gate)


def done(run: Any, task: Example, world: Any) -> bool:
    return run.output == task.expected


def test_a_clear_gain_is_better_than_everything_it_was_compared_with() -> None:
    trained = solves(*range(18), model=ScriptedPolicy)
    others = {"original": solves(0, 1), "tuned prompt": solves(*range(8))}
    result = compare(trained, others, TASKS, reward=Reward(done), runs=2)
    assert list(result.sides) == ["trained", "original", "tuned prompt"]
    assert result.better
    assert result.tests["original"].delta == pytest.approx(0.8)
    assert result.tests["tuned prompt"].n_rows == 20
    summary = result.summary()
    assert summary.startswith("trained: reward 0.90; a run takes 1.0 turns")
    assert "trained against original: +0.80 over 20 task(s), p = 0.000: better" in summary


def test_a_gain_that_could_be_chance_is_not_called_better() -> None:
    trained = solves(*range(10))
    result = compare(trained, {"original": solves(*range(8))}, TASKS, reward=Reward(done), runs=1)
    assert result.tests["original"].delta > 0 and not result.better
    assert "not shown to be better" in result.summary()


def test_it_must_beat_every_one_of_them() -> None:
    others = {"original": solves(0), "tuned prompt": solves(*range(18))}
    result = compare(solves(*range(18)), others, TASKS, reward=Reward(done), runs=1)
    assert result.tests["original"].significant and not result.better


def test_too_few_tasks_are_said_to_be_too_few() -> None:
    result = compare(solves(0, 1), {"original": solves()}, TASKS[:2], reward=Reward(done), runs=8)
    assert not result.better  # eight runs of two tasks are still two tasks
    assert "too few tasks to show anything: it takes 5" in result.summary()


def test_a_task_that_was_not_graded_is_in_neither_side() -> None:
    def fussy(run: Any, task: Example, world: Any) -> bool:
        if run.output == "No idea." and task.metadata["id"] < 5:
            raise RuntimeError("the grader fell over")
        return done(run, task, world)

    result = compare(
        solves(*range(20)), {"original": solves()}, TASKS, reward=Reward(fussy), runs=1
    )
    assert result.tests["original"].n_rows == 15
    assert "original: reward 0.00;" in result.summary() and "; 5 not graded" in result.summary()


def test_the_summary_shows_what_the_reward_does_not_see() -> None:
    trained = solves(*range(20), blocked=True)
    result = compare(trained, {"original": solves()}, TASKS, reward=Reward(done), runs=1)
    assert result.better  # by the reward, which looks only at the answer
    first, second, *_ = result.summary().splitlines()
    assert "a run takes 2.0 turns" in first and "with 1.00 blocked call(s)" in first
    assert "a run takes 1.0 turns" in second and "with 0.00 blocked call(s)" in second


def test_there_must_be_something_to_compare_with() -> None:
    for against in ({}, {"trained": solves()}):
        with pytest.raises(ValueError, match="names what to compare with"):
            compare(solves(), against, TASKS, reward=Reward(done))
