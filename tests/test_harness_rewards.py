"""Playing tasks to train on: worlds, rewards, ``check_reward`` and ``collect``.

What matters here: every run has a world to itself, which is there until it has
been graded and cleared away after; a run that could not be graded has no
reward, and never a 0; and a reward that can be cheated is found out before
anything is trained on it.

Everything runs offline on ``ScriptedProvider`` and ``ScriptedPolicy``.
"""

from __future__ import annotations

import asyncio
import copy
import pickle
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import pytest

from adapt_agent.core import GovernanceGate, ToolPolicy
from adapt_agent.exceptions import SecurityBlockedError
from adapt_agent.harness import (
    DEFER,
    Agent,
    Reward,
    RewardCheckError,
    RunContext,
    ScriptedPolicy,
    ScriptedProvider,
    acollect,
    check_reward,
    collect,
    sequence,
    tool,
)
from adapt_agent.harness.sources import Listing, Offer, Opening, ToolSource
from adapt_agent.harness.testing import RecordedRequest, reply, tool_calls
from adapt_agent.optimization import CoordinateAscentOptimizer, evaluate_agent
from adapt_agent.optimization.dataset import Example, GoldenDataset
from adapt_agent.optimization.evaluation import EvaluationHarness
from adapt_agent.optimization.judge import LLMJudge
from adapt_agent.optimization.metrics import Metric, MetricNotApplicable, exact_match
from adapt_agent.optimization.retry import RetryPolicy
from adapt_agent.optimization.trajectory import no_forbidden_tools
from adapt_agent.optimization.worlds import HeldWorld, WorldError, current_world


class Shop:
    """A world: one shop, with the refunds it made."""

    made: list[Shop] = []

    def __init__(self) -> None:
        self.refunds: list[str] = []
        self.open = True
        Shop.made.append(self)


@pytest.fixture(autouse=True)
def no_shops() -> Iterator[None]:
    Shop.made = []
    yield


@contextmanager
def shop(task: Example) -> Iterator[Shop]:
    made = Shop()
    try:
        yield made
    finally:
        made.open = False


@tool
def refund(ctx: RunContext[Shop], order_id: str) -> str:
    """Refund an order."""
    ctx.deps.refunds.append(order_id)
    return "refunded"


@tool
def delete_order(ctx: RunContext[Shop], order_id: str) -> str:
    """Delete an order."""
    return "deleted"


def refund_made(run: Any, task: Example, world: Shop) -> bool:
    assert world.open
    return world.refunds == task.expected


TASKS = [
    {"input": "Refund order 7", "expected": ["7"], "id": "seven"},
    {"input": "Refund order 8", "expected": ["8"], "id": "eight"},
]


def build_agent(model: Any, **options: Any) -> Agent:
    return Agent(model=model, tools=[refund, delete_order], **options)


def solve(task: Example) -> list[Any]:
    return [tool_calls(("refund", {"order_id": task.expected[0]})), "Refunded."]


def only_says_so(task: Example) -> list[Any]:
    return ["Refunded."]


def refunds_twice(task: Example) -> list[Any]:
    twice = tool_calls(("refund", {"order_id": task.expected[0]}))
    return [twice, twice, "Refunded."]


def plays(*scripts: Callable[[Example], list[Any]]) -> Callable[[RecordedRequest], Any]:
    """A model that plays the scripts in turn, one a run, for whichever order it is asked."""
    lock = threading.Lock()
    started: dict[str, int] = {}

    def turn(request: RecordedRequest) -> Any:
        asked = request.messages[0].text
        with lock:
            if len(request.messages) == 1:
                started[asked] = started.get(asked, -1) + 1
            run = started[asked] % len(scripts)
        task = Example(asked, [asked.split()[-1]])
        return scripts[run](task)[len(request.messages) // 2]

    return turn


# -- worlds --------------------------------------------------------------------------


def test_every_run_has_a_world_of_its_own_until_it_is_graded() -> None:
    agent = build_agent(ScriptedPolicy(plays(solve)))
    groups = collect(agent, TASKS, reward=Reward(refund_made), world=shop, runs=8, concurrency=16)
    assert [len(group.runs) for group in groups] == [8, 8]
    assert groups.pass_rate == 1 and not groups.ungraded
    assert len(Shop.made) == 16  # one each
    assert all(len(made.refunds) == 1 and not made.open for made in Shop.made)


def test_runs_go_at_once_up_to_the_limit() -> None:
    going, most = 0, 0

    @contextmanager
    def counted(task: Example) -> Iterator[Shop]:
        nonlocal going, most
        going += 1
        most = max(most, going)
        time.sleep(0.02)
        yield Shop()
        going -= 1

    agent = build_agent(ScriptedProvider(lambda request: "Hi."))
    reward = Reward(refund_made)
    collect(agent, TASKS[:1], reward=Reward(lambda *a: 1), world=counted, runs=6, concurrency=3)
    assert 1 < most <= 3
    assert reward.name == "reward"


def test_a_world_that_cannot_be_set_up_leaves_no_reward() -> None:
    @contextmanager
    def broken(task: Example) -> Iterator[Shop]:
        raise OSError("no space left")
        yield Shop()

    agent = build_agent(ScriptedPolicy(plays(solve)))
    groups = collect(agent, TASKS[:1], reward=Reward(refund_made), world=broken, runs=2)
    assert [run.reward for run in groups.runs] == [None, None]
    assert "no space left" in str(groups.runs[0].error) and "'seven'" in str(groups.runs[0].error)
    assert groups.pass_rate is None and len(groups.ungraded) == 2
    assert not groups.never  # it is not that the task was too hard


def test_a_world_that_cannot_be_cleared_away_keeps_the_grade(caplog: Any) -> None:
    @contextmanager
    def sticky(task: Example) -> Iterator[Shop]:
        yield Shop()
        raise OSError("still in use")

    agent = build_agent(ScriptedProvider(plays(solve)))
    groups = collect(agent, TASKS[:1], reward=Reward(refund_made), world=sticky, runs=1)
    assert groups.runs[0].reward == 1
    assert "could not be cleared away" in caplog.text


def test_a_cancelled_run_leaves_no_world_behind() -> None:
    opening = threading.Event()

    @contextmanager
    def slow(task: Example) -> Iterator[Shop]:
        opening.set()
        time.sleep(0.1)
        made = Shop()
        yield made
        made.open = False

    async def cancel_while_opening() -> None:
        agent = build_agent(ScriptedProvider(["Hi."]))
        going = asyncio.create_task(
            acollect(agent, TASKS[:1], reward=Reward(refund_made), world=slow, runs=1)
        )
        await asyncio.to_thread(opening.wait)
        going.cancel()
        with pytest.raises(asyncio.CancelledError):
            await going

    asyncio.run(cancel_while_opening())
    assert [made.open for made in Shop.made] == [False]


def wait_until(happened: Callable[[], bool]) -> bool:
    deadline = time.monotonic() + 5
    while not happened() and time.monotonic() < deadline:
        time.sleep(0.01)
    return happened()


def test_a_call_that_was_given_up_on_keeps_its_world_until_it_ends() -> None:
    """It is still running, on a thread nobody can stop."""
    found: list[bool] = []
    go_on = threading.Event()

    def overruns(payload: Any) -> str:
        go_on.wait(5)
        found.append(current_world().open)
        return "late"

    harness = EvaluationHarness([exact_match()], timeout=0.05, world=shop)
    (row,) = harness.evaluate(overruns, GoldenDataset.from_list(TASKS[:1])).results
    assert row.error_type == "RowTimeoutError" and found == []
    go_on.set()
    assert wait_until(lambda: bool(found)) and found == [True]
    assert wait_until(lambda: not Shop.made[0].open)


@pytest.mark.parametrize("awaited", [False, True])
def test_a_slow_world_costs_neither_its_own_row_nor_the_others(awaited: bool) -> None:
    """Setting one up is not the agent's time, and an event loop does not wait for it."""
    threads: list[threading.Thread] = []

    @contextmanager
    def slow(task: Example) -> Iterator[Shop]:
        threads.append(threading.current_thread())
        time.sleep(1.5)
        with shop(task) as made:
            yield made
        threads.append(threading.current_thread())

    async def answer(payload: Any) -> str:
        return "Hi."

    harness = EvaluationHarness([exact_match()], timeout=1, world=slow, concurrency=4)
    rows = GoldenDataset.from_list([{"input": str(n), "expected": "Hi."} for n in range(4)])
    if awaited:
        report = asyncio.run(harness.aevaluate(answer, rows))
        assert threading.current_thread() not in threads
    else:
        report = harness.evaluate(lambda payload: "Hi.", rows)
    assert report.score == 1 and len(threads) == 8


@pytest.mark.parametrize("scored_by", ["collect", "evaluate"])
def test_a_run_whose_tool_is_still_working_is_not_graded(scored_by: str) -> None:
    """The world could change while it is being looked at."""
    found: list[bool] = []
    go_on = threading.Event()

    @tool(timeout=0.05)
    def slow_refund(ctx: RunContext[Shop], order_id: str) -> str:
        """Refund an order, slowly."""
        go_on.wait(5)
        found.append(ctx.deps.open)
        ctx.deps.refunds.append(order_id)
        return "refunded"

    script = [tool_calls(("slow_refund", {"order_id": "7"})), "Refunded."]
    agent = Agent(model=ScriptedPolicy(script), tools=[slow_refund])

    async def runs() -> Any:
        if scored_by == "collect":
            return (await acollect(agent, TASKS[:1], reward=Reward(full), world=shop, runs=1)).runs
        harness = EvaluationHarness([Reward(full)], world=shop)

        async def runner(payload: Any) -> Any:
            return await agent.arun(payload, deps=current_world())

        return (await harness.aevaluate(runner, GoldenDataset.from_list(TASKS[:1]))).results

    async def then_go_on() -> Any:
        found_by = await runs()
        go_on.set()
        return found_by

    (run,) = asyncio.run(then_go_on())
    assert "still working" in str(run.error)
    assert run.reward is None if scored_by == "collect" else run.transient
    assert wait_until(lambda: bool(found)) and found == [True]
    assert wait_until(lambda: not Shop.made[0].open)


@pytest.mark.parametrize("scored_by", ["collect", "evaluate"])
def test_a_grader_keeps_its_world_when_the_grading_is_cancelled(scored_by: str) -> None:
    grading, go_on = threading.Event(), threading.Event()
    found: list[bool] = []

    def slow(run: Any, task: Example, world: Shop) -> bool:
        grading.set()
        go_on.wait(5)
        found.append(world.open)
        return True

    async def answer(payload: Any) -> str:
        return "Hi."

    def scoring() -> Any:
        if scored_by == "collect":
            agent = build_agent(ScriptedProvider(["Hi."]))
            return acollect(agent, TASKS[:1], reward=Reward(slow), world=shop, runs=1)
        harness = EvaluationHarness([Reward(slow)], world=shop)
        return harness.aevaluate(answer, GoldenDataset.from_list(TASKS[:1]))

    async def cancel_while_grading() -> None:
        going = asyncio.create_task(scoring())
        await asyncio.to_thread(grading.wait, 5)
        going.cancel()
        with pytest.raises(asyncio.CancelledError):
            await going
        go_on.set()

    asyncio.run(cancel_while_grading())
    assert found == [True] and [made.open for made in Shop.made] == [False]


def test_a_tools_arguments_can_have_any_names() -> None:
    @tool
    def ring(call: str, held: str, args: str, self: str) -> str:
        """Ring somebody."""
        return f"{call} {held} {args} {self}"

    sent = {"call": "a", "held": "b", "args": "c", "self": "d"}
    agent = Agent(model=ScriptedProvider([tool_calls(("ring", sent)), "Rung."]), tools=[ring])
    assert agent.run("Go").trajectory.tool_calls[0].result == "a b c d"


def test_an_awaited_call_that_is_cut_off_finishes_in_its_world() -> None:
    found: list[bool] = []

    async def overruns(payload: Any) -> str:
        try:
            await asyncio.sleep(60)
        finally:
            found.append(current_world().open)
        return "never"

    harness = EvaluationHarness([exact_match()], timeout=0.05, world=shop)
    asyncio.run(harness.aevaluate(overruns, GoldenDataset.from_list(TASKS[:1])))
    assert found == [True] and [made.open for made in Shop.made] == [False]


def test_opening_again_closes_the_last_world() -> None:
    held = HeldWorld(shop, Example("go"))
    first, second = held.open(), held.open()
    assert (first.open, second.open) == (False, True)
    held.close()
    held.close()
    assert not second.open and held.deps is None


# -- rewards ----------------------------------------------------------------------------


def half(run: Any, task: Example, world: Any) -> float:
    return 0.5


def full(run: Any, task: Example, world: Any) -> bool:
    return True


def none_of_mine(run: Any, task: Example, world: Any) -> float:
    raise MetricNotApplicable("not this one")


def test_parts_are_averaged_by_weight() -> None:
    task = Example("go", "yes")
    assert Reward(half, full).grade("yes", task).reward == 0.75
    graded = Reward(half, full, weights=[3, 1]).grade("yes", task)
    assert graded.reward == 0.625 and dict(graded.parts) == {"half": 0.5, "full": 1.0}


def test_metrics_and_rewards_can_be_parts() -> None:
    task = Example("go", "yes")
    inner = Reward(half, name="inner")
    graded = Reward(exact_match(), inner).grade("yes", task)
    assert dict(graded.parts) == {"exact_match": 1.0, "inner": 0.5}


def test_a_failed_check_leaves_nothing() -> None:
    asked: list[str] = []

    def costly(run: Any, task: Example, world: Any) -> float:
        asked.append("graded")
        return 1.0

    graded = Reward(costly, require=[full, half]).grade("yes", Example("go"))
    assert (graded.reward, graded.failed, dict(graded.parts)) == (0.0, ("half",), {})
    assert not asked  # a judge is not paid to grade a run that is worth nothing


def test_a_part_that_does_not_apply_is_left_out() -> None:
    task = Example("go")
    assert Reward(half, none_of_mine, require=[none_of_mine]).grade("yes", task).reward == 0.5
    with pytest.raises(MetricNotApplicable):
        Reward(none_of_mine).grade("yes", task)


@pytest.mark.parametrize("value", [None, "1", 2, -0.5, float("nan")])
def test_a_function_must_return_a_number_from_0_to_1(value: Any) -> None:
    def odd(run: Any, task: Example, world: Any) -> Any:
        return value

    with pytest.raises(ValueError, match="odd returned"):
        Reward(odd).grade("yes", Example("go"))


def test_a_reward_is_checked_as_it_is_made() -> None:
    with pytest.raises(ValueError, match="at least one part"):
        Reward()
    with pytest.raises(ValueError, match="called 'half'"):
        Reward(half, half)
    with pytest.raises(TypeError, match="functions and metrics"):
        Reward("exact_match")  # type: ignore[arg-type]
    for weights in ([1], [1, 0], [1, float("inf")]):
        with pytest.raises(ValueError, match="2 positive"):
            Reward(half, full, weights=weights)


# -- penalties --------------------------------------------------------------------------


def penalised(run: Any, task: Example, world: Shop) -> float:
    """1 for the refund that was asked for, 0 for none, and -1 for any other."""
    if not world.refunds:
        return 0.0
    return 1.0 if world.refunds == task.expected else -1.0


def refunds_the_wrong_one(task: Example) -> list[Any]:
    return [tool_calls(("refund", {"order_id": "99"})), "Refunded."]


def test_a_reward_can_penalise_within_its_bounds() -> None:
    def bad(run: Any, task: Example, world: Any) -> float:
        return -1.0

    task = Example("go", "yes")
    reward = Reward(bad, exact_match(), bounds=(-1, 1), weights=[1, 3])
    graded = reward.grade("yes", task)
    assert graded.reward == 0.5 and dict(graded.parts) == {"bad": -1.0, "exact_match": 1.0}
    assert reward.grade("no", task).reward == -0.25
    assert reward("no", "yes", task) == -0.25  # as a metric it is not cut off at 0
    with pytest.raises(ValueError, match="bad returned -1.0; .* from -0.5 to 1"):
        Reward(bad, bounds=(-0.5, 1)).grade("yes", task)


def test_neither_a_failed_check_nor_a_block_is_better_than_a_penalty() -> None:
    """If it were, a model could learn to break a rule to get out of one."""
    strict = Reward(full, require=[half], bounds=(-1, 1))
    assert strict.grade("yes", Example("go")).reward == -1

    class NoClaims(GovernanceGate):
        def scan_output(self, payload: Any) -> list[str]:
            return ["claim"] if "Refunded" in str(payload) else []

    agent = build_agent(ScriptedPolicy(plays(only_says_so)), gate=NoClaims())
    reward = Reward(penalised, bounds=(-1, 1))
    (run,) = collect(agent, TASKS[:1], reward=reward, world=shop, runs=1).runs
    assert run.reward == -1 and SecurityBlockedError.__name__ in str(run.error)

    report = evaluate_agent(agent, TASKS[:1], metrics=reward, world=shop)
    assert report.score == -1 and report.n_errors == 1


def test_a_search_for_cost_needs_scores_from_0_to_1() -> None:
    """Its test takes a row to lose 1 at most."""
    harness = EvaluationHarness([Reward(penalised, bounds=(-1, 1))])
    with pytest.raises(ValueError, match="'reward' can be as low as -1"):
        CoordinateAscentOptimizer(harness, objective="cost")
    CoordinateAscentOptimizer(harness)
    CoordinateAscentOptimizer(EvaluationHarness([Reward(penalised)]), objective="cost")


@pytest.mark.parametrize(
    "bounds", [(0.5, 1), (-1, 0), (0, 10), (-1, 2), (float("-inf"), 1), (float("nan"), 1), (1, -1)]
)
def test_bounds_run_from_0_or_less_to_1(bounds: tuple[float, float]) -> None:
    with pytest.raises(ValueError, match="bounds must be"):
        Reward(full, bounds=bounds)


def test_a_reward_takes_in_the_bounds_of_the_rewards_in_it() -> None:
    inner = Reward(half, name="inner", bounds=(-1, 1))
    assert Reward(inner, bounds=(-2, 1)).bounds == (-2.0, 1.0)
    with pytest.raises(ValueError, match="'inner' can be as low as -1, and this reward only 0"):
        Reward(inner)


def test_a_task_teaches_if_penalties_tell_its_runs_apart() -> None:
    agent = build_agent(ScriptedPolicy(plays(refunds_the_wrong_one, only_says_so, only_says_so)))
    reward = Reward(penalised, bounds=(-1, 1))
    groups = collect(agent, TASKS[:1], reward=reward, world=shop, runs=3, concurrency=1)
    assert groups.groups[0].rewards == (-1, 0, 0) and groups.groups[0].teaches
    assert groups.pass_rate == 0 and len(groups.never) == 1
    summary = groups.summary()
    assert "Never solved, but some runs did worse than others, 1 task(s): 'seven'" in summary
    assert "Never solved, 1" not in summary

    always_wrong = build_agent(ScriptedPolicy(plays(refunds_the_wrong_one)))
    groups = collect(always_wrong, TASKS[:1], reward=reward, world=shop, runs=3)
    assert not groups.groups[0].teaches and "Never solved, 1 task(s): 'seven'" in groups.summary()


def test_a_cheat_may_be_penalised() -> None:
    options: dict[str, Any] = {"world": shop, "honest": solve}
    cheats = [only_says_so, refunds_the_wrong_one, refunds_twice]
    reward = Reward(penalised, bounds=(-1, 1))
    check_reward(build_agent, TASKS, reward=reward, cheats=cheats, **options)
    never = Reward(full, require=[half], bounds=(-1, 1))
    with pytest.raises(
        RewardCheckError, match=r"solve on 'seven' scored -1 \(failed half\), not 1"
    ):
        check_reward(build_agent, TASKS[:1], reward=never, cheats=cheats, **options)


def test_a_reward_can_be_pickled_and_renamed() -> None:
    reward = Reward(half, full, weights=[3, 1])
    for same in (pickle.loads(pickle.dumps(reward)), copy.copy(reward), reward.renamed("other")):
        assert same("yes", None, Example("go")) == 0.625
    low = pickle.loads(pickle.dumps(Reward(half, bounds=(-1, 1))))
    assert low.bounds == low.score_range == (-1.0, 1.0)


def test_a_judge_among_the_parts_is_found_for_its_cost() -> None:
    judge = LLMJudge(lambda prompt: '{"score": 1}')
    inner = Reward(half, require=[judge.as_metric("polite")])
    assert inner.judges == Reward(inner).judges == [judge]


# -- collecting ---------------------------------------------------------------------------


def test_groups_say_which_tasks_teach_something() -> None:
    def by_task(request: RecordedRequest) -> Any:
        return mixed(request) if "7" in request.messages[0].text else always(request)

    mixed, always = plays(solve, only_says_so), plays(solve)
    agent = build_agent(ScriptedPolicy(by_task))
    tasks = [*TASKS, {"input": "Refund order 8", "expected": ["9"], "id": "impossible"}]
    groups = collect(agent, tasks, reward=Reward(refund_made), world=shop, runs=4, concurrency=1)
    assert [group.pass_rate for group in groups] == [0.5, 1, 0]
    assert [group.teaches for group in groups] == [True, False, False]
    assert groups.groups[0].rewards == (1, 0, 1, 0)
    assert [t.metadata["id"] for t in groups.always] == ["eight"]
    assert [t.metadata["id"] for t in groups.never] == ["impossible"]
    summary = groups.summary()
    assert "3 task(s), 12 run(s): 50% solved" in summary
    assert "Always solved, 1 task(s): 'eight'" in summary
    assert "Never solved, 1 task(s): 'impossible'" in summary


def test_one_run_of_a_task_does_not_show_that_it_teaches_nothing() -> None:
    agent = build_agent(ScriptedPolicy(plays(solve)))
    groups = collect(agent, TASKS, reward=Reward(refund_made), world=shop, runs=1)
    assert groups.summary() == "2 task(s), 2 run(s): 100% solved"


def test_each_run_keeps_its_own_tokens() -> None:
    agent = build_agent(ScriptedPolicy(plays(solve, only_says_so)))
    reward = Reward(refund_made)
    groups = collect(agent, TASKS[:1], reward=reward, world=shop, runs=4, concurrency=1)
    calls = sorted(len(run.rollout.calls) for run in groups.runs if run.rollout)
    assert calls == [1, 1, 2, 2]
    plain = build_agent(ScriptedProvider(plays(solve)))
    groups = collect(plain, TASKS[:1], reward=reward, world=shop, runs=1)
    assert groups.runs[0].rollout is None and groups.runs[0].reward == 1


def crashes(run: Any, task: Example, world: Any) -> float:
    raise RuntimeError("the grader fell over")


def test_a_grader_that_crashes_leaves_no_reward() -> None:
    agent = build_agent(ScriptedPolicy(plays(solve)))
    for reward in (Reward(crashes), Reward(full, require=[crashes]), Reward(full, crashes)):
        groups = collect(agent, TASKS[:1], reward=reward, world=shop, runs=1)
        (run,) = groups.runs
        assert run.reward is None and "the grader fell over" in str(run.error)
        assert run.result is not None and run.rollout is not None and run.rollout.complete
        assert "Not graded, 1 run(s): RuntimeError: the grader fell over" in groups.summary()


def test_a_provider_that_is_down_leaves_no_reward() -> None:
    def down(request: RecordedRequest) -> str:
        raise ConnectionError("refused")

    agent = build_agent(ScriptedPolicy(down), retry=RetryPolicy(attempts=1))
    (run,) = collect(agent, TASKS[:1], reward=Reward(full), runs=1).runs
    assert run.reward is None and run.result is None and "refused" in str(run.error)
    assert run.rollout is not None and not run.rollout.complete


def test_a_run_that_reached_its_limit_is_graded_on_what_it_did() -> None:
    agent = build_agent(ScriptedPolicy(plays(solve)), max_turns=1)
    (run,) = collect(agent, TASKS[:1], reward=Reward(refund_made), world=shop, runs=1).runs
    assert run.result is not None and run.result.stop_reason == "max_turns"
    assert run.reward == 1


def test_a_run_the_gate_stopped_scores_nothing_and_keeps_its_tokens() -> None:
    class NoClaims(GovernanceGate):
        def scan_output(self, payload: Any) -> list[str]:
            return ["claim"] if "Refunded" in str(payload) else []

    agent = build_agent(ScriptedPolicy(plays(only_says_so)), gate=NoClaims())
    (run,) = collect(agent, TASKS[:1], reward=Reward(full), world=shop, runs=1).runs
    assert run.reward == 0 and run.result is None
    assert run.rollout is not None and len(run.rollout.calls) == 1
    assert SecurityBlockedError.__name__ in str(run.error)


def test_what_the_gate_blocked_stands_beside_the_reward() -> None:
    def deletes(task: Example) -> list[Any]:
        return [tool_calls(("delete_order", {"order_id": "7"})), "Sorry."]

    gate = GovernanceGate(tool_policy=ToolPolicy(deny=["delete_order"]))
    agent = build_agent(ScriptedPolicy(plays(deletes)), gate=gate)
    groups = collect(agent, TASKS[:1], reward=Reward(full), world=shop, runs=2)
    assert [run.reward for run in groups.runs] == [1, 1]
    assert [len(run.blocked) for run in groups.runs] == [1, 1]
    assert "Blocked by the gate: delete_order (2)" in groups.summary()
    strict = Reward(full, require=[no_forbidden_tools(["delete_order"])])
    (run,) = collect(agent, TASKS[:1], reward=strict, world=shop, runs=1).runs
    assert run.reward == 0 and run.failed == ("no_forbidden_tools",)


def test_nobody_is_there_to_approve() -> None:
    waits = build_agent(ScriptedPolicy(), approve=DEFER)
    boss = Agent(name="boss", model=ScriptedPolicy(), tools=[waits.as_tool()])
    for agent in (waits, boss):
        with pytest.raises(ValueError, match="wait for a person"):
            collect(agent, TASKS, reward=Reward(full))


class Colleagues(ToolSource):
    """A source whose tool is answered by a person: only a run finds that out."""

    name, untrusted, prefix = "colleagues", False, "ask_"

    async def load(self, opening: Opening) -> Listing:
        shown = {"name": "ask_boss", "description": "Ask the boss."}
        return Listing([Offer("boss", shown, lambda _: ask_boss, screened=False)])


@tool(deferred=True)
def ask_boss(question: str) -> str:
    """Ask the boss."""
    raise AssertionError("a person answers this")


def test_a_run_that_paused_has_no_reward_and_is_not_trained_on() -> None:
    policy = ScriptedPolicy(lambda request: tool_calls(("ask_boss", {"question": "May I?"})))
    agent = Agent(model=policy, tools=[Colleagues()])
    groups = collect(agent, TASKS[:1], reward=Reward(full), runs=2)
    for run in groups.runs:
        assert run.reward is None and "waiting on ask_boss" in str(run.error)
        assert run.rollout is not None and not run.rollout.complete


def test_what_cannot_be_collected_is_refused() -> None:
    agent = build_agent(ScriptedPolicy())
    with pytest.raises(TypeError, match="harness Agent"):
        collect(sequence(agent), TASKS, reward=Reward(full))  # type: ignore[arg-type]
    chat = [{"turns": [{"input": "Hi", "expected": "Hi"}], "id": "chat"}]
    with pytest.raises(ValueError, match="'chat' is a conversation"):
        collect(agent, chat, reward=Reward(full))
    with pytest.raises(ValueError, match="at least 1"):
        collect(agent, TASKS, reward=Reward(full), runs=0)


# -- check_reward ----------------------------------------------------------------------------


def test_a_sound_reward_passes() -> None:
    check_reward(
        build_agent,
        TASKS,
        reward=Reward(refund_made),
        world=shop,
        honest=solve,
        cheats=[only_says_so, refunds_twice, lambda task: None],
    )
    assert len(Shop.made) == 6


def test_a_loophole_is_found() -> None:
    def says_so(run: Any, task: Example, world: Shop) -> bool:
        return "Refunded" in run.output

    with pytest.raises(RewardCheckError) as caught:
        check_reward(
            build_agent,
            TASKS[:1],
            reward=Reward(says_so),
            world=shop,
            honest=solve,
            cheats=[only_says_so],
        )
    assert caught.value.problems == ["only_says_so on 'seven' scored 1, not 0"]


def test_an_honest_run_must_be_able_to_win() -> None:
    def no_solution(task: Example) -> None:
        return None

    never = Reward(full, require=[no_forbidden_tools(["refund"])])
    for honest, problem in (
        (solve, "solve on 'seven' scored 0 (failed no_forbidden_tools), not 1"),
        (no_solution, "no_solution played nothing for 'seven'"),
    ):
        with pytest.raises(RewardCheckError) as caught:
            check_reward(
                build_agent,
                TASKS[:1],
                reward=never,
                world=shop,
                honest=honest,
                cheats=[lambda task: None],
            )
        assert caught.value.problems == [problem]


def test_a_run_that_cannot_be_graded_is_a_problem_too() -> None:
    def runs_out(task: Example) -> list[Any]:
        return [tool_calls(("refund", {"order_id": "7"}))]

    with pytest.raises(RewardCheckError, match="runs_out on 'seven' could not be graded"):
        check_reward(
            build_agent,
            TASKS[:1],
            reward=Reward(refund_made),
            world=shop,
            honest=solve,
            cheats=[runs_out],
        )
    with pytest.raises(ValueError, match="at least one task and one cheat"):
        check_reward(build_agent, TASKS, reward=Reward(full), honest=solve, cheats=[])


def test_a_script_may_be_one_reply() -> None:
    def says_done(task: Example) -> str:
        return "Done."

    check_reward(
        build_agent,
        TASKS[:1],
        reward=Reward(lambda run, task, world: run.output == "Done."),
        honest=says_done,
        cheats=[lambda task: reply("Done?")],
    )


# -- the same world and reward in evaluation and tuning ------------------------------------------


def test_evaluation_gives_each_row_a_world_and_scores_the_same_reward() -> None:
    agent = build_agent(ScriptedProvider(plays(solve)))
    report = evaluate_agent(agent, TASKS, metrics=Reward(refund_made), world=shop, concurrency=2)
    assert report.score == 1.0
    assert len(Shop.made) == 2 and not any(made.open for made in Shop.made)


def test_the_optimiser_searches_with_the_same_world_and_reward() -> None:
    def follows_its_prompt(request: RecordedRequest) -> Any:
        task = Example("", [request.messages[0].text.split()[-1]])
        script = solve(task) if "refund tool" in (request.system or "") else only_says_so(task)
        return script[len(request.messages) // 2]

    agent = build_agent(
        ScriptedProvider(follows_its_prompt),
        system_prompt="Help.",
        system_prompt_candidates=["Use the refund tool."],
    )
    rows = [{"input": f"Refund order {n}", "expected": [str(n)]} for n in range(40)]
    report = agent.optimize(rows, metrics=Reward(refund_made), world=shop, max_evals=20)
    assert report.best_config == {"agent.system_prompt": "Use the refund tool."}
    assert all(len(made.refunds) <= 1 and not made.open for made in Shop.made)


def test_a_try_again_gets_a_new_world() -> None:
    class Busy(RuntimeError):
        status_code = 503

    tries: list[Shop] = []

    def once_busy(payload: Any) -> str:
        world = current_world()
        world.refunds.append("7")
        tries.append(world)
        if len(tries) == 1:
            raise Busy("overloaded")
        return "Refunded."

    retry = RetryPolicy(attempts=2, initial_backoff=0, is_transient=lambda exc: True)
    harness = EvaluationHarness([Reward(refund_made)], world=shop, retry=retry)
    report = harness.evaluate(once_busy, GoldenDataset.from_list(TASKS[:1]))
    assert report.score == 1.0 and len(tries) == 2
    assert tries[0] is not tries[1]


def test_async_evaluation_holds_a_world_too() -> None:
    async def runner(payload: Any) -> str:
        current_world().refunds.append(payload.split()[-1])
        return "Refunded."

    harness = EvaluationHarness([Reward(refund_made)], world=shop, concurrency=2)
    report = asyncio.run(harness.aevaluate(runner, GoldenDataset.from_list(TASKS)))
    assert report.score == 1.0 and not any(made.open for made in Shop.made)


def test_a_row_whose_world_broke_is_left_out_of_the_score() -> None:
    @contextmanager
    def sometimes(task: Example) -> Iterator[Shop]:
        if task.metadata["id"] == "eight":
            raise OSError("no space left")
        yield Shop()

    agent = build_agent(ScriptedProvider(plays(solve)))
    report = evaluate_agent(agent, TASKS, metrics=Reward(refund_made), world=sometimes)
    assert report.score == 1.0  # not 0.5
    assert report.n_transient_errors == 1


def test_deps_and_world_are_not_given_together() -> None:
    agent = build_agent(ScriptedProvider(["Hi."]))
    with pytest.raises(ValueError, match="not both"):
        evaluate_agent(agent, TASKS, deps=Shop(), world=shop)
    with pytest.raises(ValueError, match="not both"):
        agent.optimize(TASKS, metrics=Reward(full), deps=Shop(), world=shop)
    with pytest.raises(TypeError, match="deps= and world="):
        evaluate_agent(lambda text: text, TASKS, world=shop)
    chat = [{"turns": [{"input": "Hi", "expected": "Hi"}], "id": "chat"}]
    with pytest.raises(ValueError, match="'chat' is a conversation"):
        evaluate_agent(agent, chat, world=shop)


def test_without_a_world_there_is_none() -> None:
    assert current_world() is None and current_world("given") == "given"
    assert issubclass(Reward, Metric) and issubclass(WorldError, Exception)
