"""Sampling many runs in one call: ``SampledPolicy(sample_batch=...)`` in a collection.

What matters here: runs that wait for the model at once are sampled at once; each is
given the reply to its own prompt; and nothing one run does (a slow tool, an error, a
time limit, a lock it shares with the others) leaves the rest waiting for ever.

Everything runs offline: the sampler plays a script, as ``ScriptedPolicy`` does.
"""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Callable, Sequence
from typing import Any

import pytest

from adapt_agent.core.messages import Message
from adapt_agent.harness import (
    Agent,
    Hooks,
    Reward,
    Sample,
    SampledPolicy,
    ScriptedPolicy,
    acollect,
    batching,
    collect,
    tool,
)
from adapt_agent.harness.batching import Batches
from adapt_agent.harness.testing import RecordedRequest, parse_line, render_lines, tool_calls

TASKS = [{"input": f"Order {n}?", "expected": f"order {n} is paid", "id": n} for n in range(4)]


@tool
def lookup(order_id: str) -> str:
    """Look up an order."""
    return f"order {order_id} is paid"


def looks_then_says(request: RecordedRequest) -> Any:
    """Looks up the order it was asked about, then says what it found."""
    last = request.messages[-1]
    if last.tool_results:
        return last.tool_results[0].content
    return tool_calls(("lookup", {"order_id": last.text.split()[1].rstrip("?")}))


def right(run: Any, task: Any, world: Any) -> bool:
    return bool(run.output == task.expected)


class Sampler:
    """Plays a script for a batch of prompts, and keeps the size of each batch."""

    def __init__(self, script: Any = looks_then_says):
        self.play = ScriptedPolicy(script)._play
        self.sizes: list[int] = []
        self.limits: list[int | None] = []
        self.alone = 0

    def batch(self, prompts: Sequence[Sequence[int]], max_tokens: int | None) -> list[Sample]:
        self.sizes.append(len(prompts))
        self.limits.append(max_tokens)
        return [self.play(prompt, max_tokens) for prompt in prompts]

    def one(self, prompt: Sequence[int], max_tokens: int | None) -> Sample:
        self.alone += 1
        return self.play(prompt, max_tokens)

    def policy(self, sample_batch: Any = None, **options: Any) -> SampledPolicy:
        together = sample_batch or self.batch
        return SampledPolicy(render_lines, parse=parse_line, sample_batch=together, **options)


def build(policy: SampledPolicy, **options: Any) -> Agent:
    options.setdefault("tools", [lookup])
    return Agent(model=policy, **options)


@pytest.fixture
def patient(monkeypatch: pytest.MonkeyPatch) -> None:
    """A batch waits for every run, so that its size does not depend on the machine."""
    monkeypatch.setattr(batching, "MAX_WAIT", 60)


@pytest.fixture
def hasty(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(batching, "MAX_WAIT", 0.05)


# -- one call for many runs ------------------------------------------------------------


@pytest.mark.usefixtures("patient")
@pytest.mark.parametrize("awaited", [False, True])
def test_runs_that_wait_for_the_model_at_once_are_sampled_at_once(awaited: bool) -> None:
    sampler = Sampler()

    async def batch(prompts: Any, max_tokens: int | None) -> list[Sample]:
        await asyncio.sleep(0)
        return sampler.batch(prompts, max_tokens)

    policy = sampler.policy(batch if awaited else None)
    groups = collect(build(policy), TASKS, reward=Reward(right), runs=2, concurrency=8)
    assert sampler.sizes == [8, 8]  # one call for each turn, and not one for each run
    assert groups.pass_rate == 1  # each run was given the reply to its own prompt
    assert all(len(run.rollout.calls) == 2 for run in groups.runs if run.rollout)


@pytest.mark.usefixtures("patient")
def test_a_batch_holds_no_more_than_the_runs_going_at_once() -> None:
    sampler = Sampler()
    groups = collect(build(sampler.policy()), TASKS, reward=Reward(right), runs=2, concurrency=3)
    assert groups.pass_rate == 1
    assert max(sampler.sizes) == 3 and sum(sampler.sizes) == 16


@pytest.mark.usefixtures("patient")
def test_runs_of_different_lengths_do_not_wait_for_one_that_has_finished() -> None:
    def some_look(request: RecordedRequest) -> Any:
        asked = request.messages[0].text
        return "Hello." if asked in ("Order 0?", "Order 1?") else looks_then_says(request)

    sampler = Sampler(some_look)
    collect(build(sampler.policy()), TASKS, reward=Reward(right), runs=1)
    assert sampler.sizes == [4, 2]


@pytest.mark.usefixtures("patient")
def test_a_run_that_is_being_graded_holds_nobody_up() -> None:
    """Its grader waits until the others have been sampled again."""
    sampler = Sampler(
        lambda request: "Hello." if "0" in request.messages[0].text else looks_then_says(request)
    )

    def slow(run: Any, task: Any, world: Any) -> bool:
        deadline = time.monotonic() + 5
        while task.metadata["id"] == 0 and len(sampler.sizes) < 2:
            assert time.monotonic() < deadline, "the others waited for the grader"
            time.sleep(0.01)
        return True

    groups = collect(build(sampler.policy()), TASKS, reward=Reward(slow), runs=1)
    assert sampler.sizes == [4, 3] and groups.pass_rate == 1


@pytest.mark.usefixtures("patient")
def test_sub_agents_are_sampled_with_the_other_runs() -> None:
    def script(request: RecordedRequest) -> Any:
        if request.system == "Find it.":
            return looks_then_says(request)
        last = request.messages[-1]
        if last.tool_results:
            return last.tool_results[0].content
        return tool_calls(("finder", {"input": last.text}))

    sampler = Sampler(script)
    policy = sampler.policy()
    finder = Agent(name="finder", model=policy, system_prompt="Find it.", tools=[lookup])
    boss = Agent(name="boss", model=policy, tools=[finder.as_tool()])
    groups = collect(boss, TASKS, reward=Reward(right), runs=1)
    assert groups.pass_rate == 1 and sampler.sizes == [4, 4, 4, 4]


@pytest.mark.usefixtures("patient")
def test_only_prompts_with_the_same_token_limit_share_a_call() -> None:
    sampler = Sampler(lambda request: "Hello.")
    policy = sampler.policy()

    async def ask(batches: Batches, max_tokens: int | None) -> str:
        settings = {} if max_tokens is None else {"max_tokens": max_tokens}
        with batches.run():
            await asyncio.sleep(0)
            return (await policy.arespond([Message.user("Hi")], **settings)).stop_reason

    async def all_at_once() -> list[str]:
        batches = Batches()
        return await asyncio.gather(*(ask(batches, limit) for limit in (None, 5, None, 5)))

    assert asyncio.run(all_at_once()) == ["end_turn", "max_tokens", "end_turn", "max_tokens"]
    assert sorted(zip(sampler.sizes, map(str, sampler.limits), strict=True)) == [
        (2, "5"),
        (2, "None"),
    ]


# -- nobody waits for ever -----------------------------------------------------------------


@pytest.mark.usefixtures("hasty")
def test_runs_that_cannot_all_ask_at_once_do_not_wait_for_each_other() -> None:
    """Two runs hold the lock and wait for a batch; the other two wait for the lock."""
    sampler = Sampler()
    few = asyncio.Semaphore(2)

    async def two_at_a_time(ctx: Any, request: Any, call_next: Any) -> Any:
        async with few:
            return await call_next()

    agent = build(sampler.policy(), hooks=Hooks(around_model=two_at_a_time))

    async def go() -> Any:
        return await asyncio.wait_for(acollect(agent, TASKS, reward=Reward(right), runs=1), 20)

    assert asyncio.run(go()).pass_rate == 1
    assert max(sampler.sizes) == 2 and sum(sampler.sizes) == 8


@pytest.mark.usefixtures("hasty")
def test_a_slow_tool_holds_the_others_up_only_for_a_while() -> None:
    sampler = Sampler()
    others_done = threading.Event()

    @tool(name="lookup")
    def sometimes_slow(order_id: str) -> str:
        """Look up an order."""
        if order_id == "0":
            assert others_done.wait(10), "the others waited for this tool"
        return f"order {order_id} is paid"

    def graded(run: Any, task: Any, world: Any) -> bool:
        if task.metadata["id"] == 1:
            others_done.set()
        return right(run, task, world)

    agent = build(sampler.policy(), tools=[sometimes_slow])
    assert collect(agent, TASKS, reward=Reward(graded), runs=1).pass_rate == 1


@pytest.mark.usefixtures("patient")
def test_a_run_that_runs_out_of_time_leaves_the_others_their_batch() -> None:
    sampler = Sampler()

    async def slow_batch(prompts: Any, max_tokens: int | None) -> list[Sample]:
        await asyncio.sleep(0.4)
        return sampler.batch(prompts, max_tokens)

    policy = sampler.policy(slow_batch)
    hurried, calm = build(policy, max_seconds=0.1), build(policy)

    async def ask(batches: Batches, agent: Agent) -> Any:
        with batches.run():
            await asyncio.sleep(0)
            return await agent.arun("Order 1?")

    async def both() -> Any:
        batches = Batches()
        return await asyncio.gather(ask(batches, hurried), ask(batches, calm))

    late, done = asyncio.run(both())
    assert (late.stop_reason, done.stop_reason) == ("timeout", "end_turn")
    assert done.output == "order 1 is paid" and sampler.sizes == [2, 1]


@pytest.mark.usefixtures("patient")
def test_a_judge_that_asks_the_policy_is_answered_on_its_own() -> None:
    """It asks from another thread, and its run is no longer one that batches wait for."""
    sampler = Sampler(lambda request: "yes")
    policy = sampler.policy()

    def judged(run: Any, task: Any, world: Any) -> bool:
        return policy.complete("Is that right?") == "yes"

    groups = collect(build(policy), TASKS, reward=Reward(judged), runs=1)
    assert groups.pass_rate == 1 and sorted(sampler.sizes) == [1, 1, 1, 1, 4]


# -- what goes wrong -----------------------------------------------------------------------


def broken(prompts: Any, max_tokens: int | None) -> list[Sample]:
    raise ConnectionError("the model is down")


def runs_dry(prompts: Any, max_tokens: int | None) -> list[Sample]:
    return next(iter([]))  # a StopIteration, which no future can hold


def one_short(prompts: Any, max_tokens: int | None) -> list[Sample]:
    return [Sample([1], [-0.5])] * (len(prompts) - 1)


@pytest.mark.usefixtures("patient")
@pytest.mark.parametrize(
    ("sample_batch", "why"),
    [
        (broken, "the model is down"),
        (runs_dry, "StopIteration"),
        (one_short, "sample_batch gave 3 sample(s) for 4 prompt(s)"),
    ],
)
def test_a_batch_that_fails_leaves_its_runs_with_no_reward(
    sample_batch: Callable[..., Any], why: str
) -> None:
    policy = Sampler().policy(sample_batch)
    groups = collect(build(policy), TASKS, reward=Reward(right), runs=1)
    assert [run.reward for run in groups.runs] == [None] * 4
    assert all(why in str(run.error) for run in groups.runs)


@pytest.mark.usefixtures("patient")
def test_a_cancelled_collection_stops_its_batch() -> None:
    stopped: list[bool] = []

    async def go() -> None:
        sampling = asyncio.Event()

        async def never(prompts: Any, max_tokens: int | None) -> list[Sample]:
            sampling.set()
            try:
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                stopped.append(True)
                raise
            raise AssertionError("it was cancelled")

        agent = build(Sampler().policy(never))
        going = asyncio.create_task(acollect(agent, TASKS, reward=Reward(right), runs=1))
        await asyncio.wait_for(sampling.wait(), 5)
        going.cancel()
        with pytest.raises(asyncio.CancelledError):
            await going
        assert stopped == [True]

    asyncio.run(go())


# -- outside a collection --------------------------------------------------------------------


def test_a_run_on_its_own_is_a_batch_of_one_unless_there_is_a_sampler_for_it() -> None:
    sampler = Sampler()
    result = build(sampler.policy()).run("Order 3?")
    assert result.output == "order 3 is paid" and sampler.sizes == [1, 1]

    both = Sampler()
    agent = build(both.policy(sample=both.one))
    assert agent.run("Order 3?").output == "order 3 is paid"
    assert (both.sizes, both.alone) == ([], 2)
    collect(agent, TASKS, reward=Reward(right), runs=1)
    assert both.sizes and both.alone == 2  # a collection asks for the batch


def test_a_policy_needs_a_sampler() -> None:
    with pytest.raises(TypeError, match="needs `sample` or `sample_batch`"):
        SampledPolicy(render_lines, parse=parse_line)
