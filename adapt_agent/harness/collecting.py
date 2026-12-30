"""Playing an agent's tasks to train on: :func:`collect`, and :func:`check_reward`.

::

    groups = collect(agent, tasks, reward=reward, world=shop, runs=8)
    print(groups.summary())

Each task (a golden row) is run several times, each run in a world of its own
(see :mod:`adapt_agent.optimization.worlds`), and each run is scored by the
:class:`~adapt_agent.harness.rewards.Reward`. A trainer compares the runs of a
task with one another, so a task that every run solves, or none does, teaches it
nothing: :meth:`Collected.summary` lists those.

- **A run that could not be graded has no reward**, and is not a 0: its world
  could not be set up, a provider or a tool server was down, or the grader
  raised. :attr:`ScoredRun.error` says why.
- **A run that reached a limit is graded** on what it left behind.
- **The gate stays on.** A run it stopped scores the lowest there is: 0, or less
  for a reward with ``bounds``. The verdicts of a run that went on are in :attr:`ScoredRun.blocked`, beside the reward and not part of
  it, unless a check in the reward's ``require`` reads them.
- **Nobody is there to approve a call**, so an agent that would wait for a
  person is refused.
- **Runs that wait for the model are sampled together** if it is a
  :class:`~adapt_agent.harness.policy.SampledPolicy` with a ``sample_batch``
  (see :mod:`~adapt_agent.harness.batching`): up to ``concurrency`` at a time.
- A tool that fails is answered with its error, as in any run. If that should
  not count against the model, have the reward raise when it finds one.

:func:`check_reward` plays scripts in place of the model, to test a reward
before anything is trained on it. None of this needs a trainer, or a model that
records its tokens: with another provider, :attr:`ScoredRun.rollout` is ``None``.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from adapt_agent._threads import on_worker_thread
from adapt_agent.core.messages import ModelResponse, ToolUseBlock
from adapt_agent.exceptions import AdaptError, SecurityBlockedError
from adapt_agent.harness import loop
from adapt_agent.harness._waiting import run_to_completion
from adapt_agent.harness.agent import Agent
from adapt_agent.harness.batching import Batches
from adapt_agent.harness.result import GateVerdict, RunResult
from adapt_agent.harness.rewards import ROUNDING, Grade, Reward
from adapt_agent.harness.rollout import Rollout, RolloutRecorder
from adapt_agent.harness.testing import ScriptedProvider
from adapt_agent.optimization.dataset import Example, GoldenDataset
from adapt_agent.optimization.providers import ModelProvider
from adapt_agent.optimization.worlds import HeldWorld, World, in_world, showing, task_name

logger = logging.getLogger(__name__)

#: A model to the agent that runs on it, new each time.
BuildAgent = Callable[[ModelProvider], Agent]
#: A task to what a :class:`~adapt_agent.harness.testing.ScriptedProvider` plays for it.
Script = Callable[[Example], Any]


@dataclasses.dataclass(frozen=True)
class ScoredRun:
    """One run of a task.

    Attributes:
        task: The golden row.
        reward: From 0 to 1, or less than 0 for a reward whose ``bounds`` allow
            it; ``None`` when the run could not be graded.
        parts: Each part of the reward's own score, by name.
        failed: The checks in the reward's ``require`` that did not pass.
        result: The run's result, or ``None`` when it raised.
        rollout: The tokens to train on, kept even when the run raised;
            ``None`` when the model does not record them.
        error: Why the run was stopped, or could not be graded.
    """

    task: Example
    reward: float | None = None
    parts: Mapping[str, float] = dataclasses.field(default_factory=dict)
    failed: tuple[str, ...] = ()
    result: RunResult | None = None
    rollout: Rollout | None = dataclasses.field(default=None, repr=False)
    error: str | None = None

    @property
    def solved(self) -> bool:
        """Whether the run got the full reward."""
        return self.reward is not None and self.reward >= 1 - ROUNDING

    @property
    def blocked(self) -> list[GateVerdict]:
        """What the gate blocked in a run that went on."""
        return [] if self.result is None else self.result.blocked


@dataclasses.dataclass(frozen=True)
class Group:
    """Every run of one task."""

    task: Example
    runs: tuple[ScoredRun, ...]

    @property
    def rewards(self) -> tuple[float, ...]:
        """The rewards of the runs that were graded."""
        return tuple(run.reward for run in self.runs if run.reward is not None)

    @property
    def pass_rate(self) -> float | None:
        """The share of graded runs that got the full reward."""
        graded = len(self.rewards)
        return sum(run.solved for run in self.runs) / graded if graded else None

    @property
    def teaches(self) -> bool:
        """Whether some runs did better than others, which is what is learnt from."""
        return bool(self.rewards) and max(self.rewards) - min(self.rewards) > ROUNDING


@dataclasses.dataclass(frozen=True)
class Collected:
    """What :func:`collect` returns: a :class:`Group` for each task, in order."""

    groups: tuple[Group, ...]

    def __iter__(self) -> Iterator[Group]:
        return iter(self.groups)

    def __len__(self) -> int:
        return len(self.groups)

    @property
    def runs(self) -> list[ScoredRun]:
        """Every run of every task."""
        return [run for group in self.groups for run in group.runs]

    @property
    def pass_rate(self) -> float | None:
        """The share of graded runs, over every task, that got the full reward."""
        return Group(Example(None), tuple(self.runs)).pass_rate

    @property
    def always(self) -> list[Example]:
        """Tasks every graded run solved."""
        return [group.task for group in self.groups if group.pass_rate == 1]

    @property
    def never(self) -> list[Example]:
        """Tasks no graded run scored more than 0 on."""
        return [group.task for group in self._unsolved]

    @property
    def _unsolved(self) -> list[Group]:
        return [g for g in self.groups if g.rewards and max(g.rewards) <= ROUNDING]

    @property
    def ungraded(self) -> list[ScoredRun]:
        """Runs with no reward."""
        return [run for run in self.runs if run.reward is None]

    def summary(self) -> str:
        """The pass rate, the tasks that teach nothing, and what the reward
        leaves out, as text. One run of a task cannot show that it teaches
        nothing, so those are listed only when there were more. A task that was
        never solved still teaches something if penalties told its runs apart,
        so it is listed as such."""
        runs = self.runs
        rate = "none graded" if self.pass_rate is None else f"{self.pass_rate:.0%} solved"
        lines = [f"{len(self)} task(s), {len(runs)} run(s): {rate}"]
        if len(runs) > len(self):
            lines += listed("Always solved", self.always)
            lines += listed("Never solved", [g.task for g in self._unsolved if not g.teaches])
            told_apart = [group.task for group in self._unsolved if group.teaches]
            lines += listed("Never solved, but some runs did worse than others", told_apart)
        for error, times in Counter(run.error for run in self.ungraded).most_common():
            lines.append(f"Not graded, {times} run(s): {error}")
        blocked = Counter(verdict.tool_name for run in runs for verdict in run.blocked)
        if blocked:
            shown = ", ".join(f"{name} ({times})" for name, times in blocked.most_common())
            lines.append(f"Blocked by the gate: {shown}")
        return "\n".join(lines)


def listed(what: str, tasks: Sequence[Example]) -> list[str]:
    if not tasks:
        return []
    shown = ", ".join(map(task_name, tasks[:5]))
    more = f" and {len(tasks) - 5} more" if len(tasks) > 5 else ""
    return [f"{what}, {len(tasks)} task(s): {shown}{more}"]


def collect(
    agent: Agent,
    tasks: GoldenDataset | Iterable[Any] | str | Path,
    *,
    reward: Reward,
    world: World | None = None,
    runs: int = 8,
    concurrency: int = 8,
) -> Collected:
    """Run ``agent`` on each task ``runs`` times and score every run (see the
    module docstring).

    Args:
        agent: The agent, whose model is the one being trained.
        tasks: Golden rows, as for
            :func:`~adapt_agent.optimization.evals.evaluate_agent`.
        reward: What scores a run.
        world: What gives each run its ``deps``.
        runs: Runs of each task.
        concurrency: Runs going at once, and so the most prompts in a batch for
            a policy with a ``sample_batch``.

    Raises:
        ValueError: The agent can wait for a person, or a row is a conversation.
        TypeError: ``agent`` is not a harness agent. A composition's steps each
            keep a record of their own, so train one agent at a time.
    """
    return run_to_completion(
        lambda: acollect(
            agent, tasks, reward=reward, world=world, runs=runs, concurrency=concurrency
        )
    )


async def acollect(
    agent: Agent,
    tasks: GoldenDataset | Iterable[Any] | str | Path,
    *,
    reward: Reward,
    world: World | None = None,
    runs: int = 8,
    concurrency: int = 8,
) -> Collected:
    """Async twin of :func:`collect`."""
    require_trainable(agent)
    if runs < 1 or concurrency < 1:
        raise ValueError("runs and concurrency must be at least 1")
    data = checked_tasks(tasks)
    free = asyncio.Semaphore(concurrency)
    batches = Batches()

    async def one(task: Example) -> ScoredRun:
        async with free:
            return await play(agent, task, reward, world, batches)

    try:
        played = await asyncio.gather(*(one(task) for task in data for _ in range(runs)))
    finally:
        await batches.close()
    return Collected(
        tuple(
            Group(task, tuple(played[place * runs : (place + 1) * runs]))
            for place, task in enumerate(data)
        )
    )


def require_trainable(agent: Any) -> None:
    """Refuse what cannot be run unattended, and scored as one agent."""
    if not isinstance(agent, Agent):
        raise TypeError(f"expected a harness Agent, not {type(agent).__name__}")
    if agent._can_pause():
        raise ValueError(
            f"agent {agent.name!r} can wait for a person (approve=DEFER or a deferred tool, its "
            "own or a sub-agent's), and nobody is there to answer: give it approve=None, "
            "which refuses those calls, or a function that decides"
        )


def checked_tasks(tasks: GoldenDataset | Iterable[Any] | str | Path) -> list[Example]:
    from adapt_agent.optimization.evals import coerce_dataset

    data = list(coerce_dataset(tasks, input_key=None, expected_key=None))
    for task in data:
        if task.is_conversation:
            raise ValueError(f"task {task_name(task)} is a conversation; a run takes one input")
    return data


async def play(
    agent: Agent, task: Example, reward: Reward, world: World | None, batches: Batches
) -> ScoredRun:
    """One run of ``task``, in a world of its own, and its reward. A run that
    paused has none: a tool source can bring in a deferred tool that
    :func:`require_trainable` could not see. The other runs' ``batches`` wait for
    it until its agent has finished, and not while it is graded."""
    from adapt_agent.optimization.evaluation import require_finished

    recorder = RolloutRecorder(agent.provider) if agent.provider.returns_tokens else None
    held = HeldWorld(world, task)
    result = None
    grade = None
    error = None
    try:
        with batches.run():
            deps = await on_worker_thread(held.open)
            result, stopped = await unless_blocked(agent, task, held, deps, recorder)
        if stopped is not None:
            grade, error = Grade(reward.bounds[0]), describe(stopped)
        else:
            finished = require_finished(result)
            with showing(held):
                grade = await on_worker_thread(in_world, reward.grade, finished, task, deps)
    except Exception as exc:
        logger.warning("A run of %s has no reward: %s", task_name(task), describe(exc))
        error = describe(exc)
    finally:
        await on_worker_thread(held.close)
    rollout = None if result is None else result.rollout
    if result is None and recorder is not None:
        rollout = recorder.rollout(complete=grade is not None)
    if grade is None:
        return ScoredRun(task, result=result, rollout=rollout, error=error)
    return ScoredRun(task, grade.reward, grade.parts, grade.failed, result, rollout, error)


async def unless_blocked(
    agent: Agent, task: Example, held: HeldWorld, deps: Any, recorder: RolloutRecorder | None
) -> tuple[RunResult | None, SecurityBlockedError | None]:
    """The agent's run of ``task``, or the block by the gate that stopped it."""
    try:
        with held.for_call():
            result = await loop.run(
                agent, task.inputs, (), sync_model=False, deps=deps, recorder=recorder
            )
    except SecurityBlockedError as exc:
        return None, exc
    return result, None


def describe(exc: Exception) -> str:
    return f"{type(exc).__name__}: {exc}"


# -- testing a reward ------------------------------------------------------------


class RewardCheckError(AdaptError):
    """A reward did not tell honest runs from cheating ones.

    Attributes:
        problems: One line for each run it got wrong.
    """

    def __init__(self, problems: Sequence[str]):
        self.problems = list(problems)
        super().__init__("The reward cannot be trusted yet:\n  " + "\n  ".join(self.problems))


def check_reward(
    build_agent: BuildAgent,
    tasks: GoldenDataset | Iterable[Any] | str | Path,
    *,
    reward: Reward,
    world: World | None = None,
    honest: Script,
    cheats: Sequence[Script],
) -> None:
    """Play scripts in place of the model, and check that the reward gives
    every honest run 1 and every cheat 0, or less if its ``bounds`` allow it::

        def solve(task):
            return [tool_calls(("refund", {"order_id": task.metadata["order"]})), "Refunded."]

        def only_says_so(task):
            return ["Refunded."]

        check_reward(build_agent, tasks, reward=reward, world=shop,
                     honest=solve, cheats=[only_says_so])

    The scripts' tool calls run for real, in the same worlds and behind the same
    gate as the model's will. Nothing calls a model, unless the agent has others.

    Args:
        build_agent: Returns the agent to train, on the model it is given.
        tasks: Golden rows, as for :func:`collect`.
        reward: The reward to test.
        world: What gives each run its ``deps``.
        honest: A function of the task that returns what to play for it: a
            script for :class:`~adapt_agent.harness.testing.ScriptedProvider`.
        cheats: Such functions that do not do the task, one for each way you can
            think of to look as if they had. A task that a cheat does not suit
            may return ``None``.

    Raises:
        RewardCheckError: A run scored wrongly, or could not be graded.
    """
    data = checked_tasks(tasks)
    if not data or not cheats:
        raise ValueError("a reward is checked against at least one task and one cheat")

    async def problems() -> list[str]:
        scripts = [(honest, 1.0), *((cheat, 0.0) for cheat in cheats)]
        checks = [
            check_script(build_agent, task, reward, world, script, wanted)
            for task in data
            for script, wanted in scripts
        ]
        return [problem for problem in await asyncio.gather(*checks) if problem]

    found = run_to_completion(problems)
    if found:
        raise RewardCheckError(found)


async def check_script(
    build_agent: BuildAgent,
    task: Example,
    reward: Reward,
    world: World | None,
    script: Script,
    wanted: float,
) -> str | None:
    """What is wrong with the reward for ``script``'s run of ``task``, if anything."""
    name = getattr(script, "__name__", repr(script))
    played = script(task)
    if played is None:
        return f"{name} played nothing for {task_name(task)}" if wanted else None
    if isinstance(played, (str, ModelResponse, ToolUseBlock)):
        played = [played]
    agent = build_agent(ScriptedProvider(played))
    require_trainable(agent)
    run = await play(agent, task, reward, world, Batches())
    if run.reward is not None and abs(max(run.reward, 0.0) - wanted) <= ROUNDING:
        return None
    if run.reward is None:
        return f"{name} on {task_name(task)} could not be graded: {run.error}"
    why = f" (failed {', '.join(run.failed)})" if run.failed else ""
    return f"{name} on {task_name(task)} scored {run.reward:g}{why}, not {wanted:g}"


__all__ = [
    "Collected",
    "Group",
    "RewardCheckError",
    "ScoredRun",
    "acollect",
    "check_reward",
    "collect",
]
