"""Whether training helped: :func:`compare`.

A model that does better on the tasks it was trained on has shown little. Keep
some tasks back, and compare the trained agent on those with what you had, and
with what a tuned prompt gives for far less::

    result = compare(
        trained,
        {"original": build_agent(before), "tuned prompt": tuned},
        held_out, reward=reward, world=shop, runs=4,
    )
    print(result.summary())

Each task's runs are averaged, and the averages are compared pair by pair with
the test the optimisers use. The summary also shows what the reward leaves out:
calls the gate blocked, turns and tokens. A model can win its reward and get
worse at those.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from adapt_agent.harness._waiting import run_to_completion
from adapt_agent.harness.agent import Agent
from adapt_agent.harness.collecting import Collected, Group, acollect, checked_tasks
from adapt_agent.harness.rewards import Reward
from adapt_agent.optimization.dataset import GoldenDataset
from adapt_agent.optimization.significance import PairedComparison, compare_rows
from adapt_agent.optimization.worlds import World

#: What :attr:`Comparison.sides` calls the agent that was trained.
TRAINED = "trained"


@dataclasses.dataclass(frozen=True)
class Comparison:
    """What :func:`compare` returns.

    Attributes:
        sides: Every agent's runs, by name: ``"trained"`` first.
        tests: For each agent it was compared with, whether the trained one did
            better: its ``delta`` is the gain in the mean reward.
    """

    sides: Mapping[str, Collected]
    tests: Mapping[str, PairedComparison]

    @property
    def better(self) -> bool:
        """Whether the trained agent beat every other one by more than chance."""
        return all(test.significant for test in self.tests.values())

    def summary(self) -> str:
        """The scores, what they leave out, and the verdicts, as text."""
        lines = [side_line(name, side) for name, side in self.sides.items()]
        for name, test in self.tests.items():
            verdict = "better" if test.significant else "not shown to be better"
            lines.append(
                f"trained against {name}: {test.delta:+.2f} over {test.n_rows} task(s), "
                f"p = {test.p_value:.3f}: {verdict}"
            )
            if test.n_rows < test.min_rows:
                lines.append(f"  too few tasks to show anything: it takes {test.min_rows}")
        return "\n".join(lines)


def side_line(name: str, side: Collected) -> str:
    """One agent's scores, and per run what the reward does not see."""
    finished = [run for run in side.runs if run.result is not None]
    rewards = [run.reward for run in side.runs if run.reward is not None]
    count = max(len(finished), 1)
    turns = sum(run.result.trajectory.steps or 0 for run in finished if run.result) / count
    tokens = sum(run.result.usage.total_tokens for run in finished if run.result) / count
    blocked = sum(len(run.blocked) for run in finished) / count
    costs = [run.result.cost_usd for run in finished if run.result and run.result.cost_usd]
    reward = f"{sum(rewards) / len(rewards):.2f}" if rewards else "none"
    line = (
        f"{name}: reward {reward}; a run takes {turns:.1f} turns and {tokens:,.0f} tokens, "
        f"with {blocked:.2f} blocked call(s)"
    )
    if costs:
        line += f", ${sum(costs) / count:.4f}"
    return f"{line}; {len(side.ungraded)} not graded" if side.ungraded else line


def mean_reward(group: Group) -> float | None:
    return sum(group.rewards) / len(group.rewards) if group.rewards else None


def compare(
    trained: Agent,
    against: Mapping[str, Agent],
    tasks: GoldenDataset | Iterable[Any] | str | Path,
    *,
    reward: Reward,
    world: World | None = None,
    runs: int = 4,
    concurrency: int = 8,
    alpha: float = 0.05,
) -> Comparison:
    """Run every agent on ``tasks`` and test whether ``trained`` does better
    (see the module docstring).

    Args:
        trained: The agent on the trained model.
        against: What to compare it with, by name.
        tasks: Golden rows the model was not trained on.
        reward: What scores a run.
        world: What gives each run its ``deps``.
        runs: Runs of each task for each agent, averaged.
        concurrency: Runs going at once.
        alpha: The significance level.
    """
    if not against or TRAINED in against:
        raise ValueError(f"against= names what to compare with, and not {TRAINED!r}")
    data = checked_tasks(tasks)

    async def play_all() -> dict[str, Collected]:
        return {
            name: await acollect(
                agent, data, reward=reward, world=world, runs=runs, concurrency=concurrency
            )
            for name, agent in {TRAINED: trained, **against}.items()
        }

    sides = run_to_completion(play_all)
    rows = {name: [mean_reward(group) for group in side] for name, side in sides.items()}
    return Comparison(
        sides,
        {
            name: compare_rows(rows[name], rows[TRAINED], alpha=alpha, repeats=runs)
            for name in against
        },
    )


__all__ = ["Comparison", "compare"]
