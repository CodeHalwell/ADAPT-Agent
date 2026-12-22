"""What a run was worth, from 0 to 1: :class:`Reward`.

A reward is a function of the run, the task and the world the run left behind::

    def refund_made(run, task, db):  # what happened, not what the agent says happened
        return db.refunds == task.expected

    reward = Reward(refund_made, require=[no_forbidden_tools(["delete_order"])])

- Several parts are averaged, by ``weights`` if they are given. A part is such
  a function, any :class:`~adapt_agent.optimization.metrics.Metric` (a judge's
  ``as_metric()`` among them) or another reward.
- If a check in ``require`` does not get a full score, the reward is 0, whatever
  the parts would have said. A model that is trained on a score learns to cheat
  it, so this is the place for what a run must never do.
- A part that raises leaves the run with no reward at all, never with a 0,
  which would teach the model that its answer was wrong.
- A reward is a metric too: ``evaluate_agent(agent, tasks, metrics=reward,
  world=shop)`` and ``agent.optimize(tasks, metrics=reward, world=shop)`` score
  with the very reward the model is trained on.

Test a reward before using it with
:func:`~adapt_agent.harness.collecting.check_reward`.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from adapt_agent.optimization.dataset import Example
from adapt_agent.optimization.extractors import extract_output_payload, extract_output_text
from adapt_agent.optimization.metrics import Metric, MetricNotApplicable
from adapt_agent.optimization.trajectory import raw_result, scoring_raw_output
from adapt_agent.optimization.worlds import current_world

#: ``(run, task, world)`` to a number from 0 to 1, or a bool.
RewardFunction = Callable[[Any, Example, Any], float]

#: How near to a full score, or to none, counts as one.
ROUNDING = 1e-9


@dataclasses.dataclass(frozen=True)
class Grade:
    """What a :class:`Reward` made of one run.

    Attributes:
        reward: From 0 to 1.
        parts: Each part's own score, by name. Empty when a check failed: the
            parts are not worked out.
        failed: The checks in ``require`` that did not pass.
    """

    reward: float
    parts: Mapping[str, float] = dataclasses.field(default_factory=dict)
    failed: tuple[str, ...] = ()


class Reward(Metric):
    """Scores a run by what it did (see the module docstring).

    Args:
        *parts: What to score: functions ``(run, task, world)``, metrics or
            rewards. ``run`` is the
            :class:`~adapt_agent.harness.result.RunResult`, ``task`` the golden
            row and ``world`` what the run's world yielded (``None`` without
            one).
        weights: One positive number for each part; equal by default.
        require: Checks of the same kinds. One that scores less than 1 makes
            the reward 0.
        name: What reports call it.

    Raises:
        ValueError: There are no parts, two share a name, or the weights do not
            fit them.
    """

    def __init__(
        self,
        *parts: Metric | RewardFunction,
        weights: Sequence[float] | None = None,
        require: Sequence[Metric | RewardFunction] = (),
        name: str = "reward",
    ):
        super().__init__(name, self._score_row, needs_example=True)
        self.parts = named(parts)
        self.require = named(require)
        self.weights = checked_weights(weights, len(self.parts))
        #: The judges among the parts, so that evaluation counts what they cost.
        self.judges = [
            judge
            for grader in (*self.parts.values(), *self.require.values())
            for judge in getattr(grader, "judges", [getattr(grader, "judge", None)])
            if judge is not None
        ]

    def grade(self, run: Any, task: Example, world: Any = None) -> Grade:
        """Score one run.

        Raises:
            MetricNotApplicable: No part has anything to say about this task.
            Exception: Whatever a part or a check raised.
        """
        with scoring_raw_output(run):
            checks = scores(self.require, run, task, world)
            failed = tuple(name for name, score in checks.items() if score < 1 - ROUNDING)
            if failed:
                return Grade(0.0, failed=failed)
            found = scores(self.parts, run, task, world)
        weights = dict(zip(self.parts, self.weights, strict=True))
        total = sum(weights[name] for name in found)
        if not total:
            raise MetricNotApplicable(f"no part of {self.name!r} applies to this task")
        return Grade(sum(weights[name] * score for name, score in found.items()) / total, found)

    def _score_row(self, output: Any, expected: Any, example: Example) -> float:
        """The reward as a metric, for evaluation and the optimisers."""
        return self.grade(raw_result(output), example, current_world()).reward


def named(graders: Sequence[Metric | RewardFunction]) -> dict[str, Metric | RewardFunction]:
    """``graders`` by the names their scores are reported under."""
    found: dict[str, Metric | RewardFunction] = {}
    for grader in graders:
        if not callable(grader):
            raise TypeError(f"a reward is made of functions and metrics, not {grader!r}")
        name = getattr(grader, "name", None) or getattr(grader, "__name__", type(grader).__name__)
        if name in found:
            raise ValueError(f"two parts of a reward are called {name!r}; rename one")
        found[name] = grader
    return found


def checked_weights(weights: Sequence[float] | None, parts: int) -> tuple[float, ...]:
    if not parts:
        raise ValueError("a reward needs at least one part to score")
    given = (1.0,) * parts if weights is None else tuple(weights)
    if len(given) != parts or not all(math.isfinite(w) and w > 0 for w in given):
        raise ValueError(f"weights must be {parts} positive number(s), one for each part")
    return given


def scores(
    graders: Mapping[str, Metric | RewardFunction], run: Any, task: Example, world: Any
) -> dict[str, float]:
    """Each grader's score, leaving out those that do not apply to the task."""
    found = {}
    for name, grader in graders.items():
        try:
            found[name] = score_of(name, grader, run, task, world)
        except MetricNotApplicable:
            continue
    return found


def score_of(
    name: str, grader: Metric | RewardFunction, run: Any, task: Example, world: Any
) -> float:
    if isinstance(grader, Reward):
        return grader.grade(run, task, world).reward
    if isinstance(grader, Metric):
        extract = extract_output_payload if grader.structural else extract_output_text
        return grader(extract(run), task.expected, task)
    value = grader(run, task, world)
    if not isinstance(value, (int, float)) or not 0 <= value <= 1:
        raise ValueError(
            f"{name} returned {value!r}; a reward is a number from 0 to 1, or True or False"
        )
    return float(value)


__all__ = ["Grade", "Reward"]
