"""A judge given as a function must not get the grades of another one from a cache.

Every function was known to the cache as "function", so a stricter judge, or one that asks a
better model, was handed the grades of the one before it. Changing the judge changed nothing.
"""

from __future__ import annotations

import gc
import json
from functools import partial
from pathlib import Path
from typing import Any

import pytest

from adapt_agent.optimization import LLMJudge, VerdictCache
from adapt_agent.optimization.providers import CallableProvider, EchoProvider


def grading(points: int) -> str:
    return json.dumps({"score": points, "reasoning": "as agreed"})


def lenient(prompt: str, system: str | None = None) -> str:
    return grading(10)


def strict(prompt: str, system: str | None = None) -> str:
    return grading(1)


class Client:
    """What a team may have of its own: a client with a method that grades."""

    def __init__(self, points: int) -> None:
        self.points = points
        self.asked = 0

    def grade(self, prompt: str, system: str | None = None) -> str:
        self.asked += 1
        return grading(self.points)

    __call__ = grade


class Named:
    """A judge of one's own that says which model it asks, as every provider does."""

    def __init__(self, function: Any, model: str) -> None:
        self.function, self.model = function, model

    def __call__(self, prompt: str, system: str | None = None) -> str:
        return str(self.function(prompt, system=system))


def grade(judge: Any, cache: Any) -> float:
    return LLMJudge(judge, cache=cache).score("q", "a").score


@pytest.mark.parametrize(
    ("first", "second"),
    [
        (lenient, strict),
        (lambda p, system=None: grading(10), lambda p, system=None: grading(1)),
        (partial(lenient), partial(strict)),
        (Client(10).grade, Client(1).grade),
        (Client(10), Client(1)),
        (CallableProvider(lenient), CallableProvider(strict)),
        (EchoProvider(template=grading(10)), EchoProvider(template=grading(1))),
    ],
    ids=["function", "lambda", "partial", "method", "object", "provider", "echo"],
)
def test_two_judges_do_not_share_their_grades(first: Any, second: Any) -> None:
    cache = VerdictCache()
    assert [grade(first, cache), grade(second, cache)] == [1.0, 0.1]
    assert (cache.hits, cache.misses) == (0, 2)


def test_the_same_function_is_still_asked_once() -> None:
    client, cache = Client(8), VerdictCache()
    assert [grade(client.grade, cache) for _ in range(3)] == [0.8] * 3
    judge = LLMJudge(client, cache=True)
    assert [judge.score("q", "a").score for _ in range(3)] == [0.8] * 3
    assert client.asked == 2


def test_a_function_that_is_gone_leaves_its_grades_to_nobody() -> None:
    """Python gives the ``id()`` of an object that is gone to a later one."""
    cache = VerdictCache()
    for points in range(1, 9):
        assert grade(partial(lambda p, system, n: grading(n), n=points), cache) == points / 10
        gc.collect()


@pytest.mark.parametrize(
    "judge",
    [lenient, partial(lenient), Client(1).grade, Client(1), CallableProvider(lenient)],
    ids=["function", "partial", "method", "object", "provider"],
)
def test_a_file_of_grades_needs_a_name(judge: Any, tmp_path: Path) -> None:
    for cache in (tmp_path / "verdicts.jsonl", VerdictCache(tmp_path / "verdicts.jsonl")):
        with pytest.raises(ValueError, match=r"CallableProvider\(function, model='my-judge-1'\)"):
            LLMJudge(judge, cache=cache)
    assert not (tmp_path / "verdicts.jsonl").exists()


@pytest.mark.parametrize(
    "named",
    [lambda function, name: CallableProvider(function, model=name), Named],
    ids=["provider", "own class"],
)
def test_with_a_name_a_file_serves_the_next_run(named: Any, tmp_path: Path) -> None:
    path = tmp_path / "verdicts.jsonl"
    assert grade(named(lenient, "judge-1"), path) == 1.0
    assert grade(named(strict, "judge-1"), path) == 1.0  # the same name, so the same judge
    assert grade(named(strict, "judge-2"), path) == 0.1


def test_a_judge_replaced_later_does_not_reach_the_next_run(tmp_path: Path) -> None:
    for function, points in ((lenient, 1.0), (strict, 0.1)):
        judge = LLMJudge(CallableProvider(lenient, model="x"), cache=tmp_path / "verdicts.jsonl")
        judge.complete = function
        assert judge.score("q", "a").score == points
