"""Replies and texts that kept the judge reading: each run of spaces is now read once.

A judge model that gets stuck on spaces or line breaks, or a graded answer with a
``<`` in front of thousands of them, used to take time that grew with the square of
their number: 16,000 took up to four seconds.
"""

from __future__ import annotations

import random
import re
from functools import partial

import pytest

from adapt_agent.optimization import judge
from adapt_agent.optimization.judge import LLMJudge
from tests.test_adversarial import within_ratio

#: Every expression with a run of spaces beside another.
READ_ONCE = [
    judge._FENCE_TAG_RE,
    judge._VERDICT_TAIL_RE,
    judge._LABELED_SCORE_RE,
    judge._BARE_SCORE_RE,
    judge._STANDALONE_SCORE_RE,
    judge._RATING_LINE_RE,
    judge._RATING_LEAD_RE,
]

_REPLY_SOUP = [
    "score", "Rating", "Final ", "overall ", "grade", " ", "  ", "\t", "\n", ":", "=", " is ",
    "of", "8", "10", "7.5", "-3", "/", " out of ", ".", ",", "-", "**", "`", '"', ")", "}", "x",
    "<", ">", "</", "< /", "response", "criteria", ' index="2"', "</verdict>", '{"score": 8}',
]  # fmt: skip


@pytest.mark.parametrize("seed", range(4))
def test_reading_spaces_once_finds_the_same(seed: int) -> None:
    """What follows a run of spaces never starts with one, so giving some back cannot help."""
    rng = random.Random(seed)
    plain = [re.compile(p.pattern.replace("*+", "*"), p.flags) for p in READ_ONCE]
    for _ in range(1500):
        text = "".join(rng.choice(_REPLY_SOUP) for _ in range(rng.randint(1, 12)))
        for now, before in zip(READ_ONCE, plain, strict=True):
            assert now.pattern != before.pattern
            found = [(m.span(), m.groups()) for m in now.finditer(text)]
            assert found == [(m.span(), m.groups()) for m in before.finditer(text)], text


SLOW_SHAPES = [
    ("a fence's tag", partial(judge.fence, "response"), lambda n: "<" + "\t" * n),
    ("a label", lambda text: judge.labeled_or_bare_score(text, 10), lambda n: "score" + " " * n),
    ("a rating", lambda text: judge.standalone_score(text, 10), lambda n: "8" + " " * n + "x"),
    ("a verdict", judge.extract_verdict, lambda n: '{"score": 8}' + "`" * n + "x"),
]


@pytest.mark.timing
@pytest.mark.parametrize(("label", "read", "build"), SLOW_SHAPES)
def test_what_follows_is_read_once(label: str, read, build) -> None:
    """Sixteen times the text takes about sixteen times as long, not 256."""
    linear, elapsed = within_ratio([partial(read, build(size)) for size in (500, 8000)], 64)
    assert linear, (label, elapsed)


def test_a_reply_nested_too_deep_to_read_is_a_grading_error() -> None:
    """As any other reply without a verdict, and not an exception out of ``score``."""
    verdict = LLMJudge(lambda prompt: '{"score": ' + "[" * 100_000).score("question", "answer")
    assert verdict.metadata["error_kind"] == "unparseable"
