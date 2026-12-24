"""Thousands of accents on one letter, read in one pass and as Python reads them.

Normalizing puts the marks behind a letter in the order of their combining class.
A Python without the fix for CVE-2026-3276 takes time for that which grows with
the square of their number, in one call that the scan budget cannot interrupt, so
``normalized`` sorts a long run first. The tests hold it to Python's own result, to
missing no kind of mark, and to its use wherever text from outside is normalized.
That last one looks at what Python is given to sort rather than at the clock, so it
fails on any Python and not only on one without the fix.
"""

from __future__ import annotations

import itertools
import sys
import unicodedata
from collections.abc import Callable

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from adapt_agent import AdversarialDefense, Firewall
from adapt_agent.integrations.claude_agent import mentioned_files
from adapt_agent.security import _text
from adapt_agent.security._text import fold_for_matching, nfkc_length_exceeds, normalized
from tests.test_adversarial import within_ratio

#: Marks of several classes, characters spelled out as marks, letters that take marks, and others.
CHARS = [
    *"\u0301\u0315\u0316\u0327\u0344\u0345\u3099\u302e\U0001d165\U0001e94a",
    *"\u0f71\u0f73\u0f75\u0f81\uff9e\uff9f",
    *"aéệがｶ각ﬁ 😀𝐢\U0001d160",
    *"\u034f\u200d",
]

STRETCHES = st.builds(
    lambda chars, length: "".join(itertools.islice(itertools.cycle(chars), length)),
    st.lists(st.sampled_from(CHARS), min_size=1, max_size=6),
    st.integers(0, 2 * _text._LONG_MARK_RUN),
)


@pytest.mark.parametrize("form", ["NFC", "NFKC", "NFKD"])
@given(text=st.lists(STRETCHES, max_size=4).map("".join))
@example(text="a" + "\u0315\u0316" * 50)
@example(text="a" + "𝐢" * 50 + "\u0315\u0316" * 20 + "𝐢")
@example(text="ｶ" + "\u0315\uff9e" * 50)
@settings(max_examples=300, deadline=None)
def test_the_result_is_pythons_own(form: str, text: str) -> None:
    assert normalized(form, text) == unicodedata.normalize(form, text)


def test_no_kind_of_mark_is_missed() -> None:
    """Every character of Unicode that is spelled out as marks alone counts towards a run."""
    find = _text.long_mark_run().fullmatch
    missed = [
        f"U+{ord(char):04X}"
        for char in map(chr, range(sys.maxunicode + 1))
        if all(map(unicodedata.combining, unicodedata.normalize("NFKD", char)))
        and find(char * _text._LONG_MARK_RUN) is None
    ]
    assert missed == []


def left_to_sort(form: str, text: str) -> int:
    """The length of the longest run that Python has to sort to give ``text`` its ``form``."""
    spelling = "NFKD" if "K" in form else "NFD"
    chars = "".join(unicodedata.normalize(spelling, char) for char in text)
    longest = 0
    for marks, run in itertools.groupby(chars, key=lambda char: unicodedata.combining(char) > 0):
        classes = [unicodedata.combining(char) for char in run]
        if marks and classes != sorted(classes):
            longest = max(longest, len(classes))
    return longest


def firewall_check(text: str) -> bool:
    firewall = Firewall(normalize=True)
    firewall.add_blocked_pattern("secret")
    return firewall.check_input(text)


#: What reads text from outside, and normalizes it.
READERS: dict[str, Callable[[str], object]] = {
    "folding": fold_for_matching,
    "length, far from the limit": lambda text: nfkc_length_exceeds(text, 10 * len(text)),
    "length, close to the limit": lambda text: nfkc_length_exceeds(text, len(text)),
    "detector": AdversarialDefense().analyze_input,
    "firewall": firewall_check,
    "files named in a prompt": lambda text: mentioned_files(f"@{text}", ""),
}

#: Pairs that sorting has to pull apart, each repeated behind one letter.
PAIRS = {
    "accents": "\u0315\u0316",
    "marks that stay in the text": "\u0301\u302e",
    "marks beyond U+FFFF": "\U0001d165\U0001e94a",
    "one spelled out as a mark": "\u0301\uff9e",
    "apart until an invisible character goes": "\u302e\u034f\U0001d165\u034f",
}


@pytest.mark.parametrize("pair", PAIRS.values(), ids=PAIRS)
@pytest.mark.parametrize("read", READERS.values(), ids=READERS)
def test_python_is_given_no_long_run_to_sort(
    read: Callable[[str], object], pair: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    given_to_python: set[tuple[str, str]] = set()
    normalize = unicodedata.normalize

    def watched(form: str, text: str) -> str:
        given_to_python.add((form, text))
        return normalize(form, text)

    monkeypatch.setattr(unicodedata, "normalize", watched)
    read("a" + pair * 500)
    monkeypatch.undo()
    assert max(len(text) for _, text in given_to_python) > 500
    assert max(itertools.starmap(left_to_sort, given_to_python)) < _text._LONG_MARK_RUN


@pytest.mark.timing
@pytest.mark.parametrize("pair", PAIRS.values(), ids=PAIRS)
def test_sixteen_times_the_marks_take_about_sixteen_times_as_long(pair: str) -> None:
    """And not 256."""
    defense = AdversarialDefense()
    texts = ["a" + pair * (size // len(pair)) for size in (2_500, 40_000)]
    ok, seconds = within_ratio(
        [lambda text=text: defense.analyze_input(text) for text in texts], limit=64
    )
    assert ok, seconds
