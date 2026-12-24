"""Numbers as models write them, and which one of them a text gives as its answer.

For :func:`~adapt_agent.optimization.metrics.numeric_close`. :func:`numbers_in`
reads every number in a text at its full value (``-$42``, ``1.5 million``, ``1/2``,
``6.022 × 10²³``), and :func:`answer_in` picks the one the text is about, as in
``The total for the 3 items is $42``.
"""

from __future__ import annotations

import math
import re
from bisect import bisect_left
from itertools import pairwise
from typing import NamedTuple

from adapt_agent.security._text import normalized


class Number(NamedTuple):
    """A number, where it is in :func:`plain` text, and what it is worth.

    ``bare`` leaves out a ``million``, ``k`` or ``/10`` after it, as a reference may,
    but not the rest of a fraction that can be nothing else (``½``).
    """

    start: int
    end: int
    value: float
    bare: float


_FRACTION = r"\\[dt]?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}"
#: Spellings that would not survive NFKC, or that only LaTeX uses, and what to read instead.
_SPELLINGS = [
    (re.compile(pattern), plainly)
    for pattern, plainly in (
        (r"\\(?:text|math)\w*\s*\{([^{}]*)\}", r"\1"),
        (r"(?<=\d)(?:[\u00a0\u2007\u2009\u202f]|\\[,;])(?=\d{3}(?!\d))", "_"),
        (r"(?<=\d)" + _FRACTION, r" \1⁄\2"),
        (_FRACTION, r"\1⁄\2"),
        (r"(?<=\d)(?=[\u00bc-\u00be\u2150-\u215e])", " "),
        (r"\{,\}", ","),
        (r"\\!|\\(?=[ $%])", ""),
        (r"\\(?:times|cdot)\b", "×"),
        (r"\\div\b", "÷"),
    )
]
_RAISED_RE = re.compile("[\u2070\u00b9\u00b2\u00b3\u2074-\u207b]+")
_RAISED = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻", "0123456789+-")
_PLAINER = str.maketrans({"\u2212": "-", "\u2013": "-", "\u2019": "'"})


def plain(text: str) -> str:
    """``text`` with each number spelled in plain characters: ``10⁶`` as ``10^6``, not ``106``."""
    for pattern, plainly in _SPELLINGS:
        text = pattern.sub(plainly, text)
    text = _RAISED_RE.sub(lambda raised: "^" + raised[0].translate(_RAISED), text)
    return normalized("NFKC", text).translate(_PLAINER)


_MONEY = r"(?:(?:\b[A-Z]{1,3})?[$€£¥₹]|\b(?:USD|EUR|GBP|JPY|CHF|CAD|AUD|INR|CNY|Rs\.?))\ ?"
_DIGITS = r"\d++(?:[.,]\d++)*+"
_POWER = r"(?:\ ?\^\ ?|\*\*|\ \*\*\ )[{(]?(?P<NAME>[-+]?\d{1,4})\b[)}]?"
_NUMBER_RE = re.compile(
    rf"""
    (?: (?<![\w.]) (?P<sign>[-+]) (?P<owed>{_MONEY})? | (?P<money>{_MONEY}) (?P<inner>[-+])? )?
    (?: (?<!/) (?:(?P<whole>\d{{1,3}})\ )? (?P<over>{_DIGITS}) \ ?(?P<slash>[/⁄])\ ? (?P<under>{_DIGITS}) (?!\ ?/\ ?\d)
      | (?P<digits>
            \d{{1,3}} (?: (?:_\d{{3}})+ | (?:'\d{{3}})+ | (?:\ \d{{3}}){{2,}} | (?:\ 000)+ ) (?!\d) (?:[.,]\d+)?
          | {_DIGITS} | [.,]\d+ )
        (?: [eE](?P<exponent>[-+]?\d+) | \ ?[×x*·⋅]\ ?10{_POWER.replace("NAME", "ten")}
          | {_POWER.replace("NAME", "power")} )?
        (?: [\ -]{{0,3}} (?P<word>(?i:thousand|million|billion|trillion))s?\b
          | (?P<short>k|\ ?(?:K|m|M|mn|bn|B|b|tn|T))(?![-&'\w]) )?
    )""",
    re.VERBOSE,
)
_WORTH = {"thousand": 1e3, "million": 1e6, "billion": 1e9, "trillion": 1e12}
_SHORT = {"k": 1e3, "m": 1e6, "mn": 1e6, "b": 1e9, "bn": 1e9, "t": 1e12, "tn": 1e12}
#: Those that mean this without a currency too: ``10m`` is a length and ``300K`` a temperature.
_ALWAYS_SHORT = ("k", "mn", "bn", "tn")
#: ``is minus 5``, but not ``10 minus 5``.
_MINUS_RE = re.compile(
    r"(?:^|[:=(*\n]|\b(?:is|are|was|were|be|of|about|to|at|around|approximately|equals?|answer"
    r"|result|total))\s*(?:minus|negative) \Z",
    re.IGNORECASE,
)
#: What stands before a number that only qualifies something else.
_PASSING_RE = re.compile(
    r"\b(?:in|of|the|after|before|within|during|since|until|than|per|over|under|for|not"
    r"|my|your|his|her|its|our|their)\s+(?:(?:about|only|just)\s+)?\Z",
    re.IGNORECASE,
)
#: What stands before and after a number that only counts an item of a list: ``1. Add them up``.
_ITEM_RE = re.compile(r"(?:\A|\n)[ \t>*_#-]*\Z")
_ITEM_END_RE = re.compile(r"[.)][ \t]+\S")


def digits_of(token: str) -> str | None:
    """``token``, digits with separators, for :func:`float`: decides what each separator means.

    A comma followed by exactly three digits separates thousands (``1,000``) unless
    nothing but zeros is in front (``0,125``); otherwise, with no dot present, it
    is a decimal comma (``3,14``). With both present, whichever comes last is the
    decimal mark (``1,000.5`` and ``1.000,5``).
    """
    token = re.sub("[ _']", "", token)
    dot, comma = token.rfind("."), token.rfind(",")
    mark = "," if comma > dot else "."
    if dot >= 0 and comma >= 0:
        token = token.replace("." if mark == "," else ",", "")
    groups = token.split(mark)
    in_thousands = all(len(group) == 3 for group in groups[1:]) and groups[0].strip("0") != ""
    if in_thousands and (len(groups) > 2 or (mark == "," and dot < 0)):
        return "".join(groups)
    return ".".join(groups) if len(groups) <= 2 else None


def worth(match: re.Match[str]) -> tuple[float, float] | None:
    """The ``value`` and the ``bare`` one of a match of :data:`_NUMBER_RE`, without its sign."""
    if match["over"] is not None:
        over, under = digits_of(match["over"]), digits_of(match["under"])
        if over is None or under is None or not float(under):
            return None
        value = float(over) / float(under)
        if match["whole"] is not None and value < 1:  # 2 1/2
            value += float(match["whole"])
            return value, value
        return value, value if match["slash"] == "⁄" else float(over)
    digits = digits_of(match["digits"])
    if digits is None:
        return None
    bare = float(f"{digits}e{match['exponent'] or match['ten'] or 0}")
    try:
        bare = bare ** int(match["power"] or 1)
    except (OverflowError, ZeroDivisionError):
        return None
    return bare * times_of(match), bare


def times_of(match: re.Match[str]) -> float:
    """What the ``million`` or ``k`` after a number multiplies it by."""
    short = (match["short"] or "").strip()
    if short in _ALWAYS_SHORT or (short and (match["money"] or match["owed"])):
        return _SHORT[short.lower()]
    return _WORTH.get((match["word"] or "").lower(), 1.0)


def number_at(match: re.Match[str]) -> Number | None:
    """The number of a match of :data:`_NUMBER_RE`, if its value is a finite one."""
    value, bare = worth(match) or (math.nan, math.nan)
    if not math.isfinite(value):
        return None
    if "-" in (match["sign"], match["inner"]) or is_minus(match.string, match.start()):
        value, bare = -value, -bare
    return Number(match.start(), match.end(), value, bare)


def is_minus(text: str, start: int) -> bool:
    """Whether the number at ``start`` follows a ``minus`` that is its sign."""
    word = text[max(0, start - 9) : start].lower()
    return word.endswith(("minus ", "negative ")) and (
        _MINUS_RE.search(text, max(0, start - _NEAR), start) is not None
    )


def is_item(text: str, number: Number, items: float) -> bool:
    """Whether ``number`` counts an item of a list that has had ``items`` so far, or begins one."""
    return (
        number.value in (1, items + 1)
        and _ITEM_END_RE.match(text, number.end) is not None
        and _ITEM_RE.search(text, max(0, number.start - _NEAR), number.start) is not None
    )


def is_name(text: str, number: Number) -> bool:
    """Whether ``number`` is part of a name or a unit (``CO2``, ``m²``) or a footnote (``[1]``).

    Only behind an ASCII letter: Chinese or Thai puts no space between a word and a number.
    """
    before = text[max(0, number.start - 1) : number.start]
    if before == "[":
        return text[number.end : number.end + 1] == "]"
    return before in ("_", ".", "^") or (before.isascii() and before.isalnum())


def numbers_in(text: str) -> list[Number]:
    """The numbers in :func:`plain` ``text``, in order.

    Without those that are no quantity, unless there is no other: a digit of a name
    or a unit, a footnote, and the numbers of a list.
    """
    numbers = [n for n in map(number_at, _NUMBER_RE.finditer(text)) if n is not None]
    quantities: list[Number] = []
    items = 0.0
    for number in numbers:
        if is_item(text, number, items):
            items = number.value
        elif not is_name(text, number):
            quantities.append(number)
    return quantities or numbers


#: Words, brackets and Markdown that may stand between ``is`` and the number.
_FILLER = (
    r"(?:[\s,*_`\"'\u2018\u201c\u201d(\[{|~≈]|\\[a-zA-Z(\[]++|\b(?:about|approximately|approx\.?|around|roughly"
    r"|nearly|almost|exactly|precisely|just|only|now|thus|then|therefore|hence|simply|still|equal to"
    r"|at least|at most|over|under|close to|minus|negative)\b)*+"
)
_FILLER_RE = re.compile(_FILLER, re.IGNORECASE)
_OF_RE = re.compile(r"\s+of\b" + _FILLER, re.IGNORECASE)
#: From a marker to the sentence it begins: ``**:`` and the end of the line.
_LEAD_RE = re.compile(rf"{_FILLER}(?:[:=≈]{_FILLER})?", re.IGNORECASE)
#: What gives a number: ``is $``, ``: **``, ``comes to about ``.
_GIVES_RE = re.compile(
    r"(?:[:=≈→⇒]|\b(?:is|are|was|were|be|been|equals?|gives?|giving|makes?|making|yields?|yielding|costs?"
    r"|averages?|leaves?|leaving|becomes?|(?:comes?|came|amounts?|adds up|sums up"
    r"|works out|evaluates|rounds|rose|fell|stands|stood) (?:to|at)))" + _FILLER + r"\Z",
    re.IGNORECASE,
)
#: Not ``to answer this`` or ``36 correct answers``.
_ANSWER_RE = re.compile(r"(?<!to )\banswer\b|\banswers(?=:| are\b)|####", re.IGNORECASE)
_MARKER_RE = re.compile(r"\b(?:results?|totals?|final)\b|[=≈]", re.IGNORECASE)
_BOXED_RE = re.compile(r"\\boxed\s*\{")
_SENTENCE_END_RE = re.compile(
    r"(?<!\bapprox)(?<!\bi\.e)(?<!\be\.g)[.!?](?=[\s*_\"')\]]|\Z)|。|\n(?=[^\S\n]*\S)"
)
#: An explanation in brackets, which has words: ``(3 items)``, ``(212 °F)``, but not ``(3 + 4)``.
_BRACKETS_RE = re.compile(
    r"(?<!\\)\((?=[^()]*+\))(?=[^()]*?[^\W\d_])(?![^()]*?\banswer)[^()]*+\)", re.IGNORECASE
)
#: What stands between two numbers of a calculation, before its result and before another operand.
_RESULT_RE = re.compile(rf"\s?(?:[/%°]?\ ?[^\W\d_]++\.?)?[\s)\]}}*]*[=≈]{_FILLER}\Z")
_OPERAND_RE = re.compile(
    r"\s?(?:[/%°]?\ ?[^\W\d_]++\.?\s?){0,3}[)\]}]*\s?"
    r"(?:[-+*×÷·⋅/]|\bx\b|\btimes\b|\bplus\b|\bminus\b|\bdivided by\b)[\s(\[{]*\Z"
)
#: Characters looked at between two numbers, and markers and numbers of a sentence that are tried.
_NEAR, _TRIED = 60, 64


def calculated(text: str, numbers: list[Number], at: int) -> Number | None:
    """The result of the calculation that ``numbers[at]`` begins (``6 * 7 = 42``), the number
    itself if it begins none, or ``None`` for a calculation without a result."""
    has_result = True
    for here, following in pairwise(numbers[at : at + _TRIED]):
        between = text[here.end : following.start]
        if len(between) > _NEAR:
            break
        if _RESULT_RE.match(between):
            has_result = True
        elif _OPERAND_RE.match(between):
            has_result = False
        else:
            break
        at += 1
    return numbers[at] if has_result else None


def main_one(text: str, numbers: list[Number]) -> Number | None:
    """The last of ``numbers`` that is not said in passing, as in ``for the 3 items``."""
    for number in reversed(numbers[-_TRIED:]):
        if _PASSING_RE.search(text, max(0, number.start - _NEAR), number.start) is None:
            return number
    return None


def given_after(text: str, numbers: list[Number], marker: re.Match[str]) -> Number | None:
    """The number that goes with ``marker``: the one next to it, or one in its sentence."""
    first = bisect_left(numbers, (marker.end(),))
    if first == len(numbers):
        return None
    # "The final 3 items": next to this word is no answer
    is_next = _FILLER_RE.fullmatch(text, marker.end(), numbers[first].start) is not None
    if is_next and marker[0].lower() != "final":
        return calculated(text, numbers, first)
    if marker[0] in ("=", "≈", "####"):
        return None
    return given_in_sentence(text, numbers, marker.end(), first)


def given_in_sentence(text: str, numbers: list[Number], start: int, first: int) -> Number | None:
    """The number that the sentence going on at ``start`` gives: the first after an ``is``,
    ``=`` or ``:``, or one after ``of`` at its start, or else its main one.
    ``numbers[first]`` is the first after ``start``."""
    lead = _LEAD_RE.match(text, start)
    closing = _SENTENCE_END_RE.search(text, lead.end() if lead else start)
    after = bisect_left(numbers, (closing.start() if closing else len(text),))
    for at in range(first, min(after, first + _TRIED)):
        since = max(start, numbers[at].start - _NEAR, numbers[at - 1].end if at else 0)
        if _GIVES_RE.search(text, since, numbers[at].start):
            result = calculated(text, numbers, at)
            if result is not None:
                return result
    if _OF_RE.fullmatch(text, start, numbers[first].start):
        return calculated(text, numbers, first)
    return main_one(text, numbers[first:after])


def in_a_box(text: str, numbers: list[Number]) -> Number | None:
    """The number in the last ``\\boxed{}`` of ``text``."""
    boxes = list(_BOXED_RE.finditer(text))
    if not boxes:
        return None
    at = bisect_left(numbers, (boxes[-1].end(),))
    if at == len(numbers) or "}" in text[boxes[-1].end() : numbers[at].start]:
        return None
    return calculated(text, numbers, at)


def answer_in(text: str, otherwise: int = -1) -> Number | None:
    """The number that ``text`` gives as its answer, or ``None`` if it has no number.

    That is the one in its last ``\\boxed{}``, or the one that goes with its last
    ``answer``, or with its last ``result``, ``total``, ``final`` or ``=``, or else its
    last number (``otherwise``: which one, as an index).
    """
    text = plain(text)
    numbers = numbers_in(text)
    if not numbers:
        return None
    last = numbers[otherwise]
    without = _BRACKETS_RE.sub(" ", text)
    if without != text:
        text, numbers = without, numbers_in(without)
    return in_a_box(text, numbers) or by_a_marker(text, numbers) or last


def by_a_marker(text: str, numbers: list[Number]) -> Number | None:
    """The number that goes with the last marker that has one.

    A ``=`` that a later sentence with a number follows is a step on the way to
    that sentence, and so is everything before it.
    """
    markers = list(_ANSWER_RE.finditer(text))[: -_TRIED - 1 : -1]
    markers += list(_MARKER_RE.finditer(text))[: -_TRIED - 1 : -1]
    for marker in markers:
        if marker[0] in ("=", "≈"):
            closing = _SENTENCE_END_RE.search(text, marker.end())
            if closing and numbers and numbers[-1].start > closing.start():
                return None
        number = given_after(text, numbers, marker)
        if number is not None:
            return number
    return None
