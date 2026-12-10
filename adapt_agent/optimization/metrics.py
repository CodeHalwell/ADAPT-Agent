"""Scoring metrics for agent evaluation.

Every metric maps an agent ``output`` and an ``expected`` reference to a float in
``[0, 1]`` where higher is better. Plain ``Callable[[output, expected], float]``
functions work directly (so the existing
:class:`~adapt_agent.evaluation.AgentEvaluator` style keeps working), while the
:class:`Metric` wrapper adds a name and an opt-in to receive the full
:class:`~adapt_agent.optimization.dataset.Example` -- needed by reference-free,
context-aware metrics such as the LLM-as-judge
(:meth:`~adapt_agent.optimization.judge.LLMJudge.as_metric`).

All built-ins are pure-Python and dependency-free.
"""

from __future__ import annotations

import copy
import dataclasses
import importlib
import math
import re
import unicodedata
from collections.abc import Callable, Sequence
from typing import Any

from .extractors import extract_output_text
from .retry import note_declared_fallback

try:  # Python 3.11+ moved the regex parser; the old name warns there.
    import re._constants as _sre_constants  # type: ignore[import-not-found,unused-ignore]
    import re._parser as _sre_parse  # type: ignore[import-not-found,unused-ignore]
except ImportError:  # pragma: no cover - Python 3.10
    import sre_constants as _sre_constants  # type: ignore[no-redef,unused-ignore]
    import sre_parse as _sre_parse  # type: ignore[no-redef,unused-ignore]

#: A bare metric function. Either ``(output, expected)`` or, for example-aware
#: metrics wrapped in :class:`Metric`, ``(output, expected, example)``.
MetricFn = Callable[..., float]


class Metric:
    """A named scoring function with optional access to the example.

    Args:
        name: Stable identifier used as the key in evaluation reports.
        fn: The scoring callable returning a float (clamped to ``[0, 1]``).
        needs_example: When ``True`` the harness calls ``fn(output, expected,
            example)``; otherwise ``fn(output, expected)``.
        structural: Marks a metric that scores a *structured* output (a mapping)
            rather than text. :func:`~adapt_agent.optimization.evals.evaluate_agent`
            reads this to pick
            :func:`~adapt_agent.optimization.extractors.extract_output_payload`
            over ``extract_output_text``, so the structure a structural metric
            needs is not flattened away before it runs.
        on_error: Score to record when this metric fails *permanently* -- it
            raised, and the harness classified the error as a real failure
            rather than throttling. ``None`` means no opinion, and the harness
            records ``0.0``.

            This exists because a metric can have a documented fallback of its
            own: :meth:`~adapt_agent.optimization.judge.LLMJudge.as_metric`
            sets it from the judge's ``on_error``, so a judge configured with
            ``on_error=0.7`` scores a grading failure the same whether it is
            called directly or through a harness. A transient failure ignores
            this: that row is excluded from the aggregate, so no score it could
            carry would be read.
    """

    def __init__(
        self,
        name: str,
        fn: MetricFn,
        *,
        needs_example: bool = False,
        structural: bool = False,
        on_error: float | None = None,
    ):
        self.name = name
        self.fn = fn
        self.needs_example = needs_example
        self.structural = structural
        self.on_error = None if on_error is None else _clamp(on_error)
        #: The :class:`~adapt_agent.optimization.judge.LLMJudge` behind this
        #: metric, when it is model-graded (set by ``LLMJudge.as_metric``).
        self.judge: Any = None

    def __call__(self, output: Any, expected: Any, example: Any = None) -> float:
        try:
            if self.needs_example:
                raw = self.fn(output, expected, example)
            else:
                raw = self.fn(output, expected)
            # NaN compares false against both clamp bounds, so `max(0, min(1,
            # nan))` used to come back as 1.0 -- a metric that returned NaN on
            # every row gave the run a perfect score. A non-finite value is a
            # defect in the metric, so it fails the row loudly instead.
            _require_finite(self.name, raw)
        except Exception as exc:
            # The fallback belongs to the failure, so it travels with it. A
            # metric can dispatch to another -- `checks` routes each row to the
            # scorer that row declares -- and the harness only ever sees the
            # outermost one, whose `on_error` says nothing about the metric
            # that actually raised. Noting it here covers any depth of
            # wrapping, and `note_declared_fallback` keeps the innermost:
            # the metric nearest the failure is the one that answers for it.
            if self.on_error is not None:
                note_declared_fallback(exc, self.on_error)
            raise
        return _clamp(raw)

    def renamed(self, name: str) -> Metric:
        """This metric under a different reporting name, everything else intact.

        The mapping form of ``metrics`` renames each entry after its key, and
        both places that do it used to rebuild the metric by hand, listing the
        fields to carry. A list of fields beside a constructor that owns them
        goes stale the first time the constructor grows: ``structural`` was
        dropped that way once -- a renamed ``field_match`` scored a
        model-returning agent ``0.0`` -- and ``on_error`` was dropped the same
        way the round it was added, turning a judge's declared ``0.7`` fallback
        back into a hard zero.

        So the copy is whole rather than enumerated, and a field added later is
        carried without anyone remembering to. Copying also keeps a subclass a
        subclass, which rebuilding through ``Metric(...)`` did not.
        """
        clone = copy.copy(self)
        clone.name = name
        return clone

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"Metric(name={self.name!r}, needs_example={self.needs_example})"


def coerce_metric(metric: Metric | MetricFn, *, default_name: str = "metric") -> Metric:
    """Normalise a metric or bare callable into a :class:`Metric`."""
    if isinstance(metric, Metric):
        return metric
    if callable(metric):
        name = getattr(metric, "__name__", default_name) or default_name
        return Metric(name, metric)
    raise TypeError(f"Expected a Metric or callable, got {type(metric)!r}")


# -- text normalisation -------------------------------------------------------

#: Punctuation peeled off the *start* of a token: opening quotes and brackets.
_LEADING_PUNCT = "\"'“‘«‹([{¿¡「『"
#: Punctuation peeled off the *end* of a token: sentence punctuation, closing
#: quotes and brackets. Deliberately an explicit list, not a Unicode category:
#: ``%`` is category ``Po`` and ``-`` is ``Pd``, and stripping either changes
#: what an answer *means* (``100%`` vs ``$100``, ``-5`` vs ``5``).
_TRAILING_PUNCT = ".,;:!?\"'”’»›)]}…。、，！？：；」』"

#: Characters of scripts written without spaces between words. Each becomes its
#: own token, so token metrics measure *something* on Japanese or Chinese text
#: instead of comparing one giant "word" per sentence.
_UNSEGMENTED_CHAR = re.compile("[぀-ヿ㐀-䶿一-鿿豈-﫿฀-๿຀-໿က-႟]")

_PUNCT_MODES = ("edge", "all", "none")


def _to_text(value: Any) -> str:
    return value if isinstance(value, str) else ("" if value is None else str(value))


def _punct_mode(strip_punct: bool | str) -> str:
    if strip_punct is True:
        return "edge"
    if strip_punct is False:
        return "none"
    if strip_punct not in _PUNCT_MODES:
        raise ValueError(
            f"strip_punct must be a bool or one of {_PUNCT_MODES}, got {strip_punct!r}"
        )
    return str(strip_punct)


def _strip_edge_punct(token: str) -> str:
    return token.lstrip(_LEADING_PUNCT).rstrip(_TRAILING_PUNCT)


def normalize_text(
    text: Any,
    *,
    lower: bool = True,
    strip_punct: bool | str = True,
    unicode: bool = True,
) -> str:
    """Canonicalise text for robust comparison.

    Args:
        text: Value to normalise (non-strings are ``str()``-ed; ``None`` is ``""``).
        lower: Case-fold (``"STRASSE"`` and ``"straße"`` compare equal).
        strip_punct: How punctuation is handled. ``True`` / ``"edge"`` (the
            default) strips sentence punctuation and quotes/brackets from the
            *edges of each token* -- ``"Paris."`` equals ``"paris"`` -- but
            keeps symbols that carry meaning: ``-5`` is not ``5``, ``<=`` is
            not ``>=``, ``C++`` is not ``C``, ``$100`` is not ``100%``.
            ``"all"`` replaces every non-word character with a space (the
            pre-0.6 behaviour, which made all of those pairs equal); ``False`` /
            ``"none"`` keeps punctuation untouched.
        unicode: Apply NFKC normalisation first, so composed and decomposed
            ``café``, and full-width and ASCII letters, compare equal.
    """
    s = _to_text(text)
    if unicode:
        s = unicodedata.normalize("NFKC", s)
    if lower:
        s = s.casefold()
    mode = _punct_mode(strip_punct)
    if mode == "all":
        s = re.sub(r"[^\w\s]", " ", s)
        return re.sub(r"\s+", " ", s).strip()
    tokens = s.split()
    if mode == "edge":
        tokens = [t for t in (_strip_edge_punct(tok) for tok in tokens) if t]
    return " ".join(tokens)


def _tokens(text: Any, *, strip_punct: bool | str = True) -> list[str]:
    tokens: list[str] = []
    for token in normalize_text(text, strip_punct=strip_punct).split():
        if _UNSEGMENTED_CHAR.search(token):
            # Split unsegmented script runs into single characters; keep any
            # embedded Latin/number run whole.
            tokens.extend(
                piece
                for piece in re.findall(
                    f"{_UNSEGMENTED_CHAR.pattern}|[^{_UNSEGMENTED_CHAR.pattern[1:-1]}]+", token
                )
                if piece
            )
        else:
            tokens.append(token)
    return tokens


def _clamp(value: Any) -> float:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(f):
        # NaN slips through `max`/`min` (every comparison with it is False),
        # which turned NaN into 1.0. A value with no meaning is no score.
        return 0.0
    return max(0.0, min(1.0, f))


class NonFiniteScoreError(ValueError):
    """A metric returned NaN or infinity, which is a defect in the metric."""


def _require_finite(name: str, raw: Any) -> None:
    if isinstance(raw, bool) or raw is None:
        return
    try:
        f = float(raw)
    except (TypeError, ValueError):
        return
    if not math.isfinite(f):
        raise NonFiniteScoreError(f"metric {name!r} returned a non-finite score ({raw!r})")


# -- untrusted regular expressions --------------------------------------------

#: Longest pattern accepted from a dataset row. Patterns written in code
#: (``regex_match(pattern=...)``) are the author's and are not limited.
MAX_ROW_PATTERN_LENGTH = 512


#: Longest output a row-supplied pattern is run against when the optional
#: ``regex`` package (which supports a matching timeout) is not installed.
#: Python's ``re`` cannot be interrupted, and even a well-formed pattern with a
#: single ``+`` is quadratic for an unanchored search, so the input is bounded
#: instead: at this length the worst case the static screen admits is seconds,
#: not hours.
MAX_ROW_PATTERN_INPUT = 10_000

#: Seconds a row-supplied pattern may run when ``regex`` *is* installed.
ROW_PATTERN_TIMEOUT = 2.0

#: A bounded repeat this large behaves like an unbounded one for backtracking.
_LARGE_REPEAT = 64

#: Characters used to decide whether two single-character sub-patterns can
#: match the same character (ASCII plus a few non-ASCII representatives).
_OVERLAP_SAMPLE = "".join(chr(c) for c in range(128)) + "éαЖ中٣ "


def check_untrusted_pattern(pattern: str) -> None:
    """Refuse a regex from untrusted input that could backtrack catastrophically.

    Python's ``re`` has no timeout, so a dataset row carrying ``(a+)+$`` hangs
    the whole evaluation on a modest input. This is a static screen, not a
    proof of safety. It rejects:

    * patterns over :data:`MAX_ROW_PATTERN_LENGTH`;
    * a *quantified* sub-pattern that itself contains a quantifier or an
      alternation, or that can match the empty string -- ``(a+)+``, ``(a*)*``,
      ``(a|aa)+``, ``(?:a?){30}`` -- the shapes behind exponential
      backtracking;
    * two quantifiers in a row that can match the same character with nothing
      mandatory between them -- ``\\d+\\d+``, ``a*a*a*b`` -- which backtrack
      polynomially, one degree per quantifier;
    * backreferences (``(a+)\\1``), which make matching NP-hard.

    Bounded repeats such as ``(ab){2}``, plain quantifiers such as ``\\d+``, and
    separated or disjoint ones such as ``\\d+\\.\\d+`` and ``\\s*\\d+`` pass.
    What passes can still be quadratic for an unanchored search, which is why
    :func:`regex_match` also bounds the input (:data:`MAX_ROW_PATTERN_INPUT`)
    or the time (:data:`ROW_PATTERN_TIMEOUT`) for a row-supplied pattern.

    Raises:
        ValueError: If the pattern is too long, does not compile, or is
            rejected as potentially catastrophic.
    """
    if len(pattern) > MAX_ROW_PATTERN_LENGTH:
        raise ValueError(
            f"row-supplied regex is {len(pattern)} characters, over the "
            f"{MAX_ROW_PATTERN_LENGTH}-character limit"
        )
    try:
        parsed = _sre_parse.parse(pattern)
    except re.error as exc:
        raise ValueError(f"row-supplied regex does not compile: {exc}") from exc
    hint = "or pass the pattern in code via regex_match(pattern=...)"
    if _has_nested_repeat(parsed):
        raise ValueError(
            f"row-supplied regex {pattern!r} nests a quantifier or alternation inside a "
            "quantified group, which can backtrack catastrophically; rewrite it "
            f"without the nesting, {hint}"
        )
    if _has_backreference(parsed):
        raise ValueError(
            f"row-supplied regex {pattern!r} uses a backreference, which cannot be "
            f"matched in bounded time; rewrite it without one, {hint}"
        )
    if _has_adjacent_overlapping_repeats(parsed):
        raise ValueError(
            f"row-supplied regex {pattern!r} has consecutive quantifiers that can match "
            "the same text (like \\d+\\d+), which backtracks polynomially; merge "
            f"them into one quantifier, {hint}"
        )


def _repeat_ops() -> set[Any]:
    ops = {_sre_constants.MAX_REPEAT, _sre_constants.MIN_REPEAT}
    possessive = getattr(_sre_constants, "POSSESSIVE_REPEAT", None)
    if possessive is not None:
        ops.add(possessive)
    return ops


def _is_open_repeat(high: Any) -> bool:
    """A repeat count large enough to backtrack like an unbounded one."""
    return high is _sre_constants.MAXREPEAT or high > _LARGE_REPEAT


def _nullable(subpattern: Any) -> bool:
    """Whether ``subpattern`` can match the empty string."""
    try:
        low, _high = subpattern.getwidth()
    except Exception:  # noqa: BLE001 -- unknown shape: assume the unsafe answer
        return True
    return bool(low == 0)


def _repeat_limit(high: Any) -> float:
    return math.inf if high is _sre_constants.MAXREPEAT else float(high)


def _literal_branches_are_disjoint(branches: Any) -> bool:
    """Alternatives that are plain literal strings starting with different characters.

    ``(yes|no)+`` is deterministic: the next character picks the branch, so
    there is nothing to backtrack over. ``(a|ab)+`` is not.
    """
    firsts: set[str] = set()
    for branch in branches:
        items = list(branch)
        if not items or any(op is not _sre_constants.LITERAL for op, _av in items):
            return False
        first = chr(items[0][1]).lower()
        if first in firsts:
            return False
        firsts.add(first)
    return True


def _has_nested_repeat(subpattern: Any, *, outer: float = 0.0) -> bool:
    """A quantifier (or ambiguous alternation) inside a quantified group.

    ``outer`` is the largest repeat count of the enclosing quantifiers: ``0``
    outside any, ``inf`` under an open one. Two things are *not* nesting:

    * an exact count (``\\d{3}``) is a fixed sequence, whatever encloses it:
      ``(,\\d{3})*`` has one way to match;
    * a small bounded repeat inside a small bounded repeat
      (``(\\d{1,3}\\.){3}``): each iteration has ``k`` possible lengths, so
      there are at most ``k ** outer`` ways to match, and that is allowed up
      to :data:`_LARGE_REPEAT`. ``(a{1,8}){1,8}`` -- 8**8 ways -- is not.
    """
    repeat_ops = _repeat_ops()
    for op, av in subpattern:
        if op in repeat_ops:
            low, high, body = av
            limit = _repeat_limit(high)
            if limit > 1 and _nullable(body):
                # (a?){30}, (a*)+: every iteration may consume nothing, so the
                # engine tries every way of distributing the text over them.
                return True
            choices = limit - low + 1  # how many lengths this repeat can take
            if choices > 1 and outer:
                if outer == math.inf or choices == math.inf:
                    return True
                if outer * math.log(choices) > math.log(_LARGE_REPEAT):
                    return True
            inner_outer = max(outer, limit) if limit > 1 else outer
            if _has_nested_repeat(body, outer=inner_outer):
                return True
        elif op is _sre_constants.SUBPATTERN:
            if _has_nested_repeat(av[-1], outer=outer):
                return True
        elif op is _sre_constants.BRANCH:
            if outer and not _literal_branches_are_disjoint(av[1]):
                return True
            if any(_has_nested_repeat(b, outer=outer) for b in av[1]):
                return True
        elif op in (_sre_constants.ASSERT, _sre_constants.ASSERT_NOT):
            if _has_nested_repeat(av[1], outer=outer):
                return True
        elif getattr(_sre_constants, "ATOMIC_GROUP", None) is op:
            if _has_nested_repeat(av, outer=outer):
                return True
    return False


def _children(op: Any, av: Any) -> list[Any]:
    """The sub-patterns directly inside one parsed item."""
    if op in _repeat_ops():
        return [av[2]]
    if op is _sre_constants.SUBPATTERN:
        return [av[-1]]
    if op is _sre_constants.BRANCH:
        return list(av[1])
    if op in (_sre_constants.ASSERT, _sre_constants.ASSERT_NOT):
        return [av[1]]
    if getattr(_sre_constants, "ATOMIC_GROUP", None) is op:
        return [av]
    return []


def _has_backreference(subpattern: Any) -> bool:
    groupref = {_sre_constants.GROUPREF, getattr(_sre_constants, "GROUPREF_EXISTS", None)}
    groupref.add(getattr(_sre_constants, "GROUPREF_IGNORE", None))
    for op, av in subpattern:
        if op in groupref:
            return True
        if any(_has_backreference(child) for child in _children(op, av)):
            return True
    return False


def _category_matcher(category: Any) -> Callable[[str], bool] | None:
    name = str(category)
    base: Callable[[str], bool] | None
    if "DIGIT" in name:
        base = str.isdigit
    elif "SPACE" in name:
        base = str.isspace
    elif "WORD" in name:

        def base(ch: str) -> bool:
            return ch.isalnum() or ch == "_"

    else:
        return None
    if "NOT_" in name:
        positive = base

        def negated(ch: str) -> bool:
            return not positive(ch)

        return negated
    return base


def _code_range(lo: int, hi: int) -> Callable[[str], bool]:
    def _test(ch: str) -> bool:
        return lo <= ord(ch) <= hi

    return _test


def _class_matcher(items: Any) -> Callable[[str], bool] | None:
    """A predicate for the members of a ``[...]`` class, else ``None``."""
    negate = False
    tests: list[Callable[[str], bool]] = []
    for op, av in items:
        if op is _sre_constants.NEGATE:
            negate = True
        elif op is _sre_constants.LITERAL:
            tests.append(_code_range(av, av))
        elif op is _sre_constants.RANGE:
            tests.append(_code_range(av[0], av[1]))
        elif op is _sre_constants.CATEGORY:
            test = _category_matcher(av)
            if test is None:
                return None
            tests.append(test)
        else:
            return None

    def _match(ch: str) -> bool:
        # Case-insensitive matching is the default for regex_match, so compare
        # every case form: [a-z]+ and [A-Z]+ overlap under IGNORECASE.
        forms = {ch, ch.lower(), ch.upper()}
        hit = any(test(form) for form in forms for test in tests)
        return hit != negate

    return _match


def _single_char_matcher(body: Any) -> Callable[[str], bool] | None:
    """A predicate for a repeat body that is exactly one character class, else ``None``."""
    items = list(body)
    if len(items) != 1:
        return None
    op, av = items[0]
    if op is _sre_constants.SUBPATTERN:
        return _single_char_matcher(av[-1])
    if op is _sre_constants.LITERAL:
        return _class_matcher([(op, av)])
    if op is _sre_constants.ANY:
        return _always
    if op is _sre_constants.IN:
        return _class_matcher(av)
    return None


def _first_char_matcher(body: Any) -> Callable[[str], bool] | None:
    """A predicate for the mandatory first character of a multi-item body, else ``None``."""
    items = list(body)
    if not items:
        return None
    op, av = items[0]
    if op is _sre_constants.SUBPATTERN:
        return _first_char_matcher(av[-1])
    if op is _sre_constants.LITERAL:
        return _class_matcher([(op, av)])
    if op is _sre_constants.ANY:
        return _always
    if op is _sre_constants.IN:
        return _class_matcher(av)
    return None


def _always(_ch: str) -> bool:
    return True


def _may_overlap(first: Any, second: Any) -> bool:
    """Whether two repeat bodies can match a common character (unsure -> ``True``)."""
    a = _single_char_matcher(first)
    # The later repeat only competes with the earlier one for the character it
    # *starts* with: \d+(,\d{3})* is unambiguous because "," is not a digit.
    b = _single_char_matcher(second) or _first_char_matcher(second)
    if a is None or b is None:
        return True
    return any(a(ch) and b(ch) for ch in _OVERLAP_SAMPLE)


def _has_adjacent_overlapping_repeats(subpattern: Any) -> bool:
    """Two open quantifiers in sequence, nothing mandatory between, overlapping."""
    repeat_ops = _repeat_ops()
    pending: list[Any] = []  # bodies of open repeats not yet "closed" by a mandatory item
    for op, av in subpattern:
        if op in repeat_ops and _is_open_repeat(av[1]):
            body = av[2]
            if any(_may_overlap(prev, body) for prev in pending):
                return True
            if av[0] > 0:
                # A mandatory repeat that shares no character with the ones
                # before it separates them from what follows: in \d+\D+\d+
                # the two \d+ can never compete for the same text.
                pending = [body]
            else:
                pending.append(body)
        elif op in repeat_ops:
            # A small bounded repeat (x?, x{2,3}) between two open ones: it
            # separates them only if it must consume something.
            if av[0] > 0:
                pending = []
        elif op is _sre_constants.AT:
            pass  # an anchor consumes nothing and separates nothing
        else:
            try:
                low = _sre_parse.SubPattern(subpattern.state, [(op, av)]).getwidth()[0]
            except Exception:  # noqa: BLE001
                low = 1
            if low > 0:
                pending = []
        if any(_has_adjacent_overlapping_repeats(child) for child in _children(op, av)):
            return True
    return False


def _has_open_repeat(subpattern: Any) -> bool:
    repeat_ops = _repeat_ops()
    for op, av in subpattern:
        if op in repeat_ops and _is_open_repeat(av[1]):
            return True
        if any(_has_open_repeat(child) for child in _children(op, av)):
            return True
    return False


def _compile_row_pattern(source: str, flags: int) -> Callable[[str], bool]:
    """Compile a row-supplied pattern into a bounded ``search`` predicate.

    Two bounds, because the static screen admits patterns that are still
    quadratic for an unanchored search and ``re`` cannot be interrupted:

    * with the optional ``regex`` package installed, the search runs under
      :data:`ROW_PATTERN_TIMEOUT` and a timeout is a row error;
    * otherwise the output is limited to :data:`MAX_ROW_PATTERN_INPUT`
      characters, and a longer output is a row error rather than a hang (or a
      silently truncated search).
    """
    check_untrusted_pattern(source)
    try:
        # Optional: the only engine here with a timeout.
        _regex: Any = importlib.import_module("regex")
    except ImportError:
        _regex = None
    if _regex is not None:
        try:
            timed = _regex.compile(source, flags)
        except Exception:  # noqa: BLE001 -- a syntax `regex` reads differently
            timed = None
        if timed is not None:

            def _timed(text: str) -> bool:
                try:
                    return timed.search(text, timeout=ROW_PATTERN_TIMEOUT) is not None
                except TimeoutError as exc:
                    raise ValueError(
                        f"row-supplied regex {source!r} did not finish within "
                        f"{ROW_PATTERN_TIMEOUT}s on this output"
                    ) from exc

            return _timed
    compiled = re.compile(source, flags)
    # Without an open quantifier the search is linear, so nothing to bound.
    bounded = _has_open_repeat(_sre_parse.parse(source))

    def _bounded(text: str) -> bool:
        if bounded and len(text) > MAX_ROW_PATTERN_INPUT:
            raise ValueError(
                f"output is {len(text)} characters, over the {MAX_ROW_PATTERN_INPUT}-"
                "character limit for a row-supplied regex (Python's re has no timeout); "
                "install the 'regex' package to lift the limit, or pass the pattern in "
                "code via regex_match(pattern=...)"
            )
        return compiled.search(text) is not None

    return _bounded


class MetricNotApplicable(ValueError):
    """A metric has nothing to measure on this row.

    Raised by the reference metrics for a row with no ``expected`` value. It is
    not a failure of the agent or of the metric: the evaluation harness leaves
    such a row out of that metric's mean and reports how many rows were left
    out, instead of counting it as a metric error. Raise it from a custom
    metric for the same effect.

    A subclass of :class:`ValueError`, so code that caught the ``ValueError``
    these metrics used to raise keeps working.
    """


def _require_reference(name: str, expected: Any) -> None:
    """Decline to score a row that has no reference.

    ``expected is None`` means the row is unlabelled. Comparing an output to
    "nothing" is not a measurement: an empty answer on an unlabelled row used
    to come back as a perfect ``exact_match``. The metric does not apply to
    that row (:class:`MetricNotApplicable`). Give the row an ``expected`` value
    (``""`` if an empty answer really is the right one), or score mixed
    datasets with ``checks`` so each row names the check that applies to it.
    """
    if expected is None:
        raise MetricNotApplicable(
            f"{name} has no reference for this row: expected is None. Label the row, "
            "or use the 'checks' metric so each row declares how it is scored."
        )


# -- built-in metric factories ------------------------------------------------


def exact_match(*, normalize: bool = True, punctuation: bool | str = "edge") -> Metric:
    """1.0 iff output equals expected (optionally after normalisation).

    Normalisation (the default) applies NFKC, case-folding, whitespace
    collapsing and *edge* punctuation stripping -- see :func:`normalize_text`.
    ``punctuation="all"`` restores the older rule that erased every symbol
    (``"-5"`` equal to ``"5"``); ``normalize=False`` compares raw values.
    """
    mode = _punct_mode(punctuation)

    def _fn(output: Any, expected: Any) -> float:
        _require_reference("exact_match", expected)
        if normalize:
            out = normalize_text(output, strip_punct=mode)
            exp = normalize_text(expected, strip_punct=mode)
            if not out and not exp:
                # Both normalised away to nothing. That is only a match if the
                # raw texts agree: "?" is not the empty answer.
                return 1.0 if _to_text(output).strip() == _to_text(expected).strip() else 0.0
            return 1.0 if out == exp else 0.0
        return 1.0 if output == expected else 0.0

    return Metric("exact_match", _fn)


def contains(*, normalize: bool = True, word_boundary: bool | None = None) -> Metric:
    """1.0 iff the expected reference appears in the output.

    With ``word_boundary=True`` (the default when normalising) the match must
    start and end on a
    word boundary, so ``"no"`` is not found inside ``"know"`` and ``"safe"`` is
    not found inside ``"unsafe"``. A boundary next to a character of an
    unsegmented script (Japanese, Chinese, Thai) is not required, since those
    scripts have no spaces to bound on. ``word_boundary=False`` is a plain
    substring test, and is the default with ``normalize=False``, which asks for
    the raw comparison.
    """
    bounded = normalize if word_boundary is None else word_boundary

    def _fn(output: Any, expected: Any) -> float:
        _require_reference("contains", expected)
        out = normalize_text(output) if normalize else _to_text(output)
        exp = normalize_text(expected) if normalize else _to_text(expected)
        if not exp:
            return 0.0
        if not bounded:
            return 1.0 if exp in out else 0.0
        before = "" if _UNSEGMENTED_CHAR.match(exp[0]) or not _is_word(exp[0]) else r"(?<!\w)"
        after = "" if _UNSEGMENTED_CHAR.match(exp[-1]) or not _is_word(exp[-1]) else r"(?!\w)"
        return 1.0 if re.search(before + re.escape(exp) + after, out) else 0.0

    return Metric("contains", _fn)


def _is_word(char: str) -> bool:
    return bool(re.match(r"\w", char))


def regex_match(
    pattern: str | None = None, *, flags: int = re.IGNORECASE, untrusted: bool = False
) -> Metric:
    """1.0 iff the output matches a regex.

    With an explicit ``pattern`` the expected value is ignored. Without one, the
    per-example ``expected`` value is compiled as the pattern (handy for datasets
    that carry a different acceptance regex per row).

    A row-supplied pattern is untrusted input: it is screened by
    :func:`check_untrusted_pattern` (length cap, no nested or consecutive
    overlapping quantifiers, no backreferences) before it is compiled, and it
    runs under a bound -- a timeout when the optional ``regex`` package is
    installed, otherwise a :data:`MAX_ROW_PATTERN_INPUT`-character limit on the
    output. That applies to a pattern taken from ``expected`` and to one given
    in a row's ``{"check": {"name": "regex_match", "pattern": ...}}``. A row
    with no pattern -- ``expected`` is ``None`` or empty -- is an error for
    that row, not a pass: the empty pattern matches every output, so scoring
    it 1.0 would hide an unlabeled row as a success.

    Args:
        pattern: The pattern, for every row. Written in code it is the
            author's and is neither screened nor bounded.
        flags: ``re`` flags.
        untrusted: Treat ``pattern`` as untrusted input (screen and bound it).
            Set automatically for a pattern that comes from a dataset row.
    """
    row_search: Callable[[str], bool] | None = None
    compiled: re.Pattern[str] | None = None
    if pattern is not None and untrusted:
        row_search = _compile_row_pattern(pattern, flags)
    elif pattern is not None:
        compiled = re.compile(pattern, flags)
    cache: dict[str, Callable[[str], bool]] = {}

    def _fn(output: Any, expected: Any) -> float:
        text = _to_text(output)
        if compiled is not None:
            return 1.0 if compiled.search(text) else 0.0
        search = row_search
        if search is None:
            source = _to_text(expected)
            if not source:
                raise ValueError(
                    "regex_match has no pattern for this row: expected is empty and no "
                    "pattern= was given"
                )
            search = cache.get(source)
            if search is None:
                search = _compile_row_pattern(source, flags)
                if len(cache) < 1024:
                    cache[source] = search
        return 1.0 if search(text) else 0.0

    return Metric("regex_match", _fn)


def token_f1() -> Metric:
    """Token-overlap F1 between output and expected (SQuAD-style).

    Text in scripts written without spaces (Japanese, Chinese, Thai) is
    tokenised per character, so a reordered Japanese sentence scores on its
    overlap instead of 0.0.
    """

    def _fn(output: Any, expected: Any) -> float:
        _require_reference("token_f1", expected)
        pred, gold = _tokens(output), _tokens(expected)
        if not pred and not gold:
            return 1.0
        if not pred or not gold:
            return 0.0
        gold_counts: dict[str, int] = {}
        for t in gold:
            gold_counts[t] = gold_counts.get(t, 0) + 1
        overlap = 0
        seen: dict[str, int] = {}
        for t in pred:
            seen[t] = seen.get(t, 0) + 1
            if seen[t] <= gold_counts.get(t, 0):
                overlap += 1
        if overlap == 0:
            return 0.0
        precision = overlap / len(pred)
        recall = overlap / len(gold)
        return 2 * precision * recall / (precision + recall)

    return Metric("token_f1", _fn)


def jaccard() -> Metric:
    """Jaccard similarity over the set of tokens."""

    def _fn(output: Any, expected: Any) -> float:
        _require_reference("jaccard", expected)
        a, b = set(_tokens(output)), set(_tokens(expected))
        if not a and not b:
            return 1.0
        union = a | b
        return len(a & b) / len(union) if union else 0.0

    return Metric("jaccard", _fn)


_NUMBER_PICKS = ("auto", "first", "last", "any")


def numeric_close(
    *, tolerance: float = 1e-6, relative: bool = False, which: str = "auto"
) -> Metric:
    """1.0 iff a number in the output is within tolerance of expected's.

    Numbers are read in the forms models write them: ``42``, ``-3.5``, ``.5``,
    ``1e3``, ``1,000`` (thousands separator) and ``3,14`` (decimal comma),
    including full-width and other Unicode digits.

    Args:
        tolerance: Absolute bound (or relative, with ``relative=True``).
        relative: Scale ``tolerance`` by ``|expected|``.
        which: Which number in the *output* is the answer. ``"auto"`` (the
            default) takes the number after the last answer marker (``answer``,
            ``result``, ``total``, ``=``) when there is one, else the last
            number -- so ``"Step 1: the answer is 42"`` reads 42, not 1.
            ``"first"`` and ``"last"`` do what they say (``"first"`` was the
            only behaviour before 0.6); ``"any"`` passes if any number matches
            (lenient -- an output listing many numbers can pass by accident).
    """
    if which not in _NUMBER_PICKS:
        raise ValueError(f"which must be one of {_NUMBER_PICKS}, got {which!r}")

    def _fn(output: Any, expected: Any) -> float:
        _require_reference("numeric_close", expected)
        exp_num = _extract_number(expected)
        if exp_num is None or not math.isfinite(exp_num):
            return 0.0
        bound = tolerance * (abs(exp_num) if relative else 1.0)
        candidates = _output_numbers(output, which)
        return 1.0 if any(abs(n - exp_num) <= bound for n in candidates) else 0.0

    return Metric("numeric_close", _fn)


def json_subset(*, strict_types: bool = True) -> Metric:
    """Fraction of the expected mapping's top-level keys matched in the output.

    Matching is *recursive*: a nested expected mapping matches when it is a
    subset of the output's value at that key (``{"a": {"b": 1}}`` is matched by
    ``{"a": {"b": 1, "c": 2}}``); lists must have equal length with each element
    matching in turn. With ``strict_types=True`` (the default) ``True`` does
    not match ``1``. A JSON string output is parsed, including one in a
    ```` ```json ```` fence or embedded in surrounding prose.
    """

    def _fn(output: Any, expected: Any) -> float:
        _require_reference("json_subset", expected)
        out = _as_mapping(output)
        exp = _as_mapping(expected)
        if out is None or exp is None or not exp:
            return 0.0
        matched = sum(
            1 for k, v in exp.items() if k in out and _subset_match(v, out[k], strict_types)
        )
        return matched / len(exp)

    return Metric("json_subset", _fn, structural=True)


def _subset_match(expected: Any, actual: Any, strict_types: bool) -> bool:
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            return False
        return all(
            k in actual and _subset_match(v, actual[k], strict_types) for k, v in expected.items()
        )
    if isinstance(expected, (list, tuple)):
        if not isinstance(actual, (list, tuple)) or len(actual) != len(expected):
            return False
        return all(_subset_match(e, a, strict_types) for e, a in zip(expected, actual, strict=True))
    if strict_types and (isinstance(expected, bool) != isinstance(actual, bool)):
        return False
    return bool(expected == actual)


def field_match(
    field: str,
    *,
    check: str = "exact_match",
    name: str | None = None,
    missing: float = 0.0,
    **options: Any,
) -> Metric:
    """Score **one field** of a structured output, reported under its own name.

    A single blended number hides which column moved. Scoring four fields
    separately turns a report's ``aggregate`` into the per-column table you
    actually reason about::

        {"lane": 0.94, "matter": 0.90, "action": 0.63, "pack": 0.0}

    That ``pack: 0.0`` is a column the agent never gets right; averaged into one
    score it would read as a mild dip. It also removes the main reason to reach
    for a judge on structured output -- a deterministic field check is both
    cheaper and more correct than asking an LLM whether two labels agree.

    Pair with
    :func:`~adapt_agent.optimization.extractors.extract_output_payload`, which
    keeps the structure that ``extract_output_text`` would flatten.

    Args:
        field: Key to compare on both sides.
        check: Name of the built-in metric used to compare the two values
            (``exact_match`` by default; ``numeric_close``, ``token_f1``, ...).
        name: Reporting name. Defaults to ``field``, which is what makes the
            aggregate read as a column table.
        missing: Score when either side lacks the field. ``0.0`` by default --
            a field the agent failed to emit is a failure, not a skip.
        **options: Forwarded to the inner check's factory, e.g.
            ``field_match("total", check="numeric_close", tolerance=0.01)``.

    Raises:
        ValueError: If ``check`` is unknown, or is ``field_match`` itself.
    """
    if check == "field_match":
        raise ValueError("field_match cannot nest inside itself; pick a scalar check")
    factory = BUILTIN_METRICS.get(check)
    if factory is None:
        raise ValueError(f"Unknown check {check!r}. Available: {sorted(BUILTIN_METRICS)}")
    inner = factory(**options)

    def _fn(output: Any, expected: Any) -> float:
        out, exp = _as_mapping(output), _as_mapping(expected)
        _require_reference(name or field, expected)
        if out is None or exp is None or field not in exp or field not in out:
            return missing
        if exp[field] is None:
            # An explicit null is a label here ("this field should be empty"),
            # unlike a row with no `expected` at all.
            return 1.0 if out[field] is None or _to_text(out[field]).strip() == "" else 0.0
        return inner(out[field], exp[field])

    return Metric(name or field, _fn, structural=True)


def field_metrics(fields: Sequence[str], **options: Any) -> list[Metric]:
    """Build one :func:`field_match` metric per field.

    ``metrics=field_metrics(["lane", "matter", "action", "pack"])`` replaces four
    hand-written closures, and the report comes back keyed by column.
    """
    return [field_match(field, **options) for field in fields]


def levenshtein_ratio() -> Metric:
    """Normalised edit-distance similarity in ``[0, 1]`` (1.0 == identical).

    Exact for any pair whose length product is within
    :data:`LEVENSHTEIN_EXACT_CELLS` (about 100,000 x 100,000 characters, a
    few seconds; two 10,000-character documents take milliseconds). Only
    beyond that is the distance computed inside a diagonal band, so a row
    costs a bounded amount of work: that result is still exact when the texts
    are close (the true distance fits in the band) and is otherwise a
    conservative *lower bound* on the similarity -- a long passage inserted or
    moved can be under-credited, never over-credited.
    """

    def _fn(output: Any, expected: Any) -> float:
        _require_reference("levenshtein_ratio", expected)
        a, b = normalize_text(output), normalize_text(expected)
        if not a and not b:
            return 1.0
        dist = _levenshtein(a, b)
        longest = max(len(a), len(b))
        return 1.0 - dist / longest if longest else 1.0

    return Metric("levenshtein_ratio", _fn)


def checks(
    *,
    default: Metric | MetricFn | str | None = "exact_match",
    judge: Any = None,
    aggregate: str = "min",
) -> Metric:
    """Per-example check dispatch: each dataset row declares how it is scored.

    Golden datasets often mix answer types -- one row wants an exact text match,
    the next a number within tolerance, another an LLM-judge grade. This metric
    reads the check specification from ``example.metadata["check"]`` (or
    ``"checks"``) and applies the matching scorer to that row:

    * a built-in name -- ``"exact_match"``, ``"numeric_close"``, ...
    * a parameterised form -- ``{"name": "numeric_close", "tolerance": 0.5}``
      (extra keys are passed to the metric factory)
    * ``"judge"`` / ``"llm_judge"`` -- routed to the supplied ``judge`` (its
      per-example ``criteria`` metadata is honoured as usual)
    * a list of any of the above -- combined per ``aggregate``

    Rows without a declaration fall back to ``default``.

    The dispatcher is marked **structural**, so
    :func:`~adapt_agent.optimization.evals.evaluate_agent` keeps the output's
    structure rather than flattening it to text: a row asking for
    ``field_match`` needs the fields, and which row asks is only known at call
    time. Rows asking for a text check still get text -- each one is flattened
    individually as it is scored. The one case this cannot rescue is ``checks``
    *mixed* with a plain text metric, where the all-or-nothing rule picks text
    extraction for the whole run; pass
    ``output_extractor=extract_output_payload`` if a row needs structure there,
    at the cost of the text metric, which then scores a mapping.

    Args:
        default: Check applied when a row declares none. A built-in name, a
            :class:`Metric`, or a bare callable. ``None`` makes an undeclared
            row an error (scored ``0.0`` by the harness).
        judge: An :class:`~adapt_agent.optimization.judge.LLMJudge` (anything
            with ``as_metric()``) backing rows that declare a judge check.
        aggregate: How multiple checks on one row combine: ``"min"`` (default;
            every check must pass for a perfect score) or ``"mean"``.
    """
    if aggregate not in ("min", "mean"):
        raise ValueError(f"aggregate must be 'min' or 'mean', got {aggregate!r}")
    judge_metric = _judge_check_metric(judge)
    resolved_default = None if default is None else _resolve_check(default, judge_metric, {})
    cache: dict[Any, Metric] = {}

    def _fn(output: Any, expected: Any, example: Any = None) -> float:
        spec: Any = None
        if example is not None:
            meta = getattr(example, "metadata", None) or {}
            spec = meta.get("check", meta.get("checks"))
        if spec is None:
            if resolved_default is None:
                raise ValueError("example declares no check and checks(default=None) was set")
            metric_list = [resolved_default]
        else:
            spec_list = list(spec) if isinstance(spec, (list, tuple)) else [spec]
            metric_list = [
                _resolve_check(item, judge_metric, cache, untrusted=True) for item in spec_list
            ]
        if not metric_list:
            raise ValueError("example declares an empty check list")
        # The dispatcher is marked structural, so the harness hands it the
        # *payload*. A row asking for a text check wants text, so flatten for
        # those and only those -- the row is the only thing that knows, and it
        # only knows at call time. Without this a structured output would score
        # 0.0 against a row's `exact_match`, which is the mirror of the bug
        # marking it structural fixes.
        scores = [
            m(output if m.structural else extract_output_text(output), expected, example)
            for m in metric_list
        ]
        return min(scores) if aggregate == "min" else sum(scores) / len(scores)

    return Metric("checks", _fn, needs_example=True, structural=True)


_JUDGE_CHECK_NAMES = ("judge", "llm_judge")


def _judge_check_metric(judge: Any) -> Metric | None:
    """Coerce the ``judge`` argument of :func:`checks` into a Metric (or None)."""
    if judge is None:
        return None
    as_metric = getattr(judge, "as_metric", None)
    if callable(as_metric):
        return coerce_metric(as_metric("judge"))
    return coerce_metric(judge, default_name="judge")


def _resolve_check(
    spec: Any,
    judge_metric: Metric | None,
    cache: dict[Any, Metric],
    *,
    untrusted: bool = False,
) -> Metric:
    """Resolve one check specification into a :class:`Metric`.

    ``untrusted=True`` marks a specification read from a dataset row: a regex
    it carries (``{"name": "regex_match", "pattern": ...}``, directly or as the
    inner check of ``field_match``) is screened and bounded like a pattern in
    ``expected``, instead of being compiled as if the author had written it.
    """
    if isinstance(spec, Metric):
        return spec
    if callable(spec):
        return coerce_metric(spec)
    if isinstance(spec, str):
        if spec in _JUDGE_CHECK_NAMES:
            if judge_metric is None:
                raise ValueError(
                    f"example declares check {spec!r} but checks() was built without a judge"
                )
            return judge_metric
        key: Any = spec
        params: dict[str, Any] = {}
    elif isinstance(spec, dict):
        params = dict(spec)
        name = params.pop("name", None) or params.pop("check", None)
        if not isinstance(name, str):
            raise ValueError(f"check mapping needs a 'name' string, got {spec!r}")
        if name in _JUDGE_CHECK_NAMES:
            if judge_metric is None:
                raise ValueError(
                    f"example declares check {name!r} but checks() was built without a judge"
                )
            return judge_metric
        spec = name
        try:
            key = (name, tuple(sorted(params.items())))
        except TypeError:  # unhashable parameter values: skip the cache
            key = None
    else:
        raise TypeError(f"Unsupported check specification: {spec!r}")

    if key is not None and key in cache:
        return cache[key]
    factory = metric_factory(spec)
    if factory is None:
        raise KeyError(f"Unknown check {spec!r}. Available: {available_metric_names()}")
    if untrusted and "pattern" in params:
        if spec == "regex_match" or (
            spec == "field_match" and params.get("check") == "regex_match"
        ):
            params["untrusted"] = True
        else:
            raise ValueError(
                f"check {spec!r} does not take a row-supplied 'pattern'; only regex_match does"
            )
    metric = factory(**params)
    if key is not None:
        cache[key] = metric
    return metric


# -- registry of built-in metric factories for config-driven use --------------
#
# Every factory is callable with no arguments (how :func:`get_metric` uses it);
# most also accept keyword options (how :func:`checks` builds parameterised
# per-row checks such as ``{"name": "numeric_close", "tolerance": 0.5}``).

BUILTIN_METRICS: dict[str, Callable[..., Metric]] = {
    "exact_match": exact_match,
    "contains": contains,
    "regex_match": regex_match,
    "token_f1": token_f1,
    "jaccard": jaccard,
    "numeric_close": numeric_close,
    "json_subset": json_subset,
    "levenshtein_ratio": levenshtein_ratio,
    "field_match": field_match,
    "checks": checks,
}


#: Metric families registered by other modules (trajectory metrics live in
#: :mod:`adapt_agent.optimization.trajectory`). Kept apart from
#: :data:`BUILTIN_METRICS`, whose keys are the text/structure built-ins, so a
#: lookup by name -- :func:`get_metric`, a row's ``"check"`` -- finds both.
EXTENSION_METRICS: dict[str, Callable[..., Metric]] = {}


def register_metric(name: str, factory: Callable[..., Metric]) -> None:
    """Make ``factory`` reachable by ``name`` from :func:`get_metric` and per-row checks."""
    if name in BUILTIN_METRICS:
        raise ValueError(f"{name!r} is a built-in metric name")
    EXTENSION_METRICS[name] = factory


def metric_factory(name: str) -> Callable[..., Metric] | None:
    """The factory registered under ``name`` (built-in or extension), else ``None``."""
    return BUILTIN_METRICS.get(name) or EXTENSION_METRICS.get(name)


def available_metric_names() -> list[str]:
    """Every metric name a dataset row, config or ``get_metric`` may use."""
    return sorted({*BUILTIN_METRICS, *EXTENSION_METRICS})


def get_metric(name: str) -> Metric:
    """Look up a built-in metric by name using default settings.

    Raises:
        KeyError: If ``name`` is not a built-in.
        TypeError: If the metric cannot be built without arguments --
            ``field_match`` needs a ``field``, so it is only reachable through a
            mapping spec such as ``{"name": "field_match", "field": "lane"}``.
    """
    factory = metric_factory(name)
    if factory is None:
        raise KeyError(f"Unknown built-in metric {name!r}. Available: {available_metric_names()}")
    try:
        return factory()
    except TypeError as exc:
        raise TypeError(
            f"Built-in metric {name!r} needs arguments and cannot be built by name alone. "
            f'Use a mapping spec, e.g. {{"name": "{name}", "field": "..."}}, '
            f"or call {name}(...) directly."
        ) from exc


# -- low-level helpers --------------------------------------------------------

#: A number as written in prose. The sign only counts when it is not glued to
#: a preceding word or digit, so the ``-01`` inside ``2024-01-05`` is not read
#: as minus one. Separators are captured raw and resolved by `_parse_number`.
_NUMBER_RE = re.compile(
    r"(?<![\w.])[-+−]?(?:\d+(?:[.,]\d+)*|[.,]\d+)(?:[eE][-+]?\d+)?|\d+(?:[.,]\d+)*"
)

#: Words after which the next number is the answer (``which="auto"``).
_ANSWER_MARKER = re.compile(r"(?:answer|result|total|final|=|≈|is\s*:)", re.IGNORECASE)


def _parse_number(token: str) -> float | None:
    """Resolve one regex match into a float, deciding what each separator means.

    A comma followed by exactly three digits is a thousands separator
    (``1,000``); otherwise, with no dot present, it is a decimal comma
    (``3,14``). With both present, whichever comes last is the decimal mark
    (``1,000.5`` and ``1.000,5``).
    """
    t = token.replace("−", "-")
    match = re.match(r"^(.*?)([eE][-+]?\d+)?$", t)
    if match is None:  # pragma: no cover - the pattern always matches
        return None
    mantissa, exponent = match.group(1), match.group(2) or ""
    sign = ""
    if mantissa[:1] in "+-":
        sign, mantissa = mantissa[0], mantissa[1:]
    has_dot, has_comma = "." in mantissa, "," in mantissa
    if has_dot and has_comma:
        if mantissa.rfind(",") > mantissa.rfind("."):
            mantissa = mantissa.replace(".", "").replace(",", ".")
        else:
            mantissa = mantissa.replace(",", "")
    elif has_comma:
        groups = mantissa.split(",")
        if len(groups) > 1 and all(len(g) == 3 for g in groups[1:]) and groups[0]:
            mantissa = "".join(groups)
        elif len(groups) == 2:
            mantissa = groups[0] + "." + groups[1]
        else:
            return None
    elif mantissa.count(".") > 1:
        groups = mantissa.split(".")
        if all(len(g) == 3 for g in groups[1:]) and groups[0]:
            mantissa = "".join(groups)  # 1.000.000 (dot as thousands separator)
        else:
            return None
    try:
        return float(sign + mantissa + exponent)
    except ValueError:
        return None


def _numbers_in(text: str) -> list[tuple[int, float]]:
    found: list[tuple[int, float]] = []
    for match in _NUMBER_RE.finditer(text):
        value = _parse_number(match.group(0))
        if value is not None and math.isfinite(value):
            found.append((match.start(), value))
    return found


def _extract_number(value: Any) -> float | None:
    """The reference number: the value itself, or the first number in its text."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    numbers = _numbers_in(unicodedata.normalize("NFKC", _to_text(value)))
    return numbers[0][1] if numbers else None


def _output_numbers(value: Any, which: str) -> list[float]:
    """The candidate answer number(s) in an output, per ``which``."""
    if isinstance(value, bool):
        return []
    if isinstance(value, (int, float)):
        return [float(value)] if math.isfinite(float(value)) else []
    text = unicodedata.normalize("NFKC", _to_text(value))
    numbers = _numbers_in(text)
    if not numbers:
        return []
    if which == "any":
        return [n for _, n in numbers]
    if which == "first":
        return [numbers[0][1]]
    if which == "last":
        return [numbers[-1][1]]
    markers = list(_ANSWER_MARKER.finditer(text))
    if markers:
        cut = markers[-1].end()
        after = [n for pos, n in numbers if pos >= cut]
        if after:
            return [after[0]]
    return [numbers[-1][1]]


def _as_mapping(value: Any) -> dict[str, Any] | None:
    """Coerce a structured output to a mapping, or ``None`` if it is not one.

    Accepts a dict, a JSON string, and a **model or dataclass**. The last matters
    for per-row checks: ``{"check": {"name": "field_match", ...}}`` is dispatched
    by the ``checks`` metric, which cannot be marked structural (the row decides
    at runtime), so automatic extraction leaves a Pydantic AI result as a model
    object. Without this the field would score a false 0.0.
    """
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        return _mapping_from_text(value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        try:
            return {f.name: getattr(value, f.name, None) for f in dataclasses.fields(value)}
        except Exception:
            return None
    # Any object offering a dump. Deliberately more permissive than the
    # security-side `_structured_fields`, and matched to
    # `extractors._model_to_dict` so the two agree: there, an unconvertible
    # object would silently reach a metric as itself; here the worst case is a
    # surprising score, never a missed screen.
    for attr in ("model_dump", "dict"):
        method = getattr(value, attr, None)
        if callable(method):
            try:
                dumped = method()
            except Exception:
                continue
            if isinstance(dumped, dict):
                return dumped
    return None


def _mapping_from_text(text: str) -> dict[str, Any] | None:
    """Parse a JSON object out of model text: bare, fenced, or embedded in prose.

    Models wrap structured answers in a ```` ```json ```` fence or a sentence
    ("Result: {...}") far more often than they emit bare JSON, and scoring that
    0.0 measures the formatting, not the answer.
    """
    import json

    from .extractors import _parse_json

    parsed = _parse_json(text)
    if isinstance(parsed, dict):
        return parsed
    start, end = text.find("{"), text.rfind("}")
    if 0 <= start < end:
        try:
            obj = json.loads(text[start : end + 1])
        except ValueError:
            return None
        return obj if isinstance(obj, dict) else None
    return None


#: ``len(a) * len(b)`` up to which ``levenshtein_ratio`` is exact (the
#: bit-parallel path, see :func:`_levenshtein_exact`). Past it the computation
#: is confined to a diagonal band (see :func:`_levenshtein`).
LEVENSHTEIN_EXACT_CELLS = 10_000_000_000

#: Cells the banded fallback may fill; these are Python-level cells, so the
#: budget is far smaller than the exact path's.
LEVENSHTEIN_BAND_CELLS = 5_000_000


def _levenshtein(a: str, b: str, *, max_cells: int | None = None) -> int:
    """Edit distance between ``a`` and ``b``; banded past ``max_cells``.

    Within the budget (``len(a) * len(b) <= max_cells``, default
    :data:`LEVENSHTEIN_EXACT_CELLS`) this is the exact distance. Past it only a
    band around the diagonal is filled, :data:`LEVENSHTEIN_BAND_CELLS` cells
    wide in total (``max_cells`` when given). A band restricts the alignments considered, so the value returned
    is exact whenever the true distance fits in the band and is otherwise an
    over-estimate -- never an under-estimate.
    """
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    # A shared prefix or suffix costs nothing; dropping it shrinks the table.
    start = 0
    limit = min(len(a), len(b))
    while start < limit and a[start] == b[start]:
        start += 1
    end = 0
    while end < limit - start and a[-1 - end] == b[-1 - end]:
        end += 1
    a, b = a[start : len(a) - end], b[start : len(b) - end]
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a
    n, m = len(a), len(b)
    budget = LEVENSHTEIN_EXACT_CELLS if max_cells is None else max_cells
    if n * m <= budget:
        return _levenshtein_exact(a, b)
    if max_cells is None:
        budget = LEVENSHTEIN_BAND_CELLS
    return _levenshtein_banded(a, b, max(1, budget // (2 * n)))


def _levenshtein_exact(a: str, b: str) -> int:
    """Exact edit distance, bit-parallel (Myers 1999, in Hyyro's formulation).

    ``b`` (the shorter string) becomes one bit per character of an arbitrary-
    precision integer, and each character of ``a`` updates the whole column in
    a handful of big-integer operations, so the work is ``len(a) * len(b) / 64``
    machine words instead of ``len(a) * len(b)`` Python-level cells -- two
    10,000-character documents take milliseconds, not a minute.
    """
    m = len(b)
    mask = (1 << m) - 1
    top = 1 << (m - 1)
    positions: dict[str, int] = {}
    for index, char in enumerate(b):
        positions[char] = positions.get(char, 0) | (1 << index)
    plus, minus, score = mask, 0, m
    for char in a:
        eq = positions.get(char, 0)
        xv = eq | minus
        xh = (((eq & plus) + plus) ^ plus) | eq
        ph = minus | (~(xh | plus) & mask)
        mh = plus & xh
        if ph & top:
            score += 1
        elif mh & top:
            score -= 1
        ph = ((ph << 1) | 1) & mask
        mh = (mh << 1) & mask
        plus = mh | (~(xv | ph) & mask)
        minus = ph & xv
    return score


def _levenshtein_banded(a: str, b: str, half_width: int) -> int:
    """Edit distance restricted to a band around the (scaled) diagonal.

    ``a`` is the longer string. Row ``i`` fills columns within ``half_width``
    of ``i * len(b) / len(a)``, so the band always contains both corners and
    consecutive rows overlap. Cells outside it count as unreachable.
    """
    n, m = len(a), len(b)
    inf = n + m + 1
    lo_prev, hi_prev = 0, min(m, half_width)
    previous = list(range(lo_prev, hi_prev + 1))
    for i in range(1, n + 1):
        centre = i * m // n
        lo, hi = max(0, centre - half_width), min(m, centre + half_width)
        ca = a[i - 1]
        current: list[int] = []
        for j in range(lo, hi + 1):
            best = inf
            if lo_prev <= j <= hi_prev:  # deletion from a
                best = previous[j - lo_prev] + 1
            if j > 0:
                if j - 1 >= lo:  # insertion into a
                    left = current[j - 1 - lo] + 1
                    if left < best:
                        best = left
                if lo_prev <= j - 1 <= hi_prev:  # substitution / match
                    diag = previous[j - 1 - lo_prev] + (0 if ca == b[j - 1] else 1)
                    if diag < best:
                        best = diag
            current.append(best)
        previous, lo_prev, hi_prev = current, lo, hi
    return min(previous[m - lo_prev], n + m)


__all__ = [
    "Metric",
    "MetricFn",
    "coerce_metric",
    "normalize_text",
    "exact_match",
    "contains",
    "regex_match",
    "token_f1",
    "jaccard",
    "numeric_close",
    "json_subset",
    "levenshtein_ratio",
    "field_match",
    "field_metrics",
    "checks",
    "BUILTIN_METRICS",
    "EXTENSION_METRICS",
    "available_metric_names",
    "metric_factory",
    "register_metric",
    "NonFiniteScoreError",
    "MetricNotApplicable",
    "check_untrusted_pattern",
    "MAX_ROW_PATTERN_LENGTH",
    "MAX_ROW_PATTERN_INPUT",
    "ROW_PATTERN_TIMEOUT",
    "LEVENSHTEIN_EXACT_CELLS",
    "get_metric",
]
