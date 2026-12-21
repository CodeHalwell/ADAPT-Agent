"""Transient-error classification and backoff for evaluation runs.

Why this exists: under concurrency, provider rate limiting is *expected*, and an
evaluation harness that scores a throttled example zero does not merely lose a
data point -- it corrupts the comparison. A 429 is indistinguishable from a bad
prompt once it lands as ``error`` plus a zero score, and the damage is
systematic rather than random: whichever candidate happens to be evaluated while
the provider is busiest scores lowest, so an optimizer can select a prompt for
having been lucky with rate limits. That is a measurement bug, not a robustness
nicety.

Two pieces, both duck-typed so no provider SDK is ever imported:

* :func:`is_transient_error` -- does this exception look like throttling or a
  transient server/network fault, as opposed to the agent being broken?
* :class:`RetryPolicy` -- how many attempts, and how long to wait between them,
  honouring a server-supplied ``Retry-After`` when there is one.

The classifier is deliberately generous. A false positive costs one slow retry;
a false negative silently biases every score the run produces.
"""

from __future__ import annotations

import datetime
import email.utils
import logging
import math
import random
import re
import threading
import weakref
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, cast

logger = logging.getLogger(__name__)

#: Non-5xx statuses worth retrying: request timeout, conflict, too early, throttling.
_TRANSIENT_STATUS = frozenset({408, 409, 425, 429})

#: The 5xx codes a retry cannot fix: Not Implemented and HTTP Version Not Supported.
_PERMANENT_5XX = frozenset({501, 505})


def status_is_transient(status: int) -> bool:
    """Return ``True`` when ``status`` is worth another attempt.

    A 5xx means the server, not the request, is having a problem, except for
    501 and 505, which are properties of the request: sending it again gets the
    same answer.

    The 5xx family is matched as a *range*, not a hand-listed subset. The list
    it replaces held ``500/502/503/504`` while the docstring above it claimed
    "the 5xx family" -- so 507, 508, 509 and the whole 52x gateway block were
    scored as earned zeros, and so was **529**, which is how Anthropic reports
    an overloaded model. A list that must be extended for every provider's
    chosen code drifts from the rule written beside it; a range cannot.
    """
    if status in _TRANSIENT_STATUS:
        return True
    return 500 <= status <= 599 and status not in _PERMANENT_5XX


#: Attributes that may carry an HTTP status, in the order providers use them.
_STATUS_ATTRS = ("status_code", "status", "http_status", "code")

#: Fragments of a class name (``RateLimitError``, ``ThrottlingException``) marking a transient fault.
_TRANSIENT_TYPE_FRAGMENTS = (
    "ratelimit",
    "toomanyrequests",
    "throttl",
    "timeout",
    "timedout",
    "serviceunavailable",
    "unavailable",
    "overloaded",
    "apiconnection",
    "connectionerror",
    "connectionreset",
    "internalserver",
    "badgateway",
    "temporarilyunavailable",
)

#: Fragments of an exception's message, matched case-insensitively, marking a transient fault.
_TRANSIENT_MESSAGE_FRAGMENTS = (
    "rate limit",
    "rate_limit",
    "too many requests",
    "throttl",
    "service unavailable",
    "temporarily unavailable",
    "overloaded",
    "server had an error",
    "internal server error",
    "bad gateway",
    "gateway timeout",
    "connection reset",
    "connection aborted",
    "timed out",
    "timeout",
)

#: The rule of :func:`status_is_transient` as a regex; a test keeps the two in step.
_STATUS_CODES = r"408|409|425|429|5(?!01\b|05\b)\d{2}"
_STATUS_REASONS = (
    "too many requests|request timeout|conflict|too early|internal server error|"
    "bad gateway|service unavailable|gateway timeout"
)
#: A status in status context ("Error code: 429", "HTTP 503"), never a bare number.
_STATUS_WORD = re.compile(
    rf"\b(?:error|status|statuscode|status_code|code|http|https?error)\b\W{{0,12}}"
    rf"(?:{_STATUS_CODES})\b"
    rf"|\b(?:{_STATUS_CODES})\b\W{{0,3}}(?:{_STATUS_REASONS})"
    rf"|^\s*(?:{_STATUS_CODES})\s*$"
)

#: Builtin exceptions raised by deterministic logic, whose message describes their subject.
_DETERMINISTIC_TYPES = frozenset(
    {
        ArithmeticError,
        AssertionError,
        AttributeError,
        ImportError,
        IndexError,
        KeyError,
        LookupError,
        ModuleNotFoundError,
        NameError,
        NotImplementedError,
        RecursionError,
        StopAsyncIteration,
        StopIteration,
        SyntaxError,
        TypeError,
        UnboundLocalError,
        ValueError,
        ZeroDivisionError,
    }
)


def status_of(exc: BaseException) -> int | None:
    """Return an HTTP status carried by ``exc`` (directly or on a response)."""
    for source in (exc, getattr(exc, "response", None)):
        status = None if source is None else attribute_status(source)
        if status is not None:
            return status
    return botocore_status(getattr(exc, "response", None))


def attribute_status(source: Any) -> int | None:
    """The first of :data:`_STATUS_ATTRS` on ``source`` that holds a status."""
    for attr in _STATUS_ATTRS:
        value = getattr(source, attr, None)
        if isinstance(value, bool):  # bool is an int; never a status
            continue
        if isinstance(value, int):
            return value
        if isinstance(value, str) and value.isdigit():
            return int(value)
    return None


def botocore_status(response: Any) -> int | None:
    """The status in a botocore ``ClientError.response``, a plain dict.

    It sits under ``ResponseMetadata``. Without it a Bedrock 503 or 429 not
    named "Throttling" read as permanent, and a 403 was not seen as an
    authentication failure.
    """
    if not isinstance(response, Mapping):
        return None
    metadata = response.get("ResponseMetadata")
    if not isinstance(metadata, Mapping):
        return None
    value = metadata.get("HTTPStatusCode")
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None


def type_names(exc: BaseException) -> list[str]:
    """Lowercased class names of ``exc`` and its bases, punctuation stripped."""
    return [cls.__name__.replace("_", "").lower() for cls in type(exc).__mro__]


def exception_chain(exc: BaseException) -> list[BaseException]:
    """``exc`` and everything it was raised from, outermost first.

    A provider error almost never reaches the harness bare. An SDK or a
    framework catches it and re-raises its own::

        raise RuntimeError("agent invocation failed") from TimeoutError(...)

    and every question this module asks -- is it transient, did the server ask
    for a wait -- was asked of the wrapper alone, which knows neither. The
    outer type is `RuntimeError`, it carries no status and its message says
    nothing, so a throttled call scored an **earned zero** and the report
    still called itself complete. That is the measurement bias this module
    exists to remove, arriving through the one shape most likely to occur in
    practice.

    Which links count is Python's own rule rather than one invented here:
    ``__cause__`` always, because ``raise X from Y`` is an author saying so,
    and ``__context__`` only while ``__suppress_context__`` is false, which is
    exactly the chain a traceback prints. ``raise X from None`` therefore
    hides what it says it hides.

    Cycle-safe by identity, and identity rather than equality for the same
    reason the note table is: an exception may define ``__eq__`` without
    ``__hash__``, and two distinct errors that compare equal are still two
    links. The list holds every exception it has seen, so an ``id`` cannot be
    reused underneath the walk.
    """
    chain: list[BaseException] = []
    seen: set[int] = set()
    # ⚡ Bolt: Use deque for O(1) popleft instead of O(N) list.pop(0)
    pending: deque[BaseException] = deque([exc])
    while pending:
        current = pending.popleft()
        if id(current) in seen:
            continue
        seen.add(id(current))
        chain.append(current)
        cause = current.__cause__
        if cause is not None:
            pending.append(cause)
        context = current.__context__
        if context is not None and not current.__suppress_context__:
            pending.append(context)
    return chain


def is_transient_error(exc: BaseException) -> bool:
    """Return ``True`` when ``exc`` looks like throttling or a transient fault.

    Asked of every link in :func:`exception_chain`, because a wrapper carries
    none of the evidence its cause does. Any link that looks transient makes
    the failure transient; a *stop* signal anywhere makes it permanent, since
    "stop" does not become "try again" by being wrapped.

    Each link is judged in order of decreasing reliability: an explicit HTTP
    status, then the exception's type name, then its message. Never imports a
    provider SDK.
    """
    chain = exception_chain(exc)
    if any(is_stop_signal(link) for link in chain):
        return False
    return any(link_is_transient(link) for link in chain)


def is_stop_signal(exc: BaseException) -> bool:
    """Whether ``exc`` asks the program to stop: an interrupt, an exit or a cancellation."""
    if isinstance(exc, (KeyboardInterrupt, SystemExit)):
        return True
    return type(exc).__name__ == "CancelledError"


def link_is_transient(exc: BaseException) -> bool:
    """Whether this one exception, read alone, looks transient.

    The message is the weakest signal, so it is only consulted for exceptions
    that could plausibly be provider-shaped. A deterministic builtin (see
    :data:`_DETERMINISTIC_TYPES`) that merely mentions a timeout, such as
    ``ValueError("timeout must be positive")``, is a defect to score, not a
    fault to retry: retrying it wastes the budget, then drops the row from the
    score, hiding the very bug the run should surface. The builtins are matched
    on the exact type, never ``isinstance``, so a provider's own subclass of
    ``ValueError`` keeps message matching; the status and type-name checks run
    for every exception. A provider that signals throttling with a bare
    :class:`ValueError` and nothing else to go on would be missed; pass
    ``RetryPolicy(is_transient=...)`` for that.

    A status number in the message counts only in status context ("Error
    code: 429", "HTTP 503", "429 Too Many Requests"): "order 500 not found" and
    "expected 429 items, got 3" are application errors, not throttling.

    Judged per link rather than over a joined message, which matters in the
    direction that hides bugs: a `RuntimeError("agent invocation failed")`
    wrapping a `ValueError("bad config")` must stay permanent, and reading the
    two together would let either one's wording speak for the other.
    """
    status = status_of(exc)
    if status is not None:
        return status_is_transient(status)

    names = type_names(exc)
    if any(fragment in name for name in names for fragment in _TRANSIENT_TYPE_FRAGMENTS):
        return True

    if type(exc) in _DETERMINISTIC_TYPES:
        return False

    message = str(exc).lower()
    if any(fragment in message for fragment in _TRANSIENT_MESSAGE_FRAGMENTS):
        return True
    return bool(_STATUS_WORD.search(message))


#: Longest server-requested wait believed; anything longer is a misreading or an outage notice.
_MAX_SANE_RETRY_AFTER = 86_400.0


def header(headers: Any, name: str) -> Any:
    """``headers[name]`` case-insensitively, tolerating odd header objects."""
    try:
        value = headers.get(name)
        if value is None:
            value = headers.get(name.title())
        return value
    except Exception:  # a headers object that does not behave like a mapping
        return None


def parse_retry_after(value: Any, *, milliseconds: bool = False) -> float | None:
    """Seconds from a delay-seconds value, a millisecond value, or an HTTP-date."""
    if isinstance(value, bool) or value is None:
        return None
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return sane_wait(seconds_until(value))
    return sane_wait(seconds / 1000.0 if milliseconds else seconds)


def sane_wait(seconds: float | None) -> float | None:
    """``seconds``, unless it is missing, not finite, negative or over a day."""
    if seconds is None or not math.isfinite(seconds):
        return None
    if seconds < 0.0 or seconds > _MAX_SANE_RETRY_AFTER:
        return None
    return seconds


def seconds_until(value: Any) -> float | None:
    """Seconds until the HTTP-date ``value``; a date already past means now, not never."""
    if not isinstance(value, str):
        return None
    try:
        when = email.utils.parsedate_to_datetime(value)
    except (TypeError, ValueError, IndexError):
        return None
    if when is None:
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=datetime.UTC)
    return max(0.0, (when - datetime.datetime.now(datetime.UTC)).total_seconds())


def retry_after_seconds(exc: BaseException) -> float | None:
    """Return the server's requested wait, if it supplied one.

    Reads, from every link of the exception chain: a ``retry_after``
    attribute, then the attached response's ``retry-after-ms`` header
    (milliseconds; the more precise one, sent by the Anthropic and OpenAI
    APIs), then ``retry-after`` in either of its RFC 9110 forms -- delay
    seconds or an HTTP-date. Negative, non-finite or absurd (over a day)
    values are rejected rather than trusted.

    Long waits are *returned*, not capped: deciding whether a wait fits the
    budget is :meth:`RetryPolicy.should_retry`'s job, and capping here made a
    caller retry before the server said it would accept the request.

    The whole chain is read for the reason :func:`is_transient_error` reads
    it: the wait rides on the provider error, and the wrapper an SDK raises
    from it carries neither the attribute nor the response. Missing it makes
    the backoff guess, and retry sooner than the server asked.
    """
    for link in exception_chain(exc):
        found = parse_retry_after(getattr(link, "retry_after", None))
        if found is not None:
            return found
        headers = getattr(getattr(link, "response", None), "headers", None)
        if headers is None:
            continue
        found = parse_retry_after(header(headers, "retry-after-ms"), milliseconds=True)
        if found is None:
            found = parse_retry_after(header(headers, "retry-after"))
        if found is not None:
            return found
    return None


def server_says_do_not_retry(exc: BaseException) -> bool:
    """Whether a response in the chain carries ``x-should-retry: false``.

    The Anthropic and OpenAI APIs send it when a retry cannot succeed, and their
    SDKs obey it; a retry layer above them should too.
    """
    for link in exception_chain(exc):
        headers = getattr(getattr(link, "response", None), "headers", None)
        if headers is None:
            continue
        value = header(headers, "x-should-retry")
        if isinstance(value, str) and value.strip().lower() == "false":
            return True
    return False


@dataclass(frozen=True)
class RetryPolicy:
    """Exponential backoff for transient provider errors.

    Args:
        attempts: Total tries per example, including the first. ``1`` disables
            retrying without disabling classification, so a throttled example is
            still *reported* as transient rather than as a bad answer.
        initial_backoff: Seconds to wait after the first failure.
        multiplier: Growth factor applied per subsequent failure.
        max_backoff: Ceiling on a single wait.
        jitter: Fraction of the computed delay to randomise, in ``[0, 1]``.
            Full-zero makes waits deterministic (useful in tests); the default
            spreads retries so concurrent workers do not resynchronise into the
            thundering herd that caused the throttling.
        is_transient: Classifier override. Defaults to
            :func:`is_transient_error`; supply your own to widen or narrow it.
        respect_retry_after: Prefer a server-supplied ``Retry-After`` over the
            computed backoff when one is present.
        max_retry_after: Longest server-requested wait the policy will sleep
            for. A longer request is not shortened -- retrying before the
            server asked earns another rejection -- and is not slept through
            either: the retry is abandoned at once with a warning, and the
            failure is reported as a transient one that outlived its retries.
        deadline: Longest total time, in seconds, one retry loop may spend on a
            single call -- attempts and waits together, measured from the first
            attempt. ``None`` (the default) leaves it unbounded. Once the
            elapsed time reaches it no further attempt is made, and a wait is
            shortened so it cannot overrun it. With a per-request provider
            ``timeout`` this bounds the worst case for one call at roughly
            ``deadline + timeout`` instead of ``attempts * timeout`` plus every
            backoff. Callers pass the elapsed time to :meth:`should_retry` and
            :meth:`delay_for`; without it the deadline cannot be applied.

    A server ``x-should-retry: false`` header also ends retrying (the failure
    is still *classified* as transient or not by ``is_transient``).

    Frozen on purpose. :data:`DEFAULT_RETRY_POLICY` is shared by every
    default-constructed harness, so a mutable policy would let
    ``harness.retry.attempts = 1`` silently reconfigure retrying for every other
    evaluation in the process. Rebind instead -- ``harness.retry =
    RetryPolicy(attempts=1)`` -- or build the harness with ``retry=``; mutating
    one now raises immediately rather than leaking.
    """

    attempts: int = 3
    initial_backoff: float = 0.5
    multiplier: float = 2.0
    max_backoff: float = 30.0
    jitter: float = 0.25
    is_transient: Callable[[BaseException], bool] = field(default=is_transient_error)
    respect_retry_after: bool = True
    max_retry_after: float = 120.0
    deadline: float | None = None

    def __post_init__(self) -> None:
        if self.deadline is not None and (
            isinstance(self.deadline, bool)
            or not isinstance(self.deadline, (int, float))
            or not self.deadline > 0
        ):
            raise ValueError(
                f"deadline must be a positive number of seconds, got {self.deadline!r}"
            )

    def _past_deadline(self, elapsed: float | None) -> bool:
        return self.deadline is not None and elapsed is not None and elapsed >= self.deadline

    def should_retry(
        self, exc: BaseException, attempt: int, *, elapsed: float | None = None
    ) -> bool:
        """Whether a failure on 1-based ``attempt`` earns another try.

        ``attempt=0`` asks only whether ``exc`` is transient -- callers use it
        to classify a failure after its retries are spent -- so the server's
        retry directives, which say whether *another attempt now* is worth it,
        are consulted for ``attempt >= 1`` only.

        ``elapsed`` is the time in seconds since the first attempt began; when
        it has reached :attr:`deadline` no further attempt is made.
        """
        if attempt >= max(1, self.attempts):
            return False
        if attempt >= 1 and self._past_deadline(elapsed):
            logger.warning(
                "Not retrying: %.1fs elapsed, past this policy's deadline of %.1fs (%s).",
                elapsed,
                self.deadline,
                exc,
            )
            return False
        try:
            transient = bool(self.is_transient(exc))
        except Exception:  # a broken custom classifier must not abort the run
            return False
        if not transient or attempt < 1:
            return transient
        if server_says_do_not_retry(exc):
            logger.warning("Not retrying: the server sent x-should-retry: false (%s).", exc)
            return False
        if self.respect_retry_after:
            requested = retry_after_seconds(exc)
            if requested is not None and requested > self.max_retry_after:
                logger.warning(
                    "Not retrying: the server asked for a %.0fs wait, over this policy's "
                    "max_retry_after of %.0fs (%s).",
                    requested,
                    self.max_retry_after,
                    exc,
                )
                return False
        return True

    def delay_for(self, exc: BaseException, attempt: int, *, elapsed: float | None = None) -> float:
        """Seconds to wait before retry number ``attempt`` (1-based).

        A server-requested wait is used as given, up to ``max_retry_after``
        (beyond which :meth:`should_retry` refuses the retry instead). With
        ``elapsed`` and a :attr:`deadline`, the wait is shortened so it ends at
        the deadline at the latest.
        """
        return self._within_deadline(self._raw_delay(exc, attempt), elapsed)

    def _within_deadline(self, delay: float, elapsed: float | None) -> float:
        if self.deadline is None or elapsed is None:
            return delay
        return max(0.0, min(delay, self.deadline - elapsed))

    def _raw_delay(self, exc: BaseException, attempt: int) -> float:
        if self.respect_retry_after:
            requested = retry_after_seconds(exc)
            if requested is not None:
                return min(requested, self.max_retry_after)
        delay = min(self.initial_backoff * (self.multiplier ** (attempt - 1)), self.max_backoff)
        if self.jitter > 0.0:
            spread = delay * min(self.jitter, 1.0)
            delay = max(0.0, delay + random.uniform(-spread, spread))
        return delay


#: Attribute stamped on an exception whose retries a lower layer already spent.
_EXHAUSTED_MARKER = "__adapt_retries_exhausted__"


#: Stands for an attribute an exception does not carry.
_MISSING = object()

#: Guards attaching a note's per-thread table (see :meth:`_ExceptionNote._writable_table`).
_NOTE_LOCK = threading.Lock()


class _ExceptionNote:
    """One value recorded against one exception, by whichever means it takes.

    Written once and shared, rather than open-coded per marker. The two
    mechanisms and the identity keying above took three review rounds to get
    right, and a second hand-rolled copy would be a second chance to get one of
    them wrong -- which is the failure this module has already been caught by
    elsewhere.

    **Two mechanisms**, because neither alone covers every exception and
    together they cover all of them. The table goes on an attribute where the
    exception takes one; otherwise it is kept in a dictionary keyed by
    identity, holding the exception weakly so a note cannot keep it alive. A
    builtin exception takes the attribute but has no ``__weakref__`` slot;
    refusing an attribute takes a Python-level ``__setattr__``, hence a Python
    subclass, which has ``__weakref__``. So the shapes the attribute misses (a
    frozen-dataclass or otherwise immutable provider error is the realistic
    one) are exactly the shapes a weak reference reaches.

    **Identity, not equality.** This was a :class:`weakref.WeakSet`, which
    hashes what it stores, so an exception that refuses attributes *and*
    defines ``__eq__`` without ``__hash__`` fell through both mechanisms at
    once. Two distinct exceptions that compare equal are still two separate
    retry budgets, so the key is ``id`` and the stored reference is checked
    again with ``is``, which also makes an id reused after collection harmless.
    Dropping a note silently is not a cosmetic loss: the enclosing harness then
    spends its own budget on an error a judge already retried, and one row
    makes nine provider calls instead of three while the provider is
    throttling.

    **One value per thread, not per exception.** A note belongs to one
    propagation, and a propagation is one raise caught one or more frames up
    the *same call stack* -- so the exception object alone is the wrong key the
    moment two stacks unwind the same instance at once. An instance is
    routinely shared: ``Mock(side_effect=exc)`` raises the same object every
    call, and a module-level sentinel is an ordinary thing to raise. With
    ``concurrency > 1`` two rows then read each other's notes, measured as one
    row scoring the *other* row's declared fallback -- a corrupted report
    rather than one mis-scored cell, which is what the sequential version of
    this bug already cost twice.

    The thread is the exact scope for both concurrency paths, because both put
    the raise and the catch on one thread and two simultaneous propagations on
    two: :meth:`~adapt_agent.optimization.evaluation.EvaluationHarness.evaluate`
    runs each example in a ``ThreadPoolExecutor`` worker, and ``aevaluate``
    hands each to :func:`asyncio.to_thread`. Two coroutines sharing a thread
    could not interleave here in any case -- there is no ``await`` between the
    note and the consume at the top of the ``except`` block, so the window
    holds no suspension point.

    Liveness is unchanged, which is why the table hangs off the exception
    rather than off a :class:`threading.local`: a thread-local table keyed by
    ``id`` would outlive any note that is set and never consumed, and the
    address could then be reused by an unrelated exception -- reintroducing, in
    a harder-to-see place, exactly the leak that consuming was added to stop.
    Here the table dies with the exception it is attached to.
    """

    __slots__ = ("_attribute", "_by_identity")

    def __init__(self, attribute: str) -> None:
        self._attribute = attribute
        self._by_identity: dict[int, tuple[weakref.ref[BaseException], dict[int, Any]]] = {}

    def _table(self, exc: BaseException) -> dict[int, Any] | None:
        """The per-thread table ``exc`` already carries, or ``None``."""
        carried = getattr(exc, self._attribute, _MISSING)
        if carried is not _MISSING:
            # Only this class ever writes the attribute, and only a table.
            return cast("dict[int, Any]", carried)
        entry = self._by_identity.get(id(exc))
        if entry is not None and entry[0]() is exc:
            return entry[1]
        return None

    def _writable_table(self, exc: BaseException) -> dict[int, Any] | None:
        """The per-thread table, attaching one if this exception has none.

        Attaching is the one compound step in this module (read whether the
        exception carries a table, attach one if not), so it holds
        :data:`_NOTE_LOCK`: without it two threads unwinding the same instance
        could each attach a fresh table, and one would discard the other's
        note. Everything else is a single atomic read or store, and past
        creation each thread touches only its own key. The table is checked
        once outside the lock and again inside it; the published object is an
        empty dict that every thread then writes a different key of, so a
        reader that beat the lock sees a table that is valid either way.
        """
        table = self._table(exc)
        if table is not None:
            return table
        with _NOTE_LOCK:
            table = self._table(exc)
            if table is not None:
                return table
            fresh: dict[int, Any] = {}
            try:
                setattr(exc, self._attribute, fresh)
                return fresh
            except Exception:  # an exception type that refuses attributes
                pass
            key = id(exc)

            def forget(_dead: object, key: int = key) -> None:
                """Drop a collected exception's entry; no lock, as it runs on whichever thread."""
                self._by_identity.pop(key, None)

            try:
                self._by_identity[key] = (weakref.ref(exc, forget), fresh)
                return fresh
            except TypeError:  # no `__weakref__` slot *and* no settable attribute
                return None

    def set(self, exc: BaseException, value: Any) -> None:
        table = self._writable_table(exc)
        if table is not None:
            table[threading.get_ident()] = value

    def get(self, exc: BaseException, default: Any = None) -> Any:
        table = self._table(exc)
        if table is None:
            return default
        return table.get(threading.get_ident(), default)

    def clear(self, exc: BaseException) -> None:
        table = self._table(exc)
        if table is not None:
            table.pop(threading.get_ident(), None)

    def consume(self, exc: BaseException, default: Any = None) -> Any:
        """Read the note and remove it, so it cannot answer for a later raise."""
        value = self.get(exc, default)
        self.clear(exc)
        return value


_EXHAUSTED = _ExceptionNote(_EXHAUSTED_MARKER)

#: The fallback score declared by the metric that actually raised.
_DECLARED_FALLBACK = _ExceptionNote("__adapt_declared_fallback__")


def mark_retries_exhausted(exc: BaseException) -> BaseException:
    """Record that ``exc`` already used up a retry budget. Returns ``exc``.

    Nested retry loops otherwise multiply: a judge that tries three times and
    re-raises, inside a harness that tries three times, is nine provider calls
    for one row with the backoff reset twice, piling on load just when the
    provider is throttling.
    """
    _EXHAUSTED.set(exc, True)
    return exc


def retries_already_exhausted(exc: BaseException) -> bool:
    """Whether a lower layer already spent this error's retries."""
    return bool(_EXHAUSTED.get(exc, False))


def consume_retries_exhausted(exc: BaseException) -> bool:
    """Whether a lower layer spent this error's retries, clearing the mark.

    Like the declared fallback, this belongs to **one propagation**. An earlier
    round argued the opposite -- that the mark records a property of the error
    itself, and that whichever layer sets it re-sets it on each raise anyway --
    and that reasoning had a hole: it only holds while the *same* layer raises.
    An exception object that escaped an :class:`~adapt_agent.optimization.judge.LLMJudge`
    and is then reused by some other callback carries the mark with it, and
    that callback never sets it, so the mark applies to a failure that never
    spent anything.

    The cost is not a skipped retry, which is what the old argument weighed.
    A metric that would have succeeded on its second attempt is called once,
    its row is dropped as transient, and a complete run becomes an incomplete
    one: measured, ``score=1.0, calls=2, transient=0`` became
    ``score=0.0, calls=1, transient=1, is_complete=False``.
    """
    return bool(_EXHAUSTED.consume(exc, False))


#: Whether a consumer of declared fallbacks is on this thread's stack.
_COLLECTING = threading.local()


class collecting_declared_fallbacks:  # noqa: N801 - it reads as a statement
    """Record declared fallbacks while this is active, and not otherwise.

    A note is a side channel between two frames, the metric that raises and
    the harness that catches, so a note written where the second frame does
    not exist stays on the exception with nothing to take it off. A *direct*
    call is exactly that: ``Metric(on_error=0.7)("out", "ok")`` raising a
    reusable exception left ``0.7`` attached, and a later harness evaluation of
    a metric declaring ``0.2`` consumed the stale note and scored ``0.7``. The
    judge's exhausted mark never had this problem for the same reason: it is
    stamped only under ``propagate_transient``, which only ``as_metric()``
    sets, the one path with a harness to read it.

    Nested rather than flat, because a metric may dispatch to another and the
    inner call must not switch collection off on the way out -- so each `with`
    saves and restores, and every use needs its own instance.

    Hand-written rather than :func:`contextlib.contextmanager`, which is the
    obvious spelling and **substitutes the exception** for exactly the class of
    error this module exists to handle. Its ``__exit__`` throws the exception
    into the generator and then assigns ``exc.__traceback__`` at Python level;
    an exception that refuses attributes -- a frozen dataclass, an immutable
    provider error -- raises ``AttributeError: __traceback__`` from its own
    ``__setattr__``, and *that* is what propagates. Measured: a marked
    ``RefusesAttributes`` came out of the block as an unmarked
    ``AttributeError``, so the harness spent a second retry budget and scored
    the row a hard zero instead of excluding it.

    And it is **version dependent**: 3.12 and 3.14 substitute, 3.10 does
    not -- the assignment is not in that release's ``contextlib``. A hazard
    on the interpreters most people run and a quiet no-op on the oldest one
    supported here, which is the worst shape a bug can have. A class
    ``__exit__`` touches the exception not at all.
    """

    __slots__ = ("_previous",)

    def __enter__(self) -> None:
        self._previous = getattr(_COLLECTING, "active", False)
        _COLLECTING.active = True

    def __exit__(self, *_exc_info: object) -> Literal[False]:
        """Restore the previous state; never true, which would swallow the error and loop forever."""
        _COLLECTING.active = self._previous
        return False


def collecting_a_declared_fallback() -> bool:
    """Whether anything on this stack will consume a note that is written."""
    return bool(getattr(_COLLECTING, "active", False))


def note_declared_fallback(exc: BaseException, score: float) -> BaseException:
    """Record the fallback declared by the metric raising ``exc``.

    The fallback belongs to the failure rather than to whatever is wrapped
    around it, since a metric can dispatch to another
    (:func:`~adapt_agent.optimization.metrics.checks` routes each row to the
    scorer that row declares). Reading only the outermost metric's ``on_error``
    meant a judge configured with ``0.7`` scored ``0.7`` when used directly and
    ``0.0`` through the per-row dispatcher.

    The **innermost** declaration wins, so this never overwrites one already
    carried: the metric nearest the failure is the one whose documented
    fallback answers for it, and an outer wrapper's is only reached when the
    inner declares nothing.

    A no-op unless something is collecting (see
    :class:`collecting_declared_fallbacks`). A note
    with no consumer is not merely useless: it outlives the call that made it
    and answers for the next failure of the same exception object.
    """
    if not collecting_a_declared_fallback():
        return exc
    if _DECLARED_FALLBACK.get(exc, None) is None:
        _DECLARED_FALLBACK.set(exc, float(score))
    return exc


def declared_fallback(exc: BaseException) -> float | None:
    """The fallback carried by ``exc``, or ``None`` if it carries none."""
    carried = _DECLARED_FALLBACK.get(exc, None)
    return None if carried is None else float(carried)


def consume_declared_fallback(exc: BaseException) -> float | None:
    """The fallback carried by ``exc``, removed as it is read.

    A note belongs to **one propagation**, not to the exception object for the
    rest of its life. An exception instance is routinely reused --
    ``Mock(side_effect=exc)`` raises the same object every call, and a module
    level sentinel is an ordinary thing to raise -- so a note left behind
    answered for the *next* metric's failure as well: two metrics declaring
    ``0.7`` and ``0.2`` both scored ``0.7``, and the leak crossed rows too, so
    one metric's own ``0.4`` came back as ``0.7``. That corrupts the report
    rather than merely mis-scoring one cell.

    The exhausted-retries mark is consumed the same way, by
    :func:`consume_retries_exhausted`. It was not, for one round, on the
    argument that it records a property of the error rather than of a
    propagation -- see that function for why the argument was wrong.
    """
    carried = _DECLARED_FALLBACK.consume(exc, None)
    return None if carried is None else float(carried)


#: Used when a harness is constructed without an explicit policy.
DEFAULT_RETRY_POLICY = RetryPolicy()


__all__ = [
    "RetryPolicy",
    "mark_retries_exhausted",
    "retries_already_exhausted",
    "consume_retries_exhausted",
    "note_declared_fallback",
    "declared_fallback",
    "consume_declared_fallback",
    "DEFAULT_RETRY_POLICY",
    "is_transient_error",
    "retry_after_seconds",
    "server_says_do_not_retry",
]
