"""Evaluation harness: run an agent across a golden dataset and score it.

The :class:`EvaluationHarness` is the measurement engine shared by every
optimizer. Given an agent (anything runnable) and a
:class:`~adapt_agent.optimization.dataset.GoldenDataset`, it runs each example,
applies a set of metrics (including any LLM-as-judge metric), captures latency
and errors, and returns a structured :class:`EvaluationReport` whose ``score`` is
the aggregate of the designated primary metric.

Running is non-fatal: an exception on one example is recorded as a zero-scored
error rather than aborting the whole evaluation, so a single bad candidate never
crashes an optimization loop.
"""

from __future__ import annotations

import asyncio
import contextvars
import logging
import math
import re
import threading
import time
import warnings
from collections.abc import Awaitable, Callable, Iterator
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, cast

from adapt_agent.exceptions import AdaptError, FatalEvaluationError
from adapt_agent.optimization.dataset import Example, GoldenDataset
from adapt_agent.optimization.extractors import extract_output_text, extract_usage
from adapt_agent.optimization.metrics import Metric, MetricFn, coerce_metric
from adapt_agent.optimization.retry import (
    DEFAULT_RETRY_POLICY,
    RetryPolicy,
    collecting_declared_fallbacks,
    consume_declared_fallback,
    consume_retries_exhausted,
    is_transient_error,
)
from adapt_agent.optimization.trajectory import scoring_raw_output

logger = logging.getLogger(__name__)


# -- what may excuse an agent failure as "transient" ---------------------------
#
# The retry classifier is deliberately generous: a false positive costs one
# retry. That is the right trade for the *judge*, whose provider is the harness's
# own infrastructure. It is the wrong one for the agent under test. An agent's
# own `ToolTimeout("step budget exceeded")` matches the "timeout" type-name
# fragment, and a transient row is *removed from the denominator* -- so an agent
# failing two rows of three on its own timeouts scored 1.0000. A failure of the
# system under test is a measurement, not noise.
#
# So at the agent boundary an exception is only eligible to be transient when
# something in its cause chain shows it came from infrastructure: it was raised
# by a provider SDK or HTTP client package, or it carries an HTTP status (an
# attribute, or a status in status context in its message, "Error code: 429").
# A caller who configured their own `RetryPolicy(is_transient=...)` has made the
# call themselves, and it is honoured as given.

#: Top-level packages whose exceptions are infrastructure, not agent logic.
INFRASTRUCTURE_MODULES = frozenset(
    {
        "aiohttp",
        "anthropic",
        "azure",
        "boto3",
        "botocore",
        "cohere",
        "google",
        "groq",
        "grpc",
        "h11",
        "h2",
        "httpcore",
        "httpx",
        "huggingface_hub",
        "litellm",
        "mistralai",
        "ollama",
        "openai",
        "requests",
        "together",
        "urllib3",
        "vertexai",
        "websockets",
    }
)

_HTTP_STATUS_IN_TEXT = re.compile(
    r"\b(?:error code|status code|status|http(?:\s*error)?)\b\W{0,3}(?:408|409|425|429|5\d\d)\b"
    r"|\b(?:408|409|425|429|5\d\d)\b\W{0,3}(?:too many requests|request timeout|conflict|"
    r"too early|internal server error|bad gateway|service unavailable|gateway timeout|overloaded)",
    re.IGNORECASE,
)


def _cause_chain(exc: BaseException) -> list[BaseException]:
    chain: list[BaseException] = []
    seen: set[int] = set()
    pending: list[BaseException] = [exc]
    while pending:
        current = pending.pop(0)
        if id(current) in seen:
            continue
        seen.add(id(current))
        chain.append(current)
        if current.__cause__ is not None:
            pending.append(current.__cause__)
        if current.__context__ is not None and not current.__suppress_context__:
            pending.append(current.__context__)
    return chain


def _carries_http_status(exc: BaseException) -> bool:
    for source in (exc, getattr(exc, "response", None)):
        if source is None:
            continue
        for attr in ("status_code", "status", "http_status"):
            value = getattr(source, attr, None)
            if isinstance(value, int) and not isinstance(value, bool) and 100 <= value <= 599:
                return True
    return False


def is_infrastructure_error(exc: BaseException) -> bool:
    """Whether ``exc`` shows it came from a provider or the network, not agent logic.

    True when any link of the cause chain was raised by a package in
    :data:`INFRASTRUCTURE_MODULES`, carries an HTTP status attribute, or names an
    HTTP status in status context in its message (``"Error code: 429"``,
    ``"503 Service Unavailable"``). The harness uses this to decide whether an
    exception raised *by the agent under test* may be excused as transient.
    """
    for link in _cause_chain(exc):
        if _carries_http_status(link):
            return True
        root = (type(link).__module__ or "").split(".", 1)[0]
        if root in INFRASTRUCTURE_MODULES:
            return True
        try:
            message = str(link)
        except Exception:
            continue
        if _HTTP_STATUS_IN_TEXT.search(message):
            return True
    return False


class RowTimeoutError(AdaptError):
    """The agent did not answer one row within the harness's ``timeout``.

    Counted against the agent (the row scores 0) and never retried or excused
    as a provider fault: an agent that hangs is failing the row. Deliberately
    not a :class:`TimeoutError` subclass, so no retry classifier mistakes the
    harness's own deadline for a network timeout.
    """


class RunPausedError(AdaptError):
    """A harness run paused (``stop_reason="awaiting_approval"``) instead of
    finishing: a call in it waits for a person's approval, or for a deferred
    tool's result.

    Evaluation never resumes a run, and a paused run is not a finished one:
    its output is empty and its trajectory stops short, so scoring it would
    measure an answer the agent never gave. The row is counted against the
    agent (it scores 0 on every metric and is listed by
    :meth:`EvaluationReport.failures`), and it is never retried or excused as
    a provider fault. See :func:`require_finished`.
    """


def require_finished(output: Any) -> Any:
    """Return ``output``, or raise :class:`RunPausedError` when it is the result
    of a harness run (or composition) that paused rather than finished.

    Recognised by the result's class marker, so the harness is never imported.
    The message names the run's agent and the tools its waiting calls are to,
    never their arguments.
    """
    if getattr(type(output), "_adapt_harness_result", False) is not True:
        return output
    pending = tuple(getattr(output, "pending", ()) or ())
    if getattr(output, "stop_reason", None) != "awaiting_approval" and not pending:
        return output
    names = sorted({str(getattr(call, "name", "?")) for call in pending})
    waiting = f" on {', '.join(names)}" if names else ""
    raise RunPausedError(
        f"the run of {getattr(output, 'agent', 'the agent')!r} paused, waiting{waiting}, and "
        "was not resumed; a paused run is not a finished one, so the row counts as failed"
    )


class HungAgentError(FatalEvaluationError):
    """Too many calls to the agent overran ``timeout`` and are still running.

    A synchronous call that overruns cannot be killed, only abandoned on its
    thread. A few of those are the price of moving on; an agent that hangs on
    row after row would otherwise leave one live thread (and whatever
    connection it holds) per row for as long as the process lives. Once
    ``max_hung_calls`` abandoned calls are still running the evaluation stops.
    """


_AUTH_TAGS = ("Authentication", "Permission", "InvalidAPIKey")


#: The row guard of the pass being run on this thread / task, if any.
_ROW_GUARD: contextvars.ContextVar[Any] = contextvars.ContextVar("adapt_row_guard", default=None)


@contextmanager
def row_guard(guard: Any) -> Iterator[None]:
    """Let ``guard`` watch -- and stop -- every pass started inside the block.

    ``guard.before_row()`` is called before each row is started and may raise
    to abandon the pass; ``guard.after_row(result)`` is called with each
    finished :class:`ExampleResult`. An optimizer uses this to enforce its run
    budgets between rows instead of between passes. An exception from
    ``before_row`` propagates out of :meth:`EvaluationHarness.evaluate`; no
    report is built, so a partial pass is never scored. With ``concurrency``
    above one the rows already in flight (at most ``concurrency - 1``) finish
    first and are counted by ``after_row``.
    """
    token = _ROW_GUARD.set(guard)
    try:
        yield
    finally:
        _ROW_GUARD.reset(token)


def is_fatal_metric_error(exc: BaseException) -> bool:
    """Whether a metric failure means the metric cannot grade *any* row.

    True for an exception (or anything in its cause chain) that is stamped
    ``adapt_fatal = True`` -- :class:`LLMJudge` stamps authentication and
    configuration failures -- that is an :class:`ImportError` (a provider SDK
    that is not installed), or whose class name marks an authentication or
    permission failure. Such an error is the same on every row, so the harness
    stops rather than scoring each row ``on_error``.
    """
    for link in _cause_chain(exc):
        if getattr(link, "adapt_fatal", False) is True:
            return True
        if isinstance(link, ImportError):
            return True
        name = type(link).__name__
        if any(tag in name for tag in _AUTH_TAGS):
            return True
    return False


def _call_with_timeout(
    runner: Callable[[Any], Any],
    payload: Any,
    timeout: float,
    abandoned: list[threading.Thread] | None = None,
) -> Any:
    """Run ``runner(payload)`` on a helper thread, giving up after ``timeout`` seconds.

    Python cannot kill a thread, so a call that never returns keeps its
    (daemon) thread; what this buys is that the *evaluation* moves on. The
    caller's ``contextvars`` are carried across, so tracing context survives.
    A thread given up on is appended to ``abandoned`` so the caller can bound
    how many are left running.
    """
    context = contextvars.copy_context()
    box: dict[str, Any] = {}

    def _work() -> None:
        try:
            box["value"] = context.run(runner, payload)
        except BaseException as exc:  # noqa: BLE001 -- re-raised on the caller's thread
            box["error"] = exc

    worker = threading.Thread(target=_work, daemon=True, name="adapt-eval-row")
    worker.start()
    worker.join(timeout)
    if worker.is_alive():
        if abandoned is not None:
            abandoned.append(worker)
        raise RowTimeoutError(f"the agent did not answer within {timeout:g}s")
    if "error" in box:
        raise box["error"]
    return box.get("value")


def _row_id(example: Example) -> str | None:
    meta = example.metadata if isinstance(example.metadata, dict) else {}
    value = meta.get("id")
    return None if value is None else str(value)


def _is_not_applicable(exc: BaseException) -> bool:
    """Whether ``exc`` is a metric declaring itself not applicable to a row.

    Matched by class name through the MRO rather than by import, so a metric
    module that defines its own ``MetricNotApplicable`` (or an older
    ``adapt_agent.optimization.metrics`` without one) behaves the same.
    """
    return any(cls.__name__ == "MetricNotApplicable" for cls in type(exc).__mro__)


def _percentile(values: list[float], q: float) -> float:
    """Nearest-rank percentile; ``0.0`` for no values."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, math.ceil(q / 100.0 * len(ordered)))
    return ordered[min(rank, len(ordered)) - 1]


# Framework-native "run" methods, sync entrypoints first so frameworks that
# expose both (e.g. Pydantic AI ``run_sync`` + async ``run``) use the sync one.
# Covers LangGraph (``invoke``), CrewAI (``kickoff``), Pydantic AI (``run_sync``),
# the OptimizableAgent / Microsoft Agent Framework (``run``).
_RUN_METHOD_NAMES = ("run_sync", "invoke", "kickoff", "run")

# The same list for the async path, with the preference *inverted*: a framework
# exposing both styles should be driven by its async entry point so the event
# loop is never blocked. ``aexecute`` leads because a governed agent exposes it
# alongside ``execute`` (see adapt_agent.adapters._governed).
_ARUN_METHOD_NAMES = (
    "aexecute",
    "arun",
    "ainvoke",
    "kickoff_async",
    "run",
    "invoke",
    "kickoff",
    "run_sync",
    "execute",
)


def is_pydantic_graph(agent: Any) -> bool:
    """Pydantic graphs have a keyword-only inputs argument on both run methods."""
    return any(
        cls.__name__ == "Graph" and cls.__module__.startswith("pydantic_graph.")
        for cls in type(agent).__mro__
    )


def resolve_runner(agent: Any) -> Callable[[Any], Any]:
    """Return a ``Callable[[input], output]`` from a variety of agent shapes.

    Resolution order: a recognized framework run method (``run_sync``, ``invoke``,
    ``kickoff``, ``run`` -- so a raw LangGraph graph, CrewAI ``Crew`` or Pydantic
    AI ``Agent`` works directly), then a plain callable, then a governed agent's
    ``execute``. Method-driven runners have their result *resolved* -- coroutines
    are awaited and async/sync generators are drained -- so async-native agents
    can be driven synchronously. A plain callable is returned unwrapped. Raises
    :class:`TypeError` when nothing runnable is found.
    """
    if is_pydantic_graph(agent):
        return _resolving_runner(lambda value: agent.run(inputs=value))
    for name in _RUN_METHOD_NAMES:
        method = getattr(agent, name, None)
        if callable(method):
            return _resolving_runner(method)
    if callable(agent):
        return cast("Callable[[Any], Any]", agent)
    execute = getattr(agent, "execute", None)
    if callable(execute):
        return _resolving_runner(execute)
    raise TypeError(
        "Cannot evaluate object: expected a callable, an object with a callable "
        "run method (run_sync/invoke/kickoff/run), or a governed agent with "
        "`execute`. Pass an explicit runner if your framework differs."
    )


def aresolve_runner(agent: Any) -> Callable[[Any], Awaitable[Any]]:
    """Return an ``async`` ``Callable[[input], output]`` from an agent.

    The async twin of :func:`resolve_runner`. Two differences matter:

    * **Async entry points win.** A framework exposing both styles (Pydantic AI
      ``run``/``run_sync``, LangGraph ``ainvoke``/``invoke``) is driven by the
      async one, so the caller's event loop is never blocked. A governed agent's
      :meth:`aexecute <adapt_agent.adapters._governed._GovernedAgent.aexecute>`
      is preferred over its ``execute``.
    * **The result is awaited in the caller's loop**, so concurrency is real and
      ``contextvars`` (tracing spans, request-scoped state) are preserved.

    A purely synchronous agent works too: there is simply nothing to await, and
    it is called directly. Note that such an agent *blocks the loop* for the
    duration of its call -- for a sync agent prefer
    :meth:`EvaluationHarness.evaluate` with ``concurrency``, which uses threads.
    """
    if is_pydantic_graph(agent):
        return _aresolving_runner(lambda value: agent.run(inputs=value))
    for name in _ARUN_METHOD_NAMES:
        method = getattr(agent, name, None)
        if callable(method):
            return _aresolving_runner(method)
    if callable(agent):
        return _aresolving_runner(cast("Callable[[Any], Any]", agent))
    raise TypeError(
        "Cannot evaluate object: expected a callable, an object with a callable "
        "run method (aexecute/arun/ainvoke/run/invoke/kickoff/run_sync), or a "
        "governed agent. Pass an explicit runner if your framework differs."
    )


def _resolving_runner(method: Callable[[Any], Any]) -> Callable[[Any], Any]:
    """Wrap a framework run method so sync/async results are materialized."""
    # Imported lazily; reuses the adapters' result resolver (coroutines awaited,
    # async/sync generators drained). Importing it pulls in no framework SDK.
    from adapt_agent.adapters._governed import _resolve_result

    def _runner(input_data: Any) -> Any:
        return _resolve_result(method(input_data))

    return _runner


def _aresolving_runner(method: Callable[[Any], Any]) -> Callable[[Any], Awaitable[Any]]:
    """Wrap a run method so its result is awaited/drained in the caller's loop."""
    from adapt_agent.adapters._governed import _aresolve_result

    async def _runner(input_data: Any) -> Any:
        return await _aresolve_result(method(input_data))

    return _runner


@dataclass
class ExampleResult:
    """Per-example outcome captured during evaluation."""

    index: int
    inputs: Any
    output: Any
    expected: Any
    scores: dict[str, float]
    latency: float
    error: str | None = None
    #: Metrics whose own provider call failed transiently on this row. Only
    #: these lose their score; the rest of the row still counts, so a throttled
    #: secondary judge cannot erase a primary that computed fine.
    transient_metrics: tuple[str, ...] = ()
    #: True when this example failed with a *transient* provider error (429,
    #: 5xx, timeout) that survived every retry. Such a result says nothing about
    #: the agent's quality, so it is kept out of the aggregate and out of
    #: :meth:`EvaluationReport.failures` -- see :attr:`EvaluationReport.n_transient_errors`.
    transient: bool = False
    #: How many times the agent was called for this example (1 = no retry).
    attempts: int = 1
    # Appended after 0.5, never inserted: positional construction is supported.
    #: Metrics that failed *permanently* on this row (raised, or returned a
    #: non-finite score), name -> message. Their score on the row is their
    #: declared fallback (``0.0`` by default), and the row counts towards
    #: :attr:`EvaluationReport.n_metric_errors`.
    metric_errors: dict[str, str] = field(default_factory=dict)
    #: Class name of the exception the agent raised, when it raised.
    error_type: str | None = None
    #: Token usage / cost the run reported (see
    #: :func:`~adapt_agent.optimization.extractors.extract_usage`), plus the
    #: judge's when it exposes ``last_usage``; ``None`` when nothing reported it.
    usage: dict[str, float] | None = None
    #: Per-turn records of a multi-turn row (``None`` for a single-turn row):
    #: ``{"index", "input", "output", "expected", "scores", "latency",
    #: "scored", "error"}``. The row's :attr:`scores` are the mean over its
    #: scored turns.
    turns: list[dict[str, Any]] | None = None
    #: The dataset row's ``id`` (from its metadata), when it has one. Used to
    #: match rows across runs in a baseline comparison.
    row_id: str | None = None
    #: Metrics that declared themselves *not applicable* to this row (raised
    #: ``MetricNotApplicable`` -- e.g. a reference metric on a row with no
    #: ``expected``). The row is left out of those metrics' means; it is not a
    #: metric error and not a failure of the agent.
    not_applicable: tuple[str, ...] = ()

    @property
    def primary_ok(self) -> bool:
        return self.error is None


@dataclass
class EvaluationReport:
    """Aggregate evaluation outcome over a dataset.

    Args:
        aggregate: Mean of each metric across non-error examples.
        primary_metric: Name of the metric whose aggregate is the headline score.
        results: Per-example :class:`ExampleResult` records.
        n_errors: Number of examples that raised during execution.
        n_transient_errors: How many of ``n_errors`` were transient provider
            faults (throttling, 5xx, timeouts) that outlived their retries.
            These are *excluded from* :attr:`aggregate`, so a run that hit rate
            limits scores the same as one that did not -- otherwise whichever
            candidate was evaluated while the provider was busiest would score
            lowest, and an optimizer would select for luck. Compare it against
            :attr:`n_evaluated`, never ``n`` -- ``n`` counts *stored records*
            and is capped by ``max_results``, so it can read ``n=1,
            n_transient_errors=4``. :attr:`is_complete` answers the same
            question directly.
        total_latency: Wall-clock seconds summed across example runs.
    """

    aggregate: dict[str, float]
    primary_metric: str
    results: list[ExampleResult] = field(default_factory=list)
    n_errors: int = 0
    total_latency: float = 0.0
    #: Default threshold used by :meth:`failures` when none is supplied. Set by
    #: the producing :class:`EvaluationHarness` from its ``failure_threshold``;
    #: ``1.0`` reproduces the historical "anything short of perfect is a failure"
    #: behaviour. Lower it for continuous-score metrics so :meth:`failures`
    #: isn't flooded.
    failure_threshold: float = 1.0

    # -- fields added after 0.3.0 ---------------------------------------------
    #
    # Appended, never inserted. This dataclass is public and positional
    # construction is a supported call shape, so a field placed in the middle
    # silently rebinds every argument after it: inserting these before
    # `total_latency` made the pre-existing
    # `EvaluationReport(aggregate, metric, results, 0, 4.0, 0.75)` report 4
    # transient errors and zero latency, with no error raised. Anything new
    # goes at the end.
    n_transient_errors: int = 0
    #: Rows actually evaluated. Differs from :attr:`n` once a dataset
    #: exceeds ``max_results``, which bounds *stored records* only -- every
    #: row is still run and aggregated. Use this as the denominator for the
    #: error counts, which are also totals: ``n`` would give impossible
    #: summaries like ``n=1, n_transient_errors=4``.
    n_evaluated: int = 0
    #: Rows that contributed a sample to each metric's mean. A metric whose
    #: own provider call was throttled has fewer than :attr:`n_evaluated`,
    #: which is the only way to tell its aggregate is over a subset --
    #: :attr:`is_complete` speaks for the primary metric alone.
    metric_samples: dict[str, int] = field(default_factory=dict)
    #: Rows where each metric failed transiently and lost its sample.
    transient_by_metric: dict[str, int] = field(default_factory=dict)
    #: Median and 95th-percentile per-row latency (seconds), over every row run.
    latency_p50: float = 0.0
    latency_p95: float = 0.0
    #: Summed token usage / cost across rows that reported any (see
    #: :attr:`ExampleResult.usage`); empty when nothing reported usage.
    usage: dict[str, float] = field(default_factory=dict)
    #: Rows on which at least one metric failed permanently.
    n_metric_errors: int = 0
    #: Calls made to the agent, retries and conversation turns included. What a
    #: call budget (``Optimizer(max_agent_calls=...)``) counts. ``0`` on a
    #: hand-built report.
    n_agent_calls: int = 0
    #: Rows each metric declared itself not applicable to (see
    #: :attr:`ExampleResult.not_applicable`), metric name -> count. Such rows
    #: are outside that metric's denominator; metrics that applied everywhere
    #: are absent.
    n_not_applicable: dict[str, int] = field(default_factory=dict)

    @property
    def n_agent_errors(self) -> int:
        """Rows where the agent itself failed (scored 0, still in the denominator)."""
        return max(0, self.n_errors - self.n_transient_errors)

    def completeness(self) -> dict[str, int]:
        """How much of the dataset the headline score actually covers.

        ``rows_total`` were run; ``rows_dropped_transient`` were excluded from
        the score as infrastructure faults; ``rows_scored`` is the denominator
        of :attr:`score` and *includes* ``rows_errored`` -- rows the agent
        failed, which score 0. ``rows_metric_errors`` had a metric fail on them.
        """
        return {
            "rows_total": self.n_evaluated,
            "rows_scored": self.n_scored,
            "rows_errored": self.n_agent_errors,
            "rows_dropped_transient": self.n_transient_errors,
            "rows_metric_errors": self.n_metric_errors,
        }

    @property
    def score(self) -> float:
        """The headline score (aggregate of the primary metric, 0.0 if absent)."""
        return self.aggregate.get(self.primary_metric, 0.0)

    def __post_init__(self) -> None:
        # `n_evaluated` is set explicitly by the harness, which knows the true
        # total even when `max_results` bounded what it kept. A report built by
        # hand -- the dataclass is public -- has only its records to go on, and
        # leaving the count at 0 would silently zero `avg_latency` and
        # `n_scored` for those callers.
        if not self.n_evaluated:
            self.n_evaluated = len(self.results)

    @property
    def n(self) -> int:
        """How many per-example records are *stored* (bounded by ``max_results``).

        For the number of rows actually run, use :attr:`n_evaluated`.
        """
        return len(self.results)

    @property
    def n_scored(self) -> int:
        """Rows that contributed a score: evaluated, minus transient dropouts."""
        return max(0, self.n_evaluated - self.n_transient_errors)

    @property
    def partial_metrics(self) -> list[str]:
        """Metrics whose aggregate is a mean over fewer rows than were run.

        A secondary metric can be throttled while the primary scores fine, so
        :attr:`is_complete` stays ``True`` -- correct for the optimizer, which
        ranks on the primary, but it would otherwise leave a partial secondary
        aggregate looking like a full one.
        """
        return sorted(name for name, count in self.transient_by_metric.items() if count)

    @property
    def is_complete(self) -> bool:
        """Whether every example actually produced a *primary* score.

        ``False`` means at least one row was dropped for a transient provider
        failure, so :attr:`score` is a mean over a *subset* of the dataset.
        Secondary metrics are reported by :attr:`partial_metrics` instead.
        Two such scores are not comparable with each other, nor with a complete
        one -- see :meth:`Optimizer._record`, which refuses to crown an
        incomplete trial for exactly that reason.
        """
        return self.n_transient_errors == 0

    @property
    def avg_latency(self) -> float:
        return self.total_latency / self.n_evaluated if self.n_evaluated else 0.0

    def failures(
        self, *, metric: str | None = None, threshold: float | None = None
    ) -> list[ExampleResult]:
        """Return examples scoring below ``threshold`` on a metric (or errored).

        Defaults to the primary metric. Useful for feeding an LLM proposer the
        cases an instruction still gets wrong.

        When ``threshold`` is ``None`` it falls back to :attr:`failure_threshold`
        (set by the producing harness, default ``1.0``). Supplying ``threshold``
        explicitly always wins. Lower the threshold for continuous-score metrics
        so this doesn't return every imperfect example.

        Examples that failed transiently (see :attr:`n_transient_errors`) are
        omitted: this list is what gets handed to an LLM proposer as "cases your
        instruction still gets wrong", and "the provider throttled you" is not
        evidence about the instruction.

        That holds per metric, not just per row, and in both directions.
        ``r.transient`` and ``r.error`` speak for the *primary*, so keying off
        them excluded rows where the *selected* metric measured perfectly well
        and scored badly -- hiding genuine failures, and disagreeing with
        :meth:`below` on the same data. :attr:`ExampleResult.transient_metrics`
        is the only per-metric signal, and a transient failure of the agent call
        names every metric there, so it is sufficient on its own.

        ``r.error`` still force-includes, but only when it is a real agent
        failure: on a row whose primary metric was throttled it holds the
        marker ``"transient metric failure"``, which says nothing about a
        secondary that scored fine.
        """
        name = metric or self.primary_metric
        cutoff = self.failure_threshold if threshold is None else threshold
        out: list[ExampleResult] = []
        for r in self.results:
            if name in r.transient_metrics or name in r.not_applicable:
                continue
            agent_failed = r.error is not None and not r.transient
            if agent_failed or r.scores.get(name, 0.0) < cutoff:
                out.append(r)
        return out

    def below(self, metric: str, threshold: float) -> list[ExampleResult]:
        """Return examples whose ``metric`` score is below ``threshold``.

        Unlike :meth:`failures`, this looks only at the named metric's score and
        does **not** force-include errored examples (an errored example simply
        scores ``0.0`` and is included if that is below ``threshold``).

        Rows where ``metric`` itself failed transiently are still skipped: it
        has no score on them to be below anything, only a placeholder zero.
        """
        return [
            r
            for r in self.results
            if metric not in r.transient_metrics
            and metric not in r.not_applicable
            and r.scores.get(metric, 0.0) < threshold
        ]

    def to_dict(self) -> dict[str, Any]:
        return {
            "score": self.score,
            "primary_metric": self.primary_metric,
            "aggregate": dict(self.aggregate),
            "n": self.n,
            "n_evaluated": self.n_evaluated,
            "n_errors": self.n_errors,
            "n_transient_errors": self.n_transient_errors,
            "is_complete": self.is_complete,
            "partial_metrics": self.partial_metrics,
            "metric_samples": dict(self.metric_samples),
            "n_not_applicable": dict(self.n_not_applicable),
            "avg_latency": self.avg_latency,
            "n_agent_calls": self.n_agent_calls,
            "usage": dict(self.usage),
        }

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        metrics = ", ".join(f"{k}={v:.3f}" for k, v in sorted(self.aggregate.items()))
        return (
            f"EvaluationReport(score={self.score:.3f} [{self.primary_metric}], "
            f"n={self.n}, errors={self.n_errors}"
            + (f" ({self.n_transient_errors} transient)" if self.n_transient_errors else "")
            + f", {metrics})"
        )


class EvaluationHarness:
    """Runs an agent across a dataset and scores it with one or more metrics.

    Args:
        metrics: Metrics to apply. A single metric, a list, or a name->metric
            mapping. Bare callables are wrapped automatically.
        primary_metric: Name of the headline metric. Defaults to the first
            metric supplied.
        capture_output: Store each produced output on the result records (set
            ``False`` to keep reports small for very large datasets).
        max_results: Cap on stored per-example results (bounds memory on huge
            datasets); aggregates are computed over everything regardless.
        failure_threshold: Default cutoff for
            :meth:`EvaluationReport.failures` on reports this harness produces.
            ``1.0`` (the default) keeps the historical "only a perfect score
            passes" behaviour; lower it for continuous-score metrics so the
            failure set used by proposers isn't flooded with near-misses.
        output_extractor: Optional post-processor applied to each raw agent
            output before scoring (and before storing on the result record).
            Pass :func:`adapt_agent.optimization.extractors.extract_output_text`
            to unwrap framework-native results (Pydantic AI ``AgentRunResult``,
            LangGraph state, ADK events, ...) into final response text so
            text/number metrics compare against the answer rather than a
            ``repr``. ``None`` (the default) keeps raw outputs. Extractor
            errors are non-fatal: the raw output is scored instead.
        concurrency: Default number of examples :meth:`evaluate` runs at once
            (a thread pool; ``1``, the default, is serial). Values below 1 are
            treated as 1. Results are reported in example order either way.
        retry: The :class:`~adapt_agent.optimization.retry.RetryPolicy` that
            decides which failures are transient infrastructure faults (retried,
            then dropped from the score) rather than failures of the row.
            ``None`` uses the default policy, under which an exception raised by
            the agent counts as transient only when it shows it came from a
            provider SDK, an HTTP client or an HTTP status.
        conversation_input: How a multi-turn row's history reaches the agent on
            each turn: ``"messages"`` (default), the conversation so far as a
            ``[{"role": ..., "content": ...}]`` list ending with the new user
            turn; ``"text"``, the new turn's input only; or a callable
            ``(history, turn_input) -> payload``. Anything else raises
            :class:`ValueError`.
        timeout: Seconds one call to the agent may take (``None``, the default,
            waits forever). A call that overruns is recorded as a failed row
            (``error_type="RowTimeoutError"``, score 0) and the evaluation
            moves on; it is not retried. On the synchronous path the call runs
            on a helper thread, which Python cannot kill -- a call that truly
            never returns keeps that (daemon) thread, and whatever connection
            or lock it holds, until the process exits. Give the agent's own
            client a timeout as well; this one is the backstop. On
            :meth:`aevaluate` the coroutine is cancelled, which does stop it.
            Covers the agent call only: give an LLM judge its own request
            timeout on its provider.
        max_hung_calls: How many abandoned synchronous calls may still be
            running at once (default 8). When a call would be started beyond
            that the evaluation stops with :class:`HungAgentError` instead of
            leaking a thread per row. Calls that finish late stop counting.
        cache: Deprecated and without effect; passing ``True`` warns. The
            harness always re-runs the agent, on purpose: it is handed a
            callable and a dataset, and cannot tell that the agent behind the
            callable was reconfigured between two calls, so any cache it kept
            could answer for a configuration it never ran. (An earlier
            attempt keyed on ``id()`` of the agent and dataset and served a
            freed object's report to whatever was allocated at the same
            address.) An optimizer does know what it changed: it reuses
            measurements itself, keyed on the live parameter values and the
            dataset (``cache_evaluations``), and persists them with
            ``checkpoint_path``.

    A metric that cannot grade anything as configured -- a judge whose SDK is
    not installed, or whose API key is rejected -- stops the evaluation with
    :class:`~adapt_agent.exceptions.FatalEvaluationError` instead of scoring
    every row ``on_error`` (see :func:`is_fatal_metric_error`).
    """

    def __init__(
        self,
        metrics: Metric | MetricFn | list | dict | None = None,
        *,
        primary_metric: str | None = None,
        capture_output: bool = True,
        max_results: int = 10_000,
        failure_threshold: float = 1.0,
        cache: bool = False,
        output_extractor: Callable[[Any], Any] | None = None,
        concurrency: int = 1,
        retry: RetryPolicy | None = None,
        conversation_input: str | Callable[[list[dict[str, Any]], Any], Any] = "messages",
        timeout: float | None = None,
        max_hung_calls: int = 8,
    ):
        if timeout is not None and (
            isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not timeout > 0
        ):
            raise ValueError(f"timeout must be a positive number of seconds, got {timeout!r}")
        self.timeout = timeout
        if isinstance(max_hung_calls, bool) or not isinstance(max_hung_calls, int):
            raise ValueError(f"max_hung_calls must be an integer, got {max_hung_calls!r}")
        if max_hung_calls < 1:
            raise ValueError(f"max_hung_calls must be at least 1, got {max_hung_calls!r}")
        self.max_hung_calls = max_hung_calls
        self._abandoned: list[threading.Thread] = []
        self._abandoned_lock = threading.Lock()
        if cache:
            warnings.warn(
                "EvaluationHarness(cache=True) has no effect and will be removed: the harness "
                "always re-runs the agent, because it cannot see whether the agent's "
                "configuration changed between two calls and so could not cache safely. "
                "Optimizers reuse measurements themselves, keyed on the configuration they "
                "wrote (cache_evaluations=True, the default), and persist them with "
                "checkpoint_path.",
                DeprecationWarning,
                stacklevel=2,
            )
        if not callable(conversation_input) and conversation_input not in ("messages", "text"):
            raise ValueError(
                "conversation_input must be 'messages', 'text', or a callable "
                f"(history, turn_input) -> payload, got {conversation_input!r}"
            )
        #: How a multi-turn row's history reaches the agent on each turn:
        #: ``"messages"`` (default) passes the whole conversation so far as a
        #: ``[{"role": "user"|"assistant", "content": ...}]`` list ending with
        #: the new user turn; ``"text"`` passes only the new turn's input (for an
        #: agent that keeps its own memory); a callable builds the payload.
        self.conversation_input = conversation_input
        self.metrics: list[Metric] = self._normalize_metrics(metrics)
        if not self.metrics:
            raise ValueError("EvaluationHarness requires at least one metric")
        names = [m.name for m in self.metrics]
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate metric names: {names}")
        self.primary_metric = primary_metric or names[0]
        if self.primary_metric not in names:
            raise ValueError(f"primary_metric {self.primary_metric!r} not among metrics {names}")
        self.capture_output = capture_output
        self.max_results = max_results
        self.failure_threshold = failure_threshold
        # Reserved: no caching is performed today (see class docstring).
        self.cache = cache
        self.output_extractor = output_extractor
        self.concurrency = max(1, concurrency)
        self.retry = DEFAULT_RETRY_POLICY if retry is None else retry
        self._attribute_judge_usage = True
        self._last_judge_usage: dict[Any, Any] = {}
        self._metric_provider_cache: dict[int, list[Any]] = {}

    def _reset_judge_usage(self, concurrency: int) -> None:
        # Judge usage is attributed per row only when rows are scored one at a
        # time; see `_judge_usage`.
        self._attribute_judge_usage = concurrency <= 1
        self._last_judge_usage = {
            (id(m), id(provider)): getattr(provider, "last_usage", None)
            for m in self.metrics
            for provider in self._providers_of(m)
        }

    @staticmethod
    def _normalize_metrics(metrics: Any) -> list[Metric]:
        if metrics is None:
            return []
        if isinstance(metrics, dict):
            normalized: list[Metric] = []
            for name, m in metrics.items():
                if isinstance(m, Metric):
                    # Honour the mapping key as the metric's reporting name.
                    # `renamed` copies the metric whole rather than listing the
                    # fields to carry, because that list went stale twice.
                    normalized.append(m.renamed(name))
                else:
                    normalized.append(Metric(name, m))
                # Note: a bare callable mapped under ``name`` becomes an
                # example-unaware metric (signature ``(output, expected)``).
            return normalized
        if isinstance(metrics, (list, tuple)):
            return [coerce_metric(m) for m in metrics]
        return [coerce_metric(metrics)]

    def evaluate(
        self, agent: Any, dataset: GoldenDataset, *, concurrency: int | None = None
    ) -> EvaluationReport:
        """Run ``agent`` over ``dataset`` and return an :class:`EvaluationReport`.

        Args:
            agent: Anything :func:`resolve_runner` accepts.
            dataset: The golden dataset to score against.
            concurrency: How many examples to run at once. ``None`` (the
                default) uses the harness's own ``concurrency``, itself ``1``
                unless set, which keeps the historical strictly-serial
                behaviour. Higher values
                run examples in a thread pool, which is the right tool for a
                *synchronous* agent whose time goes on network I/O -- an LLM
                round-trip per example. For an async-native agent prefer
                :meth:`aevaluate`, which needs no threads.

        Ordering is by example index regardless of completion order, and the
        per-example non-fatal error handling is identical on both paths.
        """
        runner = resolve_runner(agent)
        concurrency = self.concurrency if concurrency is None else concurrency
        self._reset_judge_usage(concurrency)
        guard = _ROW_GUARD.get()
        if concurrency <= 1:
            return self._build_report(self._serial_results(runner, dataset, guard))
        return self._build_report(self._threaded_results(runner, dataset, concurrency, guard))

    def _serial_results(
        self, runner: Callable[[Any], Any], dataset: GoldenDataset, guard: Any
    ) -> Iterator[ExampleResult]:
        for index, example in enumerate(dataset):
            if guard is not None:
                guard.before_row()
            result = self._run_one(runner, index, example)
            if guard is not None:
                guard.after_row(result)
            yield result

    def _threaded_results(
        self,
        runner: Callable[[Any], Any],
        dataset: GoldenDataset,
        concurrency: int,
        guard: Any = None,
    ) -> Iterator[ExampleResult]:
        """Run examples in a thread pool, yielding results in index order.

        Deliberately not ``ThreadPoolExecutor.map``: that submits the *whole*
        iterable up front (``fs = [self.submit(fn, *args) for args in ...]``),
        holding one future per example and consuming the dataset eagerly. This
        keeps at most ``concurrency`` runs in flight and pulls from the dataset
        lazily, so memory stays bounded on a large dataset -- the same property
        :meth:`aevaluate` gets from its worker pool.

        Refilling waits on *whichever* future finishes first rather than on the
        oldest. Waiting on the oldest would idle the rest of the pool behind one
        slow example -- and with LLM latency the spread is wide, so that
        collapses the concurrency actually achieved. Results therefore arrive
        out of order, which is fine: the accumulator restores index order.
        """
        examples = enumerate(dataset)
        stop: BaseException | None = None

        def submit_next(pool: ThreadPoolExecutor, pending: set[Any]) -> None:
            nonlocal stop
            if stop is not None:
                return
            if guard is not None:
                try:
                    guard.before_row()
                except BaseException as exc:  # stop feeding; drain what is in flight
                    stop = exc
                    return
            nxt = next(examples, None)
            if nxt is not None:
                pending.add(pool.submit(self._run_one, runner, nxt[0], nxt[1]))

        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            pending: set[Any] = set()
            for _ in range(concurrency):
                submit_next(pool, pending)
            while pending:
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    result = future.result()
                    if guard is not None:
                        guard.after_row(result)
                    submit_next(pool, pending)
                    if stop is None:
                        yield result
        if stop is not None:
            raise stop

    async def aevaluate(
        self, agent: Any, dataset: GoldenDataset, *, concurrency: int | None = None
    ) -> EvaluationReport:
        """Async twin of :meth:`evaluate`, for async-native agents.

        Runs up to ``concurrency`` examples at once against the caller's event
        loop -- no threads, so ``contextvars`` (tracing spans) are preserved and
        a governed agent's :meth:`aexecute` path is used. ``None`` takes the
        harness's own ``concurrency``.

        This is the difference between an eval you run once and one you run
        often: a coordinate-ascent sweep is ``max_evals x len(dataset)`` LLM
        round-trips, which is untenable strictly serially.

        Results are aggregated as they complete but **reported in index order**.
        Memory stays bounded whatever the dataset size: exactly ``concurrency``
        tasks are alive at a time (a worker pool over the dataset, not one task
        per example), and records past ``max_results`` are aggregated then
        dropped rather than accumulated.
        """
        runner = aresolve_runner(agent)
        concurrency = self.concurrency if concurrency is None else concurrency
        self._reset_judge_usage(concurrency)
        accumulator = _Accumulator(self)
        examples = enumerate(dataset)
        guard = _ROW_GUARD.get()

        async def _worker() -> None:
            while True:
                if guard is not None:
                    guard.before_row()
                # Safe without a lock: ``next`` on a shared iterator contains no
                # await, so the event loop cannot switch coroutines mid-call.
                try:
                    index, example = next(examples)
                except StopIteration:
                    return
                result = await self._arun_one(runner, index, example)
                if guard is not None:
                    guard.after_row(result)
                accumulator.add(result)

        workers = [asyncio.ensure_future(_worker()) for _ in range(max(1, concurrency))]
        try:
            await asyncio.gather(*workers)
        except BaseException:
            # A cancellation (or an error escaping a worker) must not leave the
            # remaining workers running detached.
            for worker in workers:
                worker.cancel()
            raise
        return accumulator.report()

    # -- per-example execution -------------------------------------------------

    def _agent_failure_is_transient(self, exc: BaseException) -> bool:
        """Whether an exception raised by the *agent under test* may be excused.

        See :func:`is_infrastructure_error`: the policy's classifier must call
        it transient **and** the exception must show it came from a provider
        or the network. A caller-supplied classifier is trusted as given.
        """
        if isinstance(exc, (RowTimeoutError, RunPausedError)):
            return False
        if not self.retry.should_retry(exc, 0):
            return False
        if self.retry.is_transient is not is_transient_error:
            return True
        return is_infrastructure_error(exc)

    def _should_retry_agent(
        self, exc: BaseException, attempt: int, *, elapsed: float | None = None
    ) -> bool:
        return self._policy_should_retry(
            exc, attempt, elapsed
        ) and self._agent_failure_is_transient(exc)

    def _policy_should_retry(self, exc: BaseException, attempt: int, elapsed: float | None) -> bool:
        """Ask the policy, passing the elapsed time so its ``deadline`` applies.

        A custom policy written before ``elapsed`` existed is asked without it.
        """
        try:
            return bool(self.retry.should_retry(exc, attempt, elapsed=elapsed))
        except TypeError:
            return bool(self.retry.should_retry(exc, attempt))

    def _policy_delay(self, exc: BaseException, attempt: int, elapsed: float | None) -> float:
        try:
            return float(self.retry.delay_for(exc, attempt, elapsed=elapsed))
        except TypeError:
            return float(self.retry.delay_for(exc, attempt))

    def _check_hung_calls(self, timeout: float) -> None:
        """Refuse to start another timed call while too many abandoned ones still run."""
        with self._abandoned_lock:
            self._abandoned[:] = [t for t in self._abandoned if t.is_alive()]
            hung = len(self._abandoned)
        if hung >= self.max_hung_calls:
            raise HungAgentError(
                f"{hung} calls to the agent overran timeout={timeout:g}s and are still "
                f"running (max_hung_calls={self.max_hung_calls}). The agent is hanging, not "
                "failing; the evaluation was stopped rather than abandon a thread per row. "
                "Give the agent's own client a timeout, or use an async agent with "
                "aevaluate(), whose calls can be cancelled."
            )

    def _call_with_retry(
        self, runner: Callable[[Any], Any], payload: Any, index: int
    ) -> tuple[Any, int, Exception | None]:
        """Run the agent once, retrying excusable failures. ``(output, attempts, error)``."""
        policy = self.retry
        attempt = 1
        started = time.monotonic()
        while True:
            try:
                timeout = getattr(self, "timeout", None)
                if timeout is None:
                    return require_finished(runner(payload)), attempt, None
                self._check_hung_calls(timeout)
                return (
                    require_finished(_call_with_timeout(runner, payload, timeout, self._abandoned)),
                    attempt,
                    None,
                )
            except HungAgentError:
                raise
            except Exception as exc:  # non-fatal: retry if transient, else record
                elapsed = time.monotonic() - started
                if not self._should_retry_agent(exc, attempt, elapsed=elapsed):
                    return None, attempt, exc
                delay = self._policy_delay(exc, attempt, elapsed)
                logger.info(
                    "Transient error on example %d (attempt %d/%d), retrying in %.2fs: %s",
                    index,
                    attempt,
                    policy.attempts,
                    delay,
                    exc,
                )
                # A thread-pool worker, or the caller's own thread on the
                # serial path: blocking here is what we want, and it is the
                # backpressure that lets the provider recover.
                time.sleep(delay)
                attempt += 1

    async def _acall_with_retry(
        self, runner: Callable[[Any], Awaitable[Any]], payload: Any, index: int
    ) -> tuple[Any, int, Exception | None]:
        policy = self.retry
        attempt = 1
        started = time.monotonic()
        while True:
            try:
                timeout = getattr(self, "timeout", None)
                if timeout is None:
                    return require_finished(await runner(payload)), attempt, None
                output = await self._await_with_timeout(runner, payload, timeout)
                return require_finished(output), attempt, None
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # non-fatal: retry if transient, else record
                elapsed = time.monotonic() - started
                if not self._should_retry_agent(exc, attempt, elapsed=elapsed):
                    return None, attempt, exc
                delay = self._policy_delay(exc, attempt, elapsed)
                logger.info(
                    "Transient error on example %d (attempt %d/%d), retrying in %.2fs: %s",
                    index,
                    attempt,
                    policy.attempts,
                    delay,
                    exc,
                )
                # `asyncio.sleep`, never `time.sleep`: this coroutine is sharing
                # the caller's loop with every other in-flight example.
                await asyncio.sleep(delay)
                attempt += 1

    async def _await_with_timeout(
        self, runner: Callable[[Any], Awaitable[Any]], payload: Any, timeout: float
    ) -> Any:
        """Await one agent call, giving up on it after ``timeout`` seconds.

        Only *our* deadline becomes :class:`RowTimeoutError`. ``asyncio.wait_for``
        cannot tell it from a ``TimeoutError`` the agent raised itself -- a
        provider's read timeout, a 504 -- and relabelling that one turned a
        transient, retryable failure into a permanent zero for the row.
        """
        task = asyncio.ensure_future(runner(payload))
        started = time.monotonic()
        try:
            done, _ = await asyncio.wait({task}, timeout=timeout)
        except asyncio.CancelledError:
            task.cancel()
            raise
        if not done:
            task.cancel()
            # Retrieve whatever the cancelled call ends with, so it is not
            # reported as an exception nobody looked at.
            task.add_done_callback(lambda t: t.cancelled() or t.exception())
            raise RowTimeoutError(f"the agent did not answer within {timeout:g}s")
        elapsed = time.monotonic() - started
        if elapsed > timeout * 1.5 + 0.05 and not getattr(self, "_warned_blocking", False):
            self._warned_blocking = True
            warnings.warn(
                f"A call to the agent took {elapsed:.2f}s although timeout={timeout:g}s. "
                "aevaluate() can only time out a call that yields to the event loop; this "
                "agent (or another row's) blocks it -- a synchronous agent, or a blocking "
                "call inside an async one -- so the timeout cannot fire. Use evaluate(), "
                "which runs synchronous agents on threads, or make the call awaitable.",
                RuntimeWarning,
                stacklevel=2,
            )
        return task.result()

    def _run_one(self, runner: Callable[[Any], Any], index: int, example: Example) -> ExampleResult:
        if example.is_conversation:
            return self._run_conversation(runner, index, example)
        start = time.perf_counter()
        output, attempts, exc = self._call_with_retry(runner, example.inputs, index)
        if exc is not None:
            return self._error_result(
                index, example, time.perf_counter() - start, exc, attempts=attempts
            )
        return self._score_one(index, example, output, time.perf_counter() - start, attempts)

    async def _arun_one(
        self, runner: Callable[[Any], Awaitable[Any]], index: int, example: Example
    ) -> ExampleResult:
        if example.is_conversation:
            return await self._arun_conversation(runner, index, example)
        start = time.perf_counter()
        output, attempts, exc = await self._acall_with_retry(runner, example.inputs, index)
        latency = time.perf_counter() - start
        if exc is not None:
            return self._error_result(index, example, latency, exc, attempts=attempts)
        # Scoring goes to a worker thread. Metrics are synchronous by contract,
        # and an LLM judge's provider call is a *network* round trip: run inline
        # here, the agent calls overlap but their judging serialises on the loop
        # and stalls every other task. `asyncio.to_thread` propagates
        # `contextvars`, so a judge still sees the caller's tracing context.
        return await asyncio.to_thread(self._score_one, index, example, output, latency, attempts)

    def _error_result(
        self, index: int, example: Example, latency: float, exc: Exception, *, attempts: int = 1
    ) -> ExampleResult:
        transient = self._agent_failure_is_transient(exc)
        if transient:
            logger.warning(
                "Example %d failed transiently after %d attempt(s); excluded from the "
                "score rather than counted against the agent: %s",
                index,
                attempts,
                exc,
            )
        else:
            logger.warning("Agent raised on example %d: %s", index, exc)
        return ExampleResult(
            index=index,
            inputs=example.inputs if self.capture_output else None,
            output=None,
            expected=example.expected,
            scores={m.name: 0.0 for m in self.metrics},
            latency=latency,
            error=str(exc),
            transient=transient,
            # The agent call itself failed, so there is no output for *any*
            # metric to measure -- naming them all keeps `transient_metrics`
            # the single source of truth for per-metric exclusion, rather than
            # something the accumulator has to infer from `transient`.
            transient_metrics=tuple(m.name for m in self.metrics) if transient else (),
            attempts=attempts,
            error_type=type(exc).__name__,
            row_id=_row_id(example),
        )

    def _score_one(
        self, index: int, example: Example, output: Any, latency: float, attempts: int = 1
    ) -> ExampleResult:
        """Apply the output extractor and every metric. Shared by both paths."""
        scored = self._score_output(index, example, output)
        transient_metrics = scored["transient_metrics"]
        not_applicable = tuple(scored.get("not_applicable") or ())
        # Only the *primary* makes the whole row unusable: it is the number the
        # optimizer compares, so a gap there means the row cannot be ranked. A
        # throttled secondary loses its own sample and nothing else -- marking
        # the row transient for it would delete a primary score that computed
        # perfectly well, and (with the completeness gate) could abort a run.
        transient = self.primary_metric in transient_metrics

        return ExampleResult(
            index=index,
            inputs=example.inputs if self.capture_output else None,
            output=scored["output"] if self.capture_output else None,
            expected=example.expected,
            scores=scored["scores"],
            latency=latency,
            error="transient metric failure" if transient else None,
            transient=transient,
            transient_metrics=tuple(transient_metrics),
            not_applicable=not_applicable,
            attempts=attempts,
            metric_errors=scored["metric_errors"],
            usage=scored["usage"],
            row_id=_row_id(example),
        )

    def _score_output(self, index: int, example: Example, raw: Any) -> dict[str, Any]:
        """Extract, then score one output with every metric.

        The *raw* result is kept for the duration of scoring so trajectory
        metrics can read the tool calls the extractor is about to flatten away,
        and so usage can be read off the framework's own result object.
        """
        usage = extract_usage(raw)
        output = raw
        if self.output_extractor is not None:
            try:
                output = self.output_extractor(raw)
            except Exception as exc:  # non-fatal: score the raw output instead
                logger.warning("Output extractor raised on example %d: %s", index, exc)

        scores: dict[str, float] = {}
        transient_metrics: list[str] = []
        not_applicable: list[str] = []
        metric_errors: dict[str, str] = {}
        with scoring_raw_output(raw):
            for metric in self.metrics:
                self._begin_metric_usage(metric)
                try:
                    score, metric_transient, error = self._score_with_metric(
                        metric, output, example, index
                    )
                except Exception as exc:
                    if not _is_not_applicable(exc):
                        raise
                    # The metric has nothing to say about this row. Its slot
                    # holds a placeholder zero that no aggregate reads.
                    score, metric_transient, error = 0.0, False, None
                    not_applicable.append(metric.name)
                scores[metric.name] = score
                if metric_transient:
                    transient_metrics.append(metric.name)
                if error is not None:
                    metric_errors[metric.name] = error
                judge_usage = self._judge_usage(metric)
                if judge_usage:
                    usage = dict(usage or {})
                    for key, value in judge_usage.items():
                        usage[f"judge_{key}"] = usage.get(f"judge_{key}", 0.0) + value
        return {
            "output": output,
            "scores": scores,
            "transient_metrics": transient_metrics,
            "not_applicable": not_applicable,
            "metric_errors": metric_errors,
            "usage": usage,
        }

    @staticmethod
    def _metric_providers(metric: Metric) -> list[Any]:
        """Every provider ``metric`` may call while scoring a row.

        A judge metric carries its judge as ``metric.judge``. A metric that
        *dispatches* to judges (``checks`` routes rows to one) may list them as
        ``metric.judges``; failing that, the judges its function closes over
        are found by walking the closure, so usage is attributed whether or not
        the dispatcher advertises them.
        """
        found: list[Any] = []
        seen: set[int] = set()

        def _add_judge(judge: Any) -> None:
            provider = getattr(judge, "complete", None)
            if provider is not None and id(provider) not in seen:
                seen.add(id(provider))
                found.append(provider)

        def _walk(obj: Any, depth: int) -> None:
            if obj is None or id(obj) in seen:
                return
            seen.add(id(obj))
            judge = getattr(obj, "judge", None)
            if judge is not None:
                _add_judge(judge)
            try:
                listed = list(getattr(obj, "judges", None) or ())
            except TypeError:
                listed = []
            for judge in listed:
                _add_judge(judge)
            if callable(getattr(obj, "complete", None)) and hasattr(obj, "as_metric"):
                _add_judge(obj)
            if depth <= 0:
                return
            fn = getattr(obj, "fn", None)
            # A callable object wrapped into a Metric keeps its own attributes.
            _walk(fn, depth - 1)
            for holder in (obj, fn):
                for cell in getattr(holder, "__closure__", None) or ():
                    try:
                        inner = cell.cell_contents
                    except ValueError:  # an empty cell
                        continue
                    if isinstance(inner, (list, tuple)):
                        for item in inner:
                            _walk(item, depth - 1)
                    elif isinstance(inner, dict):
                        for item in inner.values():
                            _walk(item, depth - 1)
                    else:
                        _walk(inner, depth - 1)

        _walk(metric, 3)
        return found

    def _begin_metric_usage(self, metric: Metric) -> None:
        """Zero this thread's provider usage before a metric call, where supported."""
        for provider in self._providers_of(metric):
            reset = getattr(provider, "_reset_thread_usage", None)
            if callable(reset):
                try:
                    reset()
                except Exception:  # noqa: BLE001 -- usage is telemetry, never fatal
                    pass

    def _providers_of(self, metric: Metric) -> list[Any]:
        cached = self._metric_provider_cache.get(id(metric))
        if cached is None:
            cached = self._metric_providers(metric)
            self._metric_provider_cache[id(metric)] = cached
        return cached

    def _judge_usage(self, metric: Metric) -> dict[str, float] | None:
        """The judges' token usage for the call this metric just made, if any.

        Summed over every provider the metric can reach (see
        :meth:`_metric_providers`). A provider that keeps *per-thread* usage
        (``_thread_usage``; the built-in providers do) is read on every path:
        each row is scored on one thread, so the reading is that row's own
        whatever the concurrency. Otherwise only ``last_usage`` exists -- the
        provider's *latest* call, which under concurrency may belong to another
        row -- so it is read on the serial path alone, and compared by identity
        with the previous reading so a metric that made no call is not billed
        for the last one.
        """
        from adapt_agent.optimization.extractors import _usage_numbers

        total: dict[str, float] = {}
        for provider in self._providers_of(metric):
            found: dict[str, float] = {}
            read = getattr(provider, "_thread_usage", None)
            if callable(read):
                try:
                    found = _usage_numbers(read()) or {}
                except Exception:  # noqa: BLE001 -- usage is telemetry, never fatal
                    found = {}
            elif self._attribute_judge_usage:
                last = getattr(provider, "last_usage", None)
                key = (id(metric), id(provider))
                if last is not None and self._last_judge_usage.get(key) is not last:
                    self._last_judge_usage[key] = last
                    found = _usage_numbers(last) or {}
            for name, value in found.items():
                total[name] = total.get(name, 0.0) + value
        return total if any(v > 0 for v in total.values()) else None

    # -- multi-turn rows -------------------------------------------------------

    def _turn_payload(self, history: list[dict[str, Any]], turn_input: Any) -> Any:
        mode = self.conversation_input
        if callable(mode):
            return mode(list(history), turn_input)
        if mode == "text":
            return turn_input
        return [*history, {"role": "user", "content": turn_input}]

    @staticmethod
    def _turn_example(example: Example, position: int, turn: dict[str, Any]) -> Example:
        meta = {k: v for k, v in example.metadata.items() if k != "turns"}
        extra = {k: v for k, v in turn.items() if k not in ("input", "expected", "score")}
        meta.update(extra)
        meta["turn_index"] = position
        return Example(inputs=turn["input"], expected=turn.get("expected"), metadata=meta)

    def _run_conversation(
        self, runner: Callable[[Any], Any], index: int, example: Example
    ) -> ExampleResult:
        """Feed a scripted conversation turn by turn, scoring each turn."""
        start = time.perf_counter()
        history: list[dict[str, Any]] = []
        records: list[dict[str, Any]] = []
        total_attempts = 0
        for position, turn in enumerate(example.turns or []):
            turn_start = time.perf_counter()
            output, attempts, exc = self._call_with_retry(
                runner, self._turn_payload(history, turn["input"]), index
            )
            total_attempts += attempts
            if exc is not None:
                return self._conversation_error(
                    index, example, time.perf_counter() - start, exc, total_attempts, records
                )
            records.append(
                self._score_turn(index, example, position, turn, output, turn_start, history)
            )
        return self._conversation_result(
            index, example, time.perf_counter() - start, total_attempts, records
        )

    async def _arun_conversation(
        self, runner: Callable[[Any], Awaitable[Any]], index: int, example: Example
    ) -> ExampleResult:
        start = time.perf_counter()
        history: list[dict[str, Any]] = []
        records: list[dict[str, Any]] = []
        total_attempts = 0
        for position, turn in enumerate(example.turns or []):
            turn_start = time.perf_counter()
            output, attempts, exc = await self._acall_with_retry(
                runner, self._turn_payload(history, turn["input"]), index
            )
            total_attempts += attempts
            if exc is not None:
                return self._conversation_error(
                    index, example, time.perf_counter() - start, exc, total_attempts, records
                )
            records.append(
                await asyncio.to_thread(
                    self._score_turn, index, example, position, turn, output, turn_start, history
                )
            )
        return self._conversation_result(
            index, example, time.perf_counter() - start, total_attempts, records
        )

    def _score_turn(
        self,
        index: int,
        example: Example,
        position: int,
        turn: dict[str, Any],
        output: Any,
        turn_start: float,
        history: list[dict[str, Any]],
    ) -> dict[str, Any]:
        latency = time.perf_counter() - turn_start
        scored_flag = turn.get("score", True) is not False
        text = extract_output_text(output)
        history.append({"role": "user", "content": turn["input"]})
        history.append(
            {"role": "assistant", "content": text if isinstance(text, str) else str(text)}
        )
        record: dict[str, Any] = {
            "index": position,
            "input": turn["input"],
            "expected": turn.get("expected"),
            "latency": latency,
            "scored": scored_flag,
        }
        if not scored_flag:
            record.update(
                output=text if self.capture_output else None,
                scores={},
                transient_metrics=[],
                not_applicable=[],
                metric_errors={},
                usage=extract_usage(output),
            )
            return record
        scored = self._score_output(index, self._turn_example(example, position, turn), output)
        record.update(
            output=scored["output"] if self.capture_output else None,
            scores=scored["scores"],
            transient_metrics=scored["transient_metrics"],
            not_applicable=scored["not_applicable"],
            metric_errors=scored["metric_errors"],
            usage=scored["usage"],
        )
        return record

    def _conversation_result(
        self,
        index: int,
        example: Example,
        latency: float,
        attempts: int,
        records: list[dict[str, Any]],
    ) -> ExampleResult:
        scored_turns = [r for r in records if r["scored"]]
        if not scored_turns:
            raise ValueError(f"example {index}: every turn has score: false; nothing to score")
        transient_metrics = sorted({m for r in scored_turns for m in r["transient_metrics"]})
        scores: dict[str, float] = {}
        for metric in self.metrics:
            samples = [
                r["scores"][metric.name]
                for r in scored_turns
                if metric.name not in r["transient_metrics"]
                and metric.name not in r.get("not_applicable", ())
            ]
            scores[metric.name] = sum(samples) / len(samples) if samples else 0.0
        # A metric is not applicable to the conversation only when it applied
        # to none of its scored turns; one applicable turn is a measurement.
        not_applicable = [
            metric.name
            for metric in self.metrics
            if all(metric.name in r.get("not_applicable", ()) for r in scored_turns)
        ]
        transient_metrics = [m for m in transient_metrics if m not in not_applicable]
        metric_errors: dict[str, str] = {}
        for r in scored_turns:
            for name, message in r["metric_errors"].items():
                metric_errors.setdefault(name, f"turn {r['index']}: {message}")
        usage: dict[str, float] = {}
        for r in records:
            for key, value in (r.get("usage") or {}).items():
                usage[key] = usage.get(key, 0.0) + value
        transient = self.primary_metric in transient_metrics
        return ExampleResult(
            index=index,
            inputs=example.inputs if self.capture_output else None,
            output=records[-1]["output"] if self.capture_output and records else None,
            expected=example.expected,
            scores=scores,
            latency=latency,
            error="transient metric failure" if transient else None,
            transient=transient,
            transient_metrics=tuple(transient_metrics),
            not_applicable=tuple(not_applicable),
            attempts=attempts,
            metric_errors=metric_errors,
            usage=usage or None,
            turns=[
                {k: v for k, v in r.items() if k not in ("transient_metrics", "not_applicable")}
                for r in records
            ],
            row_id=_row_id(example),
        )

    def _conversation_error(
        self,
        index: int,
        example: Example,
        latency: float,
        exc: Exception,
        attempts: int,
        records: list[dict[str, Any]],
    ) -> ExampleResult:
        result = self._error_result(index, example, latency, exc, attempts=attempts)
        result.error = f"turn {len(records)}: {exc}"
        result.turns = [
            {k: v for k, v in r.items() if k not in ("transient_metrics", "not_applicable")}
            for r in records
        ]
        return result

    def _score_with_metric(
        self, metric: Metric, output: Any, example: Example, index: int
    ) -> tuple[float, bool, str | None]:
        """Apply one metric, retrying it on transient failures.

        A metric is free to be a network call -- an LLM judge is the documented
        default for open-ended tasks -- so throttling *here* biases candidate
        selection exactly as throttling on the agent call does. It therefore
        gets the same treatment, and through the same configured policy: a
        custom ``RetryPolicy(is_transient=...)`` governs metric calls too, and a
        provider-backed metric that is not :class:`LLMJudge` still gets its
        retries rather than one attempt.

        Returns ``(score, transient, error)``; ``error`` describes a permanent
        failure (which the row records in :attr:`ExampleResult.metric_errors`). A transient failure that outlives its
        retries scores ``0.0`` *and* flags the row, so the caller can drop it
        from the aggregate instead of counting it against the agent.

        A *permanent* failure scores whatever the metric declares in
        ``on_error``, and ``0.0`` when it declares nothing. That is the whole
        of the fallback's remit: the adapter re-raises so the harness can
        classify the error, and once the harness has ruled it permanent the
        classification is settled and the metric's documented fallback is the
        right answer. Substituting a hard ``0.0`` there made
        ``LLMJudge(on_error=0.7)`` mean one thing on a direct call and another
        through a harness.
        """
        policy = self.retry
        started = time.monotonic()
        # Read once, and duck-typed, since a metric need only be callable with
        # a name -- a caller's own object is not required to have the field.
        declared = getattr(metric, "on_error", None)

        def _permanent(carried: float | None) -> float:
            # What the failure itself carries wins over what the outermost
            # metric declares. A metric can dispatch to another, and the
            # harness only ever holds the wrapper: `checks` routing a row to
            # `LLMJudge(on_error=0.7)` has `on_error=None` of its own, so
            # reading the wrapper scored that judge 0.0 here and 0.7 on a
            # direct call -- the same contract split the previous round closed,
            # reopened one layer down.
            fallback = declared if carried is None else carried
            return 0.0 if fallback is None else max(0.0, min(1.0, float(fallback)))

        attempt = 1
        while True:
            try:
                # Notes are collected only here, where this block will
                # consume them -- a note written with no consumer outlives
                # the call and answers for the next failure of the same
                # exception object.
                with collecting_declared_fallbacks():
                    return metric(output, example.expected, example), False, None
            except Exception as exc:
                # Both notes this attempt may carry come off here, once,
                # whatever happens next -- because five paths leave this block
                # and only two of them used to read the fallback. The three
                # that did not left it on the exception: the retry `continue`
                # (so a *successful* retry still leaked one) and both transient
                # returns. An exception instance is routinely reused, so a
                # later metric declaring `0.2` scored the earlier one's `0.7`.
                # Consuming at the single entrance rather than at each exit is
                # what makes that unable to recur.
                carried = consume_declared_fallback(exc)
                if _is_not_applicable(exc):
                    # Not a failure of any kind: the metric is saying this row
                    # is outside its remit. The caller records that.
                    consume_retries_exhausted(exc)
                    raise
                if is_fatal_metric_error(exc):
                    consume_retries_exhausted(exc)
                    raise FatalEvaluationError(
                        f"Metric {metric.name!r} cannot grade anything as configured "
                        f"({type(exc).__name__}: {exc}). The evaluation was stopped at example "
                        f"{index} rather than scoring every row as a failure.",
                        metric=metric.name,
                    ) from exc
                # A metric that runs its own retry loop (LLMJudge does) stamps
                # the error when its budget is spent. Retrying here as well
                # would multiply the budgets and reset the backoff, adding
                # load exactly while the provider is throttling.
                if consume_retries_exhausted(exc):
                    # The marker means "do not spend another budget", not
                    # "exclude this row". Exclusion is still *this* policy's
                    # call: a caller who narrowed `is_transient` to treat this
                    # error as a real failure meant it, and the metric's own
                    # classification must not overrule the harness they
                    # configured. Only the retry is suppressed here.
                    if not policy.should_retry(exc, 0):
                        logger.warning(
                            "Metric %s raised on example %d; its own retries were spent, "
                            "but this harness does not classify it as transient, so it is "
                            "scored as a failure: %s",
                            metric.name,
                            index,
                            exc,
                        )
                        return _permanent(carried), False, f"{type(exc).__name__}: {exc}"
                    logger.warning(
                        "Metric %s failed transiently on example %d (its own retries "
                        "were already spent); excluded from the score: %s",
                        metric.name,
                        index,
                        exc,
                    )
                    return 0.0, True, None
                elapsed = time.monotonic() - started
                if self._policy_should_retry(exc, attempt, elapsed):
                    delay = self._policy_delay(exc, attempt, elapsed)
                    logger.info(
                        "Metric %s hit a transient error on example %d (attempt %d/%d), "
                        "retrying in %.2fs: %s",
                        metric.name,
                        index,
                        attempt,
                        policy.attempts,
                        delay,
                        exc,
                    )
                    time.sleep(delay)
                    attempt += 1
                    continue
                # `should_retry` is False either because the error is not
                # transient or because the attempts are spent; only the second
                # marks the row, so ask the policy's own classifier which it is.
                if policy.should_retry(exc, 0):
                    logger.warning(
                        "Metric %s failed transiently on example %d after %d attempt(s); "
                        "excluded from the score rather than counted against the agent: %s",
                        metric.name,
                        index,
                        attempt,
                        exc,
                    )
                    return 0.0, True, None
                logger.warning("Metric %s raised on example %d: %s", metric.name, index, exc)
                return _permanent(carried), False, f"{type(exc).__name__}: {exc}"

    def _build_report(self, results_iter: Any) -> EvaluationReport:
        """Aggregate a stream of per-example results into a report."""
        accumulator = _Accumulator(self)
        for result in results_iter:
            accumulator.add(result)
        return accumulator.report()


class _Accumulator:
    """Running aggregation over per-example results.

    Shared by the serial, threaded and async paths so all three produce
    identical reports. Records are kept by *index* rather than by arrival, so
    results may be added out of order (as they do on the async path) and still
    come back index-ordered -- while never holding more than ``max_results`` of
    them.
    """

    def __init__(self, harness: EvaluationHarness):
        self._harness = harness
        self._results: list[ExampleResult] = []
        self._sums: dict[str, float] = {}
        self._counts: dict[str, int] = {}
        self._unordered = False
        self._n_errors = 0
        self._n_transient_errors = 0
        self._n_evaluated = 0
        self._transient_by_metric: dict[str, int] = {}
        self._total_latency = 0.0
        self._latencies: list[float] = []
        self._usage: dict[str, float] = {}
        self._n_metric_errors = 0
        self._n_agent_calls = 0
        self._not_applicable: dict[str, int] = {}

    def add(self, result: ExampleResult) -> None:
        self._n_evaluated += 1
        self._n_agent_calls += max(1, int(result.attempts or 1))
        self._total_latency += result.latency
        self._latencies.append(result.latency)
        if result.metric_errors:
            self._n_metric_errors += 1
        for key, value in (result.usage or {}).items():
            self._usage[key] = self._usage.get(key, 0.0) + value
        if result.error is not None:
            self._n_errors += 1
        if result.transient:
            # A throttled example carries a zero score it did not earn. Folding
            # that into the mean is what lets an optimizer prefer whichever
            # candidate happened to run when the provider was least busy, so the
            # row is kept (and counted) but its *primary* score is not banked.
            #
            # `result.transient` speaks only for the primary metric, and so only
            # for completeness. Which metrics actually lost a measurement is
            # `transient_metrics` -- a throttled primary says nothing about a
            # secondary that computed fine, and discarding that sample would be
            # the same "an unearned zero is not a measurement" mistake in
            # reverse. Whole-row failures name every metric there, so the one
            # rule below covers both.
            self._n_transient_errors += 1
        skip = set(result.transient_metrics)
        for name in skip:
            self._transient_by_metric[name] = self._transient_by_metric.get(name, 0) + 1
        # A metric that declared itself not applicable has no sample on this
        # row either -- but nothing went wrong, so it is counted separately and
        # never makes the report incomplete.
        for name in result.not_applicable:
            if name not in skip:
                self._not_applicable[name] = self._not_applicable.get(name, 0) + 1
        skip |= set(result.not_applicable)
        for name, score in result.scores.items():
            if name in skip:
                # This metric's own provider call failed; its zero is not a
                # measurement. Other metrics on the row are unaffected.
                continue
            self._sums[name] = self._sums.get(name, 0.0) + score
            self._counts[name] = self._counts.get(name, 0) + 1
        if result.index < self._harness.max_results:
            if self._results and result.index < self._results[-1].index:
                self._unordered = True
            self._results.append(result)

    def report(self) -> EvaluationReport:
        if self._unordered:
            self._results.sort(key=lambda r: r.index)
        aggregate = {n: self._sums[n] / self._counts[n] for n in self._sums if self._counts[n]}
        self._check_applicability()
        # Ensure every metric appears even if all examples errored before scoring.
        for metric in self._harness.metrics:
            aggregate.setdefault(metric.name, 0.0)
        return EvaluationReport(
            aggregate=aggregate,
            primary_metric=self._harness.primary_metric,
            results=self._results,
            n_errors=self._n_errors,
            n_transient_errors=self._n_transient_errors,
            n_evaluated=self._n_evaluated,
            metric_samples=dict(self._counts),
            transient_by_metric=dict(self._transient_by_metric),
            total_latency=self._total_latency,
            failure_threshold=self._harness.failure_threshold,
            latency_p50=_percentile(self._latencies, 50),
            latency_p95=_percentile(self._latencies, 95),
            usage=dict(self._usage),
            n_metric_errors=self._n_metric_errors,
            n_agent_calls=self._n_agent_calls,
            n_not_applicable=dict(self._not_applicable),
        )

    def _check_applicability(self) -> None:
        """Refuse (primary) or warn (secondary) when a metric applied to no row.

        An aggregate of ``0.0`` over zero samples reads exactly like a real
        zero. For the primary metric that would have an optimiser search on
        nothing, so it is an error; for a secondary it is a warning.
        """
        if not self._n_evaluated:
            return
        for name, count in self._not_applicable.items():
            if count < self._n_evaluated:
                continue
            message = (
                f"Metric {name!r} was not applicable to any of the {self._n_evaluated} "
                "row(s) evaluated (for a reference metric: no row has an `expected` value), "
                "so it measured nothing."
            )
            if name == self._harness.primary_metric:
                raise FatalEvaluationError(
                    message + " It is the primary metric, so there is no score to report: "
                    "add `expected` values to the dataset or choose a metric that does not "
                    "need them.",
                    metric=name,
                )
            warnings.warn(
                message + " Its aggregate of 0.0 is a placeholder, not a score.",
                UserWarning,
                stacklevel=4,
            )


__all__ = [
    "HungAgentError",
    "RowTimeoutError",
    "RunPausedError",
    "is_fatal_metric_error",
    "row_guard",
    "EvaluationHarness",
    "EvaluationReport",
    "ExampleResult",
    "RetryPolicy",
    "aresolve_runner",
    "require_finished",
    "resolve_runner",
]
