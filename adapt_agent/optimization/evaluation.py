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
import copy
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

from adapt_agent._threads import on_worker_thread
from adapt_agent.exceptions import AdaptError, FatalEvaluationError
from adapt_agent.optimization._credentials import hides_keys
from adapt_agent.optimization.dataset import Example, GoldenDataset
from adapt_agent.optimization.extractors import extract_output_text, usage_numbers
from adapt_agent.optimization.metrics import Metric, MetricFn, coerce_metric
from adapt_agent.optimization.retry import (
    DEFAULT_RETRY_POLICY,
    RetryPolicy,
    collecting_declared_fallbacks,
    consume_declared_fallback,
    consume_retries_exhausted,
    is_transient_error,
)
from adapt_agent.optimization.trajectory import (
    AgentRun,
    recording_runs,
    scoring_run,
    summed_usage,
)
from adapt_agent.optimization.worlds import (
    HeldWorld,
    World,
    WorldError,
    holding_world,
    in_world,
    showing,
    task_name,
)

logger = logging.getLogger(__name__)


# -- what may excuse an agent failure as "transient" (see is_infrastructure_error) --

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


def cause_chain(exc: BaseException) -> list[BaseException]:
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


def carries_http_status(exc: BaseException) -> bool:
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

    The retry classifier is deliberately generous, since a false positive costs
    one retry. That is the right trade for the judge, whose provider is the
    harness's own infrastructure, and the wrong one for the agent under test:
    a transient row is removed from the denominator, and an agent's own
    ``ToolTimeout("step budget exceeded")`` matches the "timeout" type-name
    fragment, so an agent failing two rows of three on its own timeouts scored
    1.0. A failure of the system under test is a measurement, not noise. A
    caller who configured their own ``RetryPolicy(is_transient=...)`` has made
    the call themselves, and it is honoured as given.
    """
    for link in cause_chain(exc):
        if carries_http_status(link):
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
        "was not resumed; a paused run is not a finished one, so it was not scored"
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


class _NoRowGuard:
    """The row guard in force when none was set: every row may start."""

    def before_row(self) -> None:
        return None

    def after_row(self, result: ExampleResult) -> None:
        return None


def current_row_guard() -> Any:
    """The row guard of the pass about to run, or one that lets every row start."""
    guard = _ROW_GUARD.get()
    return _NoRowGuard() if guard is None else guard


def refusal(guard: Any) -> BaseException | None:
    """What ``guard.before_row()`` raised to stop the pass, or ``None`` to start the next row."""
    try:
        guard.before_row()
    except BaseException as exc:  # re-raised once the rows in flight finish
        return exc
    return None


def is_fatal_metric_error(exc: BaseException) -> bool:
    """Whether a metric failure means the metric cannot grade *any* row.

    True for an exception (or anything in its cause chain) that is stamped
    ``adapt_fatal = True`` -- :class:`LLMJudge` stamps authentication and
    configuration failures -- that is an :class:`ImportError` (a provider SDK
    that is not installed), or whose class name marks an authentication or
    permission failure. Such an error is the same on every row, so the harness
    stops rather than scoring each row ``on_error``.
    """
    for link in cause_chain(exc):
        if getattr(link, "adapt_fatal", False) is True:
            return True
        if isinstance(link, ImportError):
            return True
        name = type(link).__name__
        if any(tag in name for tag in _AUTH_TAGS):
            return True
    return False


def call_with_timeout(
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

    def work() -> None:
        try:
            box["value"] = context.run(runner, payload)
        except BaseException as exc:  # noqa: BLE001 -- re-raised on the caller's thread
            box["error"] = exc

    worker = threading.Thread(target=work, daemon=True, name="adapt-eval-row")
    worker.start()
    worker.join(timeout)
    if worker.is_alive():
        if abandoned is not None:
            abandoned.append(worker)
        raise RowTimeoutError(f"the agent did not answer within {timeout:g}s")
    if "error" in box:
        raise box["error"]
    return box.get("value")


def own_copy(payload: Any) -> Any:
    """``payload`` for one call to the agent, which may change what it is given.

    An agent that adds its answer to the messages it got would otherwise write
    it into the dataset, where the next agent finds it. What cannot be copied (an
    open file, a lock) is passed on as it is, and what stands beside it in a dict
    or a list is copied all the same.
    """
    try:
        return copied(payload, {})
    except RecursionError:  # nested too deep to walk
        return payload


def copied(value: Any, copies: dict[int, Any]) -> Any:
    """``value``, copied as far as that goes. ``copies`` holds what is done, by id, as in ``deepcopy``."""
    if value is None or isinstance(value, (str, int, float)):
        return value
    if id(value) in copies:
        return copies[id(value)]
    if type(value) is dict:
        mapping = copies[id(value)] = {}
        mapping.update((key, copied(item, copies)) for key, item in value.items())
        return mapping
    if type(value) is list:
        items = copies[id(value)] = []
        items.extend(copied(item, copies) for item in value)
        return items
    before = len(copies)
    try:
        return copy.deepcopy(value, copies)
    except Exception:
        while len(copies) > before:  # what a copy that failed has left behind
            copies.popitem()
        copies[id(value)] = value
        return value


def row_id(example: Example) -> str | None:
    meta = example.metadata if isinstance(example.metadata, dict) else {}
    value = meta.get("id")
    return None if value is None else str(value)


def is_not_applicable(exc: BaseException) -> bool:
    """Whether ``exc`` is a metric declaring itself not applicable to a row.

    Matched by class name through the MRO rather than by import, so a metric
    module that defines its own ``MetricNotApplicable`` (or an older
    ``adapt_agent.optimization.metrics`` without one) behaves the same.
    """
    return any(cls.__name__ == "MetricNotApplicable" for cls in type(exc).__mro__)


def percentile(values: list[float], q: float) -> float:
    """Nearest-rank percentile; ``0.0`` for no values."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, math.ceil(q / 100.0 * len(ordered)))
    return ordered[min(rank, len(ordered)) - 1]


def add_amounts(total: dict[str, float], more: dict[str, float] | None, prefix: str = "") -> None:
    """Add each amount in ``more`` to ``total``, under its key with ``prefix`` in front."""
    for key, value in (more or {}).items():
        total[prefix + key] = total.get(prefix + key, 0.0) + value


def lowest_score(metric: Any) -> float:
    """What a row that failed scores: 0.0, or less for a reward that penalises,
    as a failure must not score better than a penalty."""
    return float(getattr(metric, "score_range", (0.0, 1.0))[0])


def fallback_score(metric: Any, fallback: Any) -> float:
    """The score of a permanent failure of ``metric``: its fallback within [0, 1],
    else the lowest it gives."""
    return lowest_score(metric) if fallback is None else max(0.0, min(1.0, float(fallback)))


def first_turn_errors(turns: list[dict[str, Any]]) -> dict[str, str]:
    """Each metric's first permanent failure across ``turns``, labelled with its turn."""
    errors: dict[str, str] = {}
    for record in turns:
        for name, message in record["metric_errors"].items():
            errors.setdefault(name, f"turn {record['index']}: {message}")
    return errors


def scored_some(result: ExampleResult, metric: str) -> bool:
    """Whether ``metric`` scored the row: for a conversation, at least one turn of it."""
    if metric not in result.metric_errors:
        return True
    return any(
        turn["scored"] and metric not in (*turn["metric_errors"], *turn.get("not_applicable", ()))
        for turn in result.turns or ()
    )


def failure_notes(exc: BaseException, declared: Any) -> tuple[Any, bool]:
    """The fallback a failed metric call scores, and whether its retries were spent.

    The fallback the failure itself carries wins over the one the outermost
    metric declares: a metric can dispatch to another, and ``checks`` routing
    a row to ``LLMJudge(on_error=0.7)`` has ``on_error=None`` of its own.

    Both notes come off once, as the handler is entered, whatever happens
    next. They used to be read at only some of the exits, and as an exception
    instance is routinely reused, a later metric declaring ``0.2`` scored an
    earlier one's ``0.7``.
    """
    carried = consume_declared_fallback(exc)
    spent = consume_retries_exhausted(exc)
    return (declared if carried is None else carried), spent


def reported_turns(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Turn records as a result reports them, without the per-metric bookkeeping.

    ``not_applicable`` stays where there is one: the turn's ``0.0`` for that metric is no score.
    """
    return [
        {k: v for k, v in r.items() if k != "transient_metrics" and (v or k != "not_applicable")}
        for r in records
    ]


def metric_providers(metric: Metric) -> list[Any]:
    """Every provider ``metric`` may call while scoring a row.

    A judge metric carries its judge as ``metric.judge``. A metric that
    *dispatches* to judges (``checks`` routes rows to one) may list them as
    ``metric.judges``; failing that, the judges its function closes over
    are found by walking the closure, so usage is attributed whether or not
    the dispatcher advertises them.
    """
    found: list[Any] = []
    seen: set[int] = set()
    collect_providers(metric, 3, found, seen)
    return found


def collect_providers(obj: Any, depth: int, found: list[Any], seen: set[int]) -> None:
    """Add the providers of the judges ``obj`` holds, then look ``depth`` levels further in.

    Further in means ``obj.fn`` (a callable object wrapped into a Metric keeps
    its own attributes) and what the closures of ``obj`` and ``obj.fn`` hold.
    """
    if obj is None or id(obj) in seen:
        return
    seen.add(id(obj))
    for judge in judges_held_by(obj):
        provider = getattr(judge, "complete", None)
        if provider is not None and id(provider) not in seen:
            seen.add(id(provider))
            found.append(provider)
    if depth <= 0:
        return
    fn = getattr(obj, "fn", None)
    collect_providers(fn, depth - 1, found, seen)
    for inner in closure_contents(obj, fn):
        collect_providers(inner, depth - 1, found, seen)


def judges_held_by(obj: Any) -> list[Any]:
    """``obj.judge``, the judges listed in ``obj.judges``, and ``obj`` itself if it is a judge."""
    held = []
    judge = getattr(obj, "judge", None)
    if judge is not None:
        held.append(judge)
    try:
        held.extend(list(getattr(obj, "judges", None) or ()))
    except TypeError:
        pass
    if callable(getattr(obj, "complete", None)) and hasattr(obj, "as_metric"):
        held.append(obj)
    return held


def closure_contents(*holders: Any) -> Iterator[Any]:
    """What the closures of ``holders`` refer to, with lists, tuples and dicts opened up."""
    for holder in holders:
        for cell in getattr(holder, "__closure__", None) or ():
            try:
                inner = cell.cell_contents
            except ValueError:  # an empty cell
                continue
            if isinstance(inner, (list, tuple)):
                yield from inner
            elif isinstance(inner, dict):
                yield from inner.values()
            else:
                yield inner


#: Framework run methods, sync first, so Pydantic AI's ``run_sync`` wins over its async ``run``.
_RUN_METHOD_NAMES = ("run_sync", "invoke", "kickoff", "run")

#: The async path's run methods: async first, so the caller's event loop is never blocked.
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
        return resolving_runner(lambda value: agent.run(inputs=value))
    for name in _RUN_METHOD_NAMES:
        method = getattr(agent, name, None)
        if callable(method):
            return resolving_runner(method)
    if callable(agent):
        return cast("Callable[[Any], Any]", agent)
    execute = getattr(agent, "execute", None)
    if callable(execute):
        return resolving_runner(execute)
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
        return aresolving_runner(lambda value: agent.run(inputs=value))
    for name in _ARUN_METHOD_NAMES:
        method = getattr(agent, name, None)
        if callable(method):
            return aresolving_runner(method)
    if callable(agent):
        return aresolving_runner(cast("Callable[[Any], Any]", agent))
    raise TypeError(
        "Cannot evaluate object: expected a callable, an object with a callable "
        "run method (aexecute/arun/ainvoke/run/invoke/kickoff/run_sync), or a "
        "governed agent. Pass an explicit runner if your framework differs."
    )


def resolving_runner(method: Callable[[Any], Any]) -> Callable[[Any], Any]:
    """Wrap a framework run method so sync/async results are materialized.

    Reuses the adapters' result resolver (coroutines awaited, async and sync
    generators drained), imported lazily; it pulls in no framework SDK.
    """
    from adapt_agent.adapters._governed import resolve_result

    def runner(input_data: Any) -> Any:
        return resolve_result(method(input_data))

    return runner


def aresolving_runner(method: Callable[[Any], Any]) -> Callable[[Any], Awaitable[Any]]:
    """Wrap a run method so its result is awaited/drained in the caller's loop."""
    from adapt_agent.adapters._governed import aresolve_result

    async def runner(input_data: Any) -> Any:
        return await aresolve_result(method(input_data))

    return runner


@dataclass
class ExampleResult:
    """Per-example outcome captured during evaluation.

    Fields from ``metric_errors`` on were appended after 0.5, never inserted:
    positional construction is supported, so anything new goes at the end.

    Attributes:
        transient_metrics: Metrics whose own provider call failed transiently
            on this row. Only these lose their score; the rest of the row still
            counts, so a throttled secondary judge cannot erase a primary that
            computed fine.
        transient: True when this example failed with a *transient* provider
            error (429, 5xx, timeout) that survived every retry. Such a result
            says nothing about the agent's quality, so it is kept out of the
            aggregate and out of :meth:`EvaluationReport.failures` -- see
            :attr:`EvaluationReport.n_transient_errors`.
        attempts: How many times the agent was called for this example (1 = no
            retry).
        metric_errors: Metrics that failed *permanently* on this row (raised,
            or returned a non-finite score), name -> message. Their score on the
            row is their declared fallback (``0.0`` by default), and the row
            counts towards :attr:`EvaluationReport.n_metric_errors`.
        error_type: Class name of the exception the agent raised, when it
            raised.
        usage: Token usage / cost the run reported (see
            :func:`~adapt_agent.optimization.extractors.extract_usage`), plus the
            judge's when it exposes ``last_usage``; ``None`` when nothing
            reported it. A workflow or conversation of which only some steps or
            turns say what they cost has ``partial_cost_usd``, not ``cost_usd``.
        turns: Per-turn records of a multi-turn row (``None`` for a single-turn
            row): ``{"index", "input", "output", "expected", "scores",
            "latency", "scored", "error"}``, and ``"not_applicable"`` with the
            metrics that did not apply to the turn, if any. The row's
            :attr:`scores` are the mean over its scored turns.
        row_id: The dataset row's ``id`` (from its metadata), when it has one.
            Used to match rows across runs in a baseline comparison.
        not_applicable: Metrics that declared themselves *not applicable* to
            this row (raised ``MetricNotApplicable``, as a reference metric does
            on a row with no ``expected``). The row is left out of those
            metrics' means; it is not a metric error and not a failure of the
            agent.
    """

    index: int
    inputs: Any
    output: Any
    expected: Any
    scores: dict[str, float]
    latency: float
    error: str | None = None
    transient_metrics: tuple[str, ...] = ()
    transient: bool = False
    attempts: int = 1
    metric_errors: dict[str, str] = field(default_factory=dict)
    error_type: str | None = None
    usage: dict[str, float] | None = None
    turns: list[dict[str, Any]] | None = None
    row_id: str | None = None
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
        failure_threshold: Default threshold used by :meth:`failures` when none
            is supplied. Set by the producing :class:`EvaluationHarness` from
            its ``failure_threshold``; ``1.0`` reproduces the historical
            "anything short of perfect is a failure" behaviour. Lower it for
            continuous-score metrics so :meth:`failures` isn't flooded.
        n_evaluated: Rows actually evaluated. Differs from :attr:`n` once a
            dataset exceeds ``max_results``, which bounds *stored records* only
            -- every row is still run and aggregated. Use this as the
            denominator for the error counts, which are also totals: ``n``
            would give impossible summaries like ``n=1, n_transient_errors=4``.
        metric_samples: Rows that contributed a sample to each metric's mean.
            A metric whose own provider call was throttled has fewer than
            :attr:`n_evaluated`, which is the only way to tell its aggregate is
            over a subset -- :attr:`is_complete` speaks for the primary metric
            alone.
        transient_by_metric: Rows where each metric failed transiently and lost
            its sample.
        latency_p50: Median per-row latency (seconds), over every row run.
        latency_p95: 95th-percentile per-row latency (seconds), over every row
            run.
        usage: Summed token usage / cost across rows that reported any (see
            :attr:`ExampleResult.usage`); empty when nothing reported usage.
        n_metric_errors: Rows on which at least one metric failed permanently.
        n_agent_calls: Calls made to the agent, retries and conversation turns
            included. What a call budget (``Optimizer(max_agent_calls=...)``)
            counts. ``0`` on a hand-built report.
        n_not_applicable: Rows each metric declared itself not applicable to
            (see :attr:`ExampleResult.not_applicable`), metric name -> count.
            Such rows are outside that metric's denominator; metrics that
            applied everywhere are absent.
        unmeasured_metrics: Metrics that failed on every answer they were given.
            Their aggregate is an error default, not a score.

    The fields from ``n_transient_errors`` on were added after 0.3.0 and are
    appended, never inserted. This dataclass is public and positional
    construction is a supported call shape, so a field placed in the middle
    silently rebinds every argument after it: inserting these before
    ``total_latency`` made the pre-existing
    ``EvaluationReport(aggregate, metric, results, 0, 4.0, 0.75)`` report 4
    transient errors and zero latency, with no error raised. Anything new goes
    at the end.
    """

    aggregate: dict[str, float]
    primary_metric: str
    results: list[ExampleResult] = field(default_factory=list)
    n_errors: int = 0
    total_latency: float = 0.0
    failure_threshold: float = 1.0
    n_transient_errors: int = 0
    n_evaluated: int = 0
    metric_samples: dict[str, int] = field(default_factory=dict)
    transient_by_metric: dict[str, int] = field(default_factory=dict)
    latency_p50: float = 0.0
    latency_p95: float = 0.0
    usage: dict[str, float] = field(default_factory=dict)
    n_metric_errors: int = 0
    n_agent_calls: int = 0
    n_not_applicable: dict[str, int] = field(default_factory=dict)
    unmeasured_metrics: list[str] = field(default_factory=list)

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
        """Count the stored records as the rows evaluated, when nobody said otherwise.

        The harness sets ``n_evaluated`` itself, since it knows the true total
        even when ``max_results`` bounded what it kept. A report built by hand
        has only its records to go on, and leaving the count at 0 would
        silently zero ``avg_latency`` and ``n_scored`` for those callers.
        """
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
            Covers the agent call only, and not setting up its ``world``:
            give an LLM judge its own request timeout on its provider.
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
        world: World | None = None,
    ):
        if timeout is not None and (
            isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not timeout > 0
        ):
            raise ValueError(f"timeout must be a positive number of seconds, got {timeout!r}")
        self.timeout = timeout
        self.world = world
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
        """Start a pass: note each judge's latest usage, attributed per row only when serial.

        See :meth:`_judge_usage` for why concurrency matters.
        """
        self._attribute_judge_usage = concurrency <= 1
        self._last_judge_usage = {
            (id(m), id(provider)): getattr(provider, "last_usage", None)
            for m in self.metrics
            for provider in self._providers_of(m)
        }

    @staticmethod
    def _normalize_metrics(metrics: Any) -> list[Metric]:
        """The metrics as a list. A mapping's keys are the reporting names.

        A :class:`Metric` under a key is copied whole by ``renamed`` (a list of
        the fields to carry went stale twice); a bare callable under a key
        becomes an example-unaware metric, called as ``(output, expected)``.
        """
        if metrics is None:
            return []
        if isinstance(metrics, dict):
            normalized: list[Metric] = []
            for name, m in metrics.items():
                if isinstance(m, Metric):
                    normalized.append(m.renamed(name))
                else:
                    normalized.append(Metric(name, m))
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
        guard = current_row_guard()
        if concurrency <= 1:
            return self._build_report(self._serial_results(runner, dataset, guard))
        return self._build_report(self._threaded_results(runner, dataset, concurrency, guard))

    def _serial_results(
        self, runner: Callable[[Any], Any], dataset: GoldenDataset, guard: Any
    ) -> Iterator[ExampleResult]:
        for index, example in enumerate(dataset):
            guard.before_row()
            result = self._run_one(runner, index, example)
            guard.after_row(result)
            yield result

    def _threaded_results(
        self,
        runner: Callable[[Any], Any],
        dataset: GoldenDataset,
        concurrency: int,
        guard: Any,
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
            if stop is None:
                stop = refusal(guard)
            if stop is not None:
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
        guard = current_row_guard()

        async def work_through_rows() -> None:
            while True:
                guard.before_row()
                # No lock needed: ``next`` holds no await, so no other worker runs mid-call.
                try:
                    index, example = next(examples)
                except StopIteration:
                    return
                result = await self._arun_one(runner, index, example)
                guard.after_row(result)
                accumulator.add(result)

        workers = [asyncio.ensure_future(work_through_rows()) for _ in range(max(1, concurrency))]
        try:
            await asyncio.gather(*workers)
        except BaseException:
            # Never leave the other workers running detached after a cancellation or an error.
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
        if isinstance(exc, WorldError):
            return True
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
        self,
        runner: Callable[[Any], Any],
        payload: Any,
        index: int,
        held: HeldWorld | None = None,
    ) -> tuple[Any, int, Exception | None]:
        """Run the agent once, retrying excusable failures. ``(run, attempts, error)``.

        Each try has a new world, when there is one. Setting it up is not the
        agent's time, so ``timeout`` does not cover it.

        Runs on a thread-pool worker, or on the caller's own thread on the
        serial path, so it sleeps between attempts: blocking is the
        backpressure that lets the provider recover.
        """
        attempt = 1
        started = time.monotonic()
        while True:
            try:
                if held is not None:
                    held.open()
                return self._call_agent(runner, payload), attempt, None
            except HungAgentError:
                raise
            except Exception as exc:  # non-fatal: retry if transient, else record
                delay = self._agent_retry_delay(exc, attempt, started, index)
                if delay is None:
                    return None, attempt, exc
                time.sleep(delay)
                attempt += 1

    async def _acall_with_retry(
        self,
        runner: Callable[[Any], Awaitable[Any]],
        payload: Any,
        index: int,
        held: HeldWorld | None = None,
    ) -> tuple[Any, int, Exception | None]:
        """The async twin of :meth:`_call_with_retry`.

        Waits with ``asyncio.sleep``, never ``time.sleep``, and sets a world up
        on a worker thread: the coroutine shares the caller's loop with every
        other example in flight.
        """
        attempt = 1
        started = time.monotonic()
        while True:
            try:
                if held is not None:
                    await on_worker_thread(held.open)
                return await self._acall_agent(runner, payload), attempt, None
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # non-fatal: retry if transient, else record
                delay = self._agent_retry_delay(exc, attempt, started, index)
                if delay is None:
                    return None, attempt, exc
                await asyncio.sleep(delay)
                attempt += 1

    @hides_keys
    def _call_agent(self, runner: Callable[[Any], Any], payload: Any) -> AgentRun:
        """One call to the agent, within ``timeout`` when one is set."""
        payload = own_copy(payload)
        timeout = getattr(self, "timeout", None)
        with recording_runs() as inside:
            if timeout is None:
                output = runner(payload)
            else:
                self._check_hung_calls(timeout)
                output = call_with_timeout(runner, payload, timeout, self._abandoned)
        return AgentRun(require_finished(output), tuple(inside))

    @hides_keys
    async def _acall_agent(self, runner: Callable[[Any], Awaitable[Any]], payload: Any) -> AgentRun:
        """One awaited call to the agent, within ``timeout`` when one is set."""
        payload = own_copy(payload)
        timeout = getattr(self, "timeout", None)
        with recording_runs() as inside:
            if timeout is None:
                output = await runner(payload)
            else:
                output = await self._await_with_timeout(runner, payload, timeout)
        return AgentRun(require_finished(output), tuple(inside))

    def _agent_retry_delay(
        self, exc: Exception, attempt: int, started: float, index: int
    ) -> float | None:
        """Seconds to wait before calling the agent again, or ``None`` to record ``exc``."""
        elapsed = time.monotonic() - started
        if not self._should_retry_agent(exc, attempt, elapsed=elapsed):
            return None
        delay = self._policy_delay(exc, attempt, elapsed)
        logger.info(
            "Transient error on example %d (attempt %d/%d), retrying in %.2fs: %s",
            index,
            attempt,
            self.retry.attempts,
            delay,
            exc,
        )
        return delay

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
            # Read the cancelled call's outcome, so it is never reported as an unretrieved error.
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
        """Run and score one row, in a world of its own when there is one."""
        if self.world is None:
            return self._run_row(runner, index, example)
        with holding_world(self._world_for(example), example) as held:

            def in_its_world(payload: Any) -> Any:
                with held.for_call():
                    return runner(payload)

            return self._run_row(in_its_world, index, example, held)

    def _world_for(self, example: Example) -> World:
        if example.is_conversation:
            raise ValueError(
                f"row {task_name(example)} is a conversation, and world= gives every call to "
                "the agent a new world: evaluate conversations without one"
            )
        assert self.world is not None
        return self.world

    def _run_row(
        self,
        runner: Callable[[Any], Any],
        index: int,
        example: Example,
        held: HeldWorld | None = None,
    ) -> ExampleResult:
        if example.is_conversation:
            return self._run_conversation(runner, index, example)
        start = time.perf_counter()
        run, attempts, exc = self._call_with_retry(runner, example.inputs, index, held)
        if exc is not None:
            return self._error_result(
                index, example, time.perf_counter() - start, exc, attempts=attempts
            )
        return self._score_one(index, example, run, time.perf_counter() - start, attempts)

    async def _arun_one(
        self, runner: Callable[[Any], Awaitable[Any]], index: int, example: Example
    ) -> ExampleResult:
        """The async twin of :meth:`_run_one`."""
        if self.world is None:
            return await self._arun_row(runner, index, example)
        held = HeldWorld(self._world_for(example), example)

        async def in_its_world(payload: Any) -> Any:
            with held.for_call():
                return await runner(payload)

        with showing(held):
            try:
                return await self._arun_row(in_its_world, index, example, held)
            finally:
                await on_worker_thread(held.close)

    async def _arun_row(
        self,
        runner: Callable[[Any], Awaitable[Any]],
        index: int,
        example: Example,
        held: HeldWorld | None = None,
    ) -> ExampleResult:
        """The async twin of :meth:`_run_row`, which scores the output on a worker thread.

        Metrics are synchronous by contract, and an LLM judge's provider call
        is a network round trip: scored inline, the agent calls would overlap
        but their judging would serialise on the loop and stall every other
        task. ``asyncio.to_thread`` carries ``contextvars`` across, so a judge
        still sees the caller's tracing context.
        """
        if example.is_conversation:
            return await self._arun_conversation(runner, index, example)
        start = time.perf_counter()
        run, attempts, exc = await self._acall_with_retry(runner, example.inputs, index, held)
        latency = time.perf_counter() - start
        if exc is not None:
            return self._error_result(index, example, latency, exc, attempts=attempts)
        return await on_worker_thread(
            in_world, self._score_one, index, example, run, latency, attempts
        )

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
            scores={m.name: lowest_score(m) for m in self.metrics},
            latency=latency,
            error=str(exc),
            transient=transient,
            # No output for any metric to measure, so every metric lost its sample.
            transient_metrics=tuple(m.name for m in self.metrics) if transient else (),
            attempts=attempts,
            error_type=type(exc).__name__,
            row_id=row_id(example),
        )

    def _score_one(
        self, index: int, example: Example, run: AgentRun, latency: float, attempts: int = 1
    ) -> ExampleResult:
        """Apply the output extractor and every metric. Shared by both paths.

        Only a transient failure of the *primary* metric makes the whole row
        transient: it is the number the optimizer compares, so a gap there
        means the row cannot be ranked. A throttled secondary loses its own
        sample and nothing else; marking the row for it would delete a primary
        score that computed perfectly well, and (with the completeness gate)
        could abort a run.
        """
        scored = self._score_run(index, example, run)
        transient_metrics = scored["transient_metrics"]
        not_applicable = tuple(scored.get("not_applicable") or ())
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
            row_id=row_id(example),
        )

    def _score_run(self, index: int, example: Example, run: AgentRun) -> dict[str, Any]:
        """Extract, then score one output with every metric.

        The run itself is kept for the duration of scoring so trajectory
        metrics can read the tool calls the extractor is about to flatten away,
        and so usage can be read off the framework's own result object.
        """
        usage = run.usage()
        output = self._extract_output(index, run.result)
        scores: dict[str, float] = {}
        transient_metrics: list[str] = []
        not_applicable: list[str] = []
        metric_errors: dict[str, str] = {}
        with scoring_run(run):
            for metric in self.metrics:
                self._begin_metric_usage(metric)
                score, transient, error, applies = self._grade(metric, output, example, index)
                scores[metric.name] = score
                if not applies:
                    not_applicable.append(metric.name)
                if transient:
                    transient_metrics.append(metric.name)
                if error is not None:
                    metric_errors[metric.name] = error
                judge_usage = self._judge_usage(metric)
                if judge_usage:
                    usage = dict(usage or {})
                    add_amounts(usage, judge_usage, prefix="judge_")
        return {
            "output": output,
            "scores": scores,
            "transient_metrics": transient_metrics,
            "not_applicable": not_applicable,
            "metric_errors": metric_errors,
            "usage": usage,
        }

    def _extract_output(self, index: int, raw: Any) -> Any:
        """The output extractor's reading of ``raw``, or ``raw`` itself when it fails."""
        if self.output_extractor is None:
            return raw
        try:
            return self.output_extractor(raw)
        except Exception as exc:  # non-fatal: score the raw output instead
            logger.warning("Output extractor raised on example %d: %s", index, exc)
            return raw

    def _grade(
        self, metric: Metric, output: Any, example: Example, index: int
    ) -> tuple[float, bool, str | None, bool]:
        """:meth:`_score_with_metric`, plus whether the metric applies to the row at all.

        A metric that declares itself not applicable has nothing to say about
        the row: its slot holds a placeholder zero that no aggregate reads.
        """
        try:
            score, transient, error = self._score_with_metric(metric, output, example, index)
        except Exception as exc:
            if not is_not_applicable(exc):
                raise
            return 0.0, False, None, False
        return score, transient, error, True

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
            cached = metric_providers(metric)
            self._metric_provider_cache[id(metric)] = cached
        return cached

    def _judge_usage(self, metric: Metric) -> dict[str, float] | None:
        """The judges' token usage for the call this metric just made, if any.

        Summed over every provider the metric can reach (see
        :func:`metric_providers`). A provider that keeps *per-thread* usage
        (``_thread_usage``; the built-in providers do) is read on every path:
        each row is scored on one thread, so the reading is that row's own
        whatever the concurrency. Otherwise only ``last_usage`` exists -- the
        provider's *latest* call, which under concurrency may belong to another
        row -- so it is read on the serial path alone, and compared by identity
        with the previous reading so a metric that made no call is not billed
        for the last one.
        """
        total: dict[str, float] = {}
        for provider in self._providers_of(metric):
            add_amounts(total, self._provider_usage(metric, provider))
        return total if any(v > 0 for v in total.values()) else None

    def _provider_usage(self, metric: Metric, provider: Any) -> dict[str, float]:
        """One provider's usage for the metric's latest call (see :meth:`_judge_usage`)."""
        read = getattr(provider, "_thread_usage", None)
        if callable(read):
            try:
                return usage_numbers(read()) or {}
            except Exception:  # noqa: BLE001 -- usage is telemetry, never fatal
                return {}
        if not self._attribute_judge_usage:
            return {}
        last = getattr(provider, "last_usage", None)
        key = (id(metric), id(provider))
        if last is None or self._last_judge_usage.get(key) is last:
            return {}
        self._last_judge_usage[key] = last
        return usage_numbers(last) or {}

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
            run, attempts, exc = self._call_with_retry(
                runner, self._turn_payload(history, turn["input"]), index
            )
            total_attempts += attempts
            if exc is not None:
                return self._conversation_error(
                    index, example, time.perf_counter() - start, exc, total_attempts, records
                )
            records.append(
                self._score_turn(index, example, position, turn, run, turn_start, history)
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
            run, attempts, exc = await self._acall_with_retry(
                runner, self._turn_payload(history, turn["input"]), index
            )
            total_attempts += attempts
            if exc is not None:
                return self._conversation_error(
                    index, example, time.perf_counter() - start, exc, total_attempts, records
                )
            records.append(
                await on_worker_thread(
                    self._score_turn, index, example, position, turn, run, turn_start, history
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
        run: AgentRun,
        turn_start: float,
        history: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Record one turn and add it to ``history``; a ``score: false`` turn is not scored."""
        latency = time.perf_counter() - turn_start
        scored_flag = turn.get("score", True) is not False
        text = extract_output_text(run.result)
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
        if scored_flag:
            scored = self._score_run(index, self._turn_example(example, position, turn), run)
        else:
            scored = {
                "output": text,
                "scores": {},
                "transient_metrics": [],
                "not_applicable": [],
                "metric_errors": {},
                "usage": run.usage(),
            }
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
        """The row a finished conversation makes: each metric averaged over its scored turns.

        A metric is not applicable to the conversation only when it applied to
        none of its scored turns; one applicable turn is a measurement.
        """
        scored_turns = [r for r in records if r["scored"]]
        if not scored_turns:
            raise ValueError(f"example {index}: every turn has score: false; nothing to score")
        not_applicable = [
            metric.name
            for metric in self.metrics
            if all(metric.name in r.get("not_applicable", ()) for r in scored_turns)
        ]
        lost = sorted({m for r in scored_turns for m in r["transient_metrics"]})
        transient_metrics = [m for m in lost if m not in not_applicable]
        transient = self.primary_metric in transient_metrics
        return ExampleResult(
            index=index,
            inputs=example.inputs if self.capture_output else None,
            output=records[-1]["output"] if self.capture_output and records else None,
            expected=example.expected,
            scores=self._conversation_scores(scored_turns),
            latency=latency,
            error="transient metric failure" if transient else None,
            transient=transient,
            transient_metrics=tuple(transient_metrics),
            not_applicable=tuple(not_applicable),
            attempts=attempts,
            metric_errors=first_turn_errors(scored_turns),
            usage=summed_usage([r.get("usage") for r in records]),
            turns=reported_turns(records),
            row_id=row_id(example),
        )

    def _conversation_scores(self, scored_turns: list[dict[str, Any]]) -> dict[str, float]:
        """Each metric's mean over the turns it measured, ``0.0`` when it measured none."""
        scores: dict[str, float] = {}
        for metric in self.metrics:
            samples = [
                r["scores"][metric.name]
                for r in scored_turns
                if metric.name not in r["transient_metrics"]
                and metric.name not in r.get("not_applicable", ())
            ]
            scores[metric.name] = sum(samples) / len(samples) if samples else 0.0
        return scores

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
        result.turns = reported_turns(records)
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
        failure (which the row records in :attr:`ExampleResult.metric_errors`).
        A transient failure that outlives its retries scores ``0.0`` *and*
        flags the row, so the caller can drop it from the aggregate instead of
        counting it against the agent.

        A *permanent* failure scores whatever the metric declares in
        ``on_error``, and ``0.0`` when it declares nothing. That is the whole
        of the fallback's remit: the adapter re-raises so the harness can
        classify the error, and once the harness has ruled it permanent the
        classification is settled and the metric's documented fallback is the
        right answer. Substituting a hard ``0.0`` there made
        ``LLMJudge(on_error=0.7)`` mean one thing on a direct call and another
        through a harness. ``on_error`` is read once, and duck-typed, since a
        metric need only be callable with a name.

        Declared fallbacks are collected only around the call, where this
        method consumes them: a note written with no consumer outlives the call
        and answers for the next failure of the same exception object.
        """
        started = time.monotonic()
        declared = getattr(metric, "on_error", None)
        attempt = 1
        while True:
            try:
                with collecting_declared_fallbacks():
                    return self._call_metric(metric, output, example), False, None
            except Exception as exc:
                fallback, spent = failure_notes(exc, declared)
                if is_not_applicable(exc):
                    raise
                self._raise_if_fatal(metric, exc, index)
                if spent:
                    return self._metric_retries_spent(metric, exc, index, fallback)
                elapsed = time.monotonic() - started
                if not self._policy_should_retry(exc, attempt, elapsed):
                    return self._metric_failed(metric, exc, index, attempt, fallback)
                self._wait_to_retry_metric(metric, exc, index, attempt, elapsed)
                attempt += 1

    @staticmethod
    @hides_keys
    def _call_metric(metric: Metric, output: Any, example: Example) -> float:
        return metric(output, example.expected, example)

    def _raise_if_fatal(self, metric: Metric, exc: Exception, index: int) -> None:
        """Stop the evaluation if ``exc`` says the metric cannot grade anything."""
        if is_fatal_metric_error(exc):
            raise FatalEvaluationError(
                f"Metric {metric.name!r} cannot grade anything as configured "
                f"({type(exc).__name__}: {exc}). The evaluation was stopped at example "
                f"{index} rather than scoring every row as a failure.",
                metric=metric.name,
            ) from exc

    def _metric_retries_spent(
        self, metric: Metric, exc: Exception, index: int, fallback: Any
    ) -> tuple[float, bool, str | None]:
        """Score a metric failure once its own retry loop (LLMJudge has one) gave up.

        Retrying here as well would multiply the budgets and reset the backoff,
        adding load exactly while the provider is throttling. The mark means
        "do not spend another budget", not "exclude this row": exclusion is
        still this policy's call. A caller who narrowed ``is_transient`` to
        treat the error as a real failure meant it, and the metric's own
        classification must not overrule the harness they configured.
        """
        if not self.retry.should_retry(exc, 0):
            logger.warning(
                "Metric %s raised on example %d; its own retries were spent, "
                "but this harness does not classify it as transient, so it is "
                "scored as a failure: %s",
                metric.name,
                index,
                exc,
            )
            return fallback_score(metric, fallback), False, f"{type(exc).__name__}: {exc}"
        logger.warning(
            "Metric %s failed transiently on example %d (its own retries "
            "were already spent); excluded from the score: %s",
            metric.name,
            index,
            exc,
        )
        return 0.0, True, None

    def _metric_failed(
        self, metric: Metric, exc: Exception, index: int, attempt: int, fallback: Any
    ) -> tuple[float, bool, str | None]:
        """Score a metric failure the policy will not retry.

        The policy declines either because the error is not transient or
        because the attempts are spent; only the second marks the row, so the
        policy's own classifier is asked which it is.
        """
        if self.retry.should_retry(exc, 0):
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
        return fallback_score(metric, fallback), False, f"{type(exc).__name__}: {exc}"

    def _wait_to_retry_metric(
        self, metric: Metric, exc: Exception, index: int, attempt: int, elapsed: float
    ) -> None:
        delay = self._policy_delay(exc, attempt, elapsed)
        logger.info(
            "Metric %s hit a transient error on example %d (attempt %d/%d), "
            "retrying in %.2fs: %s",
            metric.name,
            index,
            attempt,
            self.retry.attempts,
            delay,
            exc,
        )
        time.sleep(delay)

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
        self._failed: set[str] = set()
        self._measured: set[str] = set()

    def add(self, result: ExampleResult) -> None:
        """Fold one result into the running totals."""
        self._count_row(result)
        self._note_measured(result)
        self._bank_scores(result)
        self._keep(result)

    def _count_row(self, result: ExampleResult) -> None:
        """Count the row itself: its calls, latency, usage and failures."""
        self._n_evaluated += 1
        self._n_agent_calls += max(1, int(result.attempts or 1))
        self._total_latency += result.latency
        self._latencies.append(result.latency)
        if result.metric_errors:
            self._n_metric_errors += 1
        add_amounts(self._usage, result.usage)
        if result.error is not None:
            self._n_errors += 1
        if result.transient:
            self._n_transient_errors += 1

    def _note_measured(self, result: ExampleResult) -> None:
        """Note which metrics failed on the row's answer, and which gave it a score."""
        self._failed.update(result.metric_errors)
        if result.error is not None and not result.transient:
            return  # the agent failed: every metric's 0 is for that, and no metric ran
        no_score = {*result.transient_metrics, *result.not_applicable}
        self._measured.update(
            name for name in result.scores if name not in no_score and scored_some(result, name)
        )

    def _bank_scores(self, result: ExampleResult) -> None:
        """Bank each score that is a measurement, and count the ones that are not.

        A throttled metric carries a zero it did not earn. Folding that into the
        mean would let an optimizer prefer whichever candidate happened to run
        when the provider was least busy, so the row is kept and counted but
        the score is not banked. ``result.transient`` speaks only for the
        primary metric; which metrics lost a measurement is
        ``transient_metrics``, so a secondary that computed fine keeps its
        sample. Whole-row failures name every metric there.

        A metric that declared itself not applicable has no sample either, but
        nothing went wrong, so it is counted separately and never makes the
        report incomplete.
        """
        skip = set(result.transient_metrics)
        for name in skip:
            self._transient_by_metric[name] = self._transient_by_metric.get(name, 0) + 1
        for name in result.not_applicable:
            if name not in skip:
                self._not_applicable[name] = self._not_applicable.get(name, 0) + 1
        skip |= set(result.not_applicable)
        for name, score in result.scores.items():
            if name in skip:
                continue
            self._sums[name] = self._sums.get(name, 0.0) + score
            self._counts[name] = self._counts.get(name, 0) + 1

    def _keep(self, result: ExampleResult) -> None:
        """Keep the result itself if its index is within ``max_results``."""
        if result.index >= self._harness.max_results:
            return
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
            latency_p50=percentile(self._latencies, 50),
            latency_p95=percentile(self._latencies, 95),
            usage=dict(self._usage),
            n_metric_errors=self._n_metric_errors,
            n_agent_calls=self._n_agent_calls,
            n_not_applicable=dict(self._not_applicable),
            unmeasured_metrics=sorted(self._failed - self._measured),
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
