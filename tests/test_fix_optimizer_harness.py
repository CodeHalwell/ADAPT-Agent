"""Regression tests for the evaluation harness review fixes.

Per-row timeouts, metric failures that must stop the run instead of scoring
every row 0, agent-call accounting, the retry deadline, and judge usage that
stays attributed to its own row under concurrency.
"""

from __future__ import annotations

import asyncio
import threading
import time

import pytest

from adapt_agent.exceptions import FatalEvaluationError
from adapt_agent.optimization import (
    EvaluationHarness,
    Example,
    GoldenDataset,
    GridSearchOptimizer,
    OptimizableAgent,
    Parameter,
    ParameterKind,
    RowTimeoutError,
)
from adapt_agent.optimization.evaluation import is_fatal_metric_error
from adapt_agent.optimization.metrics import Metric, exact_match
from adapt_agent.optimization.retry import RetryPolicy


def rows(n: int) -> GoldenDataset:
    return GoldenDataset([Example(inputs=f"q{i}", expected=f"q{i}") for i in range(n)])


# -- per-row timeout ----------------------------------------------------------


@pytest.mark.timing
def test_a_hung_row_is_given_up_on_and_counted_as_a_failure():
    release = threading.Event()

    def agent(question):
        if question == "q1":
            release.wait(5)
        return question

    started = time.perf_counter()
    report = EvaluationHarness(exact_match(), timeout=0.1).evaluate(agent, rows(3))
    release.set()
    assert time.perf_counter() - started < 3
    assert report.n_errors == 1 and report.n_transient_errors == 0
    assert report.score == pytest.approx(2 / 3)
    failed = next(r for r in report.results if r.error)
    assert "RowTimeoutError" in failed.error or "did not answer within" in failed.error


@pytest.mark.timing
def test_a_hung_row_is_not_retried():
    calls = []

    def agent(question):
        calls.append(question)
        time.sleep(0.5)
        return question

    harness = EvaluationHarness(
        exact_match(), timeout=0.05, retry=RetryPolicy(attempts=3, initial_backoff=0.0)
    )
    report = harness.evaluate(agent, rows(1))
    assert report.n_errors == 1
    assert calls == ["q0"]  # a hung call that is retried only hangs again


@pytest.mark.timing
def test_the_timeout_applies_to_an_async_agent_too():
    async def agent(question):
        if question == "q0":
            await asyncio.sleep(5)
        return question

    harness = EvaluationHarness(exact_match(), timeout=0.1)
    started = time.perf_counter()
    report = asyncio.run(harness.aevaluate(agent, rows(3)))
    assert time.perf_counter() - started < 3
    assert report.n_errors == 1 and report.score == pytest.approx(2 / 3)


@pytest.mark.parametrize("bad", [0, -1, True, "5"])
def test_a_nonsense_timeout_is_refused(bad):
    with pytest.raises(ValueError, match="timeout"):
        EvaluationHarness(exact_match(), timeout=bad)


def test_row_timeout_error_is_importable_from_the_package():
    assert issubclass(RowTimeoutError, Exception)


# -- a metric that cannot run is not a score of zero ---------------------------


def _metric(fn, name="m") -> Metric:
    return Metric(name=name, fn=fn)


def test_a_metric_missing_its_dependency_stops_the_run():
    def needs_package(output, example):
        raise ImportError("No module named 'rouge_score'")

    with pytest.raises(FatalEvaluationError, match="rouge_score") as info:
        EvaluationHarness(_metric(needs_package, "rouge")).evaluate(lambda q: q, rows(4))
    assert info.value.metric == "rouge"
    assert isinstance(info.value.__cause__, ImportError)


def test_a_judge_that_cannot_authenticate_stops_the_run():
    class AuthenticationError(Exception):
        pass

    def judge(output, example):
        raise AuthenticationError("invalid api key")

    with pytest.raises(FatalEvaluationError, match="invalid api key"):
        EvaluationHarness(_metric(judge, "judge")).evaluate(lambda q: q, rows(4))


def test_an_error_stamped_fatal_stops_the_run_whatever_its_type():
    def judge(output, example):
        exc = RuntimeError("the grading model does not exist")
        exc.adapt_fatal = True
        raise exc

    with pytest.raises(FatalEvaluationError):
        EvaluationHarness(_metric(judge)).evaluate(lambda q: q, rows(2))


def test_an_ordinary_metric_bug_still_fails_only_its_row():
    def fragile(output, example):
        if output == "q1":
            raise KeyError("missing field")
        return 1.0

    report = EvaluationHarness(_metric(fragile)).evaluate(lambda q: q, rows(3))
    assert report.score == pytest.approx(2 / 3)
    assert not is_fatal_metric_error(KeyError("x"))
    assert is_fatal_metric_error(ImportError("x"))


def test_a_broken_judge_ends_an_optimization_instead_of_ranking_zeros():
    state = {"a.prompt": "BAD"}
    agent = OptimizableAgent.from_callable(
        lambda question: state["a.prompt"],
        parameters=[
            Parameter(
                name="a.prompt",
                kind=ParameterKind.PROMPT,
                candidates=["BAD", "GOOD"],
                getter=lambda: state["a.prompt"],
                setter=lambda value: state.__setitem__("a.prompt", value),
            )
        ],
    )
    graded = []

    def judge(output, example):
        graded.append(output)
        if output == "GOOD":
            raise ImportError("judge backend missing")
        return 0.0

    harness = EvaluationHarness(_metric(judge, "judge"))
    with pytest.raises(FatalEvaluationError) as info:
        GridSearchOptimizer(harness, detect_nondeterminism=False).optimize(agent, rows(4))
    assert state["a.prompt"] == "BAD"  # restored
    assert info.value.partial_result.interrupted == "FatalEvaluationError"


# -- accounting ---------------------------------------------------------------


def test_the_report_counts_agent_calls_including_retries():
    attempts: dict[str, int] = {}

    def agent(question):
        attempts[question] = attempts.get(question, 0) + 1
        if question == "q0" and attempts[question] == 1:
            raise TimeoutError("503 service unavailable")
        return question

    harness = EvaluationHarness(exact_match(), retry=RetryPolicy(attempts=3, initial_backoff=0.0))
    report = harness.evaluate(agent, rows(3))
    assert report.score == 1.0
    assert report.n_agent_calls == 4
    assert report.to_dict()["n_agent_calls"] == 4


@pytest.mark.timing
def test_the_retry_deadline_bounds_a_rows_retries():
    calls = []

    def agent(question):
        calls.append(time.perf_counter())
        time.sleep(0.06)
        raise TimeoutError("503 service unavailable")

    policy = RetryPolicy(attempts=50, initial_backoff=0.0, deadline=0.15)
    report = EvaluationHarness(exact_match(), retry=policy).evaluate(agent, rows(1))
    assert report.n_transient_errors == 1
    assert 2 <= len(calls) <= 5  # not fifty


class _CountingProvider:
    """A provider with per-thread usage, as the built-in ones expose it."""

    def __init__(self):
        self._local = threading.local()
        self.last_usage = None

    def _reset_thread_usage(self):
        self._local.usage = None

    def _thread_usage(self):
        return getattr(self._local, "usage", None)

    def __call__(self, text):
        time.sleep(0.01)  # let the other rows' calls interleave
        usage = {"input_tokens": len(text), "output_tokens": 1}
        self._local.usage = usage
        self.last_usage = usage
        return "1"


def test_judge_usage_stays_with_its_own_row_under_concurrency():
    provider = _CountingProvider()

    class Judge:
        complete = provider

    def grade(output, example):
        provider(output)
        return 1.0

    metric = Metric(name="judge", fn=grade)
    metric.judge = Judge()
    data = GoldenDataset([Example(inputs="x" * (i + 1), expected="") for i in range(8)])
    report = EvaluationHarness(metric, concurrency=4).evaluate(lambda q: q, data)
    by_row = {len(r.inputs): r.usage for r in report.results}
    assert all(usage is not None for usage in by_row.values())
    assert {n: usage["judge_input_tokens"] for n, usage in by_row.items()} == {
        n: float(n) for n in range(1, 9)
    }
    assert report.usage["judge_input_tokens"] == sum(range(1, 9))


# -- hung synchronous calls are bounded ------------------------------------------


@pytest.mark.timing
def test_an_agent_that_hangs_on_every_row_stops_the_evaluation():
    from adapt_agent.optimization.evaluation import HungAgentError

    release = threading.Event()
    started = []

    def agent(question):
        started.append(question)
        release.wait(10)
        return question

    harness = EvaluationHarness(exact_match(), timeout=0.05, max_hung_calls=3)
    try:
        with pytest.raises(HungAgentError, match="max_hung_calls=3") as info:
            harness.evaluate(agent, rows(20))
        assert isinstance(info.value, FatalEvaluationError)
        assert len(started) == 3  # three threads abandoned, not twenty
    finally:
        release.set()


@pytest.mark.timing
def test_late_finishers_stop_counting_as_hung():
    def agent(question):
        if question in ("q0", "q1"):
            time.sleep(0.15)
        return question

    harness = EvaluationHarness(exact_match(), timeout=0.05, max_hung_calls=2)
    report = harness.evaluate(agent, rows(2))
    assert report.n_errors == 2
    time.sleep(0.3)  # both overrunning calls have returned by now
    assert harness.evaluate(lambda q: q, rows(3)).score == 1.0


@pytest.mark.parametrize("bad", [0, -1, True, 1.5])
def test_a_nonsense_max_hung_calls_is_refused(bad):
    with pytest.raises(ValueError, match="max_hung_calls"):
        EvaluationHarness(exact_match(), max_hung_calls=bad)


def test_harness_cache_flag_warns_that_it_does_nothing():
    with pytest.warns(DeprecationWarning, match="no effect"):
        EvaluationHarness(exact_match(), cache=True)
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        EvaluationHarness(exact_match())
        EvaluationHarness(exact_match(), cache=False)


# -- row guards -------------------------------------------------------------------


def test_a_row_guard_can_stop_a_pass_and_no_report_is_built():
    from adapt_agent.optimization.evaluation import row_guard

    class Guard:
        def __init__(self):
            self.seen = []

        def before_row(self):
            if len(self.seen) >= 3:
                raise RuntimeError("enough")

        def after_row(self, result):
            self.seen.append(result.index)

    calls = []
    guard = Guard()
    with row_guard(guard), pytest.raises(RuntimeError, match="enough"):
        EvaluationHarness(exact_match()).evaluate(lambda q: calls.append(q) or q, rows(10))
    assert calls == ["q0", "q1", "q2"] and guard.seen == [0, 1, 2]
    # Outside the block the harness is unguarded again.
    assert EvaluationHarness(exact_match()).evaluate(lambda q: q, rows(10)).score == 1.0


def test_a_row_guard_stops_an_async_pass_too():
    from adapt_agent.optimization.evaluation import row_guard

    class Guard:
        seen = 0

        def before_row(self):
            if self.seen >= 4:
                raise RuntimeError("enough")

        def after_row(self, result):
            self.seen += 1

    async def agent(question):
        return question

    async def run():
        with row_guard(Guard()):
            return await EvaluationHarness(exact_match()).aevaluate(agent, rows(10))

    with pytest.raises(RuntimeError, match="enough"):
        asyncio.run(run())
