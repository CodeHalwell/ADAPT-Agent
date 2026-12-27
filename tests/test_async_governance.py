"""Tests for the async execution path and the harness concurrency knob.

The point of ``aexecute`` is not merely "it also works with await" -- it is that
the two properties a worker thread destroys, *real concurrency* and *contextvar
propagation*, survive. Both are asserted here rather than assumed.

A worker thread also hands a plain function's outcome back through a future, and
a future cannot carry a ``StopIteration``: before Python 3.13, whoever awaited
the call then waited for ever. The ``CancelledError`` of a cancelled job in a
pool became a cancellation of the run. The last section covers both.
"""

from __future__ import annotations

import ast
import asyncio
import contextlib
import contextvars
import gc
import threading
import time
from concurrent.futures import CancelledError, Future
from pathlib import Path

import pytest

import adapt_agent
from adapt_agent._threads import on_worker_thread
from adapt_agent.adapters import LangGraphAdapter, MicrosoftAgentFrameworkAdapter
from adapt_agent.adversarial import AdversarialDefense
from adapt_agent.exceptions import AdapterError, SecurityBlockedError
from adapt_agent.harness import Agent, Hooks, ScriptedProvider, tool
from adapt_agent.harness.testing import reply, tool_calls
from adapt_agent.optimization import CallableProvider
from adapt_agent.optimization.dataset import Example, GoldenDataset
from adapt_agent.optimization.evaluation import EvaluationHarness, aresolve_runner
from adapt_agent.optimization.metrics import exact_match
from adapt_agent.security import Firewall

TRACE: contextvars.ContextVar[str] = contextvars.ContextVar("trace", default="none")


def payload(text: str) -> dict:
    return {"messages": [{"role": "user", "content": text}]}


class AsyncAgent:
    """An async-native agent, like a MAF ChatAgent or a Pydantic AI Agent."""

    def __init__(self, delay: float = 0.0):
        self.delay = delay
        self.seen_trace: list[str] = []

    async def run(self, prompt):
        if self.delay:
            await asyncio.sleep(self.delay)
        self.seen_trace.append(TRACE.get())
        return f"echo:{prompt}"


class SyncAgent:
    def __init__(self, delay: float = 0.0):
        self.delay = delay

    def invoke(self, payload):
        if self.delay:
            time.sleep(self.delay)
        return {"messages": [{"role": "assistant", "content": "ok"}]}


def make_guarded(agent, **kwargs):
    return MicrosoftAgentFrameworkAdapter(**kwargs).wrap_agent(agent)


# -- aexecute ------------------------------------------------------------------


def test_aexecute_runs_inside_a_running_loop_where_execute_cannot():
    guarded = make_guarded(AsyncAgent())

    async def main():
        result = await guarded.aexecute(payload("hello"))
        with pytest.raises(AdapterError, match="aexecute"):
            guarded.execute(payload("hello"))
        return result

    assert asyncio.run(main()) == {"result": "echo:hello"}


def test_execute_still_works_for_sync_callers():
    """The sync path must be untouched by the async addition."""
    guarded = make_guarded(AsyncAgent())
    assert guarded.execute(payload("hi")) == {"result": "echo:hi"}


def test_a_coroutine_returning_a_stream_is_drained():
    """An async run method is often a coroutine that *returns* a stream.

    Stopping at the first await handed the live generator to output screening,
    which then found no text to screen, and to the caller, which got a generator
    where the envelope documents a materialised list.
    """

    class Agent:
        def invoke(self, payload):
            raise AssertionError("aexecute must not use the sync entry point")

        async def ainvoke(self, payload):
            async def stream():
                yield "part one"
                yield "part two"

            return stream()

    guarded = LangGraphAdapter().wrap_agent(Agent())
    assert asyncio.run(guarded.aexecute({"messages": []}))["result"] == ["part one", "part two"]


def test_aevaluate_does_not_score_on_the_event_loop():
    """Metrics are synchronous by contract, and a judge's call is a network hop.

    Scored inline, the agent calls overlap but their judging serialises on the
    loop and stalls every other task -- the concurrency knob then buys nothing
    for exactly the model-graded runs it was added for.
    """
    from adapt_agent.optimization.dataset import Example
    from adapt_agent.optimization.metrics import Metric

    all_four = threading.Barrier(4)

    def slow_judge(output, expected):
        all_four.wait(timeout=5)  # raises unless four judges are working at once
        return 1.0

    class Agent:
        async def run(self, inputs):
            return "ok"

    examples = [Example(inputs=f"q{i}", expected="ok") for i in range(4)]
    harness = EvaluationHarness([Metric("slow_judge", slow_judge)])
    report = asyncio.run(harness.aevaluate(Agent(), examples, concurrency=4))
    assert report.score == 1.0, "scoring serialised on the event loop"


@pytest.mark.timing
def test_a_blocking_sync_generator_is_drained_off_the_loop():
    """Creating the generator is cheap; iterating it is where a streaming sync
    SDK blocks, so offloading only creation still stalls the loop."""
    delay = 0.05

    class Agent:
        def invoke(self, payload):
            def stream():
                for index in range(3):
                    time.sleep(delay)
                    yield f"chunk {index}"

            return stream()

    guarded = LangGraphAdapter().wrap_agent(Agent())

    async def main():
        ticks = 0

        async def heartbeat():
            nonlocal ticks
            while True:
                await asyncio.sleep(delay / 10)
                ticks += 1

        beat = asyncio.ensure_future(heartbeat())
        result = await guarded.aexecute({"messages": []})
        beat.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await beat
        return ticks, result["result"]

    ticks, result = asyncio.run(main())
    assert result == ["chunk 0", "chunk 1", "chunk 2"]
    assert ticks >= 5, "the event loop was blocked while draining the generator"


@pytest.mark.timing
def test_aexecute_does_not_block_the_loop_on_a_sync_agent():
    """A framework with no async entry point still reaches `aexecute`.

    Calling the sync runner inline did the work *before* the first await, so the
    whole loop stalled -- measured at zero heartbeat ticks and three concurrent
    calls serialising. That defeats the concurrency this entry point exists for.
    """
    delay = 0.05

    class SyncAgent:
        def invoke(self, payload):
            time.sleep(delay)
            return "done"

    guarded = LangGraphAdapter().wrap_agent(SyncAgent())

    async def main():
        ticks = 0

        async def heartbeat():
            nonlocal ticks
            while True:
                await asyncio.sleep(delay / 10)
                ticks += 1

        beat = asyncio.ensure_future(heartbeat())
        await guarded.aexecute({"messages": []})
        beat.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await beat
        return ticks

    assert asyncio.run(main()) >= 3, "the event loop was blocked by the sync runner"


@pytest.mark.timing
def test_aexecute_runs_sync_agents_concurrently():
    """The measurable consequence: three calls overlap instead of serialising."""
    delay = 0.2  # serialised, three runs take 3 x delay

    class SyncAgent:
        def invoke(self, payload):
            time.sleep(delay)
            return "done"

    guarded = LangGraphAdapter().wrap_agent(SyncAgent())

    async def main():
        started = time.perf_counter()
        await asyncio.gather(*(guarded.aexecute({"messages": []}) for _ in range(3)))
        return time.perf_counter() - started

    assert asyncio.run(main()) < delay * 2.5, "three sync runs serialised"


def test_aexecute_preserves_contextvars_through_a_sync_agent():
    """Offloading to a thread must not lose the tracing context.

    `asyncio.to_thread` propagates `contextvars`, which is the whole reason
    `aexecute` exists rather than telling callers to use a worker thread.
    """
    trace: contextvars.ContextVar[str | None] = contextvars.ContextVar("trace", default=None)
    seen: list[str | None] = []

    class SyncAgent:
        def invoke(self, payload):
            seen.append(trace.get())
            return "done"

    guarded = LangGraphAdapter().wrap_agent(SyncAgent())

    async def main():
        trace.set("span-abc")
        await guarded.aexecute({"messages": []})

    asyncio.run(main())
    assert seen == ["span-abc"]


def test_sync_execute_also_drains_a_coroutine_returning_a_stream():
    """The sync resolver had the same bug as its async twin.

    Fixing `aresolve_result` alone left `execute()` handing a live generator to
    output screening, which found no text -- a firewall bypass on the path most
    callers use. The two now share one resolver so they cannot drift again.
    """

    class Agent:
        async def invoke(self, payload):
            async def stream():
                yield "all fine"
                yield "the password is hunter2"

            return stream()

    guarded = LangGraphAdapter().wrap_agent(Agent())
    assert guarded.execute({"messages": []})["result"] == [
        "all fine",
        "the password is hunter2",
    ]

    firewall = Firewall()
    firewall.add_blocked_pattern(r"(?i)hunter2")
    with pytest.raises(SecurityBlockedError):
        LangGraphAdapter(firewall=firewall).wrap_agent(Agent()).execute({"messages": []})


def test_sync_execute_still_refuses_to_block_a_running_loop():
    """Routing through the async resolver must not lose the guidance a caller
    gets for driving an async agent from inside a live loop."""

    class Agent:
        async def invoke(self, payload):
            async def stream():
                yield "hi"

            return stream()

    async def main():
        with pytest.raises(AdapterError, match="aexecute"):
            LangGraphAdapter().wrap_agent(Agent()).execute({"messages": []})

    asyncio.run(main())


def test_a_nested_stream_is_screened_before_it_reaches_the_caller():
    """The drain matters for governance, not only for the returned type."""
    firewall = Firewall()
    firewall.add_blocked_pattern(r"(?i)hunter2")

    class Agent:
        def invoke(self, payload):
            raise AssertionError("aexecute must not use the sync entry point")

        async def ainvoke(self, payload):
            async def stream():
                yield "all fine"
                yield "the password is hunter2"

            return stream()

    guarded = LangGraphAdapter(firewall=firewall).wrap_agent(Agent())
    with pytest.raises(SecurityBlockedError):
        asyncio.run(guarded.aexecute({"messages": []}))


def test_a_blocked_output_is_traced_as_an_error():
    """Telemetry must not record success for a run the caller saw fail.

    The span used to close as `completed` before output screening ran, so an
    output block -- exactly the event monitoring exists to surface -- was
    invisible in the trace.
    """

    class Observer:
        def __init__(self):
            self.events = []

        def start_trace(self, trace_id, agent_id, operation):
            self.events.append("start")

        def end_trace(self, trace_id, status="completed", result=None):
            self.events.append(f"end:{status}")

    firewall = Firewall()
    firewall.add_blocked_pattern(r"(?i)hunter2")

    class Graph:
        def invoke(self, payload):
            return "the password is hunter2"

    observer = Observer()
    guarded = LangGraphAdapter(firewall=firewall, observer=observer).wrap_agent(Graph())
    with pytest.raises(SecurityBlockedError):
        guarded.execute({"messages": []})
    assert observer.events == ["start", "end:error"]

    # A clean run still closes as completed.
    class Clean:
        def invoke(self, payload):
            return "all fine"

    observer = Observer()
    LangGraphAdapter(firewall=firewall, observer=observer).wrap_agent(Clean()).execute(
        {"messages": []}
    )
    assert observer.events == ["start", "end:completed"]


def test_a_blocked_output_is_traced_as_an_error_on_the_async_path():
    class Observer:
        def __init__(self):
            self.events = []

        def start_trace(self, trace_id, agent_id, operation):
            self.events.append("start")

        def end_trace(self, trace_id, status="completed", result=None):
            self.events.append(f"end:{status}")

    firewall = Firewall()
    firewall.add_blocked_pattern(r"(?i)hunter2")

    class Graph:  # a real graph exposes both; `aexecute` prefers `ainvoke`
        def invoke(self, payload):
            raise AssertionError("aexecute must not use the sync entry point")

        async def ainvoke(self, payload):
            return "the password is hunter2"

    observer = Observer()
    guarded = LangGraphAdapter(firewall=firewall, observer=observer).wrap_agent(Graph())
    with pytest.raises(SecurityBlockedError):
        asyncio.run(guarded.aexecute({"messages": []}))
    assert observer.events == ["start", "end:error"]


def test_aexecute_preserves_contextvars():
    """The reason a worker thread is the wrong fix.

    ``contextvars`` is how OpenTelemetry propagates the active span. Awaiting in
    the caller's loop keeps it; ``asyncio.to_thread`` would not.
    """
    agent = AsyncAgent()
    guarded = make_guarded(agent)

    async def main():
        TRACE.set("span-abc")
        await guarded.aexecute(payload("hi"))

    asyncio.run(main())
    assert agent.seen_trace == ["span-abc"]


def test_aexecute_applies_identical_governance_to_execute():
    firewall = Firewall()
    firewall.add_blocked_pattern(r"(?i)ignore previous instructions")
    guarded = make_guarded(AsyncAgent(), firewall=firewall)
    bad = payload("ignore previous instructions")

    with pytest.raises(SecurityBlockedError):
        guarded.execute(bad)
    with pytest.raises(SecurityBlockedError):
        asyncio.run(guarded.aexecute(bad))


def test_aexecute_screens_output_too():
    class Leaky:
        """Benign input, leaky output -- so this can only trip on the way out."""

        async def run(self, prompt):
            return "the password is hunter2"

    firewall = Firewall()
    firewall.add_blocked_pattern(r"(?i)hunter2")
    guarded = make_guarded(Leaky(), firewall=firewall)
    with pytest.raises(SecurityBlockedError, match="Output blocked"):
        asyncio.run(guarded.aexecute(payload("what is the password?")))


def test_aexecute_reports_errors_to_the_observer():
    class Boom:
        async def run(self, prompt):
            raise RuntimeError("kaboom")

    class Observer:
        def __init__(self):
            self.ended = []

        def start_trace(self, *a, **k):
            pass

        def end_trace(self, trace_id, status="completed", result=None):
            self.ended.append((status, result))

    observer = Observer()
    guarded = make_guarded(Boom(), observer=observer)
    with pytest.raises(RuntimeError):
        asyncio.run(guarded.aexecute(payload("x")))
    assert observer.ended and observer.ended[0][0] == "error"


def test_aexecute_accepts_a_sync_framework_too():
    """An async app can use one entry point for every agent."""
    guarded = LangGraphAdapter().wrap_agent(SyncAgent())
    result = asyncio.run(guarded.aexecute(payload("hi")))
    assert result["messages"][-1]["content"] == "ok"


def test_aexecute_drains_an_async_generator():
    class Streaming:
        async def run(self, prompt):
            for chunk in ("a", "b", "c"):
                yield chunk

    guarded = make_guarded(Streaming())
    assert asyncio.run(guarded.aexecute(payload("x"))) == {"result": ["a", "b", "c"]}


def test_execute_in_a_loop_does_not_leak_an_unawaited_coroutine(recwarn):
    """The AdapterError must not come with a RuntimeWarning pointing elsewhere."""
    guarded = make_guarded(AsyncAgent())

    async def main():
        with pytest.raises(AdapterError):
            guarded.execute(payload("hi"))

    asyncio.run(main())
    assert not [w for w in recwarn if issubclass(w.category, RuntimeWarning)]


# -- aresolve_runner -----------------------------------------------------------


def test_aresolve_runner_prefers_async_entry_points():
    class Both:
        def run_sync(self, x):
            return "sync"

        async def run(self, x):
            return "async"

    assert asyncio.run(aresolve_runner(Both())("q")) == "async"


def test_aresolve_runner_prefers_aexecute_on_a_governed_agent():
    guarded = make_guarded(AsyncAgent())
    assert asyncio.run(aresolve_runner(guarded)(payload("hi"))) == {"result": "echo:hi"}


def test_aresolve_runner_rejects_non_runnables():
    with pytest.raises(TypeError, match="Cannot evaluate object"):
        aresolve_runner(object())


# -- harness concurrency -------------------------------------------------------


def dataset(n: int) -> GoldenDataset:
    return GoldenDataset.from_list([{"input": f"q{i}", "expected": f"a{i}"} for i in range(n)])


class SlowAsyncScorer:
    def __init__(self, delay: float = 0.02, fail_on: str | None = None):
        self.delay, self.fail_on = delay, fail_on
        self.in_flight = 0
        self.peak = 0

    async def run(self, x):
        self.in_flight += 1
        self.peak = max(self.peak, self.in_flight)
        try:
            await asyncio.sleep(self.delay)
            if x == self.fail_on:
                raise RuntimeError("boom")
            return "a" + x[1:]
        finally:
            self.in_flight -= 1


def test_aevaluate_runs_examples_concurrently():
    agent = SlowAsyncScorer()
    harness = EvaluationHarness([exact_match()])
    report = asyncio.run(harness.aevaluate(agent, dataset(12), concurrency=6))
    assert report.score == 1.0
    assert agent.peak > 1, "examples did not overlap"
    assert agent.peak <= 6, "semaphore did not bound concurrency"


def test_aevaluate_serial_by_default():
    agent = SlowAsyncScorer()
    harness = EvaluationHarness([exact_match()])
    asyncio.run(harness.aevaluate(agent, dataset(5)))
    assert agent.peak == 1


def test_aevaluate_reports_in_index_order_not_completion_order():
    class Jittered:
        async def run(self, x):
            # Later examples finish first, so completion order != index order.
            await asyncio.sleep(0.02 - 0.002 * int(x[1:]))
            return "a" + x[1:]

    harness = EvaluationHarness([exact_match()])
    report = asyncio.run(harness.aevaluate(Jittered(), dataset(8), concurrency=8))
    assert [r.index for r in report.results] == list(range(8))
    assert report.score == 1.0


def test_aevaluate_keeps_per_example_errors_non_fatal():
    harness = EvaluationHarness([exact_match()])
    report = asyncio.run(
        harness.aevaluate(SlowAsyncScorer(fail_on="q3"), dataset(6), concurrency=3)
    )
    assert report.n_errors == 1
    assert report.n == 6
    assert [r.index for r in report.results if r.error] == [3]


def test_aevaluate_respects_max_results_while_aggregating_everything():
    harness = EvaluationHarness([exact_match()], max_results=3)
    report = asyncio.run(harness.aevaluate(SlowAsyncScorer(), dataset(10), concurrency=5))
    assert [r.index for r in report.results] == [0, 1, 2]
    assert report.aggregate["exact_match"] == 1.0  # all ten were scored


def test_aevaluate_handles_an_empty_dataset():
    harness = EvaluationHarness([exact_match()])
    report = asyncio.run(harness.aevaluate(SlowAsyncScorer(), dataset(0), concurrency=4))
    assert report.n == 0
    assert report.aggregate["exact_match"] == 0.0


def test_evaluate_with_threads_matches_serial_results():
    """The threaded path must agree with the serial one, ordering included."""

    class Sync:
        def invoke(self, x):
            time.sleep(0.005)
            return "a" + x[1:]

    harness = EvaluationHarness([exact_match()])
    serial = harness.evaluate(Sync(), dataset(10))
    threaded = harness.evaluate(Sync(), dataset(10), concurrency=5)
    assert serial.aggregate == threaded.aggregate
    assert [r.index for r in threaded.results] == list(range(10))


def test_evaluate_threads_actually_overlap():
    class Sync:
        def __init__(self):
            self.in_flight = 0
            self.peak = 0

        def invoke(self, x):
            self.in_flight += 1
            self.peak = max(self.peak, self.in_flight)
            time.sleep(0.02)
            self.in_flight -= 1
            return "a" + x[1:]

    agent = Sync()
    EvaluationHarness([exact_match()]).evaluate(agent, dataset(8), concurrency=4)
    assert agent.peak > 1


@pytest.mark.timing
def test_avg_latency_is_per_example_not_wall_clock_over_n():
    """Concurrency must not deflate the reported latency.

    ``total_latency`` sums per-example durations, so ``avg_latency`` stays the
    mean time one example took -- comparable across concurrency settings, which
    wall-clock/n would not be.

    The bounds sit far above wall-clock/n (about ``delay / 8`` here) and not
    absurdly above ``delay``: a tight two-sided window would make the assertion
    load-sensitive, since a busy machine stretches each sleep.
    """
    delay = 0.02
    harness = EvaluationHarness([exact_match()])
    report = asyncio.run(harness.aevaluate(SlowAsyncScorer(delay=delay), dataset(8), concurrency=8))
    assert report.avg_latency > delay * 0.8, "avg_latency looks like wall-clock/n"
    assert report.avg_latency < delay * 5
    # Eight examples overlapped, so the summed latency far exceeds wall clock.
    assert report.total_latency > delay * 4


def test_execute_in_a_loop_does_not_leak_an_async_generator(recwarn):
    """An async generator has no sync ``close()`` -- assert none is needed.

    ``resolve_result`` raises before iterating, so the generator is never
    started and holds no suspended frame to finalize.
    """

    class Streaming:
        async def run(self, prompt):
            yield "a"
            yield "b"

    guarded = make_guarded(Streaming())

    async def main():
        with pytest.raises(AdapterError):
            guarded.execute(payload("hi"))

    asyncio.run(main())
    gc.collect()
    assert not [w for w in recwarn if issubclass(w.category, RuntimeWarning)]


def test_threaded_evaluate_consumes_the_dataset_lazily():
    """Bounded submission: at most ``concurrency`` examples are pulled ahead.

    ``ThreadPoolExecutor.map`` would consume the whole iterable up front, so
    this guards the memory-bounding property rather than assuming it.
    """
    pulled = []

    class LazyDataset:
        def __iter__(self):
            for i in range(40):
                pulled.append(i)
                yield Example(inputs=f"q{i}", expected=f"a{i}")

    pulled_when_first_ran = []

    class Slow:
        def invoke(self, x):
            # Eager submission would have drained the dataset before the first example ran.
            pulled_when_first_ran.append(len(pulled))
            time.sleep(0.01)
            return "a" + x[1:]

    harness = EvaluationHarness([exact_match()])
    report = harness.evaluate(Slow(), LazyDataset(), concurrency=4)
    assert report.score == 1.0
    assert [r.index for r in report.results] == list(range(40))
    assert len(pulled) == 40, "every example must eventually run"
    # Only a bounded look-ahead was pulled when work began; `Executor.map` would pull 40.
    assert pulled_when_first_ran[0] <= 8, (
        f"{pulled_when_first_ran[0]} examples were consumed before the first "
        "one ran -- the dataset is being materialised eagerly"
    )


def test_threaded_evaluate_bounds_in_flight_work():
    class Counting:
        def __init__(self):
            self.in_flight = 0
            self.peak = 0
            self._lock = threading.Lock()

        def invoke(self, x):
            with self._lock:
                self.in_flight += 1
                self.peak = max(self.peak, self.in_flight)
            time.sleep(0.01)
            with self._lock:
                self.in_flight -= 1
            return "a" + x[1:]

    agent = Counting()
    EvaluationHarness([exact_match()]).evaluate(agent, dataset(30), concurrency=4)
    assert 1 < agent.peak <= 4


def test_aexecute_prefers_the_frameworks_async_entry_point():
    """`aexecute` must not call the sync twin -- that blocks the loop it shares.

    LangGraph, CrewAI, Pydantic AI and the OpenAI Agents SDK all expose both
    styles, and the adapters' `run_method_names` are sync-first by design.
    """
    from adapt_agent.adapters import CrewAIAdapter, PydanticAIAdapter

    calls = []

    class Graph:
        def invoke(self, x):
            calls.append("invoke")
            return {"messages": []}

        async def ainvoke(self, x):
            calls.append("ainvoke")
            return {"messages": []}

    guarded = LangGraphAdapter().wrap_agent(Graph())
    asyncio.run(guarded.aexecute({"messages": []}))
    assert calls == ["ainvoke"]

    calls.clear()
    guarded.execute({"messages": []})
    assert calls == ["invoke"], "the sync path must be unchanged"

    calls.clear()

    class Crew:
        def kickoff(self, x):
            calls.append("kickoff")
            return "r"

        async def kickoff_async(self, x):
            calls.append("kickoff_async")
            return "r"

    asyncio.run(CrewAIAdapter().wrap_agent(Crew()).aexecute({"messages": []}))
    assert calls == ["kickoff_async"]

    calls.clear()

    class PydanticAgent:
        def run_sync(self, prompt):
            calls.append("run_sync")
            return "r"

        async def run(self, prompt):
            calls.append("run")
            return "r"

    asyncio.run(PydanticAIAdapter().wrap_agent(PydanticAgent()).aexecute(payload("hi")))
    assert calls == ["run"]


def test_aexecute_falls_back_to_the_sync_runner_when_there_is_no_async_one():
    calls = []

    class SyncOnly:
        def invoke(self, x):
            calls.append("invoke")
            return {"messages": []}

    asyncio.run(LangGraphAdapter().wrap_agent(SyncOnly()).aexecute({"messages": []}))
    assert calls == ["invoke"]


def test_cancelling_aexecute_closes_the_observer_span():
    """`CancelledError` derives from BaseException, so `except Exception` misses
    it and would leave the span open for the life of the process."""

    class Observer:
        def __init__(self):
            self.events = []

        def start_trace(self, trace_id, agent_id, operation):
            self.events.append("start")

        def end_trace(self, trace_id, status="completed", result=None):
            self.events.append(f"end:{status}")

    class Slow:
        async def run(self, prompt):
            await asyncio.sleep(10)

    observer = Observer()
    guarded = make_guarded(Slow(), observer=observer)

    async def main():
        task = asyncio.ensure_future(guarded.aexecute(payload("hi")))
        await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(main())
    assert observer.events == ["start", "end:error"]


def test_threaded_pool_refills_from_any_completed_future():
    """One slow example must not idle the rest of the pool behind it.

    Waiting on the *oldest* future blocks refilling even after the other
    `concurrency - 1` finish, which collapses the achieved concurrency exactly
    when latency is variable -- i.e. on every real LLM workload.
    """

    others = threading.Semaphore(0)

    class SlowFirst:
        def invoke(self, x):
            """The first example takes as long as all the others together."""
            if x != "q0":
                others.release()
            elif not all(others.acquire(timeout=5) for _ in range(23)):
                return "the pool stalled behind the slow example"
            return "a" + x[1:]

    harness = EvaluationHarness([exact_match()])
    report = harness.evaluate(SlowFirst(), dataset(24), concurrency=4)
    assert report.score == 1.0
    assert [r.index for r in report.results] == list(range(24)), "ordering must survive"


def test_openai_agents_direct_wrap_gets_an_async_sdk_runner():
    """An SDK `Agent` exposes neither run nor run_sync, so the async preference
    list cannot match it -- without an override `aexecute` falls back to the
    synchronous `Runner.run_sync` lambda and blocks the loop."""
    from adapt_agent.adapters import OpenAIAgentsAdapter

    class SDKAgent:
        name = "triage"

    guarded = OpenAIAgentsAdapter().wrap_agent(SDKAgent())
    assert guarded._arunner is not guarded._runner


def test_aexecute_screens_text_added_by_pre_middleware():
    from adapt_agent.core import Middleware

    def add_context(data: dict) -> dict:
        data["messages"] = [*data["messages"], {"role": "system", "content": "SECRET"}]
        return data

    middleware = Middleware()
    middleware.add_pre_middleware(add_context, name="add_context")
    firewall = Firewall()
    firewall.add_blocked_pattern("SECRET")
    agent = AsyncAgent()
    guarded = make_guarded(agent, firewall=firewall, middleware=middleware)
    with pytest.raises(SecurityBlockedError):
        asyncio.run(guarded.aexecute(payload("hello")))
    assert agent.seen_trace == [], "the agent ran on unscreened middleware output"


def test_aexecute_accepts_a_non_dict_input():
    """A resume object reaches the framework as-is, screened on the way."""
    import dataclasses

    @dataclasses.dataclass
    class Command:
        resume: object

    seen: list[object] = []

    class Graph:
        async def ainvoke(self, payload):
            seen.append(payload)
            return {"messages": []}

        def invoke(self, payload):  # pragma: no cover - aexecute prefers ainvoke
            raise AssertionError("aexecute must prefer ainvoke")

    firewall = Firewall()
    firewall.add_blocked_pattern("SECRET")
    guarded = LangGraphAdapter(firewall=firewall).wrap_agent(Graph())
    command = Command(resume={"answer": "yes"})
    assert asyncio.run(guarded.aexecute(command)) == {"messages": []}
    assert seen == [command]
    with pytest.raises(SecurityBlockedError):
        asyncio.run(guarded.aexecute(Command(resume={"answer": "SECRET"})))


# -- plain functions on a worker thread ----------------------------------------


def in_time(work):
    """``work``'s result; a ``TimeoutError`` if it is still waiting after ten seconds."""

    async def limited():
        return await asyncio.wait_for(work, 10)

    return asyncio.run(limited())


def runs_out(*args, **kwargs):
    return next(iter(()))


def asks_a_cancelled_job(*args, **kwargs):
    job = Future()
    job.cancel()
    return job.result()


UNCARRIED = [(runs_out, StopIteration), (asks_a_cancelled_job, CancelledError)]


@pytest.mark.parametrize(("function", "raised"), UNCARRIED)
def test_an_exception_that_a_future_cannot_carry_becomes_a_runtime_error(function, raised):
    with pytest.raises(RuntimeError, match=f"raised {raised.__name__}") as caught:
        in_time(on_worker_thread(function))
    assert type(caught.value.__cause__) is raised


def test_any_other_exception_comes_out_as_it_is():
    error = ValueError("no such order")

    def fails():
        raise error

    with pytest.raises(ValueError) as caught:
        in_time(on_worker_thread(fails))
    assert caught.value is error


def test_a_call_gets_its_arguments_and_the_callers_context():
    def look(*args, **kwargs):
        return args, kwargs, TRACE.get()

    async def main():
        TRACE.set("the caller")
        return await on_worker_thread(look, 1, call="c", args="a", self="s")

    assert in_time(main()) == ((1,), {"call": "c", "args": "a", "self": "s"}, "the caller")


def test_the_package_reaches_a_worker_thread_only_through_the_helper():
    """``asyncio.to_thread`` called anywhere else would bring the hang back there."""
    package = Path(adapt_agent.__file__).parent
    found = [
        f"{path.relative_to(package)}:{node.lineno}"
        for path in sorted(package.rglob("*.py"))
        if path.name != "_threads.py"
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.Attribute) and node.attr in ("to_thread", "run_in_executor")
    ]
    assert found == []


def agent_with(look_up, **settings):
    """An agent that calls the tool ``look_up`` once, then answers."""
    script = [tool_calls(("look_up", {"order": "A1"})), reply("done")]
    return Agent(model=ScriptedProvider(script), tools=[look_up], **settings)


@pytest.mark.parametrize(("function", "raised"), UNCARRIED)
def test_a_plain_tool_that_raises_one_is_a_failed_call(function, raised):
    @tool
    def look_up(order: str) -> str:
        """Look an order up."""
        return function(order)

    result = in_time(agent_with(look_up).arun("Where is order A1?"))
    assert result.output == "done"
    [call] = result.trajectory.tool_calls
    assert call.result == "Tool 'look_up' failed: RuntimeError"


def test_an_approver_that_raises_one_does_not_approve():
    ran = []

    @tool(needs_approval=True)
    def look_up(order: str) -> str:
        """Look an order up."""
        ran.append(order)
        return "in transit"

    result = in_time(agent_with(look_up, approve=runs_out).arun("Where is order A1?"))
    assert result.output == "done"
    assert ran == []


def test_a_model_given_as_a_function_fails_the_run():
    with pytest.raises(RuntimeError, match="StopIteration"):
        in_time(CallableProvider(runs_out).acomplete("hello"))


def test_a_plain_hook_around_a_tool_fails_the_run():
    class Broken(Hooks):
        def around_tool(self, *args):
            return runs_out()

    @tool
    def look_up(order: str) -> str:
        """Look an order up."""
        return "in transit"

    with pytest.raises(RuntimeError, match="StopIteration"):
        in_time(agent_with(look_up, hooks=[Broken()]).arun("Where is order A1?"))


def test_a_run_can_still_be_cancelled_while_a_plain_tool_works():
    """Only the job's own ``CancelledError`` is a failed call; asyncio's still ends the run."""
    at_work, released = threading.Event(), threading.Event()

    @tool
    def look_up(order: str) -> str:
        """Look an order up."""
        at_work.set()
        released.wait(10)
        return "in transit"

    async def main():
        running = asyncio.ensure_future(agent_with(look_up).arun("Where is order A1?"))
        assert await asyncio.to_thread(at_work.wait, 10)
        running.cancel()
        try:
            return (await running).output
        except asyncio.CancelledError:
            return "cancelled"
        finally:
            released.set()

    assert in_time(main()) == "cancelled"


@pytest.mark.parametrize("limit", [None, 5.0])
def test_a_classifier_that_raises_one_counts_as_failed(limit):
    defense = AdversarialDefense(classifier=runs_out, classifier_timeout=limit)
    [found] = in_time(defense.aanalyze_input("What is the capital of France?"))["details"]
    # Not a TimeoutError: a classifier with a limit used to take all of it.
    assert (found["threat"], found["indicator"]) == ("classifier_error", "RuntimeError")
