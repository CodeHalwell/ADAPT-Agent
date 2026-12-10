"""Shared governance machinery for ADAPT-Agent framework adapters.

This module factors out the framework-agnostic parts of an adapter so that each
concrete adapter (LangGraph, CrewAI, Pydantic AI, ...) only has to declare a few
small details: which method runs the underlying agent, how to shape the input,
and a human-readable framework name.

The :class:`GovernedAdapter` applies, in order, on every ``execute`` call:

1. **Input screening** -- :class:`~adapt_agent.security.Firewall` and
   :class:`~adapt_agent.adversarial.AdversarialDefense` scan every string found
   in the payload.
2. **Policy enforcement** -- a :class:`~adapt_agent.core.PolicyEnforcer` is
   evaluated against the extracted :class:`~adapt_agent.core.types.AgentState`.
3. **Pre-middleware** -- a :class:`~adapt_agent.core.Middleware` pipeline may
   rewrite the payload. Text it adds or changes is screened again before the
   agent sees it.
4. **Traced execution** -- the framework agent runs, optionally traced by an
   :class:`~adapt_agent.observability.AgentObserver`.
5. **Post-middleware** -- the pipeline may rewrite the result.
6. **Output screening** -- the firewall scans every string in the result.

The design is intentionally *structural*: importing an adapter never imports the
underlying framework. The framework is only needed at runtime to build the agent
you pass to :meth:`wrap_agent`. Adapters wrap anything that exposes a recognized
"run" method -- or any plain callable -- so they work without the optional
dependency installed and are trivial to unit-test.

Async support
-------------
Several modern frameworks (Pydantic AI, the Claude Agent SDK, Microsoft Agent
Framework) are async-native, so governance has to work on both call styles.
Every wrapped agent therefore exposes **two** entry points:

* :meth:`_GovernedAgent.execute` -- synchronous. The framework result is
  resolved transparently: a coroutine is run to completion, an async generator
  (or any async iterator) is drained into a list, and a sync generator is
  likewise materialised. Called from inside a running event loop, blocking on a
  coroutine is impossible, so a clear :class:`AdapterError` is raised.
* :meth:`_GovernedAgent.aexecute` -- ``await``-able, and the correct entry point
  for any async application. It awaits the framework in the *caller's* loop, so
  concurrent requests stay concurrent and ``contextvars`` (how OpenTelemetry
  propagates the active span, among other things) are preserved. Offloading
  ``execute`` to a worker thread achieves neither.

The two share every governance stage; only the framework call itself differs.
The stages are synchronous CPU work -- firewall regexes, the policy sandbox,
middleware -- written once (as generators that hand each payload to be scanned
back to their driver). ``execute`` scans inline; ``aexecute`` runs each scan in
a worker thread, so a large payload does not stall the event loop.

Synchronous ``execute`` on an async-only framework runs the coroutine on a
long-lived event loop that belongs to the calling thread, not on a fresh loop
per call: an async HTTP client is bound to the loop it first ran on, and a loop
closed after each call breaks every pooled connection the agent holds.
"""

import asyncio
import atexit
import concurrent.futures
import contextvars
import inspect
import os
import queue
import selectors
import threading
import uuid
import weakref
from collections.abc import AsyncIterable, Callable, Generator, Iterable, Mapping
from typing import Any, cast

from adapt_agent.adapters.base import BaseAdapter
from adapt_agent.adversarial import AdversarialDefense
from adapt_agent.core.governance import (
    DEFAULT_MAX_PAYLOAD_CHARS,
    DEFAULT_MAX_SCAN_SECONDS,
    GovernanceGate,
    ToolPolicy,
    walk_texts,
)
from adapt_agent.core.governance import extract_prompt as _extract_prompt
from adapt_agent.core.governance import extract_texts as _extract_texts
from adapt_agent.core.middleware import Middleware
from adapt_agent.core.policy import PolicyEnforcer
from adapt_agent.core.types import Agent, AgentState
from adapt_agent.exceptions import AdapterError, SecurityBlockedError
from adapt_agent.integrations._common import _end_trace_error, gate_view, record_refusal
from adapt_agent.observability import AgentObserver
from adapt_agent.security.firewall import Firewall

#: A callable that runs a framework agent given its prepared input. Accepts
#: arbitrary call signatures (some adapters call it with keyword arguments).
Runner = Callable[..., Any]


def _resolve_result(value: Any, timeout: float | None = None) -> Any:
    """Materialise a sync/async framework result into a concrete value.

    * Coroutines are run to completion on the calling thread's own long-lived
      event loop (see :class:`_Bridge`), and cancelled with
      :class:`TimeoutError` after ``timeout`` seconds if given.
    * Async generators / async iterators are drained into a list -- unless the
      object is also a sync iterable, which is then iterated instead.
    * Sync generators are materialised into a list.

    Raises:
        AdapterError: If an awaitable is produced while an event loop is already
            running on this thread (where blocking is unsafe).
    """
    # ``AsyncIterable`` covers both ``async def`` generators and custom async
    # iterators (``__aiter__``/``__anext__``), which streaming SDKs often return.
    if isinstance(value, AsyncIterable):
        # An object offering both protocols is a sync stream when a sync run
        # method returned it: CrewAI's `CrewStreamingOutput` from `kickoff`
        # has no async iterator behind `__aiter__`, which raises "Async
        # iterator not available". Iterating synchronously is also simply the
        # right reading of a sync call, so `__iter__` wins here.
        if isinstance(value, Iterable):
            return list(value)
        return _run_coro(_drain_async_gen(value), value, timeout)
    if inspect.isawaitable(value):
        # Through the async resolver rather than a bare await, for two reasons.
        # The awaited value may itself be a stream -- an async run method often
        # *returns* one rather than being one -- and draining it belongs in the
        # same task as the await. Sharing the resolver also stops the sync and
        # async paths drifting apart, which is how this bug reached only one of
        # them.
        return _run_coro(_aresolve_result(value), value, timeout)
    if inspect.isgenerator(value):
        return list(value)
    return value


async def _aresolve_result(value: Any) -> Any:
    """Await/drain a framework result *inside the caller's event loop*.

    The async counterpart of :func:`_resolve_result`. Because the caller already
    owns a running loop, nothing is blocked and no new loop is created -- so
    ``contextvars`` set by the caller (OpenTelemetry's active span, request-scoped
    state) remain visible to the framework call.
    """
    if isinstance(value, AsyncIterable):
        return [item async for item in value]
    if inspect.isawaitable(value):
        # Recursively: an async run method is often a coroutine that *returns* a
        # stream rather than being one, and stopping at the first await handed
        # the live generator to output screening -- which found no text, and to
        # the caller, which got a generator where the envelope documents a list.
        return await _aresolve_result(await value)
    if inspect.isgenerator(value):
        # In a worker: a sync generator from a streaming SDK does blocking work
        # *between* yields, so draining it here would stall the loop even though
        # creating it did not.
        return await asyncio.to_thread(list, value)
    return value


async def _await(value: Any) -> Any:
    return await value


async def _drain_async_gen(gen: Any) -> list[Any]:
    return [item async for item in gen]


#: Seconds a cancelled run is given to unwind before it is abandoned.
CANCEL_GRACE_SECONDS = 5.0


class _RunTimeout(TimeoutError):
    """A run passed its ``run_timeout``. ``stuck`` is true if it ignored cancellation."""

    def __init__(self, message: str, *, stuck: bool = False) -> None:
        super().__init__(message)
        self.stuck = stuck


def _timeout_error(timeout: float, *, stuck: bool, sync: bool) -> _RunTimeout:
    if not stuck:
        return _RunTimeout(
            f"The agent run did not finish within {timeout} seconds and was cancelled. "
            "A synchronous tool that was already running in a worker thread cannot be "
            "interrupted and may still complete."
        )
    fate = (
        "its event loop was closed, so it cannot make further progress"
        if sync
        else "it is still pending on this event loop"
    )
    return _RunTimeout(
        f"The agent run did not finish within {timeout} seconds, and did not stop "
        f"within {CANCEL_GRACE_SECONDS:g} seconds of being cancelled; {fate}.",
        stuck=True,
    )


async def _settle_cancelled(task: "asyncio.Future[Any]") -> bool:
    """Cancel ``task`` and wait, for a bounded time, until it has unwound."""
    task.cancel()
    await asyncio.wait({task}, timeout=CANCEL_GRACE_SECONDS)
    if not task.done():
        return False
    if not task.cancelled():
        task.exception()  # retrieved: a failure while unwinding is not ours to report
    return True


async def _run_bounded(coro: Any, timeout: float, *, sync: bool = False) -> Any:
    """Await ``coro`` for at most ``timeout`` seconds, then cancel it.

    Unlike ``asyncio.wait_for`` the wait for the cancellation to land is itself
    bounded: a run that swallows ``CancelledError`` cannot hold its caller for
    ever, and the caller is not told "cancelled" while the run is still going.
    """
    task = asyncio.ensure_future(coro)
    try:
        done, _ = await asyncio.wait({task}, timeout=timeout)
    except BaseException:
        # The caller was cancelled: the run must not outlive it un-awaited.
        await _settle_cancelled(task)
        raise
    if done:
        return task.result()
    stopped = await _settle_cancelled(task)
    raise _timeout_error(timeout, stuck=not stopped, sync=sync)


def _discard_inherited(loop: asyncio.AbstractEventLoop) -> None:
    """Close a loop inherited through ``fork`` without touching the parent's.

    The child shares the parent's epoll instance: a normal ``close`` would
    unregister the loop's wake-up pipe from it and deafen the parent's loop to
    ``call_soon_threadsafe`` (which is how a worker thread's result arrives).
    The selector is swapped for an empty one first, so closing releases only the
    child's own descriptors.
    """
    try:
        if loop.is_closed() or loop.is_running():
            return
        inherited = getattr(loop, "_selector", None)
        if inherited is None:  # not a selector loop: leave it be, never close it
            _INHERITED.append(loop)
            return
        loop._selector = selectors.SelectSelector()  # type: ignore[attr-defined]
        loop.close()
        inherited.close()
    except Exception:  # pragma: no cover - best effort in a forked child
        _INHERITED.append(loop)


#: Inherited loops that could not be closed safely; kept alive so that garbage
#: collection never closes them either.
_INHERITED: list[Any] = []


def _dispose(loop: asyncio.AbstractEventLoop, pid: int) -> None:
    """Cancel whatever is left on ``loop`` and close it. Never raises."""
    try:
        if loop.is_closed():
            return
        if pid != os.getpid():
            _discard_inherited(loop)
            return
        if loop.is_running():
            return
        try:
            pending = asyncio.all_tasks(loop)
            for task in pending:
                task.cancel()
            if pending:
                loop.run_until_complete(asyncio.wait(pending, timeout=CANCEL_GRACE_SECONDS))
            # Bounded like the wait above: this runs from a finalizer and at
            # interpreter exit, and an async generator whose cleanup never
            # returns must not be able to hold either for ever.
            closing = loop.create_task(loop.shutdown_asyncgens())
            loop.run_until_complete(asyncio.wait({closing}, timeout=CANCEL_GRACE_SECONDS))
            if not closing.done():
                closing.cancel()
            elif not closing.cancelled():
                closing.exception()  # retrieved: nothing to report from a finalizer
        except BaseException:  # noqa: BLE001 - e.g. another loop running on this thread
            pass
        loop.close()
    except BaseException:  # noqa: BLE001 - called from finalizers and atexit
        pass


class _NestedRunner:
    """A long-lived helper thread for a sync run started from inside a run.

    A synchronous tool that the framework calls *inline* (on the event loop)
    and that itself calls ``execute`` cannot be served by the loop it is
    standing on. Its coroutine runs on this thread instead -- which, like any
    thread, keeps one loop for its lifetime, so a nested agent's pooled client
    survives from call to call exactly as a top-level one does.
    """

    def __init__(self) -> None:
        self._jobs: queue.SimpleQueue[Any] = queue.SimpleQueue()
        self._thread = threading.Thread(
            target=self._serve, name="adapt-agent-nested-run", daemon=True
        )
        self._thread.start()

    def _serve(self) -> None:
        while True:
            job = self._jobs.get()
            if job is None:
                return
            context, coro, timeout, done = job
            try:
                done.set_result(context.run(_BRIDGE.run, coro, timeout))
            except BaseException as exc:  # noqa: BLE001 - delivered to the one caller
                done.set_exception(exc)

    def run(self, coro: Any, timeout: float | None) -> Any:
        done: concurrent.futures.Future[Any] = concurrent.futures.Future()
        self._jobs.put((contextvars.copy_context(), coro, timeout, done))
        while True:
            try:
                return done.result(0.5)
            except concurrent.futures.TimeoutError:
                # Never wait for ever on a thread that is gone.
                if not self._thread.is_alive() and not done.done():
                    coro.close()
                    raise AdapterError(
                        "The helper thread running a nested agent stopped before "
                        "the run finished."
                    ) from None

    def stop(self) -> None:
        self._jobs.put(None)


class _ThreadLoop:
    """The event loop one thread drives its sync-over-async runs on."""

    def __init__(self) -> None:
        self.loop = asyncio.new_event_loop()
        self.pid = os.getpid()
        self.nested: _NestedRunner | None = None

    def usable(self) -> bool:
        return self.pid == os.getpid() and not self.loop.is_closed()

    def close(self) -> None:
        nested, self.nested = self.nested, None
        if nested is not None and self.pid == os.getpid():
            nested.stop()
        _dispose(self.loop, self.pid)

    def __del__(self) -> None:  # the owning thread ended, or the loop was replaced
        self.close()


class _Bridge:
    """Runs a coroutine to completion for a synchronous caller.

    ``execute`` on an async-only framework has to run a coroutine to completion.
    Doing that with ``asyncio.run`` opens -- and closes -- a fresh loop per call,
    and an async HTTP client is bound to the loop it first ran in: the agent's
    pooled connections then belong to a closed loop, and every second call fails
    with ``RuntimeError: Event loop is closed``. A loop that outlives the calls
    is what a pooled client needs.

    Each calling thread gets **its own** long-lived loop and drives it itself:

    * runs on different threads share nothing, so one agent's blocking tool
      cannot stall another agent, and a pool of worker threads cannot starve
      the runs its own tools start (a sync tool that calls ``execute`` on a
      sub-agent runs it on the tool's thread, not on a shared loop);
    * ``SystemExit`` or ``KeyboardInterrupt`` raised by a run reaches the caller
      of that run and nobody else;
    * the coroutine runs in a copy of the caller's ``contextvars`` context, so
      an active OpenTelemetry span still reaches the framework;
    * there is no cross-thread wait that a dead loop could leave hanging.

    A loop is closed when its thread ends and at interpreter exit, and replaced
    in a forked child (a loop inherited through ``fork`` shares the parent's
    selector and is never used again).
    """

    def __init__(self) -> None:
        self._local = threading.local()
        self._all: weakref.WeakSet[_ThreadLoop] = weakref.WeakSet()
        self._lock = threading.Lock()
        atexit.register(self.shutdown)
        if hasattr(os, "register_at_fork"):
            os.register_at_fork(after_in_child=self._after_fork)

    def _mine(self) -> _ThreadLoop:
        mine: _ThreadLoop | None = getattr(self._local, "loop", None)
        if mine is None or not mine.usable():
            if mine is not None:
                mine.close()
            mine = _ThreadLoop()
            self._local.loop = mine
            with self._lock:
                self._all.add(mine)
        return mine

    def owns(self, loop: asyncio.AbstractEventLoop) -> bool:
        """Is ``loop`` this thread's bridge loop (i.e. are we inside our own run)?"""
        mine: _ThreadLoop | None = getattr(self._local, "loop", None)
        return mine is not None and mine.loop is loop

    def run(self, coro: Any, timeout: float | None = None) -> Any:
        """Run ``coro`` on this thread's loop and return its result."""
        mine = self._mine()
        loop = mine.loop
        main = loop.create_task(coro if timeout is None else _run_bounded(coro, timeout, sync=True))
        try:
            return loop.run_until_complete(main)
        except _RunTimeout as exc:
            if exc.stuck:
                self._retire(mine)
            raise
        except BaseException:
            # KeyboardInterrupt on this thread, or SystemExit raised by the run:
            # stop the run too, or it keeps calling the model for an answer
            # nobody is waiting for -- then let the exception reach this caller.
            if not main.done() and not self._unwind(loop, main):
                self._retire(mine)
            raise

    @staticmethod
    def _unwind(loop: asyncio.AbstractEventLoop, main: "asyncio.Task[Any]") -> bool:
        """Cancel ``main`` and drive the loop, for a bounded time, until it ends."""
        main.cancel()
        stop = loop.call_later(2 * CANCEL_GRACE_SECONDS, loop.stop)
        try:
            loop.run_until_complete(main)
        except BaseException:  # noqa: BLE001 - the original exception is what matters
            pass
        finally:
            stop.cancel()
        return main.done()

    def _retire(self, mine: _ThreadLoop) -> None:
        """Close a loop holding a run that will not stop, so it cannot go on."""
        if getattr(self._local, "loop", None) is mine:
            del self._local.loop
        mine.close()

    def run_nested(self, coro: Any, timeout: float | None = None) -> Any:
        """Run ``coro`` for a sync caller that is standing on this thread's loop."""
        mine = self._mine()
        if mine.nested is None:
            mine.nested = _NestedRunner()
        return mine.nested.run(coro, timeout)

    def shutdown(self) -> None:
        """Close every idle loop. Safe to call more than once."""
        with self._lock:
            loops = list(self._all)
        for mine in loops:
            mine.close()

    def _after_fork(self) -> None:
        # Only the forking thread exists in the child; every loop is the
        # parent's. Drop them without disturbing the selector they share.
        self._lock = threading.Lock()
        loops, self._all = list(self._all), weakref.WeakSet()
        for mine in loops:
            mine.nested = None
            _discard_inherited(mine.loop)
        self._local = threading.local()


#: Runs sync ``execute`` calls on async frameworks, one loop per calling thread.
_BRIDGE = _Bridge()


def _run_coro(coro: Any, source: Any = None, timeout: float | None = None) -> Any:
    try:
        running = asyncio.get_running_loop()
    except RuntimeError:
        running = None
    if running is None:
        return _BRIDGE.run(coro, timeout)
    if _BRIDGE.owns(running):
        # A sync tool the framework called inline, inside a run this thread is
        # driving, started another sync run. The loop underneath is busy with
        # the outer run, so the inner one goes to this thread's helper.
        return _BRIDGE.run_nested(coro, timeout)
    coro.close()
    # Close the framework's own coroutine/async generator too. It was created
    # by calling the run method and is now never awaited; without this Python
    # emits a spurious "coroutine was never awaited" RuntimeWarning that
    # points at the framework rather than at the real problem below.
    _close_unawaited(source)
    raise AdapterError(
        "Cannot synchronously run an async agent from inside a running event "
        "loop. Use `await agent.aexecute(...)` (the async twin of execute, "
        "with identical governance), or call the framework's native async API "
        "directly. Offloading execute() to a worker thread also works but "
        "drops contextvars set after the hop, so prefer aexecute()."
    )


def _close_unawaited(value: Any) -> None:
    """Release a coroutine that will now never be awaited.

    A coroutine must be closed explicitly or Python emits "coroutine was never
    awaited", pointing at the framework's run method rather than at the real
    problem (a sync call from inside a running loop).

    An **async generator has no synchronous ``close()``** -- only ``aclose()``,
    itself a coroutine that cannot be awaited from here. That is deliberately
    fine: one reaching this path has never been started, because
    :func:`_resolve_result` raises before iterating it, so it holds no suspended
    frame and needs no finalization. Scheduling an ``aclose()`` task into a loop
    that is about to unwind would trade a warning we do not have for a
    "Task was destroyed but it is pending" that we would. Asserted by
    ``test_execute_in_a_loop_does_not_leak_an_async_generator``.
    """
    if value is None:
        return
    if inspect.iscoroutine(value) and value.cr_frame is not None:
        # A wrapper coroutine that was never started still holds the coroutine
        # it was going to await as an argument; closing only the wrapper leaves
        # that one to be collected unawaited, and the warning names the
        # framework's run method.
        for held in list(value.cr_frame.f_locals.values()):
            if inspect.iscoroutine(held):
                _close_unawaited(held)
    close = getattr(value, "close", None)
    if callable(close):
        try:
            close()
        except Exception:  # pragma: no cover - close() should not raise
            pass


class GovernedEnvelope(dict):  # noqa: UP006 - a dict subclass, deliberately untyped
    """The ``{"result": <payload>}`` wrapper `execute` puts around a non-dict.

    A plain ``dict`` in every respect that matters -- equality, ``isinstance``,
    JSON encoding, key access -- but *identifiable*, which a plain dict is not.
    Whether ``{"result": [...]}`` is a wrapper or a genuine one-field answer
    cannot be decided from its shape: both readings occur, and guessing wrongly
    either deletes the answer's only column or leaves the envelope in front of
    it. Since this wrapper is our own construct, it says so, and
    `extract_output_payload` stops guessing.

    The marker is an attribute rather than a key, so the mapping a caller sees
    is unchanged; extraction duck-types it, so nothing imports this module.
    """

    __adapt_governed_envelope__ = True

    def __init__(self, *, result: Any) -> None:
        super().__init__(result=result)


class GovernedAdapter(BaseAdapter):
    """Base adapter that wraps a framework agent with ADAPT-Agent governance.

    Subclasses customise behaviour by overriding the class attributes below and,
    where a framework needs special handling, the :meth:`_resolve_runner`,
    :meth:`_prepare_input` and :meth:`_call_runner` hooks.

    Class attributes:
        framework_name: Human-readable framework name (used by
            :meth:`get_framework_name` and default ``agent_id``).
        run_method_names: Method names to look for on the wrapped object, in
            priority order. The first callable match becomes the runner. If none
            match and the object itself is callable, the object is used directly.
        operation: Trace operation label recorded by the observer.

    Args:
        config: Optional adapter configuration dictionary.
        firewall: Optional :class:`Firewall` used to screen inputs/outputs.
        defense: Optional :class:`AdversarialDefense` used on inputs.
        policy_enforcer: Optional :class:`PolicyEnforcer` evaluated against the
            extracted agent state before execution.
        observer: Optional :class:`AgentObserver` used to trace executions.
        middleware: Optional :class:`Middleware` pipeline applied to the input
            payload (pre) and the result payload (post).
        agent_id: Stable identifier used in traces and policy checks. Defaults to
            ``"<framework>-agent"``.
        block_on_violation: When ``True`` (default), a firewall/defense hit or a
            ``block`` policy action raises :class:`SecurityBlockedError`. When
            ``False`` the execution proceeds but threats are still recorded.
        tool_policy: Optional :class:`~adapt_agent.core.governance.ToolPolicy`
            carried on :attr:`gate`. The outer adapter never sees an individual
            tool call -- it governs the run's boundary, and by the time it
            screens the result every tool has already run -- so this does
            nothing on its own. It exists so one adapter object can configure
            both the boundary and a native tool-call binding built from its
            gate (``adapter.gate.check_tool_call(...)``).
        max_payload_chars: Per-payload text budget for screening; see
            :class:`~adapt_agent.core.governance.GovernanceGate`.
        max_scan_seconds: Wall-clock budget for scanning one payload; see
            :class:`~adapt_agent.core.governance.GovernanceGate`.
        trusted_roles: Message roles the adversarial defense does not analyse
            (``("system", "developer")``); see
            :class:`~adapt_agent.core.governance.GovernanceGate`. Only for
            messages the application itself writes.
        run_timeout: Seconds one run may take before it is cancelled with
            :class:`TimeoutError`. Applies wherever the framework call is
            awaited -- ``aexecute``, and ``execute`` on an async framework. A
            framework's own *blocking* run method cannot be interrupted from
            outside, so ``execute`` on a synchronous entry point is not timed.
            ``None`` (default) sets no limit.
    """

    framework_name: str = "Governed"
    run_method_names: tuple[str, ...] = ("invoke",)
    #: Run methods preferred by :meth:`_GovernedAgent.aexecute`, async-native
    #: first. A framework exposing both styles (LangGraph ``ainvoke``/``invoke``,
    #: CrewAI ``kickoff_async``/``kickoff``, Pydantic AI ``run``/``run_sync``)
    #: must be driven by the async one there, or ``aexecute`` blocks the very
    #: event loop it exists to cooperate with. Empty falls back to
    #: :attr:`run_method_names`.
    async_run_method_names: tuple[str, ...] = ()
    operation: str = "invoke"

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        *,
        firewall: Firewall | None = None,
        defense: AdversarialDefense | None = None,
        policy_enforcer: PolicyEnforcer | None = None,
        observer: AgentObserver | None = None,
        middleware: Middleware | None = None,
        agent_id: str | None = None,
        block_on_violation: bool = True,
        tool_policy: ToolPolicy | None = None,
        max_payload_chars: int | None = DEFAULT_MAX_PAYLOAD_CHARS,
        run_timeout: float | None = None,
        max_scan_seconds: float | None = DEFAULT_MAX_SCAN_SECONDS,
        trusted_roles: Iterable[str] = (),
    ):
        super().__init__(config)
        if isinstance(trusted_roles, str):
            raise TypeError("trusted_roles must be a collection of role names, not a str")
        self.max_scan_seconds = max_scan_seconds
        self.trusted_roles = tuple(trusted_roles or ())
        if run_timeout is not None and (
            isinstance(run_timeout, bool)
            or not isinstance(run_timeout, (int, float))
            or run_timeout <= 0
        ):
            raise ValueError("run_timeout must be a positive number of seconds or None")
        self.run_timeout = run_timeout
        self.firewall = firewall
        self.defense = defense
        self.policy_enforcer = policy_enforcer
        self.observer = observer
        self.middleware = middleware
        self.agent_id = agent_id or f"{self.framework_name.lower().replace(' ', '-')}-agent"
        self.block_on_violation = block_on_violation
        self.tool_policy = tool_policy
        self.max_payload_chars = max_payload_chars
        # Built once now for its validation: a bad option should fail at
        # construction, not on the first request.
        self.gate  # noqa: B018

    # -- framework-specific hooks ---------------------------------------------

    def _resolve_runner(self, agent: Any) -> Runner | None:
        """Return a callable that runs ``agent`` given prepared input, or ``None``.

        The default looks for the first callable attribute named in
        :attr:`run_method_names`, then falls back to the object itself if it is
        callable. Subclasses may override to support runner/agent frameworks.
        """
        for name in self.run_method_names:
            candidate = getattr(agent, name, None)
            if callable(candidate):
                return cast(Runner, candidate)
        if callable(agent):
            return cast(Runner, agent)
        return None

    def _resolve_async_runner(self, agent: Any) -> Runner | None:
        """Return the runner :meth:`aexecute` should use, preferring async.

        Falls back to :meth:`_resolve_runner` when the adapter declares no
        async-specific methods or the object exposes none of them -- a purely
        synchronous framework is still callable from ``aexecute``.
        """
        for name in self.async_run_method_names:
            candidate = getattr(agent, name, None)
            if callable(candidate):
                return cast(Runner, candidate)
        return self._resolve_runner(agent)

    def _prepare_input(self, payload: Any) -> Any:
        """Transform the (post-middleware) payload into the runner's argument.

        The default passes the payload through unchanged (state-dict frameworks
        such as LangGraph). Prompt-based frameworks override this to return a
        string via :func:`_extract_prompt`.

        ``payload`` is usually a dict, but not always: a run is resumed with a
        framework object (a LangGraph ``Command(resume=...)``, an OpenAI Agents
        ``RunState``), which reaches this hook unchanged after screening.
        """
        return payload

    def _call_runner(self, runner: Runner, payload: Any, **run_kwargs: Any) -> Any:
        """Invoke ``runner`` with the prepared input and return the raw result.

        ``run_kwargs`` are the extra keyword arguments the caller gave
        ``execute``/``aexecute`` -- a LangGraph ``config``, a Pydantic AI
        ``deps``, an OpenAI Agents ``session`` -- forwarded to the framework
        untouched. They configure the run; they are not screened as content.
        """
        return runner(self._prepare_input(payload), **run_kwargs)

    # -- BaseAdapter contract --------------------------------------------------

    def validate_agent(self, agent: Any) -> bool:
        """Return ``True`` if a runner can be resolved from ``agent``."""
        return self._resolve_runner(agent) is not None

    def wrap_agent(self, agent: Any) -> Agent:
        """Wrap a framework agent with ADAPT-Agent governance.

        Raises:
            AdapterError: If no runnable entry point can be resolved.
        """
        if not self.validate_agent(agent):
            # An adapter with no run_method_names wraps a *callable* by design
            # (Google ADK: a run needs session/user arguments, so there is no
            # zero-argument method to bind). Saying "expected one of ''" there
            # reads as a broken adapter rather than as the wrong argument.
            expected = (
                f"Expected one of {', '.join(self.run_method_names)!r} or a plain callable."
                if self.run_method_names
                else (
                    "This adapter takes a plain callable -- one you write that performs "
                    "the run and returns (or yields) its result -- because the framework's "
                    "own entry point needs arguments the adapter cannot supply."
                )
            )
            raise AdapterError(
                f"{type(self).__name__}.wrap_agent could not find a runnable entry "
                f"point on the supplied {type(agent).__name__}. {expected} "
                f"See the adapter docstring for the object to wrap."
            )
        return _GovernedAgent(agent, self)

    def extract_state(self, agent: Any) -> AgentState:
        """Extract a normalized :class:`AgentState` from a state payload or agent.

        Accepts either a state mapping (e.g. ``{"messages": [...], ...}``) or a
        stateful object exposing ``get_state``. Extraction is best-effort and
        always returns a well-formed :class:`AgentState`.
        """
        raw: Any = agent
        get_state = getattr(agent, "get_state", None)
        if callable(get_state):
            try:
                snapshot = get_state(self.config.get("graph_config", {}))
                raw = getattr(snapshot, "values", snapshot)
            except Exception:
                raw = {}

        if not isinstance(raw, dict):
            raw = {}

        messages = raw.get("messages", [])
        if not isinstance(messages, list):
            messages = []

        context = {k: v for k, v in raw.items() if k != "messages"}

        state: AgentState = {"messages": messages, "context": context}
        if "trust_score" in raw and isinstance(raw["trust_score"], (int, float)):
            state["trust_score"] = float(raw["trust_score"])
        if "policy_violations" in raw and isinstance(raw["policy_violations"], list):
            state["policy_violations"] = raw["policy_violations"]
        return state

    def inject_middleware(self, agent: Any, middleware: Any) -> Any:
        """Attach a middleware pipeline and return a freshly wrapped agent."""
        if not isinstance(middleware, Middleware):
            raise AdapterError("inject_middleware expects an adapt_agent.core.Middleware instance.")
        self.middleware = middleware
        return self.wrap_agent(agent)

    def get_framework_name(self) -> str:
        """Return the human-readable framework name."""
        return self.framework_name

    # -- internal helpers shared with the wrapped agent ------------------------

    @property
    def gate(self) -> GovernanceGate:
        """A :class:`GovernanceGate` over this adapter's currently-set controls.

        Built per access rather than cached, so reassigning ``adapter.firewall``
        (or any other control) after construction takes effect immediately.
        """
        gate = GovernanceGate(
            firewall=self.firewall,
            defense=self.defense,
            policy_enforcer=self.policy_enforcer,
            block_on_violation=self.block_on_violation,
            agent_id=self.agent_id,
            tool_policy=self.tool_policy,
            max_payload_chars=self.max_payload_chars,
            max_scan_seconds=self.max_scan_seconds,
            trusted_roles=self.trusted_roles,
        )
        # The detector's advisories (findings below its `min_confidence`,
        # which never block) go to the observer, when there is one.
        return gate_view(gate, observer=self.observer)

    def _screen_input(self, payload: Any) -> list[str]:
        """Run firewall + adversarial defense over a payload, returning threats."""
        return self.gate.scan_input(payload)

    def _run_content(self, run_kwargs: Mapping[str, Any]) -> list[Any]:
        """Run keyword arguments that are *content* -- what the model will read.

        Run kwargs are configuration and are not screened, with the exceptions
        an adapter names here (a Pydantic AI ``message_history``). They are
        screened as input before the framework is called: inline by
        ``execute``, in a worker thread by ``aexecute``.
        """
        return []

    def _screen_run_content(self, run_kwargs: Mapping[str, Any]) -> None:
        for content in self._run_content(run_kwargs):
            threats = self._screen_input(content)
            if threats and self.block_on_violation:
                raise SecurityBlockedError("Input blocked by security controls", threats)

    def _screen_output(self, payload: Any) -> list[str]:
        """Run firewall over an output payload, returning threats."""
        return self.gate.scan_output(payload)

    def _output_view(self, result: Any, input_data: Any = None) -> Any:
        """What output screening should read of ``result``: what the run *produced*.

        A framework's result object usually carries more than the answer -- the
        agent's own instructions, the caller's run context, the input it was
        given. None of that is output, and screening it makes an output rule
        fire on the application's own configuration: a rule protecting a secret
        that the system prompt mentions then blocks every run, whatever the
        model said.

        The default screens the whole result. An adapter whose framework returns
        such an object overrides this to return the final output and everything
        the run generated. An override must fail closed: when it does not
        recognise the result, it returns it whole.
        """
        return result


class _GovernedAgent:
    """A framework agent wrapped with ADAPT-Agent governance.

    Implements the :class:`~adapt_agent.core.types.Agent` protocol (``execute``
    and ``get_state``).
    """

    def __init__(self, agent: Any, adapter: GovernedAdapter):
        self._agent = agent
        self._adapter = adapter
        # ``wrap_agent`` validates the agent first, so a runner always resolves.
        self._runner: Runner = cast(Runner, adapter._resolve_runner(agent))
        # Resolved separately so `aexecute` uses the framework's async entry
        # point where one exists, rather than blocking on its sync twin.
        self._arunner: Runner = cast(Runner, adapter._resolve_async_runner(agent))
        self._last_state: AgentState = {"messages": [], "context": {}}

    def execute(self, input_data: Any, **run_kwargs: Any) -> dict[str, Any]:
        """Run the wrapped agent with governance applied, synchronously.

        Order of operations: input screening -> policy check -> pre-middleware
        (and re-screening of what it changed) -> traced run -> post-middleware
        -> output screening.

        ``input_data`` is normally a state dict. A framework object -- the
        ``Command(resume=...)`` that resumes a LangGraph run, an OpenAI Agents
        ``RunState`` -- is screened like any payload and handed to the adapter
        unchanged. Pre-middleware works on dicts and cannot run on it, so a
        configured pre-middleware makes such an input an :class:`AdapterError`
        rather than a silently skipped stage.

        Extra keyword arguments are forwarded to the framework's run method
        unchanged, which is how run-scoped configuration reaches it: a
        LangGraph ``config={"configurable": {"thread_id": ...}}``, a Pydantic
        AI ``deps=``/``message_history=``, an OpenAI Agents ``session=``. They
        are configuration, not content, and are not screened.

        An async-native framework is driven by running its coroutine to
        completion, which is impossible from inside a running event loop. In an
        async application use :meth:`aexecute` instead -- it applies exactly the
        same governance, and is the preferred entry point for any async-native
        framework. From synchronous code the coroutine runs on an event loop
        that the calling thread keeps for its lifetime, so an agent's pooled
        async client keeps working from one call to the next *on that thread*.
        A sync tool that calls ``execute`` on another governed agent is served
        too, whether the framework runs it in a worker thread or inline.

        Raises:
            SecurityBlockedError: If a control blocks the input/output (and
                ``block_on_violation`` is enabled).
            AdapterError: If the framework is async and an event loop is already
                running on this thread.
            TimeoutError: If the adapter has a ``run_timeout`` and an awaited
                run exceeds it.
        """
        trace_id, payload = self._before(input_data)
        try:
            self._adapter._screen_run_content(run_kwargs)
            raw = self._adapter._call_runner(self._runner, payload, **run_kwargs)
            result = _resolve_result(raw, self._adapter.run_timeout)
        except BaseException as exc:  # close the span on KeyboardInterrupt too
            self._trace_error(trace_id, exc)
            raise
        return self._after(trace_id, result, input_data=payload)

    async def aexecute(self, input_data: Any, **run_kwargs: Any) -> dict[str, Any]:
        """Run the wrapped agent with governance applied, asynchronously.

        The async twin of :meth:`execute`, and the right entry point for an
        async application: the framework is awaited in the caller's own event
        loop, so concurrent requests stay concurrent and ``contextvars`` -- the
        mechanism OpenTelemetry uses to propagate the active span -- survive the
        call. Running :meth:`execute` in a worker thread preserves neither.

        Every governance stage is identical to :meth:`execute`; only the
        framework call itself is awaited rather than blocked on. A *synchronous*
        framework works here too (nothing to await is simply passed through), so
        an async app can use this entry point uniformly.

        The firewall and detector scans are CPU work, and a large payload takes
        long enough to matter: they run in a worker thread, so one request's
        scan does not stall every other request on the loop. Policy, middleware
        and tracing stay on the loop, in the caller's context.

        Raises:
            SecurityBlockedError: If a control blocks the input/output (and
                ``block_on_violation`` is enabled).
            TimeoutError: If the adapter has a ``run_timeout`` and the run
                exceeds it.
        """
        trace_id, payload = await self._abefore(input_data)
        try:
            if self._adapter._run_content(run_kwargs):
                # A scan, like the others: off the loop.
                await asyncio.to_thread(self._adapter._screen_run_content, run_kwargs)
            timeout = self._adapter.run_timeout
            if timeout is None:
                result = await self._arun(payload, run_kwargs)
            else:
                result = await _run_bounded(self._arun(payload, run_kwargs), timeout)
        except BaseException as exc:
            # BaseException, not Exception: `asyncio.CancelledError` derives from
            # BaseException, so a cancelled request would otherwise leave the
            # observer span open forever.
            self._trace_error(trace_id, exc)
            raise
        return await self._aafter(trace_id, result, input_data=payload)

    async def _arun(self, payload: Any, run_kwargs: dict[str, Any]) -> Any:
        raw = await self._acall_runner(payload, **run_kwargs)
        return await _aresolve_result(raw)

    async def _acall_runner(self, payload: Any, **run_kwargs: Any) -> Any:
        """Invoke the async-preferred runner without blocking the caller's loop.

        A framework with no async entry point still reaches `aexecute` -- the
        resolver falls back to the sync runner so an async app can use one entry
        point uniformly. But calling it does the work *before* the first await,
        which blocks the whole loop: measured with a slow sync agent, a
        heartbeat task got zero ticks and three concurrent calls serialised
        (0.45s for 3 x 150ms). That defeats the concurrency this method exists
        for, and this docstring promises.

        A declared coroutine or async-generator function returns immediately, so
        it is called inline. Anything else goes to a worker thread --
        ``asyncio.to_thread`` propagates ``contextvars``, so an active
        OpenTelemetry span still reaches the framework. A runner that merely
        *returns* a coroutine (some adapters resolve one via a lambda) takes the
        thread hop too and pays only its cost, because it returns at once.
        """
        runner = self._arunner
        if inspect.iscoroutinefunction(runner) or inspect.isasyncgenfunction(runner):
            return self._adapter._call_runner(runner, payload, **run_kwargs)
        return await asyncio.to_thread(self._adapter._call_runner, runner, payload, **run_kwargs)

    # -- shared governance stages ---------------------------------------------
    # execute() and aexecute() differ only in how the framework result is
    # materialised; keeping the stages here means governance can never drift
    # between the two call styles.

    def _before(self, input_data: Any) -> tuple[str, Any]:
        """Stages 1-3: input screening, policy, pre-middleware. Opens the trace."""
        payload = _drive(self._input_stages(input_data), self._adapter._screen_input)
        return self._open_trace(), payload

    async def _abefore(self, input_data: Any) -> tuple[str, Any]:
        """:meth:`_before` with each scan run in a worker thread."""
        adapter = self._adapter
        stages = self._input_stages(input_data)
        if adapter.firewall is None and adapter.defense is None:
            payload = _drive(stages, adapter._screen_input)  # nothing to scan: no hop
        else:
            payload = await _adrive(stages, adapter._screen_input)
        return self._open_trace(), payload

    def _open_trace(self) -> str:
        """Stage 4 begins: open the span (the run itself is the caller's job)."""
        adapter = self._adapter
        trace_id = uuid.uuid4().hex
        if adapter.observer is not None:
            adapter.observer.start_trace(trace_id, adapter.agent_id, adapter.operation)
        return trace_id

    def _input_stages(self, input_data: Any) -> Generator[Any, list[str], Any]:
        """Stages 1-3 as a generator: yields a payload to scan, is sent its threats.

        Written once and driven two ways. ``execute`` scans inline; ``aexecute``
        scans in a worker thread, because a regex pass over a large payload on
        the event loop stalls every other request for as long as it takes.
        Everything else -- policy, middleware, refusal records -- runs in the
        caller's own thread and context either way, so the two entry points
        cannot drift apart. Returns the payload the agent should receive.
        """
        adapter = self._adapter
        middleware = adapter.middleware
        rewrites = middleware is not None and middleware.has_input_stages
        if rewrites and not isinstance(input_data, dict):
            # Refused before anything runs: skipping a configured stage would
            # be a control that is accepted and silently does nothing.
            raise AdapterError(
                f"{type(adapter).__name__} has pre-middleware configured, which "
                f"processes dict payloads, but execute() received a "
                f"{type(input_data).__name__}. Pass a dict, or run this input "
                f"through an adapter without pre-middleware."
            )

        # 1. Input screening.
        in_threats = yield input_data
        if in_threats and adapter.block_on_violation:
            self._refused(in_threats, stage="input")
            raise SecurityBlockedError("Input blocked by security controls", in_threats)

        # 2. Policy enforcement against the extracted state.
        #
        # Policy is evaluated *whatever* the blocking mode: `check_state` is what
        # records violations and fires warn/log handlers, so gating the call on
        # `block_on_violation` would turn the documented report-only rollout into
        # silence -- no auditing at all, rather than auditing without refusal.
        # Only the refusal itself is conditional.
        #
        # The state is evaluated but NOT committed to `_last_state` here. A
        # refused request must leave the wrapped agent exactly as it found it:
        # committing first meant `get_state()` returned the very payload policy
        # had just blocked, and an output block left the request's input there
        # as if it had been served. `_after` commits, on success only.
        if isinstance(input_data, dict):
            candidate_state = adapter.extract_state(input_data)
        else:
            candidate_state = self._foreign_state(input_data)
        blocking = adapter.gate.policy_violations(candidate_state)
        if blocking and adapter.block_on_violation:
            policy_threats = [f"policy:{v}" for v in blocking]
            self._refused(policy_threats, stage="policy")
            raise SecurityBlockedError("Input blocked by policy", policy_threats)

        # 3. Pre-middleware, then screening of whatever it changed. Stage 1
        # saw the caller's payload, not the one the agent will get: text a
        # middleware adds (retrieved context, a template, a rewritten prompt)
        # would otherwise reach the agent unscreened.
        payload = input_data
        if middleware is not None and rewrites:
            scanning = adapter.firewall is not None or adapter.defense is not None
            # Snapshot first: a middleware may mutate nested objects in place,
            # which the shallow copy `process_input` makes does not isolate.
            before = set(walk_texts(input_data).texts) if scanning else set()
            payload = middleware.process_input(input_data)
            if scanning:
                after = walk_texts(payload)
                if after.incomplete or not before.issuperset(after.texts):
                    rewritten_threats = yield payload
                    if rewritten_threats and adapter.block_on_violation:
                        self._refused(rewritten_threats, stage="middleware")
                        raise SecurityBlockedError(
                            "Input blocked by security controls after pre-middleware",
                            rewritten_threats,
                        )

        return payload

    def _foreign_state(self, input_data: Any) -> AgentState:
        """Best-effort state for policy when the input is not a dict.

        A resume object or other mapping may be something this adapter's
        ``extract_state`` does not understand. A failure there must not turn a
        resume into a crash, so it falls back to an empty state -- which policy
        then judges like any other.
        """
        try:
            if isinstance(input_data, Mapping):
                return self._adapter.extract_state(dict(input_data))
            return self._adapter.extract_state(input_data)
        except Exception:
            return {"messages": [], "context": {}}

    def _trace_error(self, trace_id: str, exc: BaseException) -> None:
        if self._adapter.observer is not None:
            _end_trace_error(self._adapter.observer, trace_id, exc)

    def _refused(self, threats: list[str], *, stage: str) -> None:
        """Tell the observer about a refusal made before any span was opened.

        An input or policy block happens before the run starts, so there is no
        span to close as failed -- without this the refusal, the very event
        monitoring exists to surface, leaves nothing in the observer at all.
        """
        adapter = self._adapter
        record_refusal(adapter.observer, adapter.agent_id, adapter.operation, threats, stage=stage)

    def _after(self, trace_id: str, result: Any, *, input_data: Any = None) -> dict[str, Any]:
        """Stages 5-6: post-middleware, output screening, then close the trace.

        The trace closes *last*, and as an error if either stage raises. Closing
        it first recorded a successful execution for a run the caller saw fail:
        an output block is exactly the event monitoring exists to surface, and
        the runner's own ``try`` no longer covers this method.

        ``input_data`` is the payload the run was given, for adapters whose
        result echoes it (see :meth:`GovernedAdapter._output_view`).
        """
        try:
            result = _drive(self._output_stages(result, input_data), self._adapter._screen_output)
        except BaseException as exc:  # CancelledError derives from BaseException
            self._trace_error(trace_id, exc)
            raise
        return self._finish(trace_id, result)

    async def _aafter(
        self, trace_id: str, result: Any, *, input_data: Any = None
    ) -> dict[str, Any]:
        """:meth:`_after` with the output scan run in a worker thread."""
        adapter = self._adapter
        stages = self._output_stages(result, input_data)
        try:
            if adapter.firewall is None:
                result = _drive(stages, adapter._screen_output)  # nothing to scan: no hop
            else:
                result = await _adrive(stages, adapter._screen_output)
        except BaseException as exc:
            self._trace_error(trace_id, exc)
            raise
        return self._finish(trace_id, result)

    def _output_stages(self, result: Any, input_data: Any) -> Generator[Any, list[str], Any]:
        """Stages 5-6 as a generator, driven like :meth:`_input_stages`."""
        adapter = self._adapter
        # 5. Post-middleware.
        if adapter.middleware is not None:
            wrapped = adapter.middleware.process_output({"result": result})
            result = wrapped["result"]

        # 6. Output screening, of what the run produced.
        try:
            view = adapter._output_view(result, input_data)
        except Exception:
            view = result  # an unreadable result is screened whole, never skipped
        out_threats = yield view
        if out_threats and adapter.block_on_violation:
            raise SecurityBlockedError("Output blocked by security controls", out_threats)
        return result

    def _finish(self, trace_id: str, result: Any) -> dict[str, Any]:
        adapter = self._adapter
        if adapter.observer is not None:
            adapter.observer.end_trace(trace_id, status="completed")

        # Track state from the actual returned payload. Non-dict framework
        # results (AgentRunResult, CrewOutput, ...) are wrapped in {"result": ...}
        # so get_state() reflects the latest execution rather than stale input.
        output_payload = result if isinstance(result, dict) else GovernedEnvelope(result=result)
        state = adapter.extract_state(output_payload)
        self._last_state = state
        _remember_state(self, state)
        return output_payload

    def get_state(self) -> AgentState:
        """Return the state of the most recent run *seen from here*.

        One wrapped agent may serve concurrent requests. Each run records its
        state against the context it finished in (the calling thread, or the
        asyncio task that awaited ``aexecute``), so a caller reads the state of
        its own run rather than whichever request happened to finish last. From
        a context that has run nothing, it is the last run to finish overall.
        """
        mine = _recalled_state(self)
        return self._last_state if mine is None else mine


#: Per-context record of each wrapped agent's last state. A ``ContextVar`` holds
#: an immutable mapping keyed by ``id(agent)``; the weak reference guards
#: against an id being reused after its agent is collected.
_RUN_STATES: contextvars.ContextVar[tuple[tuple[int, Any, AgentState], ...]] = (
    contextvars.ContextVar("adapt_agent_run_states", default=())
)
#: How many agents' states one context remembers.
_MAX_REMEMBERED = 32


def _remember_state(agent: Any, state: AgentState) -> None:
    key = id(agent)
    try:
        ref: Any = weakref.ref(agent)
    except TypeError:  # pragma: no cover - a subclass with __slots__
        return
    kept = tuple(entry for entry in _RUN_STATES.get() if entry[0] != key and entry[1]() is not None)
    _RUN_STATES.set((*kept[-(_MAX_REMEMBERED - 1) :], (key, ref, state)))


def _recalled_state(agent: Any) -> AgentState | None:
    key = id(agent)
    for entry_key, ref, state in _RUN_STATES.get():
        if entry_key == key and ref() is agent:
            return state
    return None


def _drive(stages: Generator[Any, list[str], Any], scan: Callable[[Any], list[str]]) -> Any:
    """Run governance ``stages`` to completion, scanning inline."""
    try:
        payload = next(stages)
        while True:
            payload = stages.send(scan(payload))
    except StopIteration as done:
        return done.value


async def _adrive(stages: Generator[Any, list[str], Any], scan: Callable[[Any], list[str]]) -> Any:
    """Run governance ``stages`` to completion, scanning in a worker thread."""
    try:
        payload = next(stages)
        while True:
            threats = await asyncio.to_thread(scan, payload)
            payload = stages.send(threats)
    except StopIteration as done:
        return done.value
    finally:
        stages.close()


__all__ = [
    "GovernedAdapter",
    "GovernedEnvelope",
    "_GovernedAgent",
    "_aresolve_result",
    "_extract_prompt",
    "_extract_texts",
]
