"""User hooks: your code at eight points in the run, always ahead of the gate.

Subclass :class:`Hooks` and override the methods you need, or pass plain
functions to its constructor::

    from adapt_agent.harness import Agent, Hooks

    class Redact(Hooks):
        def after_tool(self, ctx, call, value):
            if call.name == "lookup_customer":
                return {**value, "email": "[redacted]"}
            return None  # keep the value as it is

    agent = Agent(model=..., tools=[lookup_customer], hooks=[Redact()])

Each method may be a plain function or a coroutine function. Return ``None``
to leave things as they are, or a replacement:

========================  ==========================================  ================================
Hook                      Runs                                        A replacement is
========================  ==========================================  ================================
``before_model``          before each model call                      a ``ModelResponse`` used in
                                                                      place of calling the model
``after_model``           when each response arrives, before it is    a ``ModelResponse``
                          appended or acted on
``before_tool``           before a call's arguments are validated     the arguments to run with
                          and checked by the gate
``after_tool``            when a tool returns, before the gate        the value the model is shown
                          checks its result
========================  ==========================================  ================================

Two run once per run, around everything above:

========================  ==========================================  ================================
Hook                      Runs                                        A replacement is
========================  ==========================================  ================================
``before_run``            at the start of a run, before the gate's    the input to run with
                          input check
``after_run``             once the run has its result, after the      none: it only looks
                          gate's output check
========================  ==========================================  ================================

``before_run(ctx, input)`` is given a copy of the run's input (``ctx.messages``
is a copy of the history it carries on from), and what it returns is the input
the run uses: the gate's input check screens that, so a hook cannot get text
past it. ``after_run(ctx, result)`` is given a copy of the
:class:`~adapt_agent.harness.result.RunResult` as a stream's
:class:`~adapt_agent.harness.events.RunFinished` carries it, without what the
gate kept from view, once the output check has passed the answer. It sees
every run that returns a result, whatever its stop reason; a run that raises
(a blocked input or answer, a truncated turn, a hook's error, cancellation)
has no result, so it is not called. It must return ``None``: the result has
been screened, so it cannot be replaced. If it raises, the run ends with its
error: the caller gets the error, not the result, the trace ends in error and
a run log records an error. It is not bounded by ``max_seconds``, as the run
has finished; ``before_run`` is.

A run that pauses for a person (see :mod:`adapt_agent.harness.resume`) has
not finished, so ``after_run`` is not given its paused result; it is given the
final result once, when the resume that finishes the run returns it. A resume
carries on a run that has already started, so ``before_run`` is not called
again.

Two more wrap a call rather than replace what goes in or comes out:

=============================================  =================================================
Hook                                           Wraps
=============================================  =================================================
``around_model(ctx, request, call_next)``      the model call (after ``before_model``, before
                                               ``after_model``), retries and fallbacks included;
                                               returns a ``ModelResponse``
``around_tool(ctx, call, call_next)``          the tool itself (after the gate has checked the
                                               call, before ``after_tool``); returns the value
=============================================  =================================================

``call_next`` takes no arguments, so a wrapper can time, retry, cache or cut
short a call but cannot change what runs: what goes to the model and the
arguments the tool gets are fixed before the wrapper is called. In a plain
function ``call_next()`` returns the answer; in a coroutine function, await
it. A plain-function wrapper runs on a thread of its own while it waits. With
several :class:`Hooks`, the first given is the outermost.

What a wrapper returns goes on as if the call had returned it:
``around_model``'s response through the ``after_model`` hooks and the gate,
``around_tool``'s value through the ``after_tool`` hooks and the gate's result
check. A response a wrapper made up or kept from an earlier call is sent back
to the provider rebuilt from its fields, as one ``before_model`` supplies is.
The usage counted for the model call is that of the calls ``call_next`` made,
whatever the response says. An exception the tool raised that a wrapper lets
through is reported to the model as the tool's failure, as without a wrapper;
any other exception from a wrapper ends the run. A
:class:`~adapt_agent.exceptions.SecurityBlockedError` from the tool ends the
run even if a wrapper catches it.

**Matchers.** ``Hooks(tools="mcp__github__*")``, or a sequence of such globs,
runs that object's ``before_tool``, ``after_tool`` and ``around_tool`` only for
tools whose names match (case-sensitive, as :mod:`fnmatch` matches them). A
subclass can set ``tools`` as a class attribute instead. The model and run
hooks run for every call and every run either way.

**Hooks run before the gate's checks, never instead of them.** The gate checks
the arguments ``before_tool`` returned, because those are what will run, and
screens the value ``after_tool`` returned, because that is what the model will
see. A replacement response from ``after_model`` is what gets appended, and its
tool calls and final text go through the gate like any other. A block it
changed, however it changed it, goes back to the provider rebuilt from what
the hook left, never as the provider's own copy, and so does a text or tool-call
block in a response ``before_model`` supplies, which the provider did not
return for this call (its provider blocks, such as thinking, are kept as
given). So a hook can change what happens, but it cannot route anything
around the gate.

**Hooks are given copies.** The conversation, the request, the response and
the call a hook is given are its own copies, so changing one in place changes
nothing in the run: return a replacement instead. What a hook returns is
copied too, so an object it keeps cannot change the run later. (The value
``after_tool`` and ``around_tool`` are given is the tool's own, since only the
hooks and the result check see it. :attr:`HookContext.deps` is the one
exception: the run's dependencies are your own clients and connections, so
they are passed by reference.) So the history stays append-only: the
assistant message keeps
the call the model actually made, even when ``before_tool`` changed the
arguments that ran, and the trajectory records the arguments that ran.

With several :class:`Hooks`, they run in the order given and each sees the
previous one's result. The first ``before_model`` to return a response wins.

A hook that raises ends the run: hooks are your code, so a bug in one should
show up rather than be passed to the model as a tool error. Plain-function
hooks run on the event loop (all but the around-hooks), so keep them quick and
make a hook ``async`` if it does I/O.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import copy
import dataclasses
import fnmatch
import inspect
import threading
from collections.abc import Awaitable, Callable, Coroutine, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import CancelledError, Future
from typing import Any

from adapt_agent.core.messages import (
    Block,
    Message,
    ModelResponse,
    TextBlock,
    ToolSpec,
    ToolUseBlock,
)
from adapt_agent.optimization.providers import TokenUsage


@dataclasses.dataclass(frozen=True)
class HookContext:
    """Where the run is when a hook is called.

    Attributes:
        agent: The agent's name.
        run_id: The run's id, as in :attr:`RunResult.run_id
            <adapt_agent.harness.result.RunResult.run_id>` and the trace.
        turn: Model calls made so far in this run (the call about to be made
            has not been counted yet in ``before_model``).
        messages: The conversation so far, oldest first: a copy, since the
            history is append-only.
        deps: The ``deps=`` given to the run (``None`` if none were). Passed
            by reference, not copied: they are your own clients and
            connections, the one exception to hooks being given copies.
        usage: The tokens the run has spent so far, as its budget counts them
            (its sub-agents' included): a copy, so changing it changes nothing.
        cost_usd: What they cost so far, or ``None`` when a price is not known.
    """

    agent: str
    run_id: str
    turn: int
    messages: tuple[Message, ...]
    deps: Any = dataclasses.field(default=None, repr=False)
    usage: TokenUsage = dataclasses.field(default_factory=TokenUsage)
    cost_usd: float | None = None


@dataclasses.dataclass(frozen=True)
class ModelRequest:
    """The model call ``before_model`` is about to let through: a copy, so
    changing it changes nothing; return a response to answer in the model's place.

    Attributes:
        messages: The conversation as it will be sent.
        tools: The tools offered.
        system: The system prompt.
        settings: The other request settings (``effort``, ``model``, ...).
        purpose: ``"turn"`` for a turn of the run, or ``"summary"`` for the
            call a :class:`~adapt_agent.harness.context.Summarize` policy
            makes to have the conversation summarised.
    """

    messages: tuple[Message, ...]
    tools: tuple[ToolSpec, ...]
    system: str | None
    settings: Mapping[str, Any]
    purpose: str = "turn"


class Hooks:
    """Override any of the eight methods, or pass them as functions.

    Args:
        before_model: ``before_model(ctx, request) -> ModelResponse | None``.
        after_model: ``after_model(ctx, response) -> ModelResponse | None``.
        before_tool: ``before_tool(ctx, call) -> Mapping | None``: replacement
            arguments for the call.
        after_tool: ``after_tool(ctx, call, value) -> Any``: a replacement for
            the tool's return value (``None`` keeps it). ``call`` carries the
            arguments that ran.
        around_model: ``around_model(ctx, request, call_next) -> ModelResponse``:
            wraps the model call; ``call_next()`` makes it.
        around_tool: ``around_tool(ctx, call, call_next) -> Any``: wraps the
            tool; ``call_next()`` runs it and returns its value, which is what
            the wrapper usually returns. Whatever it returns, ``None``
            included, is the value.
        before_run: ``before_run(ctx, input) -> Any``: the input to run with
            instead (``None`` keeps it), before the gate's input check.
        after_run: ``after_run(ctx, result) -> None``: called with a copy of
            the run's result once the gate's output check has passed it.
        tools: A glob, or a sequence of globs, naming the tools this object's
            ``before_tool``, ``after_tool`` and ``around_tool`` run for
            (``"mcp__github__*"``). ``None`` (the default) means every tool.
    """

    #: The tools this object's tool hooks run for: a glob, a sequence of
    #: globs, or ``None`` for every tool. A subclass may set it here.
    tools: str | Sequence[str] | None = None

    def __init__(
        self,
        *,
        before_model: Callable[..., Any] | None = None,
        after_model: Callable[..., Any] | None = None,
        before_tool: Callable[..., Any] | None = None,
        after_tool: Callable[..., Any] | None = None,
        around_model: Callable[..., Any] | None = None,
        around_tool: Callable[..., Any] | None = None,
        before_run: Callable[..., Any] | None = None,
        after_run: Callable[..., Any] | None = None,
        tools: str | Sequence[str] | None = None,
    ):
        given = {
            "before_model": before_model,
            "after_model": after_model,
            "before_tool": before_tool,
            "after_tool": after_tool,
            "around_model": around_model,
            "around_tool": around_tool,
            "before_run": before_run,
            "after_run": after_run,
        }
        for label, fn in given.items():
            if fn is not None and not callable(fn):
                raise TypeError(f"{label} must be callable, not {type(fn).__name__}")
        self._fns = {label: fn for label, fn in given.items() if fn is not None}
        if tools is not None:
            # An instance attribute, so it stands in front of a subclass's own.
            self.tools = _patterns(tools)

    def __repr__(self) -> str:
        tools = _patterns(self.tools)
        shown = "" if tools is None else f"tools={list(tools)!r}"
        if type(self) is not Hooks:
            return f"{type(self).__name__}({shown})"
        return f"Hooks({', '.join([*self._fns, *([shown] if shown else [])])})"

    def handles(self, tool_name: str) -> bool:
        """Whether this object's tool hooks run for ``tool_name`` (see ``tools``)."""
        patterns = _patterns(self.tools)
        return patterns is None or any(fnmatch.fnmatchcase(tool_name, p) for p in patterns)

    def _fn(self, label: str) -> Callable[..., Any] | None:
        # ``getattr`` with a default: a subclass that never called
        # ``super().__init__()`` has no ``_fns``.
        return getattr(self, "_fns", {}).get(label)

    def before_model(self, ctx: HookContext, request: ModelRequest) -> Any:
        """Called before each model call. Return a ``ModelResponse`` to use it
        instead of calling the model."""
        fn = self._fn("before_model")
        return None if fn is None else fn(ctx, request)

    def after_model(self, ctx: HookContext, response: ModelResponse) -> Any:
        """Called with each response before the loop appends it or acts on it."""
        fn = self._fn("after_model")
        return None if fn is None else fn(ctx, response)

    def before_tool(self, ctx: HookContext, call: ToolUseBlock) -> Any:
        """Called before a call is validated and checked. Return the arguments
        to run with instead."""
        fn = self._fn("before_tool")
        return None if fn is None else fn(ctx, call)

    def after_tool(self, ctx: HookContext, call: ToolUseBlock, value: Any) -> Any:
        """Called with a tool's return value before the gate checks it."""
        fn = self._fn("after_tool")
        return None if fn is None else fn(ctx, call, value)

    def around_model(
        self, ctx: HookContext, request: ModelRequest, call_next: Callable[[], Any]
    ) -> Any:
        """Wraps the model call: ``call_next()`` makes it. Return the response."""
        fn = self._fn("around_model")
        return call_next() if fn is None else fn(ctx, request, call_next)

    def around_tool(
        self, ctx: HookContext, call: ToolUseBlock, call_next: Callable[[], Any]
    ) -> Any:
        """Wraps the tool, once the gate has checked the call: ``call_next()``
        runs it. Return the value."""
        fn = self._fn("around_tool")
        return call_next() if fn is None else fn(ctx, call, call_next)

    def before_run(self, ctx: HookContext, input: Any) -> Any:
        """Called at the start of a run, before the gate's input check. Return
        the input to run with instead."""
        fn = self._fn("before_run")
        return None if fn is None else fn(ctx, input)

    def after_run(self, ctx: HookContext, result: Any) -> Any:
        """Called with a copy of the run's result once the gate's output check
        has passed it. Return ``None``."""
        fn = self._fn("after_run")
        return None if fn is None else fn(ctx, result)


#: Where hooks run, in the order of a run.
POINTS = (
    "before_run",
    "before_model",
    "around_model",
    "after_model",
    "before_tool",
    "around_tool",
    "after_tool",
    "after_run",
)


def _patterns(value: Any) -> tuple[str, ...] | None:
    """A ``tools`` matcher as a tuple of globs, or ``None`` for every tool."""
    if value is None:
        return None
    if isinstance(value, str):
        value = (value,)
    try:
        patterns = tuple(value)
    except TypeError:
        raise TypeError(
            f"tools must be a glob or a sequence of globs, not {type(value).__name__}"
        ) from None
    if not all(isinstance(p, str) and p for p in patterns):
        raise TypeError("tools must be a glob or a sequence of globs (non-empty strings)")
    if not patterns:
        # An empty list would match nothing, so the hooks would never run.
        raise ValueError("tools must name at least one glob; leave it out for every tool")
    return patterns


def for_tool(hooks: tuple[Hooks, ...], tool_name: str) -> tuple[Hooks, ...]:
    """The hooks in ``hooks`` whose ``tools`` matcher takes ``tool_name``."""
    return tuple(hook for hook in hooks if hook.handles(tool_name))


def hooks_at(hooks: tuple[Hooks, ...], point: str) -> tuple[Hooks, ...]:
    """The hooks in ``hooks`` that do something at ``point``, one of :data:`POINTS`.

    The loop calls only these, so a point no hook uses costs nothing, not even
    the copies a hook is given.
    """
    return tuple(hook for hook in hooks if _acts_at(hook, point))


def _acts_at(hook: Hooks, point: str) -> bool:
    method = getattr(hook, point)
    overridden = getattr(method, "__func__", None) is not getattr(Hooks, point)
    return overridden or hook._fn(point) is not None


def as_hooks(value: Hooks | Iterable[Hooks] | None) -> tuple[Hooks, ...]:
    """Normalise the ``hooks=`` argument to a tuple, checking each entry."""
    if value is None:
        return ()
    items = (value,) if isinstance(value, Hooks) else tuple(value)
    for item in items:
        if not isinstance(item, Hooks):
            raise TypeError(
                f"hooks must be Hooks instances (subclass Hooks or use Hooks(before_tool=...)), "
                f"not {type(item).__name__}"
            )
        _patterns(item.tools)  # a subclass's own matcher is checked here
    return items


async def _result(value: Any) -> Any:
    return await value if inspect.isawaitable(value) else value


async def run_before_run(hooks: tuple[Hooks, ...], ctx: HookContext, input_data: Any) -> Any:
    """The input the ``before_run`` hooks settle on.

    Each hook is given its own copy of the input so far, and what it returns
    is copied too, so neither the caller's object nor one a hook keeps can
    change the run.
    """
    for hook in hooks:
        answer = await _result(hook.before_run(ctx, copy.deepcopy(input_data)))
        if answer is not None:
            input_data = copy.deepcopy(answer)
    return input_data


async def run_after_run(hooks: tuple[Hooks, ...], ctx: HookContext, result: Any) -> None:
    """Call each ``after_run`` hook with its own copy of ``result``.

    A hook must return ``None``: the result has been screened, so it cannot be
    replaced.
    """
    for hook in hooks:
        answer = await _result(hook.after_run(ctx, copy.deepcopy(result)))
        if answer is not None:
            raise TypeError(
                f"{hook!r}.after_run must return None, not {type(answer).__name__}: the gate "
                "has screened the result, so a hook cannot replace it"
            )


async def run_before_model(
    hooks: tuple[Hooks, ...], ctx: HookContext, request: ModelRequest
) -> ModelResponse | None:
    """The first response a ``before_model`` hook returns, or ``None``.

    Each hook is given its own copy of ``request``.
    """
    for hook in hooks:
        answer = await _result(hook.before_model(ctx, copy.deepcopy(request)))
        if answer is None:
            continue
        if not isinstance(answer, ModelResponse):
            raise TypeError(
                f"{hook!r}.before_model must return a ModelResponse or None, "
                f"not {type(answer).__name__}"
            )
        # Not the provider's answer to this call, so no payload in it is the
        # provider's own: its text and tool-call blocks are rebuilt from their
        # fields, which are what the gate checks.
        return _settled(answer, copy.deepcopy(answer), returned=())
    return None


async def run_after_model(
    hooks: tuple[Hooks, ...], ctx: HookContext, response: ModelResponse
) -> ModelResponse:
    """``response`` after every ``after_model`` hook has had its say.

    Each hook is given its own copy of the response so far.
    """
    original = response
    # The provider's own blocks as they came, copied: its payloads are mutable,
    # and a hook may have kept a reference to one some other way.
    returned = [copy.deepcopy(block) for block in _native(original.content)]
    for hook in hooks:
        answer = await _result(hook.after_model(ctx, copy.deepcopy(response)))
        if answer is None:
            continue
        if not isinstance(answer, ModelResponse):
            raise TypeError(
                f"{hook!r}.after_model must return a ModelResponse or None, "
                f"not {type(answer).__name__}"
            )
        response = copy.deepcopy(answer)
    return _settled(original, response, returned)


def _native(content: Iterable[Block]) -> Iterator[TextBlock | ToolUseBlock]:
    """The text and tool-call blocks in ``content`` that carry a payload."""
    for block in content:
        if isinstance(block, (TextBlock, ToolUseBlock)) and block.raw is not None:
            yield block


def _differs(was: Block, block: Block) -> bool:
    """Whether ``block`` no longer says what ``was`` said, payload included
    (block equality leaves ``raw`` out)."""
    return was != block or getattr(was, "raw", None) != getattr(block, "raw", None)


def _settled(
    original: ModelResponse, response: ModelResponse, returned: Sequence[Block]
) -> ModelResponse:
    """A hook's replacement for ``original``, made safe to append.

    A provider is sent a block's ``raw`` back verbatim, so a text or tool-call
    block keeps its payload only while it is exactly one the provider returned
    (``returned``, as it was before the hooks ran), payload and all. Any other
    -- changed with :func:`dataclasses.replace`, copied and then changed,
    edited in place, or given a payload by a hook -- is rebuilt from its
    fields, which are what the gate checks: otherwise the gate would screen one
    thing while the model read another. The call was made and billed whatever
    a hook returns, so a replacement that reports no usage keeps the provider's.
    """
    content: list[Block] = []
    changed = response is not original
    for block in response.content:
        if isinstance(block, (TextBlock, ToolUseBlock)) and block.raw is not None:
            if all(_differs(was, block) for was in returned):
                block = dataclasses.replace(block, raw=None)
                changed = True
        content.append(block)
    if not changed:
        return response
    usage = original.usage if response.usage is None else response.usage
    return dataclasses.replace(response, content=tuple(content), usage=usage)


async def run_before_tool(
    hooks: tuple[Hooks, ...], ctx: HookContext, call: ToolUseBlock
) -> ToolUseBlock:
    """``call`` with the arguments the ``before_tool`` hooks settled on.

    The id and name never change, so the result still answers the call the
    model made. Each hook whose ``tools`` matcher takes the call's tool is
    given its own copy of the call.
    """
    for hook in for_tool(hooks, call.name):
        answer = await _result(hook.before_tool(ctx, copy.deepcopy(call)))
        if answer is None:
            continue
        if not isinstance(answer, Mapping):
            raise TypeError(
                f"{hook!r}.before_tool must return the arguments as a mapping, or None, "
                f"not {type(answer).__name__}"
            )
        call = dataclasses.replace(call, arguments=copy.deepcopy(dict(answer)), raw=None)
    return call


async def run_after_tool(
    hooks: tuple[Hooks, ...], ctx: HookContext, call: ToolUseBlock, value: Any
) -> Any:
    """``value`` after every ``after_tool`` hook has had its say.

    Each hook whose ``tools`` matcher takes the call's tool is given its own
    copy of the call.
    """
    for hook in for_tool(hooks, call.name):
        answer = await _result(hook.after_tool(ctx, copy.deepcopy(call), value))
        if answer is not None:
            value = answer
    return value


# -- around-hooks --------------------------------------------------------------------


async def run_around_model(
    hooks: tuple[Hooks, ...],
    ctx: HookContext,
    request: ModelRequest,
    call_model: Callable[[], Awaitable[ModelResponse]],
) -> ModelResponse:
    """The response the ``around_model`` hooks settle on, the first given outermost.

    ``call_model`` makes the model call (with its retries and fallbacks); the
    innermost wrapper's ``call_next`` calls it. Each wrapper is given its own
    copy of ``request`` and of each response ``call_next`` returns, and what
    it returns is copied in turn.

    The response that comes out is made safe to append, as a hook's
    replacement is (see :func:`_settled`): a text or tool-call block keeps its
    payload only while it is exactly one the provider returned to a call made
    here, so a response kept from an earlier call or made up goes back rebuilt
    from its fields. Its usage is that of the calls made here, whatever it
    says, so a cached answer costs nothing and a retried call is counted twice.
    """
    made: list[ModelResponse] = []

    async def model() -> ModelResponse:
        response = await call_model()
        made.append(response)
        return response

    async def layer(index: int) -> ModelResponse:
        if index == len(hooks):
            return await model()
        hook = hooks[index]

        async def inner() -> ModelResponse:
            return copy.deepcopy(await layer(index + 1))

        answer = await _wrapped(hook, "around_model", (ctx, copy.deepcopy(request)), inner)
        if not isinstance(answer, ModelResponse):
            raise TypeError(
                f"{hook!r}.around_model must return a ModelResponse, not {type(answer).__name__}"
            )
        return copy.deepcopy(answer)

    response = await layer(0)
    returned = [block for call in made for block in _native(call.content)]
    return dataclasses.replace(_settled(response, response, returned), usage=_spent(made))


def _spent(made: Sequence[ModelResponse]) -> Any:
    """The usage of the calls in ``made``, or ``None`` when none reported any."""
    usages = [response.usage for response in made if response.usage is not None]
    if not usages:
        return None
    total = usages[0]
    for usage in usages[1:]:
        total = total.plus(usage)
    return total


async def run_around_tool(
    hooks: tuple[Hooks, ...],
    ctx: HookContext,
    call: ToolUseBlock,
    run_tool: Callable[[], Awaitable[Any]],
) -> Any:
    """The value the ``around_tool`` hooks settle on, the first given outermost.

    ``run_tool`` runs the tool with the arguments the gate passed; the
    innermost wrapper's ``call_next`` calls it. Each wrapper is given its own
    copy of ``call``. The value is passed on as it is, as ``after_tool``'s is.
    The caller filters ``hooks`` by their ``tools`` matchers.
    """

    async def layer(index: int) -> Any:
        if index == len(hooks):
            return await run_tool()

        async def inner() -> Any:
            return await layer(index + 1)

        return await _wrapped(hooks[index], "around_tool", (ctx, copy.deepcopy(call)), inner)

    return await layer(0)


def _implementation(hook: Hooks, point: str) -> Callable[..., Any]:
    """What runs at ``point``: a subclass's own method, or the function given
    to the constructor (so a coroutine function is recognised as one)."""
    method: Callable[..., Any] = getattr(hook, point)
    if getattr(method, "__func__", None) is getattr(Hooks, point):
        fn = hook._fn(point)
        if fn is not None:
            return fn
    return method


async def _wrapped(
    hook: Hooks, point: str, args: tuple[Any, ...], inner: Callable[[], Coroutine[Any, Any, Any]]
) -> Any:
    """Call ``hook``'s around-hook at ``point`` with ``args`` and a ``call_next``
    that runs ``inner``.

    A coroutine function runs on the event loop, and ``call_next()`` gives it
    an awaitable. A plain function has to wait for ``call_next()`` without
    awaiting, so it runs on a thread of its own (not the shared pool, where
    wrappers waiting on tools that need a thread could take every worker), and
    ``call_next()`` runs ``inner`` on the event loop and waits for it there. If
    the run gives up on the wrapper (its time limit), what ``call_next`` is
    running is cancelled.
    """
    loop = asyncio.get_running_loop()
    running: list[Future[Any]] = []
    lock = threading.Lock()
    finished = False

    def call_next() -> Any:
        try:
            here = asyncio.get_running_loop()
        except RuntimeError:
            here = None
        if here is loop:
            return inner()
        with lock:
            if finished:  # the run has stopped waiting for this wrapper
                raise CancelledError("the run no longer waits for this call")
            future: Future[Any] = asyncio.run_coroutine_threadsafe(inner(), loop)
            running.append(future)
        return future.result()

    fn = _implementation(hook, point)
    if inspect.iscoroutinefunction(fn):
        return await fn(*args, call_next)
    try:
        answer = await _on_own_thread(fn, *args, call_next)
    finally:
        with lock:
            finished = True
            for future in running:
                future.cancel()
    return await _result(answer)


async def _on_own_thread(fn: Callable[..., Any], *args: Any) -> Any:
    """``fn(*args)`` on a new thread, with the caller's context variables."""
    loop = asyncio.get_running_loop()
    done: asyncio.Future[Any] = loop.create_future()
    context = contextvars.copy_context()

    def settle(outcome: Callable[[], None]) -> None:
        if not done.done():  # not if the run has given up waiting
            outcome()

    def hand_back(outcome: Callable[[], None]) -> None:
        with contextlib.suppress(RuntimeError):  # the loop has closed: nobody is waiting
            loop.call_soon_threadsafe(settle, outcome)

    def target() -> None:
        try:
            value = context.run(fn, *args)
        except BaseException as exc:  # noqa: BLE001 - handed to the awaiting task
            error = exc
            hand_back(lambda: done.set_exception(error))
        else:
            hand_back(lambda: done.set_result(value))

    threading.Thread(target=target, name="adapt-around-hook", daemon=True).start()
    return await done


__all__ = ["HookContext", "Hooks", "ModelRequest", "as_hooks"]
