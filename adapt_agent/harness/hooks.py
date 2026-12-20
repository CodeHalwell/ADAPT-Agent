"""User hooks: your code at four points in the loop, always ahead of the gate.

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
``after_tool`` is given is the tool's own, since only the hook and the result
check see it. :attr:`HookContext.deps` is the one exception: the run's
dependencies are your own clients and connections, so they are passed by
reference.) So the history stays append-only: the assistant message keeps
the call the model actually made, even when ``before_tool`` changed the
arguments that ran, and the trajectory records the arguments that ran.

With several :class:`Hooks`, they run in the order given and each sees the
previous one's result. The first ``before_model`` to return a response wins.

A hook that raises ends the run: hooks are your code, so a bug in one should
show up rather than be passed to the model as a tool error. Plain-function
hooks run on the event loop, so keep them quick and make a hook ``async`` if it
does I/O.
"""

from __future__ import annotations

import copy
import dataclasses
import inspect
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from typing import Any

from adapt_agent.core.messages import (
    Block,
    Message,
    ModelResponse,
    TextBlock,
    ToolSpec,
    ToolUseBlock,
)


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
    """

    agent: str
    run_id: str
    turn: int
    messages: tuple[Message, ...]
    deps: Any = dataclasses.field(default=None, repr=False)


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
    """Override any of the four methods, or pass them as functions.

    Args:
        before_model: ``before_model(ctx, request) -> ModelResponse | None``.
        after_model: ``after_model(ctx, response) -> ModelResponse | None``.
        before_tool: ``before_tool(ctx, call) -> Mapping | None``: replacement
            arguments for the call.
        after_tool: ``after_tool(ctx, call, value) -> Any``: a replacement for
            the tool's return value (``None`` keeps it). ``call`` carries the
            arguments that ran.
    """

    def __init__(
        self,
        *,
        before_model: Callable[..., Any] | None = None,
        after_model: Callable[..., Any] | None = None,
        before_tool: Callable[..., Any] | None = None,
        after_tool: Callable[..., Any] | None = None,
    ):
        given = {
            "before_model": before_model,
            "after_model": after_model,
            "before_tool": before_tool,
            "after_tool": after_tool,
        }
        for label, fn in given.items():
            if fn is not None and not callable(fn):
                raise TypeError(f"{label} must be callable, not {type(fn).__name__}")
        self._fns = {label: fn for label, fn in given.items() if fn is not None}

    def __repr__(self) -> str:
        if type(self) is not Hooks:
            return f"{type(self).__name__}()"
        return f"Hooks({', '.join(self._fns)})"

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


#: Where hooks run, in the order of a turn.
POINTS = ("before_model", "after_model", "before_tool", "after_tool")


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
    return items


async def _result(value: Any) -> Any:
    return await value if inspect.isawaitable(value) else value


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
    model made. Each hook is given its own copy of the call.
    """
    for hook in hooks:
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

    Each hook is given its own copy of the call.
    """
    for hook in hooks:
        answer = await _result(hook.after_tool(ctx, copy.deepcopy(call), value))
        if answer is not None:
            value = answer
    return value


__all__ = ["HookContext", "Hooks", "ModelRequest", "as_hooks"]
