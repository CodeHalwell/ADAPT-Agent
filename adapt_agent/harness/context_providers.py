"""Context providers: code that gives an agent tools, text and settings for each run.

A context provider is an object an agent is given with
``Agent(context_providers=[...])``. It can do any of four things, each by
overriding one method of :class:`ContextProvider`:

* ``tools()``: tools the agent should have. They join the agent's own tools as
  the agent's own copies, when the agent is built, so the gate checks each
  call and screens each result like any other tool's, a
  :class:`~adapt_agent.core.governance.ToolPolicy` can deny them, and their
  descriptions are tunable as ``<name>.tool.<tool>.description``.
* ``before_run(ctx)``: text for this run's system prompt, given the run's
  :class:`~adapt_agent.harness.run_context.RunContext`. It is added the way
  the agent's ``instructions`` text is: once the gate's input check has passed
  it, at the end of the system prompt, after the instructions' text. A run
  that paused and is resumed calls it again for each resumed stretch, as it
  does the instructions, since the system prompt is built afresh.
* ``after_run(ctx, result)``: called with a copy of the run's
  :class:`~adapt_agent.harness.result.RunResult` once the gate's output check
  has passed the answer, without what the gate kept from view (as a stream's
  :class:`~adapt_agent.harness.events.RunFinished` carries it). A run that
  pauses has not ended: its paused result is not passed on, and the final
  result is, once, when the resume that finishes the run returns it.
* ``parameters(prefix)``: the provider's tunable settings, which
  :meth:`Agent.parameters <adapt_agent.harness.Agent.parameters>` lists under
  ``<name>.<provider>.*``.

::

    from adapt_agent.harness import Agent, ContextProvider

    class Account(ContextProvider):
        name = "account"

        def before_run(self, ctx):
            return f"The signed-in user is on the {ctx.deps.plan} plan."

    agent = Agent(model=..., context_providers=[Account()])

:class:`~adapt_agent.harness.memory.Memory` is the first provider the harness
ships.

**Untrusted text.** A provider whose text may hold content nobody vouched for
-- what an earlier run's model wrote, a web page -- sets ``untrusted = True``.
Its text still passes the gate's input check first, and then taints the run
from its start, under the provider's name (see
:mod:`~adapt_agent.harness.taint`). Such a provider's agent counts as one that
can read untrusted content when it runs as a sub-agent.

**Order and failures.** Providers run in the order given, ``before_run`` after
the agent's ``instructions`` and ``after_run`` before the ``after_run`` hooks.
Each method may be a plain function or a coroutine function; a plain one runs
on the event loop, so make it ``async`` if it does I/O. Failures fail closed:

* ``tools()`` that raises, or gives something that is not a tool, stops the
  agent being built;
* ``before_run`` that raises ends the run with its error, and text the gate
  blocks raises :class:`~adapt_agent.exceptions.SecurityBlockedError` whatever
  ``on_block`` says, since carrying on without it would be running a
  different agent. It counts against ``max_seconds``;
* ``after_run`` that raises, or returns anything but ``None``, ends the run
  with that error, as an ``after_run`` hook does: the caller gets the error,
  not the result. It sees only runs that return a result.

A provider is shared, not copied: an agent holds the provider it was given,
so tuning a provider's setting through one agent tunes it for every agent
that holds the same object. The tools are the agent's own copies.
"""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable, Collection, Iterable
from typing import TYPE_CHECKING, Any

from adapt_agent.harness.run_context import RunContext
from adapt_agent.harness.tools import Tool, as_tool

if TYPE_CHECKING:
    from adapt_agent.harness.result import RunResult
    from adapt_agent.optimization.parameters import Parameter

#: What a provider's name may be: it is one segment of a parameter name.
_NAME = re.compile(r"[A-Za-z0-9_-]+")

#: Names a provider cannot take: the agent's own parameters start ``<name>.`` with these.
RESERVED = frozenset(
    {
        "agent",
        "context",
        "few_shot",
        "max_turns",
        "model",
        "output_retries",
        "router",
        "skill",
        "skills",
        "system_prompt",
        "tool",
        "tools",
    }
)


class ContextProvider:
    """Tools, text and settings for an agent's runs; override what you need.

    Attributes:
        name: The provider's name: the middle of its parameter names
            (``<agent>.<name>.<setting>``) and the taint source its untrusted
            text is recorded under. Letters, digits, ``_`` and ``-``. Set it
            on the class or the instance.
        untrusted: Whether the text :meth:`before_run` returns may hold
            untrusted content. If so it taints the run, once the gate's input
            check has passed it.
    """

    name: str = ""
    untrusted: bool = False

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self.name!r})"

    def tools(self) -> Iterable[Tool | Callable[..., Any]]:
        """Tools to add to the agent's own, called once when the agent is built."""
        return ()

    def before_run(self, ctx: RunContext[Any]) -> str | None | Awaitable[str | None]:
        """Text to add to the end of this run's system prompt, or ``None``."""
        return None

    def after_run(self, ctx: RunContext[Any], result: RunResult) -> None | Awaitable[None]:
        """Called with a copy of a run's result once the gate has passed its answer."""
        return None

    def parameters(self, prefix: str) -> list[Parameter]:
        """The provider's tunable settings, each named ``f"{prefix}.<setting>"``
        and bound to the provider's own fields."""
        return []


def overrides(provider: ContextProvider, method: str) -> bool:
    """Whether ``provider`` does something in ``method``: the loop calls only
    those, so a provider costs nothing where it does nothing."""
    own = getattr(type(provider), method, None)
    return own is not getattr(ContextProvider, method) or method in vars(provider)


def as_providers(
    value: Iterable[ContextProvider] | ContextProvider | None, *, reserved: Collection[str] = ()
) -> tuple[ContextProvider, ...]:
    """Check ``Agent(context_providers=...)`` and return it as a tuple.

    Raises:
        TypeError: An entry is not a :class:`ContextProvider`.
        ValueError: A name is missing or malformed, two providers share one,
            or one names a parameter the agent already has (``reserved``).
    """
    if value is None:
        return ()
    items = (value,) if isinstance(value, ContextProvider) else tuple(value)
    names: set[str] = set()
    for item in items:
        check_provider(item, names, reserved)
        names.add(item.name)
    return items


def check_provider(item: Any, taken: Collection[str], reserved: Collection[str]) -> None:
    """Check one entry of ``Agent(context_providers=...)``, given the names
    the entries before it took; raises as :func:`as_providers` says."""
    if not isinstance(item, ContextProvider):
        raise TypeError(
            "context_providers must be ContextProvider instances (subclass ContextProvider), "
            f"not {type(item).__name__}"
        )
    name = item.name
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        raise ValueError(
            f"{type(item).__name__} needs a name of letters, digits, '_' and '-' (set name "
            f"on the class or the instance), not {name!r}"
        )
    if name in taken:
        raise ValueError(f"two context providers are named {name!r}")
    if name in RESERVED or name in reserved:
        raise ValueError(
            f"a context provider cannot be named {name!r}: the agent has parameters of its "
            "own under that name"
        )
    if not isinstance(item.untrusted, bool):
        raise TypeError(f"{item!r}.untrusted must be True or False")


def provider_tools(providers: Iterable[ContextProvider]) -> list[Tool]:
    """The tools ``providers`` give, in order, as tools (not yet copied).

    Raises:
        TypeError: A provider gave something that is neither a :class:`Tool`
            nor a plain function.
    """
    out: list[Tool] = []
    for provider in providers:
        for item in provider.tools() or ():
            if not isinstance(item, Tool) and (not callable(item) or isinstance(item, type)):
                raise TypeError(
                    f"{provider!r}.tools() must give Tool objects or functions, "
                    f"not {type(item).__name__}"
                )
            out.append(as_tool(item))
    return out


__all__ = ["RESERVED", "ContextProvider", "as_providers", "overrides", "provider_tools"]
