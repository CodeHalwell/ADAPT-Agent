"""The run's context: :class:`RunContext`, and the dependencies it carries.

Pass your own objects -- a database connection, an HTTP client, the user's
account -- as ``deps=`` when you run an agent, and a tool that declares a
parameter annotated :class:`RunContext` (under any name) is given them, with
where the run has got to::

    @dataclasses.dataclass
    class Deps:
        db: Database
        user_id: str

    @tool
    def recent_orders(ctx: RunContext[Deps], days: int = 7) -> list[dict]:
        \"\"\"The user's orders from the last few days.\"\"\"
        return ctx.deps.db.orders(ctx.deps.user_id, days=days)

    agent.run("What did I order last week?", deps=Deps(db, "u1"))

The parameter is left out of the tool's schema and its argument checks: the
model never sees it and cannot set it. Hooks find the same objects in
:attr:`HookContext.deps <adapt_agent.harness.hooks.HookContext.deps>`, and an
agent's ``instructions`` function is called with a :class:`RunContext` at the
start of each run.

**Dependencies are passed by reference.** They are your own clients and
connections, so the harness never copies them, which makes them the one
exception to "hooks are given copies". For the same reason they are never
recorded: they stay out of the transcript, :meth:`RunResult.to_record()
<adapt_agent.harness.result.RunResult.to_record>`, the events a stream yields,
a saved session, the state the gate's policy rules read and the trace.

A session's state reaches tools the same way, as :attr:`RunContext.state`:
see :class:`~adapt_agent.harness.session.Session`.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Generic, TypeVar, get_origin

from adapt_agent.optimization.providers import TokenUsage

#: The type of a run's ``deps``, for ``RunContext[Deps]``.
DepsT = TypeVar("DepsT")


@dataclasses.dataclass(frozen=True)
class RunContext(Generic[DepsT]):
    """Where a run is, and the dependencies it was given.

    A tool receives one in a parameter annotated ``RunContext`` (or
    ``RunContext[Deps]``), and an agent's ``instructions`` function is called
    with one. Each is made for that call: the usage is a copy, so changing it
    changes nothing in the run.

    Attributes:
        deps: The ``deps=`` given to the run (``None`` if none were), by
            reference. Left out of the ``repr``, since it may hold credentials.
        run_id: The run's id, as in :attr:`RunResult.run_id
            <adapt_agent.harness.result.RunResult.run_id>` and the trace.
        agent: The agent's name.
        turn: Model calls made so far in this run: ``0`` for the
            ``instructions``, and for a tool, the call that asked for it.
        usage: The tokens the run has used so far (a copy).
        cost_usd: What they cost so far, or ``None`` when no price is known
            for the model.
        state: The run's state, by reference, as ``deps`` are: in a
            :class:`~adapt_agent.harness.session.Session`'s run, a working
            copy of :attr:`Session.state
            <adapt_agent.harness.session.Session.state>`, which the session
            takes on when the run succeeds (and drops when it raises); outside
            a session, an empty dict that ends with the run. A sub-agent's run
            uses its parent's. A tool may read and write it, and the gate's
            checks that follow see what it wrote (``state["session_state"]``).
            Only what JSON holds: anything else ends the run with
            ``TypeError``. Left out of the ``repr``.
        dry_run: Whether this is a dry run, whose tools do not run (see
            :meth:`Agent.run <adapt_agent.harness.Agent.run>`), so the
            ``instructions`` and context providers can write nothing in one.
        approved: For a tool, whether this very call was approved: by the
            agent's approver (``approve=``), or by a person's decision on
            resume. ``False`` for a call nobody was asked about, and outside a
            tool.
    """

    deps: DepsT = dataclasses.field(repr=False)
    run_id: str
    agent: str
    turn: int
    usage: TokenUsage
    cost_usd: float | None
    state: dict[str, Any] = dataclasses.field(default_factory=dict, repr=False)
    dry_run: bool = False
    approved: bool = False


def is_run_context(annotation: Any) -> bool:
    """Whether a parameter's (resolved) annotation is ``RunContext`` or
    ``RunContext[...]``."""
    return annotation is RunContext or get_origin(annotation) is RunContext


__all__ = ["DepsT", "RunContext", "is_run_context"]
