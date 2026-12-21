"""Introspection for the ADAPT-Agent harness (:mod:`adapt_agent.harness`).

A harness :class:`~adapt_agent.harness.Agent` *declares* its tunable knobs in
:meth:`~adapt_agent.harness.Agent.parameters`, bound to its own fields, so
nothing has to be discovered: this introspector returns that list. That keeps
``OptimizableAgent.from_agent(agent)`` and ``describe()`` exact.

A composition (:func:`~adapt_agent.harness.sequence` and the other runners) is
recognised the same way and tuned as one unit: its
:meth:`~adapt_agent.harness.Composition.parameters` are named by step
(``<agent>.system_prompt``) plus its own (``<name>.max_iterations``,
``<name>.transfer_to_<agent>.description``). Registered under a component name,
as in :class:`~adapt_agent.optimization.workflow.AgentWorkflow`, each is
prefixed with that name, as an agent's are (see
:func:`~adapt_agent.optimization.introspection.introspect`).

Duck-typed like the others: the agent and composition classes carry the
marker attributes ``_adapt_harness_agent`` and ``_adapt_harness_composition``,
so this module never imports the harness (nothing in ``optimization`` depends
on it).

Importing this module registers the introspector under the ``"adapt_harness"``
key.
"""

from __future__ import annotations

from typing import Any

from adapt_agent.optimization.introspection import register
from adapt_agent.optimization.parameters import Parameter

#: The class markers of a harness agent and of a composition of them.
_MARKERS = ("_adapt_harness_agent", "_adapt_harness_composition")


def _predicate(obj: Any) -> bool:
    kind = type(obj)
    return any(getattr(kind, marker, False) for marker in _MARKERS) and callable(
        getattr(obj, "parameters", None)
    )


def _introspect(obj: Any) -> list[Parameter]:
    params = obj.parameters()
    return [p for p in params if isinstance(p, Parameter)]


register("adapt_harness", _predicate, _introspect)

__all__: list[str] = []
