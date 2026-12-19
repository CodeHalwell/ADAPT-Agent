"""Introspection for the ADAPT-Agent harness (:mod:`adapt_agent.harness`).

A harness :class:`~adapt_agent.harness.Agent` *declares* its tunable knobs in
:meth:`~adapt_agent.harness.Agent.parameters`, bound to its own fields, so
nothing has to be discovered: this introspector returns that list. That keeps
``OptimizableAgent.from_agent(agent)`` and ``describe()`` exact.

Duck-typed like the others: the agent class carries the marker attribute
``_adapt_harness_agent``, so this module never imports the harness (nothing in
``optimization`` depends on it).

Importing this module registers the introspector under the ``"adapt_harness"``
key.
"""

from __future__ import annotations

from typing import Any

from adapt_agent.optimization.introspection import register
from adapt_agent.optimization.parameters import Parameter


def _predicate(obj: Any) -> bool:
    return bool(getattr(type(obj), "_adapt_harness_agent", False)) and callable(
        getattr(obj, "parameters", None)
    )


def _introspect(obj: Any) -> list[Parameter]:
    params = obj.parameters()
    return [p for p in params if isinstance(p, Parameter)]


register("adapt_harness", _predicate, _introspect)

__all__: list[str] = []
