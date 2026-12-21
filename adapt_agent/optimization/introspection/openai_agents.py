"""Introspection for the OpenAI Agents SDK.

The `OpenAI Agents SDK <https://openai.github.io/openai-agents-python>`_ models an
agent as an ``Agent`` object carrying ``instructions`` (a system prompt, either a
string or a callable), a ``handoff_description`` (the text a routing agent reads
when deciding to delegate to this agent), a ``model`` (a string identifier or a
``Model`` object), ``model_settings`` (temperature / top_p / max_tokens), a list
of ``tools``, and a list of ``handoffs`` to other agents or ``Handoff`` wrappers.
The handoffs list is what makes an orchestrator route work between sub-agents, so
it is also the signal that distinguishes this framework from the other supported
ones.

This module turns a live ``Agent`` into tunable
:class:`~adapt_agent.optimization.parameters.Parameter` objects bound to the agent
in place, recursing into handed-off sub-agents so multi-agent topologies are fully
covered. A handoff entry may also be a ``Handoff`` *wrapper* (built with
``handoff(...)``) rather than a bare agent. The wrapper's ``tool_description`` --
the text the routing LLM actually reads -- is bound as a PROMPT, and the wrapped
agent is reached through the private weak reference the SDK keeps on it
(``Handoff._agent_ref``); an agent exposed to another as a *tool*
(``agent.as_tool()``) is reached the same way through
``FunctionTool._agent_instance``. Both are private attributes, so they are read
defensively: a missing attribute or a collected weak reference just means that
agent is not introspected. It never imports
``agents``; everything is duck-typed via ``getattr`` / ``hasattr`` so importing
this module is safe with nothing installed.
"""

from __future__ import annotations

from typing import Any

from adapt_agent.optimization.introspection import (
    bind_attr,
    bind_hyperparams,
    bind_text,
    named_components,
    register,
    slug,
    tool_subset_candidates,
)
from adapt_agent.optimization.parameters import Parameter, ParameterKind


def slugify(name: Any) -> str:
    """Slugify an agent name into a component identifier (fallback ``"agent"``)."""
    return slug(name) or "agent"


#: Other frameworks' markers: Microsoft Agent Framework, CrewAI and Google ADK, in that order.
_FOREIGN_MARKERS = ("chat_client", "kickoff", "sub_agents")


def predicate(obj: Any) -> bool:
    """Return ``True`` for an OpenAI Agents ``Agent``-shaped object.

    An ``Agent`` has ``instructions``, ``tools`` and -- distinctively -- a
    ``handoffs`` *list/tuple*, which separates it from the other frameworks. A
    bare or ``None`` ``handoffs`` attribute is too weak a signal: it would let
    this introspector claim other frameworks' objects. Objects carrying foreign
    markers (``chat_client``/``kickoff``/``sub_agents``) are rejected outright so
    a Microsoft ``Agent`` or magentic orchestrator is never misrouted here (this
    introspector is registered before Microsoft's). Wrapped so it never raises.
    """
    try:
        for foreign in _FOREIGN_MARKERS:
            if hasattr(obj, foreign):
                return False
        if not (hasattr(obj, "instructions") and hasattr(obj, "tools")):
            return False
        return isinstance(getattr(obj, "handoffs", None), (list, tuple))
    except Exception:
        return False


def looks_like_agent(obj: Any) -> bool:
    """Return ``True`` if a handoff target is itself an introspectable agent."""
    try:
        return hasattr(obj, "instructions")
    except Exception:
        return False


def looks_like_handoff(obj: Any) -> bool:
    """Return ``True`` if a handoff entry is a ``Handoff`` wrapper object.

    A ``Handoff`` carries ``tool_description`` and ``agent_name`` but no
    ``instructions`` (the wrapped agent is captured inside its
    ``on_invoke_handoff`` closure, not held as an attribute).
    """
    try:
        return (
            hasattr(obj, "tool_description")
            and hasattr(obj, "agent_name")
            and not hasattr(obj, "instructions")
        )
    except Exception:
        return False


def introspect_model(obj: Any, component: str, params: list[Parameter], clients: set[int]) -> None:
    """Append model-related parameters for ``obj.model`` (string or object)."""
    model = getattr(obj, "model", None)
    if isinstance(model, str):
        param = bind_attr(
            obj, "model", f"{component}.model", ParameterKind.MODEL, component=component
        )
        if param is not None:
            params.append(param)
        return
    if model is None or id(model) in clients:
        return
    clients.add(id(model))
    # ``model`` is a Model object: expose its identifier attribute, whichever exists.
    for attr in ("model", "model_name"):
        if hasattr(model, attr):
            param = bind_attr(
                model, attr, f"{component}.model", ParameterKind.MODEL, component=component
            )
            if param is not None:
                params.append(param)
            break


def introspect_model_settings(
    obj: Any, component: str, params: list[Parameter], clients: set[int]
) -> None:
    """Append hyperparameters from ``obj.model_settings`` (temperature/top_p/...)."""
    settings = getattr(obj, "model_settings", None)
    if settings is None or id(settings) in clients:
        return
    clients.add(id(settings))
    params.extend(bind_hyperparams(settings, component))


def linked_agent(link: Any) -> Any:
    """The agent behind a private reference attribute, or ``None``.

    The value is a weak reference (``Handoff._agent_ref``) or the agent itself
    (``FunctionTool._agent_instance``); a dead reference or anything that does
    not look like an agent yields ``None``.
    """
    try:
        target = link() if callable(link) and not hasattr(link, "instructions") else link
        return target if target is not None and looks_like_agent(target) else None
    except Exception:
        return None


def introspect_agent(obj: Any, component: str, params: list[Parameter], clients: set[int]) -> None:
    """Append one agent's prompts, model, settings, tools and handoffs.

    ``instructions`` is a PROMPT only when it is a plain string: it may be a
    callable that computes the instructions per run, which cannot be tuned.
    ``handoff_description`` is the text a *routing* agent reads when deciding
    whether to delegate here, so in a multi-agent topology it steers routing as
    directly as the instructions steer answers. With two or more tools, drop-one
    candidates make tool selection a real search space; ``handoffs`` is bound as
    the ROUTING list holding the topology.
    """
    for attr in ("instructions", "handoff_description"):
        prompt = bind_text(obj, attr, component)
        if prompt is not None:
            params.append(prompt)

    introspect_model(obj, component, params, clients)
    introspect_model_settings(obj, component, params, clients)

    current_tools = getattr(obj, "tools", None)
    candidates = (
        tool_subset_candidates(current_tools) if isinstance(current_tools, (list, tuple)) else None
    )
    tools = bind_attr(
        obj,
        "tools",
        f"{component}.tools",
        ParameterKind.TOOL,
        component=component,
        candidates=candidates or None,
    )
    if tools is not None:
        params.append(tools)

    routing = bind_attr(
        obj, "handoffs", f"{component}.handoffs", ParameterKind.ROUTING, component=component
    )
    if routing is not None:
        params.append(routing)


def workflow_nodes(root: Any) -> list[tuple[str, Any]]:
    """Collect agents and handoff wrappers once in depth-first order."""
    nodes: list[tuple[str, Any]] = []
    visited: set[int] = set()
    pending = [root]
    while pending:
        obj = pending.pop()
        if obj is None or id(obj) in visited:
            continue
        visited.add(id(obj))
        if looks_like_handoff(obj):
            nodes.append((f"{slugify(obj.agent_name)}_handoff", obj))
            pending.append(linked_agent(getattr(obj, "_agent_ref", None)))
        elif looks_like_agent(obj):
            nodes.append((slugify(getattr(obj, "name", None)), obj))
            tools = getattr(obj, "tools", None)
            if isinstance(tools, (tuple, list)):
                pending.extend(
                    linked_agent(getattr(t, "_agent_instance", None)) for t in reversed(tools)
                )
            handoffs = getattr(obj, "handoffs", None)
            if isinstance(handoffs, (tuple, list)):
                pending.extend(reversed(handoffs))
    return nodes


def introspect_handoff(wrapper: Any, component: str, params: list[Parameter]) -> None:
    """Append a ``Handoff`` wrapper's ``tool_description``, the text the routing model reads."""
    description = bind_text(wrapper, "tool_description", component)
    if description is not None:
        params.append(description)


def introspect(obj: Any) -> list[Parameter]:
    """Return tunable parameters for an OpenAI Agents ``Agent`` (best effort)."""
    params: list[Parameter] = []
    try:
        clients: set[int] = set()
        for component, node in named_components(workflow_nodes(obj)):
            if looks_like_handoff(node):
                introspect_handoff(node, component, params)
            else:
                introspect_agent(node, component, params, clients)
    except Exception:
        # Best-effort: never raise out of an introspector.
        return params
    return params


register("openai_agents", predicate, introspect)


__all__ = ["predicate", "introspect"]
