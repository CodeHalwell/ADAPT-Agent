"""Introspection for `Microsoft Agent Framework <https://github.com/microsoft/agent-framework>`_.

Microsoft Agent Framework is Microsoft's unified successor to Semantic Kernel and
AutoGen. Its runnable object is an ``Agent`` (historically ``ChatAgent``) with a
client object holding the model, an optional ``.name``, and a callable ``run``.
This module turns a live agent into a flat list of tunable
:class:`~adapt_agent.optimization.parameters.Parameter` objects without ever
importing ``agent_framework``: everything is discovered by duck-typing.

**Two layouts, both supported.** The SDK moved its configuration around, and an
introspector that only knows the old shape silently finds nothing -- which looks
exactly like "this agent has no tunable knobs" rather than like a bug:

======================  ==========================  ================================
what                    older layout                current layout (1.x)
======================  ==========================  ================================
client                  ``.chat_client``            ``.client``
system prompt           ``.instructions``           ``default_options["instructions"]``
tools                   ``.tools``                  ``default_options["tools"]``
sampling settings       client attrs / agent attrs  ``default_options[...]``
======================  ==========================  ================================

Every lookup tries the attribute first and falls back to the ``default_options``
mapping, so both layouts yield the same parameter names.

For a built workflow or its ``as_agent()`` wrapper, parameters belong to
the agents held by the workflow's executors, including nested workflows.

A client attribute is what distinguishes this agent from a Pydantic AI ``Agent``
-- which *also* carries ``.instructions`` and a callable ``run``, but no client
-- so the predicate requires one. It additionally rejects objects carrying
``handoffs``/``sub_agents``/``agents``/``kickoff`` (OpenAI Agents, Google ADK,
CrewAI) to avoid false positives.

Importing this module registers the introspector under the
``"microsoft_agent_framework"`` key.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from adapt_agent.optimization.introspection import (
    bind_attr,
    bind_mapping_key,
    named_components,
    register,
    tool_subset_candidates,
)
from adapt_agent.optimization.parameters import Parameter, ParameterKind

#: client attributes that may hold the model identifier, in priority order.
_MODEL_ATTRS = ("model_id", "model", "ai_model_id", "deployment_name")

#: Attributes that may hold the chat client, newest layout last.
_CLIENT_ATTRS = ("chat_client", "client")

#: Mapping attribute holding per-agent defaults in current releases.
_OPTIONS_ATTR = "default_options"


def _client_of(obj: Any) -> Any:
    """Return the agent's chat client under whichever attribute holds it."""
    for attr in _CLIENT_ATTRS:
        client = getattr(obj, attr, None)
        if client is not None:
            return client
    return None


def _options_of(obj: Any) -> dict[str, Any] | None:
    """Return the ``default_options`` mapping when the agent carries one."""
    options = getattr(obj, _OPTIONS_ATTR, None)
    return options if isinstance(options, dict) else None


def workflow_of(obj: Any) -> Any:
    """Return the native workflow behind a Workflow or WorkflowAgent."""
    try:
        workflow = getattr(obj, "workflow", obj)
        if (
            callable(getattr(obj, "run", None))
            and isinstance(getattr(workflow, "executors", None), dict)
            and callable(getattr(workflow, "as_agent", None))
            and callable(getattr(workflow, "get_executors_list", None))
        ):
            return workflow
    except Exception:
        return None
    return None


def _predicate(obj: Any) -> bool:
    return workflow_of(obj) is not None or is_chat_agent(obj)


def is_chat_agent(obj: Any) -> bool:
    """Return ``True`` when ``obj`` looks like a Microsoft Agent Framework agent.

    Requires a client (``.chat_client`` or ``.client``), a callable ``run``, and
    somewhere a system prompt *could* live -- an ``instructions`` attribute, or a
    ``default_options`` mapping.

    Note the mapping is not required to contain an ``instructions`` key. An
    agent constructed without instructions is still a Microsoft agent with a
    tunable model and sampling settings, and refusing to claim it would leave
    those undiscoverable rather than merely leave the prompt undiscoverable. The
    client check below, not this one, is what keeps other frameworks out.

    The client requirement is load-bearing, not incidental: a Pydantic AI
    ``Agent`` also has ``.instructions`` and a callable ``run``, and carries none
    of the foreign markers below, so dropping the client check would make this
    predicate swallow it. Objects carrying ``handoffs``/``sub_agents``/
    ``agents``/``kickoff`` (OpenAI Agents, Google ADK, CrewAI) are rejected
    outright.
    """
    try:
        for foreign in ("handoffs", "sub_agents", "agents", "kickoff"):
            if hasattr(obj, foreign):
                return False
        if _client_of(obj) is None:
            return False
        if not hasattr(obj, "instructions") and _options_of(obj) is None:
            return False
        if not callable(getattr(obj, "run", None)):
            return False
        return True
    except Exception:
        return False


def _slug(text: Any) -> str | None:
    """Slugify a name string (lowercase, spaces -> underscores). ``None`` if empty."""
    if not isinstance(text, str):
        return None
    slug = text.strip().lower().replace(" ", "_")
    return slug or None


#: Sampling knobs and their bounds, shared by the attribute and mapping binders.
_HYPERPARAMS: tuple[tuple[str, tuple[float, float]], ...] = (
    ("temperature", (0.0, 2.0)),
    ("top_p", (0.0, 1.0)),
    ("max_tokens", (1, 32000)),
    ("frequency_penalty", (-2.0, 2.0)),
    ("presence_penalty", (-2.0, 2.0)),
)


def _introspect_hyperparams(source: Any, component: str) -> list[Parameter]:
    """Introspect temperature/top_p/max_tokens as attributes of ``source``."""
    candidates = [
        bind_attr(
            source,
            attr,
            f"{component}.{attr}",
            ParameterKind.HYPERPARAM,
            component=component,
            bounds=bounds,
        )
        for attr, bounds in _HYPERPARAMS
    ]
    return [p for p in candidates if p is not None]


def _introspect_option_hyperparams(obj: Any, component: str) -> list[Parameter]:
    """Introspect the same sampling knobs as ``default_options`` keys.

    Current releases keep sampling settings in the options mapping rather than
    as attributes, so an attribute-only walk finds nothing to tune.
    """
    candidates = [
        bind_mapping_key(
            obj,
            _OPTIONS_ATTR,
            key,
            f"{component}.{key}",
            ParameterKind.HYPERPARAM,
            component=component,
            bounds=bounds,
        )
        for key, bounds in _HYPERPARAMS
    ]
    return [p for p in candidates if p is not None]


def _bind_tool_like(obj: Any, attr: str, component: str, kind: ParameterKind) -> Parameter | None:
    """Bind a ``tools``/``skills`` list/tuple attribute as an optimizable parameter.

    When the attribute holds a list/tuple with >=2 entries, attach drop-one
    ablation candidates (via :func:`tool_subset_candidates`) so the optimizer can
    actually search tool/skill selection. With <2 entries the parameter is still
    bound (for visibility) but carries no extra candidates.
    """
    current = getattr(obj, attr, None)
    if isinstance(current, (list, tuple)):
        return bind_attr(
            obj,
            attr,
            f"{component}.{attr}",
            kind,
            component=component,
            candidates=tool_subset_candidates(current) or None,
        )

    # Current releases keep tools in ``default_options`` rather than on the agent.
    options = _options_of(obj)
    if options is None or not isinstance(options.get(attr), (list, tuple)):
        return None
    return bind_mapping_key(
        obj,
        _OPTIONS_ATTR,
        attr,
        f"{component}.{attr}",
        kind,
        component=component,
        candidates=tool_subset_candidates(options[attr]) or None,
    )


def client_parameters(obj: Any, component: str, clients: set[int]) -> list[Parameter]:
    client = _client_of(obj)
    params: list[Parameter] = []
    if client is not None and id(client) not in clients:
        clients.add(id(client))
        params.extend(_introspect_hyperparams(client, component))
        for attr in _MODEL_ATTRS:
            model = bind_attr(
                client, attr, f"{component}.model", ParameterKind.MODEL, component=component
            )
            if model is not None:
                return [model, *params]
    override = bind_mapping_key(
        obj,
        _OPTIONS_ATTR,
        "model_id",
        f"{component}.model",
        ParameterKind.MODEL,
        component=component,
    )
    if override is not None:
        params.append(override)
    return params


def agent_parameters(obj: Any, component: str, clients: set[int]) -> list[Parameter]:
    """Discover one participant, binding any shared client settings only once."""
    params: list[Parameter] = []
    try:
        name = f"{component}.instructions"
        instructions = bind_attr(
            obj, "instructions", name, ParameterKind.PROMPT, component=component
        ) or bind_mapping_key(
            obj, _OPTIONS_ATTR, "instructions", name, ParameterKind.PROMPT, component=component
        )
        if instructions is not None:
            params.append(instructions)
        params.extend(client_parameters(obj, component, clients))
        seen = {p.name for p in params}
        for param in (
            *_introspect_hyperparams(obj, component),
            *_introspect_option_hyperparams(obj, component),
        ):
            if param.name not in seen:
                params.append(param)
                seen.add(param.name)
        for attr, kind in (("tools", ParameterKind.TOOL), ("skills", ParameterKind.SKILL)):
            selection = _bind_tool_like(obj, attr, component, kind)
            if selection is not None:
                params.append(selection)
    except Exception:
        return params
    return params


def check_fresh(graph: Any, executors: list[Any]) -> None:
    if getattr(graph.status, "name", None) != "IDLE" or any(
        getattr(e, "_full_conversation", None) for e in executors
    ):
        raise ValueError(
            "Evaluation needs a fresh, idle Microsoft workflow without prior history. "
            "Build a new workflow, or supply a runner that builds one for each row."
        )


def _isolate_session(owner: Any, agent: Any, memo: dict[int, Any]) -> None:
    """Replace clean sessions on the copy, including their history-store keys."""
    session = getattr(owner, "_session", None)
    if session is None or id(session) in memo:
        return
    error = (
        "Evaluation needs fresh Microsoft sessions. Supply an explicit runner for custom sessions."
    )
    if session.state or session.service_session_id is not None:
        raise ValueError(error)
    fresh = agent.create_session()
    if (
        fresh.session_id == session.session_id
        or fresh.state
        or fresh.service_session_id is not None
    ):
        raise ValueError(error)
    memo[id(session)] = fresh


def _executor_agent(executor: Any, memo: dict[int, Any] | None) -> Any:
    # GroupChat's orchestrator and Magentic's manager expose no public agent property.
    owner = getattr(executor, "_manager", executor)
    agent = getattr(owner, "agent", None) or getattr(owner, "_agent", None)
    if memo is not None and agent is not None:
        _isolate_session(owner, agent, memo)
    return agent


def workflow_agents(workflow: Any, *, memo: dict[int, Any] | None = None) -> list[Any]:
    """Visit each live participant once, even when several executors share it."""
    agents: dict[int, Any] = {}
    visited: set[int] = set()

    def visit(graph: Any) -> None:
        if graph is None or id(graph) in visited:
            return
        visited.add(id(graph))
        executors = graph.get_executors_list()
        if memo is not None:
            check_fresh(graph, executors)
        for executor in executors:
            agent = _executor_agent(executor, memo)
            if is_chat_agent(agent):
                agents[id(agent)] = agent
            else:
                visit(workflow_of(agent) or workflow_of(getattr(executor, "workflow", None)))

    visit(workflow)
    return list(agents.values())


def check_isolatable(obj: Any) -> None:
    """Raise ``ValueError`` now if :func:`run_workflow` could not isolate ``obj``.

    Each row runs on a private copy of the workflow. A workflow that has already
    run, holds a used session or cannot be copied would fail that on *every*
    row, which the harness records as a zero-scored row error rather than a stop.
    Checking once, when the runner is built, turns that into one clear error.
    """
    _isolated_copy(obj)


def _isolated_copy(obj: Any) -> Any:
    workflow = workflow_of(obj)
    memo: dict[int, Any] = {}
    for agent in workflow_agents(workflow, memo=memo):
        client = _client_of(agent)
        memo[id(client)] = client
    try:
        isolated = deepcopy(obj, memo)
    except Exception as exc:
        raise ValueError(
            "Cannot isolate this Microsoft workflow for evaluation. "
            "Supply a runner that builds a fresh workflow for each row."
        ) from exc
    if workflow_of(isolated) is workflow:
        raise ValueError("The Microsoft workflow cannot be copied safely for evaluation.")
    return isolated


def run_workflow(obj: Any, data: Any) -> Any:
    """Run a row with private workflow sessions and the live model clients."""
    from adapt_agent.adapters._governed import _resolve_result

    return _resolve_result(_isolated_copy(obj).run(data))


def _introspect(obj: Any) -> list[Parameter]:
    workflow = workflow_of(obj)
    if workflow is None:
        return agent_parameters(obj, _slug(getattr(obj, "name", None)) or "agent", set())

    params: list[Parameter] = []
    clients: set[int] = set()
    entries = (
        (_slug(getattr(agent, "name", None)) or f"agent_{index}", agent)
        for index, agent in enumerate(workflow_agents(workflow), start=1)
    )
    for component, agent in named_components(entries):
        params.extend(agent_parameters(agent, component, clients))
    return params


register("microsoft_agent_framework", _predicate, _introspect)


__all__ = ["_predicate", "_introspect"]
