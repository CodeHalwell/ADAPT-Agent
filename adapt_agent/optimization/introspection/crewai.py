"""Introspection for `CrewAI <https://docs.crewai.com>`_ crews and standalone agents.

A CrewAI ``Crew`` orchestrates a list of ``Agent`` objects against a list of
``Task`` objects and is executed with ``crew.kickoff(...)``. This module turns a
live ``Crew`` into a flat list of tunable
:class:`~adapt_agent.optimization.parameters.Parameter` objects without ever
importing ``crewai``: everything is discovered by duck-typing with ``getattr``.

For each agent we expose its ``role``/``goal``/``backstory`` prompts, its model
(a string identifier, or an introspected LLM object's
``model``/``temperature``/``top_p``/``max_tokens``), its ``tools`` allow-list,
its ``max_iter`` hyperparameter, and its ``allow_delegation`` routing switch
(with ``[True, False]`` candidates, so the optimizer can search whether letting
the agent delegate helps or hurts). For each task we expose its ``description``
and ``expected_output`` prompts, named after the task's ``name`` when it has one
(falling back to the positional ``task_<index>``).

Importing this module registers the introspector under the ``"crewai"`` key.
"""

from __future__ import annotations

from typing import Any

from adapt_agent.optimization.introspection import (
    bind_attr,
    named_components,
    register,
    tool_subset_candidates,
)
from adapt_agent.optimization.parameters import Parameter, ParameterKind


def _predicate(obj: Any) -> bool:
    """A Crew or standalone Agent exposes kickoff and its own configuration."""
    try:
        if not callable(getattr(obj, "kickoff", None)):
            return False
        for foreign in ("handoffs", "sub_agents", "system_prompt", "chat_client"):
            if hasattr(obj, foreign):
                return False
        agents = getattr(obj, "agents", None)
        if agents is not None:
            return isinstance(agents, (list, tuple))
        return all(hasattr(obj, field) for field in ("role", "goal", "backstory", "llm"))
    except Exception:
        return False


def _slug(text: Any) -> str | None:
    """Slugify a role string (lowercase, spaces -> underscores). ``None`` if empty."""
    if not isinstance(text, str):
        return None
    slug = text.strip().lower().replace(" ", "_")
    return slug or None


def _introspect_llm(llm: Any, component: str) -> list[Parameter]:
    """Introspect an LLM *object* held on an agent's ``llm`` attribute."""
    params: list[Parameter] = []
    model = bind_attr(llm, "model", f"{component}.model", ParameterKind.MODEL, component=component)
    if model is None:
        model = bind_attr(
            llm, "model_name", f"{component}.model", ParameterKind.MODEL, component=component
        )
    candidates = [
        model,
        bind_attr(
            llm,
            "temperature",
            f"{component}.temperature",
            ParameterKind.HYPERPARAM,
            component=component,
            bounds=(0.0, 2.0),
        ),
        bind_attr(
            llm,
            "top_p",
            f"{component}.top_p",
            ParameterKind.HYPERPARAM,
            component=component,
            bounds=(0.0, 1.0),
        ),
        bind_attr(
            llm,
            "max_tokens",
            f"{component}.max_tokens",
            ParameterKind.HYPERPARAM,
            component=component,
            bounds=(1, 32000),
        ),
    ]
    params.extend(p for p in candidates if p is not None)
    return params


def _template_prompt(obj: Any, field: str, name: str, component: str) -> Parameter | None:
    """Bind a prompt field CrewAI re-renders from a remembered template.

    ``Crew.kickoff(inputs=...)`` interpolates ``{variables}`` into ``role`` /
    ``goal`` / ``backstory`` (and a task's ``description`` / ``expected_output``)
    *in place*, after stashing the original template in ``_original_<field>``;
    every later kickoff renders from that stash, not from the public field. So a
    plain ``setattr`` on the field is overwritten at the next kickoff and the
    tuned text never reaches the model -- while reading the field after a run
    returns the rendered text rather than the template.

    The parameter therefore reads the stashed template when there is one and
    writes the public field *and* every stash that would otherwise win over it
    (``_original_<field>``, plus a task's ``_input_description``, which seeds
    ``_original_description`` when that is unset). Before the first kickoff
    there is no stash and this is an ordinary attribute write.
    """
    if not hasattr(obj, field):
        return None
    stashes = [f"_original_{field}"]
    if field == "description":
        stashes.append("_input_description")

    def _live_stashes() -> list[str]:
        # "" marks an unknown caller text (see Task._input_description), not a template.
        return [n for n in stashes if getattr(obj, n, None) not in (None, "")]

    def _getter() -> Any:
        for stash in _live_stashes():
            return getattr(obj, stash)
        return getattr(obj, field, None)

    def _setter(value: Any) -> None:
        if not isinstance(value, str):
            raise TypeError(f"{name} must be a str, got {type(value).__name__}")
        setattr(obj, field, value)
        for stash in _live_stashes():
            setattr(obj, stash, value)
        if _getter() != value:
            raise RuntimeError(f"writing {name} did not change what the next kickoff renders")

    return Parameter(
        name=name,
        kind=ParameterKind.PROMPT,
        value=_getter(),
        getter=_getter,
        setter=_setter,
        component=component,
        metadata={"source": f"attr:{field}"},
    )


def _introspect_agent(agent: Any, component: str, clients: set[int]) -> list[Parameter]:
    """Introspect a single CrewAI ``Agent``."""
    params: list[Parameter] = []

    prompts = [
        _template_prompt(agent, field, f"{component}.{field}", component)
        for field in ("role", "goal", "backstory")
    ]
    params.extend(p for p in prompts if p is not None)

    llm = getattr(agent, "llm", None)
    if isinstance(llm, str):
        model = bind_attr(
            agent, "llm", f"{component}.model", ParameterKind.MODEL, component=component
        )
        if model is not None:
            params.append(model)
    elif llm is not None and id(llm) not in clients:
        clients.add(id(llm))
        params.extend(_introspect_llm(llm, component))

    current_tools = getattr(agent, "tools", None)
    tools = bind_attr(
        agent,
        "tools",
        f"{component}.tools",
        ParameterKind.TOOL,
        component=component,
        candidates=(
            tool_subset_candidates(current_tools)
            if isinstance(current_tools, (list, tuple))
            else None
        ),
    )
    if tools is not None:
        params.append(tools)

    max_iter = bind_attr(
        agent,
        "max_iter",
        f"{component}.max_iter",
        ParameterKind.HYPERPARAM,
        component=component,
        bounds=(1, 50),
    )
    if max_iter is not None:
        params.append(max_iter)

    # ``allow_delegation`` decides whether this agent may hand work to its
    # crew-mates -- a routing switch, and with explicit candidates a genuinely
    # searchable one: the optimizer can measure whether delegation helps or
    # just adds hops. Bound only when it is a real bool, so a Mock-ish or
    # unset attribute never turns into a knob.
    if isinstance(getattr(agent, "allow_delegation", None), bool):
        delegation = bind_attr(
            agent,
            "allow_delegation",
            f"{component}.allow_delegation",
            ParameterKind.ROUTING,
            component=component,
            candidates=[True, False],
        )
        if delegation is not None:
            params.append(delegation)

    return params


def _unique_component(component: str, index: int, used: set[str]) -> str:
    """Return ``component``, suffixed with the positional index while taken.

    Two tasks may share a name (or names that slug identically), and a name
    can even slug to another task's positional fallback. Identical components
    would emit identical parameter names -- a duplicate ``SearchSpace`` entry
    downstream -- where the positional components could never collide. The
    index is unique per task, so one suffix round settles ordinary collisions;
    the loop covers a name crafted to match the suffixed form as well.
    """
    candidate = component
    while candidate in used:
        candidate = f"{candidate}_{index}"
    used.add(candidate)
    return candidate


def _introspect_task(task: Any, index: int, used: set[str]) -> list[Parameter]:
    """Introspect a single CrewAI ``Task``.

    A task with a ``name`` is namespaced under it (slugged): the name survives
    reordering the task list, where a positional ``task_<index>`` silently
    rebinds every exported config to a different task. Nameless tasks keep the
    positional fallback, and a component already claimed by an earlier task is
    disambiguated with the positional index (see :func:`_unique_component`).
    """
    component = _unique_component(
        _slug(getattr(task, "name", None)) or f"task_{index}", index, used
    )
    candidates = [
        _template_prompt(task, field, f"{component}.{field}", component)
        for field in ("description", "expected_output")
    ]
    return [p for p in candidates if p is not None]


def _introspect(obj: Any) -> list[Parameter]:
    """Bind a standalone agent or walk the agents and tasks of a crew."""
    params: list[Parameter] = []
    try:
        if getattr(obj, "agents", None) is None:
            return _introspect_agent(obj, _slug(obj.role) or "agent_0", set())
        tasks = getattr(obj, "tasks", None) or []
        agents = list(obj.agents)
        agents.append(getattr(obj, "manager_agent", None))
        agents.extend(getattr(task, "agent", None) for task in tasks)
        entries = (
            (_slug(getattr(agent, "role", None)) or f"agent_{i}", agent)
            for i, agent in enumerate(agents)
            if agent is not None
        )
        clients: set[int] = set()
        for component, agent in named_components(entries):
            params.extend(_introspect_agent(agent, component, clients))
        used_task_components: set[str] = set()
        seen: set[int] = set()
        for i, task in enumerate(tasks):
            if id(task) not in seen:
                seen.add(id(task))
                params.extend(_introspect_task(task, i, used_task_components))
    except Exception:
        return params
    return params


register("crewai", _predicate, _introspect)


__all__ = ["_predicate", "_introspect"]
