"""Build a tunable target from named agents and ordinary Python functions."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from copy import deepcopy
from dataclasses import replace
from functools import partial
from typing import Any

from adapt_agent.adapters._governed import resolve_result
from adapt_agent.optimization.evaluation import resolve_runner
from adapt_agent.optimization.introspection import detect, introspect_components
from adapt_agent.optimization.parameters import detach
from adapt_agent.optimization.runners import framework_runner
from adapt_agent.optimization.target import OptimizableAgent
from adapt_agent.optimization.trajectory import (
    AgentRun,
    note_runs,
    record_run,
    record_workflow,
    recording_runs,
)

Step = Callable[[Any], Any]


class WorkflowTarget(OptimizableAgent):
    """What an :class:`AgentWorkflow` builds. As a step of another one it is not recorded itself:
    each of its own steps is."""


def recorded(run: Step, component: Any, *, is_agent: bool) -> Step:
    """``run``, with its result awaited and kept for the harness that scores the workflow."""
    if isinstance(component, WorkflowTarget):
        return lambda value: resolve_result(run(value))
    return lambda value: record_run(
        lambda given: resolve_result(run(given)), value, is_agent=is_agent
    )


def run_branch(step: Step, value: Any) -> AgentRun:
    """Own the default event loop used by synchronous SDKs on this worker."""
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        with recording_runs() as inside:
            return AgentRun(step(value), tuple(inside))
    finally:
        asyncio.set_event_loop(None)
        loop.close()


class _Trace:
    """Record one invocation before later steps can mutate its intermediate values."""

    def __init__(self, enabled: bool):
        self.steps: list[dict[str, Any]] | None = [] if enabled else None

    def record(self, component: str, output: Any) -> None:
        if self.steps is not None:
            self.steps.append({"component": component, "output": detach(output)})

    def result(self, answer: Any, final_component: str | None) -> Any:
        if self.steps is None:
            return answer
        stages = {step["component"]: step["output"] for step in self.steps}
        result = {"answer": answer, "stages": stages, "final_component": final_component}
        if len(stages) < len(self.steps):
            result["steps"] = self.steps
        return result


class AgentWorkflow:
    """Compose live components into one optimisation target.

    SDK steps return final text by default. Python callables retain structured
    results. Supply a step in ``runners`` to adapt its input, preserve native
    output, or create a fresh session from the live component for each call.

    An evaluation counts the tool calls, tokens and cost of every step, whatever
    the step passes on. A plain function is passed over, unless its result lists
    tool calls. An agent whose result leaves its tool calls out makes those of
    the whole workflow unknown.

    With ``trace=True``, return the final ``answer``, the last output of each
    named step in ``stages`` and the ``final_component`` (None for a callable
    join). Repeated components also produce an ordered list of ``steps`` with
    each invocation's ``component`` and ``output``.

    A harness agent or composition (``sequence``, ``parallel``, ``loop``,
    ``handoff``) is recognised by its class marker and tuned as one component.
    Its parameters gain the component's key as a prefix unless they already
    start with it, so a composition registered under its own name keeps its
    own ``<name>.max_iterations`` and its steps' names become
    ``<name>.<agent>.system_prompt``. A step whose harness run paused for a
    person raises
    :class:`~adapt_agent.optimization.evaluation.RunPausedError`, so its row
    fails rather than scoring the empty text of an unfinished run.
    """

    def __init__(
        self,
        components: Mapping[str, Any],
        *,
        runners: Mapping[str, Step] | None = None,
        trace: bool = False,
    ):
        self.components = dict(components)
        self.runners = dict(runners or {})
        self.trace = trace
        if not self.components or any(not isinstance(k, str) or not k for k in components):
            raise ValueError("Provide at least one component with a non-empty name")
        for name, run in self.runners.items():
            if name not in self.components or not callable(run):
                raise ValueError(f"Expected a callable runner for a known component, got {name!r}")

    def step(self, name: str) -> Step:
        """Resolve one component while retaining its live parameter bindings."""
        if name not in self.components:
            raise ValueError(f"Unknown workflow step {name!r}")
        agent = self.components[name]
        framework = detect(agent)
        run = self.runners.get(name)
        if run is None:
            run = framework_runner(agent) if framework else resolve_runner(agent)
        is_agent = bool(framework) or isinstance(agent, OptimizableAgent)
        return recorded(run, agent, is_agent=is_agent)

    def target(self, names: tuple[str, ...], run: Step, name: str) -> OptimizableAgent:
        if not names:
            raise ValueError("Select at least one workflow step")
        components = {key: self.components[key] for key in names}
        discovered = [
            replace(param, component=key)
            for key, child in components.items()
            if not isinstance(child, OptimizableAgent)
            for param in introspect_components({key: child})
        ]
        nested = [
            replace(
                param,
                name=f"{key}.{param.name}",
                component=key,
                getter=param.read,
                setter=param.write if param.setter else None,
            )
            for key, child in components.items()
            if isinstance(child, OptimizableAgent)
            for param in child.parameters
        ]
        target = WorkflowTarget(
            partial(record_workflow, run), parameters=discovered + nested, name=name
        )
        target.components = components
        return target

    def sequence(self, *names: str) -> OptimizableAgent:
        """Pass each result to the next step. One name runs a single agent."""
        steps = [(key, self.step(key)) for key in names]

        def run(value: Any) -> Any:
            trace = _Trace(self.trace)
            for key, step in steps:
                value = step(value)
                trace.record(key, value)
            return trace.result(value, names[-1])

        return self.target(names, run, "sequence")

    def fan_out(self, *names: str, join: str | Step) -> OptimizableAgent:
        """Run independent branches in parallel and join a name-to-result mapping."""
        if not names or len(set(names)) != len(names):
            raise ValueError("Fan-out requires distinct branch names")
        branches = {key: self.step(key) for key in names}
        if not isinstance(join, str) and not callable(join):
            raise TypeError("join must be a step name or callable")
        merge = (
            self.step(join)
            if isinstance(join, str)
            else recorded(join, join, is_agent=isinstance(join, OptimizableAgent))
        )

        def run(value: Any) -> Any:
            trace = _Trace(self.trace)
            with ThreadPoolExecutor(max_workers=len(branches)) as pool:
                pending = {
                    key: pool.submit(copy_context().run, run_branch, step, deepcopy(value))
                    for key, step in branches.items()
                }
                outputs = {}
                for key, future in pending.items():
                    branch = future.result()
                    outputs[key] = branch.result
                    trace.record(key, branch.result)
                    # Here, not in the branch: calls are in the branches' order, not in finishing order.
                    note_runs(branch.inside)
            answer = merge(outputs)
            if isinstance(join, str):
                trace.record(join, answer)
                return trace.result(answer, join)
            return trace.result(answer, None)

        selected = (*names, join) if isinstance(join, str) else names
        return self.target(selected, run, "fan_out")

    def group_chat(
        self,
        *speakers: str,
        max_turns: int,
        until: Callable[[str, Any], bool] | None = None,
    ) -> OptimizableAgent:
        """Rotate speakers with a fresh text transcript and return the last reply."""
        if max_turns < 1:
            raise ValueError("max_turns must be positive")
        steps = [(key, self.step(key)) for key in speakers]

        def run(value: Any) -> Any:
            trace = _Trace(self.trace)
            transcript = [f"user: {value}"]
            for index in range(max_turns):
                speaker, step = steps[index % len(steps)]
                reply = step("\n".join(transcript))
                trace.record(speaker, reply)
                if until is not None and until(speaker, reply):
                    break
                transcript.append(f"{speaker}: {reply}")
            return trace.result(reply, speaker)

        return self.target(speakers, run, "group_chat")

    def graph(
        self, start: str, route: Callable[[str, Any], str | None], *, max_steps: int = 32
    ) -> OptimizableAgent:
        """Route each result to the next named node. Return None from route to finish."""
        steps = {key: self.step(key) for key in self.components}
        if start not in steps or max_steps < 1:
            raise ValueError("Provide a known start node and a positive max_steps")

        def run(value: Any) -> Any:
            trace = _Trace(self.trace)
            current = start
            for _ in range(max_steps):
                value = steps[current](value)
                trace.record(current, value)
                following = route(current, value)
                if following is None:
                    return trace.result(value, current)
                if following not in steps:
                    raise ValueError(f"Unknown workflow step {following!r} after {current!r}")
                current = following
            raise RuntimeError(f"Workflow exceeded max_steps={max_steps}")

        return self.target(tuple(steps), run, "graph")
