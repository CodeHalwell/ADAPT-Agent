"""Tuning a harness agent or composition:
:meth:`Agent.optimize <adapt_agent.harness.Agent.optimize>`,
:meth:`Composition.optimize <adapt_agent.harness.composition.Composition.optimize>`,
``Agent(tuned=...)`` and ``sequence(..., tuned=...)``.

::

    report = agent.optimize(golden, metrics=["exact_match"], max_cost=5.0,
                            constraints={"cost": ("<=", 1.0)}, out="tuned.yaml")
    print(report)                                  # read it, review tuned.yaml
    agent = Agent(..., tuned="tuned.yaml")         # at the next start

``optimize`` runs :func:`~adapt_agent.optimization.optimizers.make_default_optimizer`
over the target as an :class:`~adapt_agent.optimization.target.OptimizableAgent`
(:func:`tuning_target`), and writes what it keeps with
:meth:`~adapt_agent.optimization.optimizers.OptimizationResult.to_config`.
``tuned=`` loads such a file with
:func:`~adapt_agent.optimization.optimizers.load_tuned_config` and applies it
strictly. The optimisation stack is imported inside these functions, not when
the harness is imported.

A composition is tuned as one target: its
:meth:`~adapt_agent.harness.composition.Composition.parameters` are named by
step (``<agent>.system_prompt``) plus its own (``<name>.max_iterations``,
``<name>.exit_loop.description``, ``<name>.transfer_to_<agent>.description``),
each bound to the live step agents and the composition, so a search changes
them in place.

**Paused runs.** A run that pauses for a person (``approve=DEFER``, or a
deferred tool) ends with ``stop_reason="awaiting_approval"`` and no answer. The
evaluation a search makes never resumes it and never scores it as finished:
it counts as a failed row (see
:func:`~adapt_agent.optimization.evaluation.require_finished`). The search's
runs are also kept out of the checkpoint stores, so a paused run of a
candidate setting is never left where something could resume it.
"""

from __future__ import annotations

import contextlib
import dataclasses
import math
import os
import re
from collections.abc import Iterable, Iterator, Mapping
from typing import TYPE_CHECKING, Any

from adapt_agent.harness.runlog import RunLog
from adapt_agent.harness.subagents import below, models_of
from adapt_agent.optimization.pricing import model_price
from adapt_agent.optimization.worlds import World, current_world

if TYPE_CHECKING:
    from adapt_agent.harness.agent import Agent
    from adapt_agent.harness.composition import Composition
    from adapt_agent.optimization.optimizers import OptimizationResult, TunedConfig
    from adapt_agent.optimization.target import OptimizableAgent

#: Stop reasons of a run that finished as asked; any other counts as unsuccessful in run metrics.
_FINISHED = frozenset({"end_turn", "stop_sequence"})

#: Constraint measures that read the agent's own cost.
_COST_MEASURES = frozenset({"cost", "total_cost"})

#: A recommendation suggesting a new tool, from LLMToolProposer or the pipeline's own pass.
_TOOL_SUGGESTION = re.compile(r"^\[[^\]]+\] (?:consider tool: |tool ')")


@dataclasses.dataclass
class TuningReport:
    """What :meth:`Agent.optimize <adapt_agent.harness.Agent.optimize>` or
    :meth:`Composition.optimize <adapt_agent.harness.composition.Composition.optimize>`
    found.

    Attributes:
        agent: The agent's name, or the composition's.
        result: The optimiser's own report, an
            :class:`~adapt_agent.optimization.optimizers.OptimizationResult`:
            the scores, the significance test, the configuration it kept
            (``best_config``) and any it discarded (``rejected_config``).
        config: The configuration kept, as ``{agent name: {parameter: value}}``
            (:meth:`~adapt_agent.optimization.optimizers.OptimizationResult.to_config`);
            empty when no change was kept. This is what ``out`` was given. For
            a composition, each step's parameters are under its agent's name
            and the composition's own under its name.
        path: Where ``config`` was written, or ``None``.
        tool_suggestions: New tools the judge suggested, for a person to read
            (:class:`~adapt_agent.optimization.proposers.LLMToolProposer`, which
            runs when a judge is given). Advisory only: none is added to the
            agent.
        run_metrics: The agent's runs in its run log, read by
            :class:`~adapt_agent.optimization.performance.AgentOptimizer`:
            ``total_executions``, ``avg_execution_time`` (seconds) and
            ``success_rate``. Empty when there was no log to read.
        performance_suggestions: ``AgentOptimizer``'s latency and token
            suggestions from those runs.
        run_log: The log the run metrics came from, or ``None``.
        kind: What was tuned: ``"agent"``, or the composition's kind
            (``"sequence"``, ``"parallel"``, ``"loop"`` or ``"handoff"``).
    """

    agent: str
    result: OptimizationResult
    config: dict[str, Any]
    path: str | None = None
    tool_suggestions: list[str] = dataclasses.field(default_factory=list)
    run_metrics: dict[str, Any] = dataclasses.field(default_factory=dict)
    performance_suggestions: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    run_log: str | None = None
    kind: str = "agent"

    @property
    def improved(self) -> bool:
        """Whether a significant gain was found and kept (``result.improved``)."""
        return bool(self.result.improved)

    @property
    def best_config(self) -> dict[str, Any]:
        """The parameters the search changed and kept (``result.best_config``)."""
        return dict(self.result.best_config)

    @property
    def recommendations(self) -> list[str]:
        """Every note the optimiser left (``result.recommendations``), tool
        suggestions included."""
        return list(self.result.recommendations)

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent": self.agent,
            "result": self.result.to_dict(),
            "config": self.config,
            "path": self.path,
            "tool_suggestions": list(self.tool_suggestions),
            "run_metrics": dict(self.run_metrics),
            "performance_suggestions": [dict(s) for s in self.performance_suggestions],
            "run_log": self.run_log,
            "kind": self.kind,
        }

    def __str__(self) -> str:
        result = self.result
        p_value = "n/a" if result.p_value is None else f"{result.p_value:.4g}"
        lines = [
            f"Tuning report for {self.kind} {self.agent!r}",
            f"  score: {result.baseline_score:.4f} -> {result.best_score:.4f} "
            f"(significant={result.significant}, p={p_value}, n_rows={result.n_rows}, "
            f"basis={result.significance_basis or 'none'})",
            *cost_lines(result),
            f"  kept: {', '.join(sorted(result.best_config)) or 'nothing'}",
        ]
        if result.rejected_config:
            lines.append(
                f"  not kept: {', '.join(sorted(result.rejected_config))} "
                f"({result.rejected_reason or 'not shown to help'})"
            )
        if self.path is not None:
            lines.append(f"  written to: {self.path}")
        if self.tool_suggestions:
            lines.append("  tool suggestions (advisory; none was added):")
            lines.extend(f"    {item}" for item in self.tool_suggestions)
        if self.run_metrics:
            metrics = self.run_metrics
            lines.append(
                f"  runs in {self.run_log}: {metrics.get('total_executions', 0)}, "
                f"mean {metrics.get('avg_execution_time', 0.0):.3f}s, "
                f"success rate {metrics.get('success_rate', 0.0):.0%}"
            )
        for item in self.performance_suggestions:
            value = item.get("value")
            shown = f"{value:.4g}" if isinstance(value, (int, float)) else value
            lines.append(f"  run metrics: {item.get('suggestion')} ({item.get('metric')}={shown})")
        return "\n".join(lines)


def cost_lines(result: OptimizationResult) -> list[str]:
    """What a run costs before and after, for a search for a lower cost."""
    from adapt_agent.optimization.optimizers import fmt_change

    if result.objective != "cost":
        return []
    line = f"  cost per run: {fmt_change(result.baseline_cost, result.best_cost)}"
    if result.validation_cost is not None:
        held_out = fmt_change(result.validation_baseline_cost, result.validation_cost)
        line += f"; held out: {held_out}"
    if result.improved:
        return [f"{line}, for a score shown to be within {result.margin:g}"]
    if result.best_config:
        line += f"; that its score is within {result.margin:g} was not shown"
    return [line]


def tuning_target(agent: Agent | Composition, *, deps: Any = None) -> OptimizableAgent:
    """``agent`` (a harness Agent, or a composition) as an
    :class:`~adapt_agent.optimization.target.OptimizableAgent` whose
    parameters keep their own names (``<name>.<parameter>``; a composition's
    named by step, see :meth:`~adapt_agent.harness.composition.Composition.parameters`),
    and whose runs are given ``deps``, or the row's own world when there is
    one. A composition's parameters are taken as
    they are, not introspected under a component name, which would prefix
    them all with that name."""
    from adapt_agent.harness.composition import Composition  # (it imports this module)
    from adapt_agent.optimization.target import OptimizableAgent

    def runner(input_data: Any) -> Any:
        return agent.run(input_data, deps=current_world(deps))

    if isinstance(agent, Composition):
        target = OptimizableAgent(runner, parameters=agent.parameters(), name=agent.name)
        target.components = {agent.name: agent}
        return target
    return OptimizableAgent.from_agent(
        agent, runner=runner, component_name=agent.name, name=agent.name
    )


def apply_tuned(agent: Agent | Composition, path: str | os.PathLike[str]) -> TunedConfig:
    """Load the tuned config at ``path`` and apply it to ``agent`` (a harness
    Agent, or a composition).

    :func:`~adapt_agent.optimization.optimizers.load_tuned_config` warns
    (``UserWarning``) when the agent no longer holds the values the config was
    tuned against; the config is still applied, and the warning says so. The
    apply is strict: a key that names no parameter, or a value outside a
    parameter's bounds, raises
    :class:`~adapt_agent.exceptions.ConfigApplyError` and nothing is written.
    """
    from adapt_agent.optimization.optimizers import load_tuned_config

    target = tuning_target(agent)
    config = load_tuned_config(os.fspath(path), agent=target)
    target.apply(dict(config))
    return config


def run_metrics(
    records: Iterable[Mapping[str, Any]], *, agent: str
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """:class:`~adapt_agent.optimization.performance.AgentOptimizer`'s
    statistics and suggestions for ``agent``'s runs among ``records`` (a run
    log's lines). Other agents' records are left out; a run counts as a
    success when it ended with ``end_turn`` or ``stop_sequence``."""
    from adapt_agent.optimization.performance import AgentOptimizer

    mine = [record for record in records if record.get("agent") == agent]
    if not mine:
        return {}, []
    collector = AgentOptimizer(max_metrics=len(mine))
    stats: dict[str, Any] = {}
    for record in mine:
        usage = record.get("usage")
        usage = usage if isinstance(usage, Mapping) else {}
        tokens = number(usage.get("input_tokens")) + number(usage.get("output_tokens"))
        stats = collector.analyze_performance(
            agent,
            execution_time=number(record.get("duration_s")),
            token_usage=int(tokens),
            success=record.get("stop_reason") in _FINISHED,
        )
    return stats, collector.suggest_optimizations(agent)


def optimize(
    agent: Agent | Composition,
    dataset: Any,
    *,
    metrics: Any,
    judge: Any,
    primary_metric: str | None,
    val_dataset: Any,
    max_evals: int,
    max_cost: float | None,
    constraints: Mapping[str, Any] | None,
    allow_small_sample: bool,
    objective: str,
    margin: float,
    out: str | os.PathLike[str] | None,
    deps: Any,
    world: World | None,
    run_log: RunLog | str | os.PathLike[str] | None,
    options: dict[str, Any],
) -> TuningReport:
    """:meth:`Agent.optimize <adapt_agent.harness.Agent.optimize>` and
    :meth:`Composition.optimize <adapt_agent.harness.composition.Composition.optimize>`
    (see there)."""
    from adapt_agent.harness.composition import Composition
    from adapt_agent.optimization.evals import (
        choose_extractor,
        coerce_dataset,
        coerce_judge,
        preflight_judge,
        require_one_source,
    )
    from adapt_agent.optimization.evaluation import EvaluationHarness
    from adapt_agent.optimization.optimizers import make_default_optimizer

    require_one_source(deps, world)
    require_prices(agent, max_cost=max_cost, constraints=constraints, objective=objective)
    data = coerce_dataset(dataset, input_key=None, expected_key=None)
    held_out = (
        None
        if val_dataset is None
        else coerce_dataset(val_dataset, input_key=None, expected_key=None)
    )
    judge_obj = coerce_judge(judge)
    preflight_judge(judge_obj)
    metric_list = search_metrics(metrics, judge_obj)
    harness = EvaluationHarness(
        metric_list,
        primary_metric=primary_metric,
        output_extractor=choose_extractor(metric_list),
        world=world,
    )
    # The agent in use, before the search adds runs of its own.
    log_path, stats, suggestions = read_run_metrics(agent, run_log)

    factory = options.pop("agent_factory", None)
    if factory is not None:
        options["agent_factory"] = worker_factory(factory, deps, like=agent)
    if constraints is not None:
        options["constraints"] = constraints
    optimizer = make_default_optimizer(
        harness,
        judge=judge_obj,
        max_evals=max_evals,
        max_cost=max_cost,
        allow_small_sample=allow_small_sample,
        objective=objective,
        margin=margin,
        **options,
    )
    target = tuning_target(agent, deps=deps)
    with search_runs_unlogged(agent):
        result = optimizer.optimize(target, data, val_dataset=held_out)
    config = result.to_config(os.fspath(out)) if out is not None else result.to_config()
    return TuningReport(
        agent=agent.name,
        result=result,
        config=config,
        path=None if out is None else os.path.abspath(os.fspath(out)),
        tool_suggestions=[r for r in result.recommendations if _TOOL_SUGGESTION.match(r)],
        run_metrics=stats,
        performance_suggestions=suggestions,
        run_log=log_path,
        kind=agent.kind if isinstance(agent, Composition) else "agent",
    )


def require_prices(
    agent: Agent | Composition,
    *,
    max_cost: float | None,
    constraints: Mapping[str, Any] | None,
    objective: str = "score",
) -> None:
    """Refuse a cost limit on a search, or a search for a lower cost, when a
    model that can answer has no known price.

    ``max_cost`` counts the cost each run reports, and a run on a model with
    no price reports none, so the search could spend past the limit; a
    ``"cost"`` constraint could not be checked, nor two costs compared. The
    models are the one the agent asks for, every candidate of its
    ``<name>.model`` parameter (the search may switch to any of them), each
    fallback's and route's, and the decision models it asks, and the same for
    each of its sub-agents, whose spend its runs count; for a composition,
    the same for each of its agents.
    """
    from adapt_agent.harness.composition import Composition

    costed = sorted(name for name in (constraints or {}) if name in _COST_MEASURES)
    if max_cost is None and not costed and objective != "cost":
        return
    missing = [model for model in answering_models(agent) if not priced(model)]
    if missing:
        limit = "max_cost" if max_cost is not None else "objective='cost'"
        if max_cost is None and costed:
            limit = f"the {costed[0]!r} constraint"
        what = "composition" if isinstance(agent, Composition) else "agent"
        raise ValueError(
            f"{what} {agent.name!r} is to be tuned under {limit}, but no price is known for "
            f"model(s) {missing}, so the cost of their runs could not be counted; register "
            "their prices with adapt_agent.optimization.pricing.set_model_prices"
        )


def answering_models(agent: Agent | Composition) -> list[str]:
    from adapt_agent.harness.composition import Composition

    if isinstance(agent, Composition):  # every model any of its agents can answer with
        every = (model for step in agent.agents for model in answering_models(step))
        return list(dict.fromkeys(every))
    models: list[str] = [agent.settings.get("model") or agent.model_id]
    for param in agent.parameters():
        if param.name == f"{agent.name}.model":
            models.extend(str(m) for m in param.candidates or () if m is not None)
    # Its fallbacks', routes' and decision models, and each sub-agent's, at any depth.
    models.extend(models_of([agent], candidates=True))
    return list(dict.fromkeys(m for m in models if m))


def priced(model: str) -> bool:
    """Whether a price is known for ``model``, or for the model of a
    ``"provider:model"`` name."""
    if model_price(model) is not None:
        return True
    _, colon, bare = model.partition(":")
    return bool(colon and bare) and model_price(bare) is not None


def search_metrics(metrics: Any, judge: Any) -> list[Any]:
    """The metrics the search scores with.

    As :func:`~adapt_agent.optimization.evals.evaluate_agent` reads them, with
    one difference: a judge given beside explicit ``metrics`` scores only
    where they name it (``"judge"``, or a ``"checks"`` row that asks for it).
    It is not added as a metric of its own, which would grade every row of
    every candidate.
    """
    from adapt_agent.optimization.evals import metric_from_spec
    from adapt_agent.optimization.metrics import checks, coerce_metric

    judge_metric = None if judge is None else coerce_metric(judge.as_metric("judge"))
    if metrics is None:
        return [judge_metric] if judge_metric is not None else [checks()]
    if isinstance(metrics, Mapping):
        return [
            metric_from_spec(spec, judge_metric).renamed(str(name))
            for name, spec in metrics.items()
        ]
    specs = list(metrics) if isinstance(metrics, (list, tuple)) else [metrics]
    return [metric_from_spec(spec, judge_metric) for spec in specs]


def read_run_metrics(
    agent: Agent | Composition, run_log: RunLog | str | os.PathLike[str] | None
) -> tuple[str | None, dict[str, Any], list[dict[str, Any]]]:
    """The run log to read, and the run metrics in it.

    ``run_log=None`` reads the agent's own log, when it has one and the file
    exists; a log named explicitly must exist. Only the records of runs of
    ``agent`` itself (by name) count.
    """
    from adapt_agent.optimization.harvest import read_run_log

    if run_log is None:
        own = getattr(agent, "run_log", None)
        if own is None or not os.path.isfile(own.path):
            return None, {}, []
        path = own.path
    elif isinstance(run_log, RunLog):
        path = run_log.path
    elif isinstance(run_log, (str, os.PathLike)):
        path = os.path.abspath(os.fspath(run_log))
    else:
        raise TypeError(f"run_log must be a RunLog, a path or None, not {type(run_log).__name__}")
    stats, suggestions = run_metrics(read_run_log(path), agent=agent.name)
    return path, stats, suggestions


def worker_factory(factory: Any, deps: Any, *, like: Agent | Composition) -> Any:
    """``agent_factory`` for the optimisers: each copy keeps the parameter
    names of what it copies (``like``: an agent, or a composition), is given
    ``deps``, and neither logs nor checkpoints any of its runs."""
    from adapt_agent.harness.composition import Composition

    composed = isinstance(like, Composition)
    wanted = "composition" if composed else "Agent"
    if not callable(factory):
        raise TypeError(f"agent_factory must be a callable returning a fresh harness {wanted}")

    def build() -> OptimizableAgent:
        copy = factory()
        if composed:
            return composition_worker(copy, deps)
        if not getattr(type(copy), "_adapt_harness_agent", False):
            raise TypeError(f"agent_factory must return a harness Agent, not {type(copy).__name__}")
        copy.run_log = None
        copy.checkpoints = None
        for child in below(copy.toolbox.values()):  # its sub-agents' runs too
            child.run_log = None
        return tuning_target(copy, deps=deps)

    return build


def composition_worker(copy: Any, deps: Any) -> OptimizableAgent:
    """A composition an ``agent_factory`` built, as a search worker's target:
    given ``deps``, and with every run of it kept out of the run logs and
    checkpoint stores (its agents', their sub-agents' and its own, if it has
    them)."""
    from adapt_agent.harness.composition import Composition

    if not isinstance(copy, Composition):
        raise TypeError(
            f"agent_factory must return a harness composition, not {type(copy).__name__}"
        )
    for agent in copy.agents:
        agent.run_log = None
        agent.checkpoints = None
        for child in below(agent.toolbox.values()):
            child.run_log = None
    for name in _OWN_RECORDS:
        if getattr(copy, name, None) is not None:
            setattr(copy, name, None)
    return tuning_target(copy, deps=deps)


@contextlib.contextmanager
def search_runs_unlogged(agent: Agent | Composition) -> Iterator[None]:
    """Keep the search's runs out of the agent's run log, and its sub-agents'
    runs out of theirs; for a composition, out of every one of its agents'.

    They run candidate settings, not the agent in use; logged, they would come
    back from harvesting as rows, and skew the run metrics. For the same
    reason they are kept out of the checkpoint store: a candidate's run that
    paused for a person would otherwise wait there, for something that
    resumes what it finds in the store to carry it on. The logs and stores
    are put back when the search ends, however it ends.

    A composition's steps are set aside first, then its own records, and they
    are put back in reverse order, so an agent that is a step and also a
    sub-agent of another step gets its own log back.
    """
    from adapt_agent.harness.composition import Composition

    if isinstance(agent, Composition):
        with contextlib.ExitStack() as stack:
            for step in agent.agents:
                stack.enter_context(search_runs_unlogged(step))
            stack.enter_context(own_records_detached(agent))
            yield
        return
    log = agent.run_log
    store = agent.checkpoints
    children = [(child, child.run_log) for child in below(agent.toolbox.values())]
    agent.checkpoints = None
    agent.run_log = None
    for child, _ in children:
        child.run_log = None
    try:
        yield
    finally:
        agent.run_log = log
        agent.checkpoints = store
        for child, kept in children:
            child.run_log = kept


#: Where a composition keeps records of its own runs: a run log, were it given one, and checkpoints.
_OWN_RECORDS = ("run_log", "checkpoints")


@contextlib.contextmanager
def own_records_detached(composition: Composition) -> Iterator[None]:
    """A composition's own run log and checkpoint store, if it has them, set
    aside while the block runs and put back however it ends."""
    kept = {
        name: getattr(composition, name)
        for name in _OWN_RECORDS
        if getattr(composition, name, None) is not None
    }
    for name in kept:
        setattr(composition, name, None)
    try:
        yield
    finally:
        for name, value in kept.items():
            setattr(composition, name, value)


def number(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0.0
    return float(value) if math.isfinite(value) else 0.0


__all__ = ["TuningReport", "apply_tuned", "require_prices", "run_metrics", "tuning_target"]
