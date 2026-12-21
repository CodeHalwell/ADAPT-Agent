"""Governed composition: several harness agents run as one.

::

    from adapt_agent.harness import Budget
    from adapt_agent.harness.composition import handoff, loop, parallel, sequence

    pipeline = sequence(researcher, writer, budget=Budget(cost=1.00))
    result = pipeline.run("What changed in the refund policy?")

Four runners, over harness :class:`~adapt_agent.harness.Agent` objects:

* :func:`sequence` runs its agents in turn, each on the answer of the one
  before it;
* :func:`parallel` runs its agents at once, each on its own copy of the input,
  then joins their answers with a function or with one more agent;
* :func:`loop` runs one agent again and again, each round on its previous
  answer, until ``until(answer)`` holds, the agent calls ``exit_loop``, or
  ``max_iterations`` rounds have run;
* :func:`handoff` runs its first agent, which may hand the conversation to one
  of the others by calling ``transfer_to_<agent>``.

Each returns a :class:`Composition`, with :meth:`~Composition.run`,
:meth:`~Composition.arun`, :meth:`~Composition.parameters` and
:meth:`~Composition.optimize`.

**One run, governed and measured as one.** Each step is an ordinary run of its
agent, with every gate checkpoint in place, built on the same machinery as a
sub-agent's run (see :mod:`adapt_agent.harness.subagents`):

* **The gate.** Each step passes its own agent's gate, under its own name, so
  each verdict says which agent decided. A step whose agent was given no gate
  runs under the composition's ``gate=``; an ``ask`` in a step whose agent was
  given no approver goes to the composition's ``approve=`` (``approve=False``
  on the agent keeps it refusing). What a step reads from another step (its
  input) passes its own input check, as any input does.
* **Spend.** Every step's tokens and cost, its sub-agents' included, are added
  to the composition's spend as they are spent. The composition's
  ``budget=`` bounds them all, on top of each agent's own budget, and its
  ``max_seconds=`` bounds them all, on top of each agent's own.
* **Taint.** A step that reads another step's answer starts with that step's
  taint, since its input was written by a model that read what that step
  read (see :mod:`adapt_agent.harness.taint`). The result reports every
  source any step read.
* **Tracing.** With an observer, the composition has one trace, and each
  step's ``invoke_agent`` trace sits under it. A step whose agent has no
  observer of its own uses the composition's.
* **Deps** go to every step, by reference, and are never recorded.
* **State.** The steps share one run state (:attr:`RunContext.state
  <adapt_agent.harness.run_context.RunContext.state>`), as a sub-agent shares
  its parent's: a later step's tools, and its policy rules (as
  ``state["session_state"]``), see what an earlier step's tools wrote there.
  It starts empty and is not kept once the run ends.

**Steering is done with tool calls.** A handoff's ``transfer_to_<agent>`` and a
loop's ``exit_loop`` are tools the composition offers its steps (see
:mod:`adapt_agent.harness.control`). The gate's tool-call check sees each call,
so a :class:`~adapt_agent.core.governance.ToolPolicy` can allow or deny it (an
allowlist has to name it), an ``ask`` goes to the approver, and it shows in the
trajectory. A refused call is answered as refused, and the agent carries on.

**How a composition ends.** It stops at the first step that does not finish
(any stop reason but ``end_turn`` or ``stop_sequence``; a handoff's source
excepted), and between steps once its own budget is spent or its time is up.
Its :class:`CompositionResult` holds the output, data, model and stop reason
of the step it ended with (or ``"budget"`` or ``"timeout"`` when its own limit
stopped it between steps), the trajectory, gate verdicts, summaries, usage and
cost of every step in order, and each step's own
:class:`~adapt_agent.harness.result.RunResult` in :attr:`CompositionResult.steps`.
It scores with :func:`~adapt_agent.optimization.evals.evaluate_agent` and the
extractors as a single run's result does.

**Tuning.** :meth:`Composition.parameters` lists each step's parameters (named
``<agent>.*``, so the steps' names must differ) and the composition's own:
``<name>.max_iterations`` and ``<name>.exit_loop.description`` for a loop,
``<name>.transfer_to_<agent>.description`` for a handoff. Each is bound to the
live object, so ``OptimizableAgent(composition.run,
parameters=composition.parameters())`` can apply a config to them.
:meth:`Composition.optimize` tunes them all in one call, as
:meth:`Agent.optimize <adapt_agent.harness.Agent.optimize>` tunes an agent's,
and each runner's ``tuned=`` applies the config it wrote when the composition
is built (see :mod:`adapt_agent.harness.tuning`).

A step is a harness ``Agent``; a composition is not a step of another
composition. Compositions are not checkpointed or paused, and keep no run log
of their own (each agent's own run log still records its runs). A step's run
cannot pause either, as a sub-agent's cannot (see
:mod:`adapt_agent.harness.resume`): under ``approve=DEFER`` its asks are
refused, a call to a deferred tool is answered as not run, and an agent's
``checkpoints=`` store keeps nothing for a step, since a step alone could not
carry the composition on.
"""

from __future__ import annotations

import asyncio
import copy
import dataclasses
import inspect
import json
import os
import time
import uuid
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from typing import Any, ClassVar

from adapt_agent.core.governance import GovernanceGate
from adapt_agent.core.messages import Message
from adapt_agent.harness._redaction import public
from adapt_agent.harness.agent import (
    Agent,
    Approver,
    _approve_all,
    _attr,
    _count,
    _description,
    _positive_int,
    _run_to_completion,
)
from adapt_agent.harness.budget import Budget, Spend, require_price
from adapt_agent.harness.control import EXIT_LOOP, ControlTool, exit_tool, transfer_tool
from adapt_agent.harness.loop import _as_text, _Run
from adapt_agent.harness.result import GateVerdict, RunResult, Summary
from adapt_agent.harness.subagents import FINISHED, ParentRun, models_of
from adapt_agent.harness.taint import CLEAN, Carried, Taint
from adapt_agent.harness.tools import render_result
from adapt_agent.harness.tuning import TuningReport, apply_tuned, tuning_target
from adapt_agent.harness.tuning import optimize as _optimize
from adapt_agent.integrations._common import _end_trace_error, gate_view
from adapt_agent.optimization.extractors import ToolCall, Trajectory
from adapt_agent.optimization.parameters import Parameter, ParameterKind

#: The trace operation for one run of a composition.
OPERATION = "harness.composition"

#: What a handoff's target is given as its input: the conversation so far, as
#: text. ``{transcript}`` starts with the user's input.
HANDOVER = (
    "[Agent {source!r} has handed this conversation to you, agent {target!r}. Carry it on "
    "from where it stands. The conversation so far:]\n\n{transcript}"
)

#: A parallel's join: a function of the branches' answers, by agent name,
#: returning the composition's answer as text (or a coroutine function).
Join = Callable[[dict[str, str]], str | Awaitable[str]]

#: A loop's stopping rule: a function of a round's answer, true to stop (or a
#: coroutine function).
Until = Callable[[str], Any]


@dataclasses.dataclass
class CompositionResult(RunResult):
    """What a run of a :class:`Composition` returns: a
    :class:`~adapt_agent.harness.result.RunResult` for the whole run, and each
    step's own.

    The fields a run result has read as follows (see the module docstring):

    * ``output``, ``data``, ``model``, ``provider`` and ``messages``: those of
      the step the composition ended with. After a :func:`parallel` join
      function, ``output`` is the function's text, and ``data`` and
      ``messages`` are empty.
    * ``stop_reason``: that step's, or ``"budget"`` or ``"timeout"`` when the
      composition's own limit stopped it between steps.
    * ``trajectory``, ``decisions`` and ``summaries``: every step's, in the
      order of :attr:`steps`; ``trajectory.steps`` counts every model call.
    * ``usage``, ``cost_usd``: the composition's spend, every step's included.
    * ``fallback_calls``: summed over the steps.
    * ``taint_level``, ``taint_sources``: every source any step read.
    * ``agent``, ``run_id``, ``duration_s``: the composition's name, its run's
      id (also its trace's) and its wall-clock seconds.

    Attributes:
        steps: Each step's own result, in the order the steps ran: a
            parallel's branches in the order given, then its join agent.
        kind: ``"sequence"``, ``"parallel"``, ``"loop"`` or ``"handoff"``.
    """

    steps: list[RunResult] = dataclasses.field(default_factory=list)
    kind: str = ""

    def to_record(self) -> dict[str, Any]:
        """The run as JSON-safe data: a run's record, with ``composition``
        (the kind) and each step's own record under ``steps``."""
        record = super().to_record()
        record["composition"] = self.kind
        record["steps"] = [step.to_record() for step in self.steps]
        return record


class Composition:
    """Several harness agents run as one; made by :func:`sequence`,
    :func:`parallel`, :func:`loop` and :func:`handoff`.

    The options every composition takes follow the
    :class:`~adapt_agent.harness.Agent` arguments of the same names:

    Args:
        name: The composition's name: its trace label, the ``agent`` of its
            result, and the prefix of its own parameters. It must differ from
            its agents' names, which must differ from each other.
        budget: A :class:`~adapt_agent.harness.budget.Budget` for the whole
            run, every step's spend included, on top of each agent's own. A
            cost budget needs a known price for every model any step, or a
            sub-agent below one, can answer with.
        max_seconds: Wall-clock limit for the whole run, on top of each
            agent's own (``None``: no limit).
        gate: The gate a step whose agent was given none runs under. Without
            one, such a step runs under a gate with no controls, as the agent
            would on its own. It also screens a :func:`parallel` join
            function's text with its output check.
        approve: The approver for an ``ask`` in a step whose agent was given
            no approver (``approve=None``): an
            :data:`~adapt_agent.harness.agent.Approver`, ``True``, or ``None`` /
            ``False`` to refuse (the default, failing closed).
        observer: An :class:`~adapt_agent.observability.AgentObserver`; the
            run gets a trace, with each step's trace under it.
    """

    #: Lets code outside the harness (the optimisation stack) recognise a
    #: composition without importing this module.
    _adapt_harness_composition: ClassVar[bool] = True
    #: ``"sequence"``, ``"parallel"``, ``"loop"`` or ``"handoff"``.
    kind: ClassVar[str] = ""
    #: The tuned config applied when the composition was built (``tuned=``; a
    #: :class:`~adapt_agent.optimization.optimizers.TunedConfig`, with its
    #: ``provenance``), or ``None``.
    tuned_config: dict[str, Any] | None = None

    def __init__(
        self,
        agents: Iterable[Agent],
        *,
        name: str,
        budget: Budget | None = None,
        max_seconds: float | None = None,
        gate: GovernanceGate | None = None,
        approve: bool | Approver | None = None,
        observer: Any = None,
    ):
        if not isinstance(name, str) or not name:
            raise ValueError("name must be a non-empty string")
        if budget is not None and not isinstance(budget, Budget):
            raise TypeError(f"budget must be a Budget, not {type(budget).__name__}")
        if max_seconds is not None and (
            isinstance(max_seconds, bool)
            or not isinstance(max_seconds, (int, float))
            or not max_seconds > 0
        ):
            raise ValueError(f"max_seconds must be a positive number, not {max_seconds!r}")
        if gate is not None and not isinstance(gate, GovernanceGate):
            raise TypeError(f"gate must be a GovernanceGate, not {type(gate).__name__}")
        if approve is not None and not isinstance(approve, bool) and not callable(approve):
            raise TypeError(
                f"approve must be an approver function, True, False or None, not "
                f"{type(approve).__name__}"
            )
        members = list(agents)
        named: dict[str, Agent] = {}
        for member in members:
            if not isinstance(member, Agent):
                raise TypeError(
                    f"a composition's steps are harness Agents, not {type(member).__name__}"
                )
            if member.name in named or member.name == name:
                raise ValueError(
                    f"{member.name!r} names two members of composition {name!r}; each member "
                    "is a different agent, and each agent, and the composition, needs a name of "
                    "its own, as their parameters are named by them"
                )
            named[member.name] = member
        self.name = name
        self.budget = budget
        self.max_seconds = max_seconds
        self.gate = gate
        # The gate a step given none runs under: never no gate at all.
        self._base_gate: GovernanceGate = (
            gate if gate is not None else GovernanceGate(agent_id=name)
        )
        self.approve = approve
        self.observer = observer
        _require_prices(self.budget, members, name)

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(name={self.name!r}, agents={[a.name for a in self.agents]!r})"
        )

    @property
    def agents(self) -> list[Agent]:
        """Every agent the composition runs, in order, each once."""
        raise NotImplementedError

    @property
    def approver(self) -> Approver | None:
        """The approver in force for its steps, or ``None`` when asks are refused."""
        if self.approve is True:
            return _approve_all
        if self.approve is None or self.approve is False:
            return None
        return self.approve

    # -- running ----------------------------------------------------------------

    def run(self, input_data: Any, *, deps: Any = None) -> CompositionResult:
        """Run the composition on ``input_data`` and wait for the result.

        As :meth:`Agent.run <adapt_agent.harness.Agent.run>`: model calls use
        each provider's synchronous client on a worker thread, and it works
        inside a running event loop. ``deps`` go to every step, by reference,
        and are never recorded.

        Raises:
            SecurityBlockedError: A step's gate blocked its input or its
                answer (or, with ``on_block="raise"``, a call or a result),
                or the composition's gate blocked a join function's text.
            ValueError: A cost budget has no price for a model a step can
                answer with (a tuned model, say).
        """
        return _run_to_completion(lambda: self._execute(input_data, deps, sync_model=True))

    async def arun(self, input_data: Any, *, deps: Any = None) -> CompositionResult:
        """Async twin of :meth:`run`, using each provider's async client."""
        return await self._execute(input_data, deps, sync_model=False)

    async def _execute(self, input_data: Any, deps: Any, *, sync_model: bool) -> CompositionResult:
        # Again at each start: a tuned config may have changed a step's model.
        _require_prices(self.budget, self.agents, self.name)
        return await _CompositionRun(self, deps=deps, sync_model=sync_model).execute(input_data)

    async def _compose(self, run: _CompositionRun, input_data: Any) -> _Ending:
        raise NotImplementedError

    # -- tuning -------------------------------------------------------------------

    def parameters(self) -> list[Parameter]:
        """Every step's :meth:`~adapt_agent.harness.Agent.parameters` (named
        ``<agent>.*``), then the composition's own (``<name>.*``), each bound to
        the live object it tunes.

        Raises:
            ValueError: Two parameters would share a name.
        """
        params = [param for agent in self.agents for param in agent.parameters()]
        for param in self._own_parameters():
            param.component = self.name
            param.metadata.setdefault("framework", "adapt_harness")
            param.metadata["composition"] = self.kind
            params.append(param)
        seen: set[str] = set()
        for param in params:
            if param.name in seen:
                raise ValueError(
                    f"two parameters of composition {self.name!r} are named {param.name!r}; "
                    "rename an agent"
                )
            seen.add(param.name)
        return params

    def _own_parameters(self) -> list[Parameter]:
        return []

    def optimize(
        self,
        dataset: Any,
        *,
        metrics: Any = None,
        judge: Any = None,
        primary_metric: str | None = None,
        val_dataset: Any = None,
        max_evals: int = 60,
        max_cost: float | None = None,
        constraints: Mapping[str, Any] | None = None,
        allow_small_sample: bool = False,
        out: str | os.PathLike[str] | None = None,
        deps: Any = None,
        **options: Any,
    ) -> TuningReport:
        """Tune this composition's :meth:`parameters` against ``dataset``, in
        one search, as :meth:`Agent.optimize <adapt_agent.harness.Agent.optimize>`
        tunes an agent's::

            report = pipeline.optimize(golden, metrics=["exact_match"], out="tuned.yaml")
            pipeline = sequence(researcher, writer, tuned="tuned.yaml")  # the next start

        Every row runs the whole composition, so a change to one step is
        scored by the answer the composition gives. The parameters are each
        step's (``<agent>.system_prompt`` and the rest) and the
        composition's own (``<name>.max_iterations``,
        ``<name>.exit_loop.description``,
        ``<name>.transfer_to_<agent>.description``), and the search changes
        them in place, on the step agents themselves: do not serve from the
        composition, or from its agents, while it is tuned. A change is kept
        only when its gain passes the paired significance test, and ``out``
        gets what was kept, as ``{agent or composition name: {parameter:
        value}}``, for a person to review and for ``tuned=`` to load.

        The search's own runs are not written to any agent's run log, nor
        kept in a checkpoint store. A run that pauses for a person (an agent
        under ``approve=DEFER``, or a deferred tool) is never resumed and
        never scored as a finished one: its row counts as failed (see
        :func:`~adapt_agent.optimization.evaluation.require_finished`).

        Args:
            dataset, metrics, judge, primary_metric, val_dataset, max_evals,
            allow_small_sample, out, deps:
                As for :meth:`Agent.optimize <adapt_agent.harness.Agent.optimize>`.
            max_cost: The most the search may spend, in USD. It needs a known
                price for every model any of the composition's agents can
                answer with (each one's model, model candidates and fallbacks,
                and its sub-agents'), or it raises ``ValueError`` before
                anything runs.
            constraints: Limits a kept change must respect, relative to the
                untuned composition, as for ``Agent.optimize``. A cost
                constraint needs known prices, as ``max_cost`` does.
            **options: Passed to ``make_default_optimizer``, as for
                ``Agent.optimize``. ``agent_factory`` must build a fresh
                composition with the same names; each copy is given ``deps``,
                and none of its agents logs or checkpoints its runs.

        Returns:
            A :class:`~adapt_agent.harness.tuning.TuningReport` whose ``agent``
            is the composition's name and ``kind`` its kind. Its run metrics
            are empty unless the composition keeps a run log of its own.
        """
        return _optimize(
            self,
            dataset,
            metrics=metrics,
            judge=judge,
            primary_metric=primary_metric,
            val_dataset=val_dataset,
            max_evals=max_evals,
            max_cost=max_cost,
            constraints=constraints,
            allow_small_sample=allow_small_sample,
            out=out,
            deps=deps,
            run_log=None,
            options=dict(options),
        )

    def _tuned(self, tuned: str | os.PathLike[str] | None) -> Composition:
        """Apply the tuned config at ``tuned``, if one is given, as the
        composition is built, as ``Agent(tuned=)`` applies one; return the
        composition.

        Strict: a key that names none of :meth:`parameters` (a config tuned
        for another agent or composition, or a misspelt name) or a value out
        of bounds raises ``ConfigApplyError``, and nothing is written. A
        config tuned against other values than the composition now holds is
        applied with a ``UserWarning``. Since a step's model may have been
        tuned, every model is then priced again under the composition's cost
        budget and each agent's own; if one has no price the config is taken
        back off before ``ValueError`` is raised, so no call is ever made at
        an unknown cost.
        """
        if tuned is None:
            return self
        before = tuning_target(self).snapshot()
        config = apply_tuned(self, tuned)
        try:
            _require_prices(self.budget, self.agents, self.name)
            for agent in self.agents:  # each agent's own budget, its sub-agents' models included
                for model in models_of([agent]):
                    require_price(agent.budget, model, agent=agent.name)
        except ValueError:
            tuning_target(self).restore(before)
            raise
        self.tuned_config = config
        return self


class Sequential(Composition):
    """Agents run in turn, each on the answer of the one before; made by :func:`sequence`."""

    kind = "sequence"

    def __init__(self, steps: Sequence[Agent], **options: Any):
        if not steps:
            raise ValueError("a sequence needs at least one agent")
        super().__init__(steps, **options)
        #: The agents, in the order they run.
        self.steps: tuple[Agent, ...] = tuple(steps)

    @property
    def agents(self) -> list[Agent]:
        return list(self.steps)

    async def _compose(self, run: _CompositionRun, input_data: Any) -> _Ending:
        results: list[RunResult] = []
        given, taint = input_data, CLEAN
        for agent in self.steps:
            if run.limit() is not None:
                break
            _, result = await run.step(agent, given, taint=taint)
            results.append(result)
            if result.stop_reason not in FINISHED:
                break
            # The next step reads this answer, which this step's model wrote.
            given, taint = result.output, _carried(result)
        return _Ending(results, results[-1] if results else None)


class Parallel(Composition):
    """Agents run at once on copies of the input, then joined; made by :func:`parallel`."""

    kind = "parallel"

    def __init__(
        self, branches: Sequence[Agent], *, join: Join | Agent | None = None, **options: Any
    ):
        if not branches:
            raise ValueError("a parallel needs at least one agent")
        if join is not None and not isinstance(join, Agent) and not callable(join):
            raise TypeError(
                f"join must be a function of the answers, an Agent or None, not "
                f"{type(join).__name__}"
            )
        super().__init__([*branches, *([join] if isinstance(join, Agent) else [])], **options)
        #: The agents that run at once, in the order their results are kept.
        self.branches: tuple[Agent, ...] = tuple(branches)
        #: How the branches' answers become the composition's: a function, an
        #: agent, or ``None`` for the answers as a JSON object by agent name.
        self.join = join

    @property
    def agents(self) -> list[Agent]:
        return [*self.branches, *([self.join] if isinstance(self.join, Agent) else [])]

    async def _compose(self, run: _CompositionRun, input_data: Any) -> _Ending:
        if run.limit() is not None:
            return _Ending([], None)
        tasks = [
            # Each branch gets its own copy of the input, so none sees another's changes.
            asyncio.ensure_future(run.step(agent, copy.deepcopy(input_data), taint=CLEAN))
            for agent in self.branches
        ]
        results = [result for _, result in await _all(tasks)]
        unfinished = next((r for r in results if r.stop_reason not in FINISHED), None)
        if unfinished is not None:
            return _Ending(results, unfinished)
        answers = {
            agent.name: result.output for agent, result in zip(self.branches, results, strict=True)
        }
        join = self.join
        if isinstance(join, Agent):
            if run.limit() is not None:
                return _Ending(results, results[-1])
            # The join agent reads every branch's answer, so it starts with all their taint.
            read = Taint()
            for result in results:
                read.add(*_carried(result))
            _, joined = await run.step(join, answers, taint=read.carried())
            return _Ending([*results, joined], joined)
        text: Any
        if join is None:
            text = json.dumps(answers, ensure_ascii=False)
        else:
            text = join(dict(answers))
            if inspect.isawaitable(text):
                text = await text
            if not isinstance(text, str):
                raise TypeError(f"{self.name!r}: join must return text, not {type(text).__name__}")
        # The composition's answer, new text no step's gate has seen: screened
        # by the composition's gate as any final answer is.
        await run.gate.areview_output(text)
        return _Ending(results, results[-1], output=text)


class Loop(Composition):
    """One agent run round after round on its previous answer; made by :func:`loop`."""

    kind = "loop"

    def __init__(
        self,
        agent: Agent,
        *,
        until: Until | None = None,
        max_iterations: int,
        exit_description: str | None = None,
        **options: Any,
    ):
        _positive_int("max_iterations", max_iterations)
        if until is not None and not callable(until):
            raise TypeError(f"until must be a function of the answer, not {type(until).__name__}")
        super().__init__([agent], **options)
        if EXIT_LOOP in agent.toolbox:
            raise ValueError(
                f"agent {agent.name!r} has a tool named {EXIT_LOOP!r}, the name of the tool a "
                "loop offers"
            )
        #: The agent each round runs.
        self.agent = agent
        #: Stops the loop once it holds for a round's answer; ``None``: never.
        self.until = until
        #: The most rounds one run makes; tunable as ``<name>.max_iterations``.
        self.max_iterations = max_iterations
        #: The ``exit_loop`` tool each round is offered; its description is
        #: tunable as ``<name>.exit_loop.description``.
        self.exit_tool: ControlTool = exit_tool(exit_description)

    @property
    def agents(self) -> list[Agent]:
        return [self.agent]

    async def _compose(self, run: _CompositionRun, input_data: Any) -> _Ending:
        results: list[RunResult] = []
        given, taint = input_data, CLEAN
        for _ in range(self.max_iterations):
            if run.limit() is not None:
                break
            step, result = await run.step(
                self.agent, given, taint=taint, controls=(self.exit_tool,)
            )
            results.append(result)
            if result.stop_reason not in FINISHED or step.exit_requested:
                break
            if self.until is not None and await _holds(self.until, result.output):
                break
            # The next round reads this answer, which this round's model wrote.
            given, taint = result.output, _carried(result)
        return _Ending(results, results[-1] if results else None)

    def _own_parameters(self) -> list[Parameter]:
        return [
            _attr(
                self,
                "max_iterations",
                f"{self.name}.max_iterations",
                ParameterKind.HYPERPARAM,
                check=_count,
                bounds=(1, max(2 * self.max_iterations, 2)),
                step=1,
            ),
            _attr(
                self.exit_tool,
                "description",
                f"{self.name}.{EXIT_LOOP}.description",
                ParameterKind.PROMPT,
                check=_description,
            ),
        ]


class Handoff(Composition):
    """A first agent that may hand the conversation to another; made by :func:`handoff`."""

    kind = "handoff"

    def __init__(
        self,
        agent: Agent,
        *,
        to: Iterable[Agent],
        max_handoffs: int = 1,
        descriptions: Mapping[str, str] | None = None,
        **options: Any,
    ):
        targets = tuple(to)
        if not targets:
            raise ValueError("a handoff needs at least one agent to hand to")
        _positive_int("max_handoffs", max_handoffs)
        super().__init__([agent, *targets], **options)
        given = dict(descriptions or {})
        unknown = [key for key in given if key not in {t.name for t in targets}]
        if unknown:
            raise ValueError(f"descriptions name agents that are not targets: {unknown!r}")
        #: The agent that starts the conversation.
        self.first = agent
        #: The agents it may hand the conversation to.
        self.targets: tuple[Agent, ...] = targets
        #: The most handoffs in one run: 1 (the default) lets only the first
        #: agent hand off; more lets a target hand on to another target.
        self.max_handoffs = max_handoffs
        #: The ``transfer_to_<agent>`` tool for each target, by the target's
        #: name; each description is tunable as
        #: ``<name>.transfer_to_<agent>.description``.
        self.transfers: dict[str, ControlTool] = {
            target.name: transfer_tool(target.name, given.get(target.name)) for target in targets
        }
        for member in self.agents:
            taken = [t.name for t in self.transfers.values() if t.name in member.toolbox]
            if taken:
                raise ValueError(
                    f"agent {member.name!r} has a tool named {taken[0]!r}, the name of a tool "
                    "the handoff offers"
                )

    @property
    def agents(self) -> list[Agent]:
        return [self.first, *self.targets]

    def _offered(self, agent: Agent, handoffs: int) -> tuple[ControlTool, ...]:
        """The transfer tools ``agent`` is offered after ``handoffs`` handoffs:
        one per target but itself, while the bound leaves room for one more."""
        if handoffs >= self.max_handoffs:
            return ()
        return tuple(tool for name, tool in self.transfers.items() if name != agent.name)

    async def _compose(self, run: _CompositionRun, input_data: Any) -> _Ending:
        results: list[RunResult] = []
        targets = {target.name: target for target in self.targets}
        agent, given, taint, handoffs = self.first, input_data, CLEAN, 0
        transcript = [f"user: {_as_text(input_data)}"]
        while run.limit() is None:
            step, result = await run.step(
                agent, given, taint=taint, controls=self._offered(agent, handoffs)
            )
            results.append(result)
            if result.stop_reason != "handoff" or step.handed_to is None:
                break
            target = targets[step.handed_to]
            handoffs += 1
            transcript.extend(_transcript(step, given))
            run.note(
                "handoff",
                f"{agent.name} handed the conversation to {target.name}",
                {"from": agent.name, "to": target.name},
            )
            # The target reads the conversation, which this step's model wrote:
            # it starts with this step's taint, and its input check screens it.
            given = HANDOVER.format(
                source=agent.name, target=target.name, transcript="\n".join(transcript)
            )
            agent, taint = target, _carried(result)
        return _Ending(results, results[-1] if results else None)

    def _own_parameters(self) -> list[Parameter]:
        return [
            _attr(
                tool,
                "description",
                f"{self.name}.{tool.name}.description",
                ParameterKind.PROMPT,
                check=_description,
            )
            for tool in self.transfers.values()
        ]


# -- the runners ---------------------------------------------------------------------


def sequence(
    *agents: Agent,
    name: str = "sequence",
    budget: Budget | None = None,
    max_seconds: float | None = None,
    gate: GovernanceGate | None = None,
    approve: bool | Approver | None = None,
    observer: Any = None,
    tuned: str | os.PathLike[str] | None = None,
) -> Sequential:
    """Run ``agents`` in turn, each on the answer of the one before.

    The first agent gets the input; each later one gets the answer of the one
    before it as its input (a typed answer's JSON text), which its gate's
    input check screens, and starts with that agent's taint. The sequence
    stops at the first agent that does not finish. The options are as for
    :class:`Composition`, and:

    Args:
        tuned: A tuned config to apply as the composition is built: a file
            :meth:`Composition.optimize` wrote (``out=``). It is applied as
            ``Agent(tuned=...)`` applies one, to the step agents and the
            composition: a name none of :meth:`Composition.parameters` has
            (a config tuned for another agent or composition) or a value out
            of bounds raises :class:`~adapt_agent.exceptions.ConfigApplyError`
            and nothing is written; a config tuned against other values than
            they now hold is applied with a ``UserWarning``; and under a cost
            budget, the composition's or an agent's own, a step's tuned model
            needs a known price, or ``ValueError`` is raised and the config
            is taken back off. ``None`` (the default): nothing is applied.
    """
    made = Sequential(
        agents,
        name=name,
        budget=budget,
        max_seconds=max_seconds,
        gate=gate,
        approve=approve,
        observer=observer,
    )
    made._tuned(tuned)
    return made


def parallel(
    *agents: Agent,
    join: Join | Agent | None = None,
    name: str = "parallel",
    budget: Budget | None = None,
    max_seconds: float | None = None,
    gate: GovernanceGate | None = None,
    approve: bool | Approver | None = None,
    observer: Any = None,
    tuned: str | os.PathLike[str] | None = None,
) -> Parallel:
    """Run ``agents`` at once, each on its own copy of the input, then join
    their answers.

    Args:
        join: How the answers become the composition's answer, once every
            agent has finished (if one does not, the composition stops there,
            with its stop reason, and nothing is joined):

            * a function (or coroutine function) of the answers, a
              ``{agent name: answer}`` dict in the order the agents were
              given, returning text, which the composition's gate screens
              with its output check;
            * an :class:`~adapt_agent.harness.Agent`, run as a last step with
              that dict as its input (sent to the model as JSON, and screened
              by its gate's input check like any input), starting with the
              taint of every branch;
            * ``None`` (the default): the dict as JSON text, screened as a
              function's text is.

    The other options are as for :class:`Composition`, and ``tuned`` as for
    :func:`sequence`. If an agent raises, the others are cancelled and the
    error is raised.
    """
    made = Parallel(
        agents,
        join=join,
        name=name,
        budget=budget,
        max_seconds=max_seconds,
        gate=gate,
        approve=approve,
        observer=observer,
    )
    made._tuned(tuned)
    return made


def loop(
    agent: Agent,
    *,
    max_iterations: int,
    until: Until | None = None,
    exit_description: str | None = None,
    name: str = "loop",
    budget: Budget | None = None,
    max_seconds: float | None = None,
    gate: GovernanceGate | None = None,
    approve: bool | Approver | None = None,
    observer: Any = None,
    tuned: str | os.PathLike[str] | None = None,
) -> Loop:
    """Run ``agent`` round after round, each round on the previous round's answer.

    Each round is a fresh run, which starts with the previous round's taint.
    The loop ends after a round once any of these holds:

    * ``until(answer)`` is true for the round's answer (``until`` may be a
      coroutine function);
    * the agent called ``exit_loop`` and the gate passed the call: it is
      answered, the round carries on to its answer, and no further round runs;
    * ``max_iterations`` rounds have run (required; tunable as
      ``<name>.max_iterations``);
    * the round did not finish (a limit, a refusal), or the composition's own
      budget or time limit is reached.

    Args:
        max_iterations: The most rounds in one run.
        until: A function of a round's answer, true to stop; ``None``: only
            ``exit_loop`` and the limits end the loop.
        exit_description: What the model is told ``exit_loop`` is for;
            tunable as ``<name>.exit_loop.description``.

    The other options are as for :class:`Composition`, and ``tuned`` as for
    :func:`sequence`.
    """
    made = Loop(
        agent,
        max_iterations=max_iterations,
        until=until,
        exit_description=exit_description,
        name=name,
        budget=budget,
        max_seconds=max_seconds,
        gate=gate,
        approve=approve,
        observer=observer,
    )
    made._tuned(tuned)
    return made


def handoff(
    agent: Agent,
    *,
    to: Iterable[Agent],
    max_handoffs: int = 1,
    descriptions: Mapping[str, str] | None = None,
    name: str = "handoff",
    budget: Budget | None = None,
    max_seconds: float | None = None,
    gate: GovernanceGate | None = None,
    approve: bool | Approver | None = None,
    observer: Any = None,
    tuned: str | os.PathLike[str] | None = None,
) -> Handoff:
    """Run ``agent``, which may hand the conversation to one of the agents in ``to``.

    ``agent`` is offered a ``transfer_to_<target>`` tool for each target. The
    gate checks a call to one as it checks any call. Once one passes, the
    agent's run ends with ``stop_reason="handoff"``, any later calls in that
    turn are answered as not run, and the target carries the conversation on:

    * its input is the conversation so far, as text (:data:`HANDOVER`): the
      user's input, then each agent's text, its tool calls and what they
      returned, less what the gate kept from view. Text only, so it is valid
      for any provider, whatever tools the target has. Its gate's input check
      screens it;
    * it starts with the taint of the agent that handed it on;
    * its answer is the composition's.

    Args:
        to: The agents the conversation may be handed to (names must differ).
        max_handoffs: The most handoffs in one run. With 1 (the default) only
            ``agent`` hands off. With more, a target is offered a transfer to
            each other target, never back to ``agent``, while the count is
            below the limit.
        descriptions: What the model is told each transfer tool is for, by
            target name; tunable as ``<name>.transfer_to_<target>.description``.

    The other options are as for :class:`Composition`, and ``tuned`` as for
    :func:`sequence`.
    """
    made = Handoff(
        agent,
        to=to,
        max_handoffs=max_handoffs,
        descriptions=descriptions,
        name=name,
        budget=budget,
        max_seconds=max_seconds,
        gate=gate,
        approve=approve,
        observer=observer,
    )
    made._tuned(tuned)
    return made


# -- one run ------------------------------------------------------------------------


@dataclasses.dataclass
class _Ending:
    """How a composition's run ended: every step's result in order, the one
    it ended with, and a join function's text in place of that one's output."""

    results: list[RunResult]
    last: RunResult | None
    output: str | None = None


class _CompositionRun:
    """One run of a composition: what its steps share. Internal.

    Each step is a :class:`~adapt_agent.harness.loop._Run` given a
    :class:`~adapt_agent.harness.subagents.ParentRun` made from this run, as a
    sub-agent's run is given one made from its parent's: so the steps add to
    this run's spend, are bounded by its budget and deadline, and inherit its
    gate, approver and observer exactly as a sub-agent inherits its parent's.
    """

    def __init__(self, composition: Composition, *, deps: Any, sync_model: bool):
        self.composition = composition
        #: Given to every step by reference; never recorded.
        self.deps = deps
        self.sync_model = sync_model
        self.run_id = uuid.uuid4().hex
        #: The run's spend: every step's spend is added to it as it is spent.
        self.spend = Spend()
        self.deadline: float | None = None
        self.observer = composition.observer
        self.approver = composition.approver
        base = composition._base_gate
        # Relabelled with the composition's name for its own check (a join's text).
        self.gate = (
            gate_view(base, agent_id=composition.name, observer=self.observer)
            if type(base) is GovernanceGate
            else base
        )
        #: The composition's own limit that stopped it between steps, if any.
        self.stopped: str | None = None
        #: The run's state (see RunContext.state), shared by every step, as a
        #: sub-agent shares its parent's: what a step's tools write there, a
        #: later step's tools and policy rules read. It starts empty and is
        #: kept nowhere once the run ends.
        self.state: dict[str, Any] = {}

    async def execute(self, input_data: Any) -> CompositionResult:
        composition = self.composition
        started = time.monotonic()
        if composition.max_seconds is not None:
            self.deadline = started + composition.max_seconds
        observer = self.observer
        if observer is not None:
            metadata = {
                "composition": composition.kind,
                "steps": [agent.name for agent in composition.agents],
            }
            observer.start_trace(self.run_id, composition.name, OPERATION, metadata)
        try:
            ending = await composition._compose(self, input_data)
        except BaseException as exc:  # CancelledError derives from BaseException
            if observer is not None:
                _end_trace_error(observer, self.run_id, exc)
            raise
        if observer is not None:
            observer.end_trace(self.run_id, status="completed")
        return self._result(ending, time.monotonic() - started)

    def _parent(self) -> ParentRun:
        """This run as each step's run sees it (see :class:`ParentRun`)."""
        budget = self.composition.budget
        return ParentRun(
            agent=self.composition.name,
            run_id=self.run_id,
            depth=-1,
            spend=self.spend,
            limits=((self.spend, budget),) if budget is not None else (),
            deadline=self.deadline,
            approver=self.approver,
            gate=self.composition._base_gate,
            observer=self.observer,
            span_id=self.run_id if self.observer is not None else None,
            state=self.state,
        )

    async def step(
        self,
        agent: Agent,
        input_data: Any,
        *,
        taint: Carried,
        controls: Sequence[ControlTool] = (),
    ) -> tuple[_Run, RunResult]:
        """Run ``agent`` as a step of this run, on ``input_data``, starting
        with ``taint`` and offered ``controls``; return its run and result."""
        run = _Run(
            agent,
            self.sync_model,
            deps=self.deps,
            parent=self._parent(),
            taint=taint,
            controls=controls,
        )
        return run, await run.execute(input_data, ())

    def limit(self) -> str | None:
        """The composition's own limit that stops it before its next step, if any."""
        if self.stopped is None:
            if self.spend.reached(self.composition.budget) is not None:
                self.stopped = "budget"
            elif self.deadline is not None and time.monotonic() >= self.deadline:
                self.stopped = "timeout"
        return self.stopped

    def note(self, kind: str, description: str, metadata: dict[str, Any]) -> None:
        """Add an event to the composition's trace, if it has one."""
        if self.observer is not None:
            self.observer.log_event(self.run_id, kind, description, metadata=metadata)

    def _result(self, ending: _Ending, duration_s: float) -> CompositionResult:
        last = ending.last
        joined = ending.output is not None
        calls: list[ToolCall] = []
        turns = 0
        decisions: list[GateVerdict] = []
        summaries: list[Summary] = []
        read = Taint()
        for result in ending.results:
            calls.extend(result.trajectory.tool_calls)
            turns += result.trajectory.steps or 0
            decisions.extend(result.decisions)
            summaries.extend(result.summaries)
            read.add(*_carried(result))
        level, sources = read.carried()
        output = ending.output if ending.output is not None else (last.output if last else "")
        return CompositionResult(
            output=output,
            messages=[] if joined or last is None else list(last.messages),
            trajectory=Trajectory(calls, turns),
            decisions=decisions,
            usage=self.spend.usage,
            cost_usd=self.spend.cost,
            stop_reason=self.stopped or (last.stop_reason if last else "end_turn"),
            model=last.model if last else "",
            run_id=self.run_id,
            duration_s=duration_s,
            agent=self.composition.name,
            summaries=summaries,
            data=None if joined or last is None else last.data,
            provider=last.provider if last else "",
            fallback_calls=sum(result.fallback_calls for result in ending.results),
            taint_level=level,
            taint_sources=sources,
            steps=list(ending.results),
            kind=self.composition.kind,
        )


# -- helpers --------------------------------------------------------------------------


def _carried(result: RunResult) -> Carried:
    """What ``result``'s run read, to start a run that reads its answer from."""
    return result.taint_level, result.taint_sources


def _require_prices(budget: Budget | None, agents: Iterable[Agent], name: str) -> None:
    """Refuse a cost budget with no known price for a model one of ``agents``,
    or a sub-agent below one, can answer with (or be tuned to)."""
    if budget is None or budget.cost is None:
        return
    for model in models_of(agents, candidates=True):
        require_price(budget, model, agent=name)


async def _all(
    tasks: Sequence[asyncio.Future[tuple[_Run, RunResult]]],
) -> list[tuple[_Run, RunResult]]:
    """The results of ``tasks``, in order. If one raises, the others are
    cancelled, and the first error (in order) is raised once all have stopped."""
    try:
        await asyncio.wait(tasks, return_when=asyncio.FIRST_EXCEPTION)
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    for task in tasks:
        if not task.cancelled() and task.exception() is not None:
            raise task.exception()  # type: ignore[misc]
    return [task.result() for task in tasks]


async def _holds(until: Until, output: str) -> bool:
    answer = until(output)
    if inspect.isawaitable(answer):
        answer = await answer
    return bool(answer)


def _transcript(run: _Run, given: Any) -> list[str]:
    """A step's conversation as lines of text, for the agent it was handed to.

    Its example turns, and the input it was given (already in the
    transcript), are left out. Each message is shown as a stream would show it
    (see :mod:`~adapt_agent.harness._redaction`): a turn whose text the gate
    withheld reads as withheld, and a call the gate never passed as the model
    wrote it shows by name only. Provider blocks (thinking and the like) are
    left out, as they mean nothing to another agent.
    """
    messages = run.messages[run._kept :]
    if messages and messages[0] == Message.user(_as_text(given)):
        messages = messages[1:]
    name = run.agent.name
    called: dict[str, str] = {}
    lines: list[str] = []
    for message in messages:
        shown = public(message)
        if shown.role == "assistant":
            if shown.text:
                lines.append(f"{name}: {shown.text}")
            for call in shown.tool_calls:
                called[call.id] = call.name
                arguments = (
                    f" with {render_result(dict(call.arguments))[0]}" if call.arguments else ""
                )
                lines.append(f"{name} called {call.name}{arguments}")
            continue
        for result in shown.tool_results:
            tool = called.get(result.tool_use_id, "a tool")
            verb = "answered with an error" if result.is_error else "returned"
            lines.append(f"{tool} {verb}: {result.content}")
        if shown.text:
            lines.append(f"user: {shown.text}")
    return lines


__all__ = [
    "HANDOVER",
    "OPERATION",
    "Composition",
    "CompositionResult",
    "Handoff",
    "Join",
    "Loop",
    "Parallel",
    "Sequential",
    "Until",
    "handoff",
    "loop",
    "parallel",
    "sequence",
]
