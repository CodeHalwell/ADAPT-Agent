"""The harness agent: configuration, declared parameters, ``run()`` / ``arun()``."""

from __future__ import annotations

import asyncio
import contextvars
import dataclasses
import os
import warnings
from collections.abc import (
    AsyncGenerator,
    Awaitable,
    Callable,
    Coroutine,
    Iterable,
    Mapping,
    Sequence,
)
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Literal, TypeVar

from adapt_agent.core.governance import BLOCK, GovernanceGate, ToolDecision
from adapt_agent.core.messages import Message, ToolUseBlock, messages_from_dicts
from adapt_agent.harness import loop
from adapt_agent.harness.budget import Budget, require_price
from adapt_agent.harness.context import ContextPolicy, as_policies
from adapt_agent.harness.context import request_settings as context_settings
from adapt_agent.harness.events import Event
from adapt_agent.harness.hooks import Hooks, as_hooks
from adapt_agent.harness.mcp import MCPServer
from adapt_agent.harness.output import FINAL_RESULT, OutputValidator, as_validators, output_schema
from adapt_agent.harness.result import RunResult
from adapt_agent.harness.run_context import RunContext
from adapt_agent.harness.runlog import RunLog
from adapt_agent.harness.session import Session
from adapt_agent.harness.skills import LOAD_SKILL, SkillSource, as_skills, skill_tool, skills_prompt
from adapt_agent.harness.tools import Tool, as_tool
from adapt_agent.harness.tuning import TuningReport, apply_tuned
from adapt_agent.harness.tuning import optimize as _optimize
from adapt_agent.optimization.introspection import tool_subset_candidates
from adapt_agent.optimization.parameters import Parameter, ParameterKind
from adapt_agent.optimization.providers import (
    ModelProvider,
    ToolCallingUnsupported,
    get_provider,
)
from adapt_agent.optimization.retry import RetryPolicy

_T = TypeVar("_T")

#: ``approver(decision, call) -> bool`` (or a coroutine function). Return
#: ``True`` to let the call run; anything else, an exception included, refuses it.
#: ``call`` is a copy: the gate has checked its arguments, and changing them
#: changes nothing.
Approver = Callable[[ToolDecision, ToolUseBlock], bool | Awaitable[bool]]

#: ``instructions(ctx) -> str | None`` (or a coroutine function): text added to
#: the end of the system prompt for one run, given the run's
#: :class:`~adapt_agent.harness.run_context.RunContext`.
Instructions = Callable[[RunContext[Any]], str | None | Awaitable[str | None]]


class Agent:
    """A governed tool-calling agent whose loop ADAPT-Agent owns.

    The gate screens the input, every tool call, every tool result, every call
    that needs a person's approval, and the final answer, at fixed points in
    the loop (see :mod:`adapt_agent.harness.loop`). Each run returns a
    :class:`~adapt_agent.harness.result.RunResult` the evaluation stack reads
    directly, and :meth:`parameters` declares exactly what an optimizer may tune.

    Args:
        model: The provider to call: a
            :class:`~adapt_agent.optimization.providers.ModelProvider` with
            tool calling (:attr:`~ModelProvider.supports_tools`), or a provider
            name for :func:`~adapt_agent.optimization.providers.get_provider`,
            optionally with a model (``"anthropic:claude-opus-5-5"``).
        name: The agent's name: its gate and trace label, and the prefix of its
            parameter names.
        system_prompt: The system prompt: fixed text, and tunable.
        instructions: A function of the run's
            :class:`~adapt_agent.harness.run_context.RunContext` (plain or
            ``async``) returning text or ``None``, called at the start of each
            run, once the input has passed the gate. Its text goes through the
            gate's input check, then is added to the end of the system prompt
            for that run. It is code, so it is not tuned: :attr:`system_prompt`
            stays the tunable text.
        few_shot: Example turns placed before the conversation (messages, or
            ``{"role", "content"}`` mappings), or a text block of examples
            appended to the system prompt.
        tools: :class:`~adapt_agent.harness.tools.Tool` objects or plain
            functions (wrapped with :func:`~adapt_agent.harness.tools.tool`).
            The agent keeps its own copies, so tuning one agent's tool
            descriptions leaves another's alone. An
            :class:`~adapt_agent.harness.mcp.MCPServer` here adds that
            server's tools, loaded at the start of each run (see
            :mod:`adapt_agent.harness.mcp`).
        skills: Skills the model may read (see :mod:`adapt_agent.harness.skills`):
            :class:`~adapt_agent.skills.Skill` objects, or paths to a skill's
            directory or a directory of skills. Their descriptions go into the
            system prompt and the agent gets a ``load_skill`` tool.
        output_type: The type of the answer (see
            :mod:`adapt_agent.harness.output`): a dataclass, ``TypedDict``,
            ``Enum``, plain type or Pydantic model. The model answers through
            a ``final_result`` tool built from it, and
            :attr:`RunResult.data <adapt_agent.harness.result.RunResult.data>`
            holds the answer read into the type. ``None`` (the default): a
            plain-text answer.
        output_validators: Functions ``validator(data)``, or
            ``validator(ctx, data)`` when the first parameter is annotated
            :class:`~adapt_agent.harness.run_context.RunContext` (either may be
            a coroutine function), run in order on the typed answer. Each
            returns a replacement, or ``None`` to keep it, or raises
            :class:`~adapt_agent.harness.output.RetryOutput` to have the model
            answer again.
        output_retries: How many times a rejected typed answer is sent back for
            another try before the run ends with ``stop_reason="invalid_output"``.
            A plain-text answer gets one nudge to use the tool, which counts
            against this.
        gate: The :class:`~adapt_agent.core.governance.GovernanceGate`. Without
            one, a gate with no controls is used: every checkpoint still runs,
            and allows everything.
        approve: What happens to a call the gate says needs approval: an
            :data:`Approver`, ``True`` to approve every such call, or ``None`` /
            ``False`` to refuse them (the default, failing closed).
        on_block: ``"continue"`` (the default) tells the model a call was
            refused or a result withheld, and lets it choose another route;
            ``"raise"`` ends the run with
            :class:`~adapt_agent.exceptions.SecurityBlockedError` at the first
            block.
        hooks: :class:`~adapt_agent.harness.hooks.Hooks` (one or several, run
            in order): your code before, after and around each model call and
            tool call. They run ahead of the gate's checks, so the gate checks
            what they produce (see :mod:`adapt_agent.harness.hooks`).
        observer: An :class:`~adapt_agent.observability.AgentObserver`; each
            run gets an ``invoke_agent`` trace and each tool call an
            ``execute_tool`` span.
        run_log: A :class:`~adapt_agent.harness.runlog.RunLog` that each run
            appends its public record to (``None``, the default: no log, as
            records hold user content). A logged run's text is screened as a
            streamed run's is (see :mod:`adapt_agent.harness.runlog`).
        retry: A :class:`~adapt_agent.optimization.retry.RetryPolicy` for model
            calls: an error it calls transient (a rate limit, an overloaded or
            unreachable server) is retried with its backoff. ``None`` (the
            default) makes each call once.
        fallbacks: Providers to try in order when a model call still fails
            with a transient error once its retries are spent (each gets the
            same retries): providers with tool calling, or provider names as
            ``model`` takes. Another error is raised at once. A fallback is
            sent the same conversation, tools and settings, less the model id;
            one from another vendor cannot be sent the first vendor's own
            blocks (thinking, compaction), so it carries on with less context.
            Its calls are priced for its own model.
        settings: Request settings for every model call (``{"effort": "high"}``).
        context: How long runs stay inside the context window (see
            :mod:`adapt_agent.harness.context`): a
            :class:`~adapt_agent.harness.context.ServerCompaction`,
            :class:`~adapt_agent.harness.context.ClearToolResults` or
            :class:`~adapt_agent.harness.context.Summarize` policy, or several
            of them. None of them edits the history.
        max_turns: Most model calls in one run.
        max_tool_calls: Most tool calls handled in one run, refused and invalid
            ones included (``None``: no limit).
        max_seconds: Wall-clock limit for one run, loading its instructions
            and MCP tools included (``None``: no limit).
        budget: A :class:`~adapt_agent.harness.budget.Budget`: the most tokens
            or money one run may spend. Every provider call counts, retries and
            fallbacks included; it is checked before each model call and before
            a reply's tools run. A run that reaches it stops with
            ``stop_reason="budget"``. A cost budget needs a known price for the
            model and for each fallback, or the agent is not built.
        max_tool_result_chars: Longest tool result the model is shown; longer
            ones are cut, with a note saying so, before they join the history.
        max_pause_turns: Most paused turns (``stop_reason="pause_turn"``)
            resumed in one run.
        model_candidates: Model ids the optimizer may try.
        system_prompt_candidates: System prompts the optimizer may try.
        tuned: A tuned config to apply as the agent is built: a file written by
            :meth:`optimize` (``out=``) or
            :meth:`~adapt_agent.optimization.optimizers.OptimizationResult.to_config`,
            read with :func:`~adapt_agent.optimization.optimizers.load_tuned_config`.
            A config tuned against other values than the agent now holds is
            still applied, with a ``UserWarning`` naming them. A key that names
            none of the agent's :meth:`parameters`, or a value outside a
            parameter's bounds, raises
            :class:`~adapt_agent.exceptions.ConfigApplyError` and the agent is
            not built. ``None`` (the default): nothing is applied.
    """

    #: Marks the class for :mod:`adapt_agent.optimization.introspection.harness`,
    #: which recognises it without importing this package.
    _adapt_harness_agent = True

    def __init__(
        self,
        *,
        model: ModelProvider | str,
        name: str = "agent",
        system_prompt: str = "",
        instructions: Instructions | None = None,
        few_shot: str | Iterable[Message | Mapping[str, Any]] = (),
        tools: Iterable[Tool | MCPServer | Callable[..., Any]] = (),
        skills: Iterable[SkillSource] = (),
        output_type: Any = None,
        output_validators: Iterable[OutputValidator] = (),
        output_retries: int = 1,
        gate: GovernanceGate | None = None,
        approve: bool | Approver | None = None,
        on_block: Literal["continue", "raise"] = "continue",
        hooks: Hooks | Iterable[Hooks] | None = None,
        observer: Any = None,
        run_log: RunLog | None = None,
        retry: RetryPolicy | None = None,
        fallbacks: Iterable[ModelProvider | str] = (),
        settings: Mapping[str, Any] | None = None,
        context: ContextPolicy | Iterable[ContextPolicy] | None = None,
        max_turns: int = 10,
        max_tool_calls: int | None = None,
        max_seconds: float | None = None,
        budget: Budget | None = None,
        max_tool_result_chars: int | None = None,
        max_pause_turns: int = 5,
        model_candidates: Sequence[str] | None = None,
        system_prompt_candidates: Sequence[str] | None = None,
        tuned: str | os.PathLike[str] | None = None,
    ):
        provider = _tool_provider(model)
        if retry is not None and not isinstance(retry, RetryPolicy):
            raise TypeError(f"retry must be a RetryPolicy or None, not {type(retry).__name__}")
        if isinstance(fallbacks, (str, ModelProvider)):
            fallbacks = (fallbacks,)
        backups = tuple(_tool_provider(item, label="fallback") for item in fallbacks)
        if not isinstance(name, str) or not name:
            raise ValueError("name must be a non-empty string")
        if on_block not in ("continue", "raise"):
            raise ValueError(f"on_block must be 'continue' or 'raise', not {on_block!r}")
        if instructions is not None and not callable(instructions):
            raise TypeError(
                "instructions must be a function of the run's context, not "
                f"{type(instructions).__name__}; put fixed text in system_prompt"
            )
        if run_log is not None and not isinstance(run_log, RunLog):
            raise TypeError(f"run_log must be a RunLog, not {type(run_log).__name__}")
        _positive_int("max_turns", max_turns)
        _positive_int("max_pause_turns", max_pause_turns, allow_zero=True)
        if max_tool_calls is not None:
            _positive_int("max_tool_calls", max_tool_calls, allow_zero=True)
        if max_tool_result_chars is not None:
            _positive_int("max_tool_result_chars", max_tool_result_chars)
        if max_seconds is not None and (
            isinstance(max_seconds, bool)
            or not isinstance(max_seconds, (int, float))
            or not max_seconds > 0
        ):
            raise ValueError(f"max_seconds must be a positive number, not {max_seconds!r}")
        _positive_int("output_retries", output_retries, allow_zero=True)
        validators = as_validators(output_validators)
        if output_type is None and validators:
            raise ValueError("output_validators check a typed answer, so they need an output_type")
        if output_type is not None:
            output_schema(output_type)  # refuse a type with no schema now, not at the first run
        if budget is not None and not isinstance(budget, Budget):
            raise TypeError(f"budget must be a Budget, not {type(budget).__name__}")

        self.provider = provider
        self.name = name
        #: The model id sent with each call; tunable as ``<name>.model``.
        self.model_id: str = provider.model
        self.system_prompt = system_prompt
        #: Called at the start of each run for text to add to the system prompt.
        self.instructions = instructions
        toolbox: dict[str, Tool] = {}
        servers: dict[str, MCPServer] = {}
        for item in tools:
            if isinstance(item, MCPServer):
                if item.name in servers:
                    raise ValueError(f"two MCP servers are named {item.name!r}")
                servers[item.name] = item
                continue
            copied = as_tool(item).copy()
            if copied.name in toolbox:
                raise ValueError(f"two tools are named {copied.name!r}")
            toolbox[copied.name] = copied
        #: Every tool the agent was given; :attr:`tools` is the active subset.
        self.toolbox: dict[str, Tool] = toolbox
        self.tools: list[Tool] = list(toolbox.values())
        if output_type is not None and FINAL_RESULT in toolbox:
            raise ValueError(
                f"a tool is named {FINAL_RESULT!r}, the name of the tool a typed answer is given "
                "through"
            )
        #: The MCP servers whose tools each run loads at its start.
        self.mcp_servers: tuple[MCPServer, ...] = tuple(servers.values())
        skillbox = as_skills(skills)
        if skillbox and LOAD_SKILL in toolbox:
            raise ValueError(f"a tool is named {LOAD_SKILL!r}, the name of the skill tool")
        #: Every skill the agent was given; :attr:`skills` is the active subset.
        self.skillbox = skillbox
        self.skills = list(skillbox.values())
        self.gate = gate if gate is not None else GovernanceGate(agent_id=name)
        if skillbox:
            _warn_if_refused(self.gate, LOAD_SKILL)
        self.approve = approve
        self.observer = observer
        #: Where each run's record goes (:class:`RunLog`), or ``None``.
        self.run_log = run_log
        self.hooks: tuple[Hooks, ...] = as_hooks(hooks)
        #: How model calls are retried (``None``: they are not).
        self.retry = retry
        #: Providers tried in order once the primary's retries are spent.
        self.fallbacks: tuple[ModelProvider, ...] = backups
        self.settings: dict[str, Any] = dict(settings or {})
        #: The context policies (:mod:`adapt_agent.harness.context`).
        self.context: tuple[ContextPolicy, ...] = as_policies(context)
        # Raises if a server-side policy needs what the provider lacks.
        server = self._context_settings(provider)
        if "context_management" in self.settings and (
            server or any(self._context_settings(each) for each in backups)
        ):
            raise ValueError(
                "context_management is set both in settings and by a context policy; use one"
            )
        self.few_shot: str | list[Message] = (
            few_shot if isinstance(few_shot, str) else messages_from_dicts(few_shot)
        )
        self.max_turns = max_turns
        self.max_tool_calls = max_tool_calls
        self.max_seconds = max_seconds
        #: The run budget (:class:`~adapt_agent.harness.budget.Budget`), or ``None``.
        self.budget = budget
        # Fails closed: a cost budget for a model with no known price is refused.
        require_price(budget, self.settings.get("model") or self.model_id, agent=name)
        for fallback in backups:  # a fallback's calls are priced for its own model
            require_price(budget, fallback.model, agent=name)
        self.max_tool_result_chars = max_tool_result_chars
        self.max_pause_turns = max_pause_turns
        self.on_block = on_block
        #: The answer's type, or ``None`` for plain text (see
        #: :mod:`adapt_agent.harness.output`).
        self.output_type: Any = output_type
        self.output_validators: tuple[OutputValidator, ...] = validators
        #: Rejected typed answers sent back for another try; tunable as
        #: ``<name>.output_retries``.
        self.output_retries = output_retries
        self.model_candidates = list(model_candidates or [])
        self.system_prompt_candidates = list(system_prompt_candidates or [])
        #: The tuned config applied when the agent was built (a
        #: :class:`~adapt_agent.optimization.optimizers.TunedConfig`, with its
        #: ``provenance``), or ``None``.
        self.tuned_config: dict[str, Any] | None = None
        if tuned is not None:
            self.tuned_config = apply_tuned(self, tuned)
            # A tuned model is priced like the one it replaced: the budget fails closed.
            require_price(self.budget, self.settings.get("model") or self.model_id, agent=self.name)

    def __repr__(self) -> str:
        skills = f", skills={[s.name for s in self.skills]!r}" if self.skills else ""
        servers = f", mcp={[s.name for s in self.mcp_servers]!r}" if self.mcp_servers else ""
        return (
            f"Agent(name={self.name!r}, model={self.model_id!r}, "
            f"tools={[t.name for t in self.tools]!r}{skills}{servers})"
        )

    # -- running ----------------------------------------------------------------

    def run(
        self,
        input_data: Any,
        *,
        history: Iterable[Message | Mapping[str, Any]] = (),
        deps: Any = None,
    ) -> RunResult:
        """Run the agent on ``input_data`` and wait for the result.

        Model calls use the provider's synchronous client on a worker thread,
        so repeated ``run()`` calls never share an async client between event
        loops. From inside a running event loop (a notebook, an async web
        handler) the run happens on a helper thread; prefer :meth:`arun` there.

        Args:
            input_data: The user's message. Anything other than a string is
                sent to the model as JSON (and screened as given).
            history: Earlier messages, typically a previous
                :attr:`RunResult.messages <adapt_agent.harness.result.RunResult.messages>`.
            deps: Your own objects for this run (clients, connections, the
                user's account), given by reference to tools that take a
                :class:`~adapt_agent.harness.run_context.RunContext`, to hooks
                and to the ``instructions``. They are never copied and never
                recorded.

        Raises:
            SecurityBlockedError: The gate blocked the input or the final
                answer, or (with ``on_block="raise"``) a tool call or result.
            TruncatedResponseError: A model turn was cut off at the token
                limit; its tool calls were not run.
        """
        previous = messages_from_dicts(history)
        return _run_to_completion(
            lambda: loop.run(self, input_data, previous, sync_model=True, deps=deps)
        )

    async def arun(
        self,
        input_data: Any,
        *,
        history: Iterable[Message | Mapping[str, Any]] = (),
        deps: Any = None,
    ) -> RunResult:
        """Async twin of :meth:`run`, using the provider's async client."""
        return await loop.run(
            self, input_data, messages_from_dicts(history), sync_model=False, deps=deps
        )

    def astream(
        self,
        input_data: Any,
        *,
        history: Iterable[Message | Mapping[str, Any]] = (),
        deps: Any = None,
    ) -> AsyncGenerator[Event, None]:
        """Run the agent, yielding events as the run goes::

            async for event in agent.astream("Where is order 1042?"):
                ...

        The events are in :mod:`adapt_agent.harness.events`. Each turn's text
        is yielded only after the gate has screened it, every tool call gets a
        :class:`~adapt_agent.harness.events.ToolFinished`, and the last event
        is a :class:`~adapt_agent.harness.events.RunFinished` carrying the
        :class:`~adapt_agent.harness.result.RunResult`, less what the gate
        kept from view (a session keeps the full record). Leaving the loop early
        cancels the run. Errors are raised from the loop, as :meth:`arun`
        raises them. ``history`` and ``deps`` are as for :meth:`run`.
        """
        return loop.stream(self, input_data, messages_from_dicts(history), deps=deps)

    def session(self, *, messages: Iterable[Message | Mapping[str, Any]] = ()) -> Session:
        """A :class:`~adapt_agent.harness.session.Session`: a conversation
        with this agent that carries on from run to run."""
        return Session(self, messages=messages)

    # -- what the loop reads ----------------------------------------------------

    @property
    def approver(self) -> Approver | None:
        """The approver in force, or ``None`` when asks are refused."""
        if self.approve is True:
            return _approve_all
        if self.approve is None or self.approve is False:
            return None
        return self.approve

    def run_tools(self) -> list[Tool]:
        """The tools offered in a run: :attr:`tools`, and ``load_skill`` when
        the agent has skills. The tools of :attr:`mcp_servers` join them at
        the run's start."""
        return [*self.tools, skill_tool(self.skills)] if self.skills else list(self.tools)

    def system_text(self) -> str | None:
        """The system prompt sent: :attr:`system_prompt`, the skills section,
        and a text block of examples. A run adds the text :attr:`instructions`
        returns for it after all of these."""
        parts = [self.system_prompt] if self.system_prompt else []
        if self.skills:
            parts.append(skills_prompt(self.skills))
        if isinstance(self.few_shot, str) and self.few_shot.strip():
            parts.append(self.few_shot)
        return "\n\n".join(parts) or None

    def example_messages(self) -> list[Message]:
        """Example turns placed before a fresh conversation."""
        return [] if isinstance(self.few_shot, str) else list(self.few_shot)

    def request_settings(self, provider: ModelProvider | None = None) -> dict[str, Any]:
        """The settings sent with each call: :attr:`settings`, those the
        server-side context policies add, and the model id when tuned away.

        For one of the :attr:`fallbacks` (``provider``), the context policies'
        settings are that provider's, and no model id is sent: a fallback
        answers with its own model.
        """
        target = self.provider if provider is None else provider
        out = dict(self.settings)
        if target is not self.provider:
            out.pop("model", None)
        server = self._context_settings(target)
        if server:
            given = out.get("betas") or ()
            betas = [given] if isinstance(given, str) else list(given)
            out["betas"] = list(dict.fromkeys([*betas, *server["betas"]]))
            out["context_management"] = server["context_management"]
        if target is self.provider and self.model_id and self.model_id != self.provider.model:
            out["model"] = self.model_id
        return out

    def _context_settings(self, provider: ModelProvider) -> dict[str, Any]:
        """The settings the server-side context policies add for ``provider``.

        The agent's own provider must have server-side context management for
        such a policy (``ValueError`` otherwise); a fallback without it is sent
        none, and carries on without the policy.
        """
        if provider is self.provider:
            return context_settings(self.context, provider)
        try:
            return context_settings(self.context, provider)
        except ValueError:
            return {}

    # -- optimisation -------------------------------------------------------------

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
        run_log: RunLog | str | os.PathLike[str] | None = None,
        **options: Any,
    ) -> TuningReport:
        """Tune this agent's :meth:`parameters` against ``dataset``::

            report = agent.optimize(golden, metrics=["exact_match"], max_cost=5.0,
                                    constraints={"cost": ("<=", 1.0)}, out="tuned.yaml")

        Runs :func:`~adapt_agent.optimization.optimizers.make_default_optimizer`
        (few-shot examples, then prompts, then models and settings, then tools)
        on this agent. A change is kept only when its gain passes the paired
        significance test; the agent is left with what was kept, and ``out``
        gets it as a file for a person to review and for ``Agent(tuned=...)``
        to load at the next start. The search's own runs are not written to
        the agent's run log. Do not serve from the agent while it is tuned:
        the search changes its settings as it goes.

        Args:
            dataset: The golden rows: a
                :class:`~adapt_agent.optimization.dataset.GoldenDataset`, a list
                of records (harvested rows, once their ``expected`` answers are
                filled in) or a ``.json`` / ``.jsonl`` / ``.csv`` path.
            metrics: What to score, as
                :func:`~adapt_agent.optimization.evals.evaluate_agent` takes it.
                ``None``: the judge alone when one is given, else the per-row
                ``checks`` dispatcher.
            judge: An :class:`~adapt_agent.optimization.judge.LLMJudge` (or a
                provider name, or a completion function) that proposes prompt
                rewrites and new tools. It scores only where ``metrics`` name
                it (``"judge"``, or a ``checks`` row that asks for it), or when
                ``metrics`` is ``None``.
            primary_metric: The metric the search improves; the first one by
                default.
            val_dataset: Held-out rows for the final check, which the search
                never sees.
            max_evals: The most candidate evaluations.
            max_cost: The most the search may spend, in USD: the agent's runs
                and the judge's calls. It needs a known price for every model
                the agent can answer with (its model, each model candidate and
                each fallback), or it raises ``ValueError`` before anything
                runs.
            constraints: Limits a kept change must respect, ``{measure: (op,
                limit)}``, relative to the untuned agent:
                ``{"cost": ("<=", 1.0)}`` is "no dearer than now". A third
                element ``"absolute"`` makes the limit a plain number. A cost
                constraint needs known prices, as ``max_cost`` does.
            allow_small_sample: Keep a change on its point estimate when the
                rows are too few for any test to be significant. ``False`` (the
                default) keeps only significant gains.
            out: Where to write the tuned config (``.yaml``, or ``.json``). It
                is written whether or not anything was kept, with the run's
                scores in its header.
            deps: Given to every run the search makes, as to :meth:`run`. They
                are never recorded.
            run_log: The run log whose records feed the run metrics
                (:class:`~adapt_agent.optimization.performance.AgentOptimizer`):
                a :class:`RunLog` or its path. ``None``: the agent's own log,
                if it has one.
            **options: Passed to ``make_default_optimizer``: ``alpha``,
                ``repeats``, ``holdout_fraction``, ``max_seconds``,
                ``max_tokens``, ``max_agent_calls``, ``proposer_judge``,
                ``suggest_tools``, ``seed``, ``verbose``, ``checkpoint_path``,
                ``on_trial``, ``agent_factory`` (it must build a harness Agent;
                each copy is given ``deps``) and the rest.

        Returns:
            A :class:`~adapt_agent.harness.tuning.TuningReport`: the optimiser's
            result, the config, the judge's tool suggestions and the run
            metrics, in one place.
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
            run_log=run_log,
            options=dict(options),
        )

    def parameters(self) -> list[Parameter]:
        """The knobs an optimizer may turn, bound to this agent's own fields.

        * ``<name>.system_prompt`` (prompt);
        * ``<name>.model`` (model id);
        * ``<name>.<setting>`` for each of the provider's
          :meth:`~adapt_agent.optimization.providers.ModelProvider.tunable_settings`;
        * ``<name>.max_turns``;
        * ``<name>.tools``: tool names, searched by dropping one at a time and
          never able to add a tool the agent was not given;
        * ``<name>.tool.<tool>.description`` for each tool;
        * ``<name>.skills``: skill names, searched the same way as the tools,
          and ``<name>.skill.<skill>.description`` for each skill, when the
          agent has skills;
        * ``<name>.few_shot``;
        * ``<name>.output_retries``, from 0 to 3, when the agent has an
          ``output_type``.

        Changing the tools between runs is safe: each run is a fresh
        conversation, and the tool set never changes within one.
        """
        name = self.name
        params: list[Parameter] = [
            _attr(
                self,
                "system_prompt",
                f"{name}.system_prompt",
                ParameterKind.PROMPT,
                candidates=(
                    _unique([self.system_prompt, *self.system_prompt_candidates])
                    if self.system_prompt_candidates
                    else None
                ),
            ),
            _attr(
                self,
                "model_id",
                f"{name}.model",
                ParameterKind.MODEL,
                candidates=(
                    _unique([self.model_id, *self.model_candidates])
                    if self.model_candidates
                    else None
                ),
            ),
        ]
        for spec in self.provider.tunable_settings():
            params.append(_setting(self, spec.name, f"{name}.{spec.name}", spec))
        params.append(
            _attr(
                self,
                "max_turns",
                f"{name}.max_turns",
                ParameterKind.HYPERPARAM,
                bounds=(1, max(2 * self.max_turns, 2)),
                step=1,
            )
        )
        params.append(self._tools_parameter(f"{name}.tools"))
        for tool_name, item in self.toolbox.items():
            params.append(
                _attr(
                    item,
                    "description",
                    f"{name}.tool.{tool_name}.description",
                    ParameterKind.PROMPT,
                )
            )
        if self.skillbox:
            params.append(self._skills_parameter(f"{name}.skills"))
            for skill_name in self.skillbox:
                params.append(
                    self._skill_description(skill_name, f"{name}.skill.{skill_name}.description")
                )
        params.append(_attr(self, "few_shot", f"{name}.few_shot", ParameterKind.FEW_SHOT))
        if self.output_type is not None:
            params.append(
                _attr(
                    self,
                    "output_retries",
                    f"{name}.output_retries",
                    ParameterKind.HYPERPARAM,
                    bounds=(0, max(3, self.output_retries)),
                    step=1,
                )
            )
        for param in params:
            param.component = name
            param.metadata.setdefault("framework", "adapt_harness")
        return params

    def _tools_parameter(self, label: str) -> Parameter:
        names = list(self.toolbox)
        subsets = tool_subset_candidates(names)

        def _get() -> list[str]:
            return [t.name for t in self.tools]

        def _set(value: Any) -> None:
            if not isinstance(value, (list, tuple)) or not all(isinstance(v, str) for v in value):
                raise ValueError(f"{label} must be a list of tool names")
            unknown = [v for v in value if v not in self.toolbox]
            if unknown:
                raise ValueError(
                    f"{label} may only choose among the agent's own tools; unknown: {unknown!r}"
                )
            self.tools = [self.toolbox[v] for v in dict.fromkeys(value)]

        return Parameter(
            name=label,
            kind=ParameterKind.TOOL,
            value=_get(),
            candidates=subsets or None,
            getter=_get,
            setter=_set,
            metadata={"source": "attr:tools"},
        )

    def _skills_parameter(self, label: str) -> Parameter:
        subsets = tool_subset_candidates(list(self.skillbox))

        def _get() -> list[str]:
            return [s.name for s in self.skills]

        def _set(value: Any) -> None:
            if not isinstance(value, (list, tuple)) or not all(isinstance(v, str) for v in value):
                raise ValueError(f"{label} must be a list of skill names")
            unknown = [v for v in value if v not in self.skillbox]
            if unknown:
                raise ValueError(
                    f"{label} may only choose among the agent's own skills; unknown: {unknown!r}"
                )
            self.skills = [self.skillbox[v] for v in dict.fromkeys(value)]

        return Parameter(
            name=label,
            kind=ParameterKind.SKILL,
            value=_get(),
            candidates=subsets or None,
            getter=_get,
            setter=_set,
            metadata={"source": "attr:skills"},
        )

    def _skill_description(self, skill_name: str, label: str) -> Parameter:
        def _get() -> str:
            return self.skillbox[skill_name].description

        def _set(value: Any) -> None:
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{label} must be non-empty text")
            changed = dataclasses.replace(self.skillbox[skill_name], description=value)
            self.skillbox[skill_name] = changed
            self.skills = [changed if s.name == skill_name else s for s in self.skills]

        return Parameter(
            name=label,
            kind=ParameterKind.PROMPT,
            value=_get(),
            getter=_get,
            setter=_set,
            metadata={"source": f"skill:{skill_name}.description"},
        )


async def _approve_all(decision: ToolDecision, call: ToolUseBlock) -> bool:
    return True


def _warn_if_refused(gate: Any, tool_name: str) -> None:
    """Warn when the gate's tool policy refuses ``tool_name`` outright."""
    policy = getattr(gate, "tool_policy", None)
    verdict = getattr(policy, "verdict", None)
    if not callable(verdict):
        return
    action, _ = verdict(tool_name)
    if action == BLOCK:
        warnings.warn(
            f"the gate's tool policy refuses {tool_name!r}, so the model cannot read any "
            f"skill; add {tool_name!r} to its allow list",
            UserWarning,
            stacklevel=3,
        )


def _tool_provider(model: ModelProvider | str, *, label: str = "model") -> ModelProvider:
    """``model`` as a provider that can drive an Agent: one with tool calling."""
    provider = _provider(model)
    if not provider.supports_tools:
        raise ToolCallingUnsupported(
            f"{type(provider).__name__} has no tool calling (respond), so it cannot "
            f"{'drive an Agent' if label == 'model' else 'be a fallback'}; use a provider "
            "whose supports_tools is True"
        )
    return provider


def _provider(model: ModelProvider | str) -> ModelProvider:
    if isinstance(model, ModelProvider):
        return model
    if isinstance(model, str) and model:
        provider_name, _, model_id = model.partition(":")
        kwargs = {"model": model_id} if model_id else {}
        return get_provider(provider_name, **kwargs)
    raise TypeError(f"model must be a ModelProvider or a provider name, not {type(model).__name__}")


def _positive_int(label: str, value: Any, *, allow_zero: bool = False) -> None:
    low = 0 if allow_zero else 1
    if isinstance(value, bool) or not isinstance(value, int) or value < low:
        raise ValueError(f"{label} must be an integer >= {low}, not {value!r}")


def _unique(values: Iterable[Any]) -> list[Any]:
    out: list[Any] = []
    for value in values:
        if value not in out:
            out.append(value)
    return out


def _attr(obj: Any, attr: str, label: str, kind: ParameterKind, **kw: Any) -> Parameter:
    return Parameter(
        name=label,
        kind=kind,
        value=getattr(obj, attr),
        getter=lambda: getattr(obj, attr),
        setter=lambda value: setattr(obj, attr, value),
        metadata={"source": f"attr:{attr}"},
        **kw,
    )


def _setting(agent: Agent, key: str, label: str, spec: Any) -> Parameter:
    def _get() -> Any:
        return agent.settings.get(key)

    def _set(value: Any) -> None:
        if value is None:
            agent.settings.pop(key, None)
        else:
            agent.settings[key] = value

    return Parameter(
        name=label,
        kind=ParameterKind.HYPERPARAM,
        value=_get(),
        candidates=list(spec.candidates) if spec.candidates else None,
        bounds=spec.bounds,
        step=spec.step,
        getter=_get,
        setter=_set,
        metadata={"source": f"settings[{key}]"},
    )


def _run_to_completion(make: Callable[[], Coroutine[Any, Any, _T]]) -> _T:
    """Run the coroutine ``make()`` returns, even from inside a running event loop.

    Outside a loop it gets a fresh one. Inside one (where ``asyncio.run`` is
    refused) it runs on a helper thread with its own loop, carrying the
    caller's context variables across.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(make())
    context = contextvars.copy_context()
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(context.run, lambda: asyncio.run(make())).result()


__all__ = ["Agent", "Approver", "Instructions"]
