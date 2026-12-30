"""The harness agent: configuration, declared parameters, ``run()`` / ``arun()``."""

from __future__ import annotations

import copy
import dataclasses
import os
import warnings
from collections.abc import (
    AsyncGenerator,
    Awaitable,
    Callable,
    Iterable,
    Mapping,
    Sequence,
)
from typing import Any, Literal

from adapt_agent.core.governance import BLOCK, GovernanceGate, ToolDecision
from adapt_agent.core.messages import Message, ToolUseBlock, messages_from_dicts
from adapt_agent.harness import loop
from adapt_agent.harness._waiting import run_to_completion
from adapt_agent.harness.budget import Budget, require_price
from adapt_agent.harness.context import ContextPolicy, as_policies, summarizer
from adapt_agent.harness.context import request_settings as context_settings
from adapt_agent.harness.context_providers import ContextProvider, as_providers, provider_tools
from adapt_agent.harness.events import Event
from adapt_agent.harness.hooks import Hooks, as_hooks
from adapt_agent.harness.mcp import MCPServer
from adapt_agent.harness.mcp import tool_name as mcp_tool_name
from adapt_agent.harness.output import FINAL_RESULT, OutputValidator, as_validators, output_schema
from adapt_agent.harness.result import RunResult
from adapt_agent.harness.resume import DEFER, Checkpoint, _Defer, checkpoint_key
from adapt_agent.harness.routing import Ask, Router, as_asks, router_parameters
from adapt_agent.harness.run_context import RunContext
from adapt_agent.harness.runlog import RunLog
from adapt_agent.harness.session import Session
from adapt_agent.harness.skills import (
    LOAD_SKILL,
    SkillLibrary,
    SkillSource,
    skill_tool,
    skills_prompt,
    split_skills,
)
from adapt_agent.harness.sources import ToolSource, usable_name
from adapt_agent.harness.stores import Store
from adapt_agent.harness.subagents import (
    AgentTool,
    agent_tool,
    below,
    check_tree,
    models_of,
    sub_agents,
)
from adapt_agent.harness.tools import Tool, as_tool
from adapt_agent.harness.tuning import TuningReport, apply_tuned
from adapt_agent.harness.tuning import optimize as _optimize
from adapt_agent.optimization.introspection import tool_subset_candidates
from adapt_agent.optimization.parameters import Parameter, ParameterKind
from adapt_agent.optimization.providers import (
    ModelProvider,
    ToolCallingUnsupported,
    available_providers,
    get_provider,
)
from adapt_agent.optimization.retry import RetryPolicy
from adapt_agent.optimization.worlds import World
from adapt_agent.skills import Skill

#: The settings every provider reads alike, the only ones another vendor's provider is sent.
PORTABLE_SETTINGS = ("max_tokens",)

#: ``approver(decision, call) -> bool``, plain or async (see :class:`Agent`'s ``approve``).
Approver = Callable[[ToolDecision, ToolUseBlock], bool | Awaitable[bool]]

#: ``instructions(ctx) -> str | None``, plain or async: text added to one run's system prompt.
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
            run (and of each stretch a :meth:`resume` runs), once the input
            has passed the gate. Its text goes through the gate's input check,
            then is added to the end of the system prompt for that run. It is
            code, so it is not tuned: :attr:`system_prompt` stays the tunable
            text.
        few_shot: Example turns placed before the conversation (messages, or
            ``{"role", "content"}`` mappings), or a text block of examples
            appended to the system prompt.
        tools: :class:`~adapt_agent.harness.tools.Tool` objects or plain
            functions (wrapped with :func:`~adapt_agent.harness.tools.tool`).
            The agent keeps its own copies, so tuning one agent's tool
            descriptions leaves another's alone. A tool made with
            ``enabled=False`` goes in the agent's tool pool: it is not offered
            until ``<name>.tools`` switches it on (see :meth:`parameters`). An
            :class:`~adapt_agent.harness.mcp.MCPServer` here adds that
            server's tools, loaded at the start of each run (see
            :mod:`adapt_agent.harness.mcp`), a
            :class:`~adapt_agent.harness.dotfetch.DotFetchTools` adds the
            tools of a dotfetch registry that fit the run's input (see
            :mod:`adapt_agent.harness.dotfetch`), a
            :class:`~adapt_agent.harness.interpreter.CodeInterpreter` adds a
            tool that runs the model's Python in a sandbox (see
            :mod:`adapt_agent.harness.interpreter`), and another agent's
            :meth:`as_tool` adds that agent as a sub-agent (see
            :mod:`adapt_agent.harness.subagents`).
        skills: Skills the model may read (see :mod:`adapt_agent.harness.skills`):
            :class:`~adapt_agent.skills.Skill` objects, or paths to a skill's
            directory or a directory of skills. Their descriptions go into the
            system prompt and the agent gets a ``load_skill`` tool. A
            :class:`~adapt_agent.harness.dotfetch.DotFetchSkills` adds, for
            each run, the skills of a dotfetch registry that fit its input.
        context_providers: :class:`~adapt_agent.harness.context_providers.ContextProvider`
            objects (see :mod:`adapt_agent.harness.context_providers`), such as
            a :class:`~adapt_agent.harness.memory.Memory`, run in order. Their
            tools join the agent's own as the agent's copies; the text each
            returns at the start of a run (and of each resumed stretch) is
            added to the end of that run's system prompt, after the
            ``instructions``' text, once the gate's input check has passed it;
            each is called with a copy of the run's result once the run ends
            (never with a paused one); and their settings are parameters under
            ``<name>.<provider>.*``. Each needs a name of its own.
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
            and allows everything. Run as a sub-agent, an agent without one
            uses its parent's gate.
        approve: What happens to a call the gate says needs approval: an
            :data:`Approver`, ``True`` to approve every such call, ``None`` /
            ``False`` to refuse them (the default, failing closed), or
            :data:`~adapt_agent.harness.resume.DEFER` to pause the run until a
            person decides (see :mod:`adapt_agent.harness.resume`). An approver
            is called with the gate's decision and a copy of the call (the gate
            has checked its arguments, so changing them changes nothing); only
            ``True`` lets the call run, and anything else, an exception
            included, refuses it. Run as a sub-agent, an agent left at ``None``
            asks its parent's approver, or waits as under ``DEFER`` when its
            parent defers and has no approver; as a composition's step, it asks
            the composition's, or waits when the composition defers. ``False``
            keeps refusing. A sub-agent's run pauses with its parent's (the
            parent's call that started it waits), and a step's with its
            composition (see :mod:`adapt_agent.harness.composition`).
        on_block: ``"continue"`` (the default) tells the model a call was
            refused or a result withheld, and lets it choose another route;
            ``"raise"`` ends the run with
            :class:`~adapt_agent.exceptions.SecurityBlockedError` at the first
            block.
        hooks: :class:`~adapt_agent.harness.hooks.Hooks` (one or several, run
            in order): your code before, after and around each model call and
            tool call, and at the start and end of each run (a resumed run
            does not start again, and ``after_run`` sees only its final
            result). They run ahead of the gate's checks, so the gate checks
            what they produce (see :mod:`adapt_agent.harness.hooks`).
        observer: An :class:`~adapt_agent.observability.AgentObserver`; each
            run gets an ``invoke_agent`` trace and each tool call an
            ``execute_tool`` span. Run as a sub-agent, an agent without one
            uses its parent's.
        run_log: A :class:`~adapt_agent.harness.runlog.RunLog` that each run
            appends its public record to (``None``, the default: no log, as
            records hold user content). A logged run's text is screened as a
            streamed run's is (see :mod:`adapt_agent.harness.runlog`).
        checkpoints: A :class:`~adapt_agent.harness.stores.Store` that each
            run keeps its state in, under ``"checkpoints/<run_id>"``, at each
            turn boundary and when it pauses, so that :meth:`resume` can carry
            it on (see :mod:`adapt_agent.harness.resume`). Only a top-level
            run keeps them: none are kept for a run as a sub-agent (its
            parent's checkpoint holds it when it pauses) or a composition's
            step (the composition's own ``checkpoints=`` keeps a step's).
            ``None`` (the default): none are kept.
        retry: A :class:`~adapt_agent.optimization.retry.RetryPolicy` for model
            calls: an error it calls transient (a rate limit, an overloaded or
            unreachable server) is retried with its backoff. ``None`` (the
            default) makes each call once.
        fallbacks: Providers to try in order when a model call still fails
            with a transient error once its retries are spent (each gets the
            same retries): providers with tool calling, or provider names as
            ``model`` takes. Another error is raised at once. A fallback is
            sent the same conversation, tools and settings, less the model id;
            one from another vendor is sent only :data:`PORTABLE_SETTINGS`, and
            cannot be sent the first vendor's own blocks (thinking,
            compaction), so it carries on with less context.
            Its calls are priced for its own model.
        router: A :class:`~adapt_agent.harness.routing.Router`: a small
            decision model picks a lighter model or effort for the runs that
            need no more, and the agent's own model takes the rest (see
            :mod:`adapt_agent.harness.routing`).
        ask: :class:`~adapt_agent.harness.routing.Ask` questions (one or
            several) about each tool call the gate allows; a likely yes sends
            the call for approval. A sub-agent that runs under its parent's
            gate asks its parent's too.
        settings: Request settings for every model call (``{"effort": "high"}``),
            written for ``model``'s API. A provider from another vendor that
            ``<name>.model`` switches the run to is sent only
            :data:`PORTABLE_SETTINGS`.
        context: How long runs stay inside the context window (see
            :mod:`adapt_agent.harness.context`): a
            :class:`~adapt_agent.harness.context.ServerCompaction`,
            :class:`~adapt_agent.harness.context.ClearToolResults` or
            :class:`~adapt_agent.harness.context.Summarize` policy, or several
            of them. None of them edits the history.
        max_turns: Most model calls in one run.
        max_tool_calls: Most tool calls handled in one run, refused and invalid
            ones included (``None``: no limit).
        max_repeat_tool_calls: Most turns running that may make the same tool
            calls, with the same arguments (``None``: no limit). A small model can
            answer an error with the call that caused it until its turns run out.
            A turn that also makes a call the last one did not is no repeat. A
            tool that polls is, so leave room for it (see
            :mod:`adapt_agent.harness.repeats`).
        on_repeat: What becomes of the next such turn, whose calls are not run.
            ``"warn"`` (the default) tells the model so, and to try something
            different; ``"stop"`` ends the run with
            ``stop_reason="max_repeat_tool_calls"``.
        max_seconds: Wall-clock limit for one run, loading its instructions
            and MCP tools included (``None``: no limit).
        budget: A :class:`~adapt_agent.harness.budget.Budget`: the most tokens
            or money one run may spend. Every provider call counts, retries and
            fallbacks included; it is checked before each model call and before
            a reply's tools run. A run that reaches it stops with
            ``stop_reason="budget"``. A cost budget needs a known price for the
            model, for each fallback, for each of the ``model_candidates``, for
            each route's model and decision model, and for each model a
            sub-agent can ask, or the agent is not built. A sub-agent's spend
            counts against it.
        max_tool_result_chars: Longest tool result the model is shown; longer
            ones are cut, with a note saying so, before they join the history.
        max_pause_turns: Most paused turns (``stop_reason="pause_turn"``)
            resumed in one run.
        model_candidates: Models the optimizer may try, as ``<name>.model``: a
            model id for ``model``'s own provider (``"claude-haiku-5-5"``), a
            provider name and model as ``model`` takes them
            (``"gemini:gemini-3.8-flash"``), or a provider with tool calling,
            configured as you want it. Choosing one from another provider
            switches the provider each run uses. Each must have tool calling,
            and a cost budget needs a price for each, or the agent is not
            built. Text before the first ``:`` that names a registered
            provider is read as one, so write an Ollama model such as
            ``mistral:7b`` as ``"ollama:mistral:7b"``.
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

    #: Lets the optimisation stack recognise an agent without importing this package.
    _adapt_harness_agent = True

    def __init__(
        self,
        *,
        model: ModelProvider | str,
        name: str = "agent",
        system_prompt: str = "",
        instructions: Instructions | None = None,
        few_shot: str | Iterable[Message | Mapping[str, Any]] = (),
        tools: Iterable[Tool | ToolSource | Callable[..., Any]] = (),
        skills: Iterable[SkillSource | SkillLibrary] = (),
        context_providers: Iterable[ContextProvider] = (),
        output_type: Any = None,
        output_validators: Iterable[OutputValidator] = (),
        output_retries: int = 1,
        gate: GovernanceGate | None = None,
        approve: bool | Approver | _Defer | None = None,
        on_block: Literal["continue", "raise"] = "continue",
        hooks: Hooks | Iterable[Hooks] | None = None,
        observer: Any = None,
        run_log: RunLog | None = None,
        checkpoints: Store | None = None,
        retry: RetryPolicy | None = None,
        fallbacks: Iterable[ModelProvider | str] = (),
        router: Router | None = None,
        ask: Ask | Iterable[Ask] | None = None,
        settings: Mapping[str, Any] | None = None,
        context: ContextPolicy | Iterable[ContextPolicy] | None = None,
        max_turns: int = 10,
        max_tool_calls: int | None = None,
        max_repeat_tool_calls: int | None = None,
        on_repeat: Literal["warn", "stop"] = "warn",
        max_seconds: float | None = None,
        budget: Budget | None = None,
        max_tool_result_chars: int | None = None,
        max_pause_turns: int = 5,
        model_candidates: Sequence[str | ModelProvider] | None = None,
        system_prompt_candidates: Sequence[str] | None = None,
        tuned: str | os.PathLike[str] | None = None,
    ):
        provider = tool_provider(model)
        if retry is not None and not isinstance(retry, RetryPolicy):
            raise TypeError(f"retry must be a RetryPolicy or None, not {type(retry).__name__}")
        backups = fallback_providers(fallbacks)
        check_options(
            name=name,
            on_block=on_block,
            instructions=instructions,
            run_log=run_log,
            checkpoints=checkpoints,
            max_turns=max_turns,
            max_pause_turns=max_pause_turns,
            max_tool_calls=max_tool_calls,
            max_tool_result_chars=max_tool_result_chars,
            max_seconds=max_seconds,
            output_retries=output_retries,
        )
        check_repeats(max_repeat_tool_calls, on_repeat)
        validators = output_checks(output_type, output_validators)
        check_type("budget", budget, Budget)
        check_type("router", router, Router)
        # A provider's parameters are <name>.<provider>.*, so it may not be named as a setting is.
        providers = as_providers(
            context_providers, reserved={spec.name for spec in provider.tunable_settings()}
        )

        #: The provider each run calls; ``<name>.model`` may switch it to a model candidate's.
        self.provider = provider
        #: The provider given as ``model=``: the settings are for it, and so is a plain model id.
        self.home_provider = provider
        self.name = name
        #: The model id sent with each call; tunable as ``<name>.model``.
        self.model_id: str = provider.model
        self.system_prompt = system_prompt
        #: Called at the start of each run for text to add to the system prompt.
        self.instructions = instructions
        toolbox, sources = collect_tools(tools, providers, typed=output_type is not None)
        servers = {s.name: s for s in sources if isinstance(s, MCPServer)}
        #: The context providers, in order.
        self.context_providers: tuple[ContextProvider, ...] = providers
        #: Every tool the agent was given, its pool included; :attr:`tools` are those runs offer.
        self.toolbox: dict[str, Tool] = toolbox
        # A pooled tool (enabled=False) is not offered until <name>.tools switches it on.
        self.tools: list[Tool] = [t for t in toolbox.values() if t.enabled]
        # Refuses a sub-agent that would be its own sub-agent, and two sub-agents with one name.
        check_tree(self)
        #: The MCP servers runs load tools from, each allowlist cut to what ``<name>.tools`` chose.
        self.mcp_servers: tuple[MCPServer, ...] = tuple(servers.values())
        #: Where else runs load tools from (a ``DotFetchTools``): the agent's own copies.
        self.tool_sources: tuple[ToolSource, ...] = own_sources(sources, providers)
        # The servers as given, whose allowlists bound what <name>.tools chooses.
        self._declared_servers: dict[str, MCPServer] = dict(servers)
        # Each allowlisted MCP tool, by its name in a run, as (server, the server's name for it).
        self._mcp_tools = allowlisted(servers.values(), taken=toolbox)
        #: Descriptions runs offer in place of MCP servers' own, by ``mcp__<server>__<tool>`` name.
        self.mcp_descriptions: dict[str, str] = {}
        # The order <name>.tools was last written in: own and MCP tools are held apart.
        self._tool_order: list[str] = []
        skillbox, libraries = split_skills(skills, taken=toolbox)
        #: Every skill the agent was given; :attr:`skills` is the active subset.
        self.skillbox = skillbox
        self.skills = list(skillbox.values())
        #: Where runs find more skills (a ``DotFetchSkills``).
        self.skill_sources: tuple[SkillLibrary, ...] = libraries
        # A gate made for an agent given none, which a sub-agent's run swaps for its parent's.
        self.gate: GovernanceGate = gate if gate is not None else GovernanceGate(agent_id=name)
        self._default_gate = None if gate is not None else self.gate
        if skillbox or libraries:
            warn_if_refused(self.gate, LOAD_SKILL)
        self.approve = approve
        self.observer = observer
        #: Where each run's record goes (:class:`RunLog`), or ``None``.
        self.run_log = run_log
        #: Where runs keep their checkpoints (a :class:`Store`), or ``None``.
        self.checkpoints = checkpoints
        self.hooks: tuple[Hooks, ...] = as_hooks(hooks)
        #: How model calls are retried (``None``: they are not).
        self.retry = retry
        #: Providers tried in order once the primary's retries are spent.
        self.fallbacks: tuple[ModelProvider, ...] = backups
        self.settings: dict[str, Any] = dict(settings or {})
        #: The context policies (:mod:`adapt_agent.harness.context`).
        self.context: tuple[ContextPolicy, ...] = as_policies(context)
        self._check_context()
        self.few_shot: str | list[Message] = (
            few_shot if isinstance(few_shot, str) else messages_from_dicts(few_shot)
        )
        self.max_turns = max_turns
        self.max_tool_calls = max_tool_calls
        self.max_repeat_tool_calls = max_repeat_tool_calls
        self.on_repeat = on_repeat
        self.max_seconds = max_seconds
        #: The run budget (:class:`~adapt_agent.harness.budget.Budget`), or ``None``.
        self.budget = budget
        labels, chosen = parse_model_candidates(model_candidates, provider)
        # The providers behind the candidates on another provider, by label.
        self._candidate_providers: dict[str, ModelProvider] = chosen
        #: The models ``<name>.model`` may choose, as its values (see :meth:`parameters`).
        self.model_candidates: list[str] = labels
        #: The :class:`Router`, each route's model named as ``<name>.model`` would name it.
        self.router: Router | None = settle_routes(router, provider, chosen)
        #: The :class:`Ask` questions about each tool call.
        self.ask: tuple[Ask, ...] = as_asks(ask)
        # Fails closed: any of them may answer, be tuned to or decide, a sub-agent's included.
        for asked in models_of([self], candidates=True):
            require_price(budget, asked, agent=name)
        self.max_tool_result_chars = max_tool_result_chars
        self.max_pause_turns = max_pause_turns
        self.on_block = on_block
        #: The answer's type, or ``None`` for plain text (see :mod:`adapt_agent.harness.output`).
        self.output_type: Any = output_type
        self.output_validators: tuple[OutputValidator, ...] = validators
        #: Rejected typed answers sent back for another try; tunable as ``<name>.output_retries``.
        self.output_retries = output_retries
        self.system_prompt_candidates = list(system_prompt_candidates or [])
        #: The config ``tuned=`` applied (a ``TunedConfig``, with its provenance), or ``None``.
        self.tuned_config: dict[str, Any] | None = None
        self._take_tuned(tuned)

    def _take_tuned(self, tuned: str | os.PathLike[str] | None) -> None:
        """Apply the tuned config at ``tuned``, if one is given, then price
        the models again: a tuned model, a sub-agent's included, is priced
        like the one it replaced, so the budget fails closed."""
        if tuned is None:
            return
        self.tuned_config = apply_tuned(self, tuned)
        for model in models_of([self]):
            require_price(self.budget, model, agent=self.name)

    def __repr__(self) -> str:
        skills = f", skills={[s.name for s in self.skills]!r}" if self.skills else ""
        servers = f", mcp={[s.name for s in self.mcp_servers]!r}" if self.mcp_servers else ""
        found = [s.name for s in (*self.tool_sources, *self.skill_sources)]
        sources = f", sources={found!r}" if found else ""
        return (
            f"Agent(name={self.name!r}, model={self.model_id!r}, "
            f"tools={[t.name for t in self.tools]!r}{skills}{servers}{sources})"
        )

    # -- running ----------------------------------------------------------------

    def run(
        self,
        input_data: Any,
        *,
        history: Iterable[Message | Mapping[str, Any]] = (),
        deps: Any = None,
        dry_run: bool = False,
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
            dry_run: Run the model and the gate, but no tool. Each call that
                would have run is answered with a note saying it did not, and
                listed in :attr:`RunResult.planned
                <adapt_agent.harness.result.RunResult.planned>`; nobody is
                asked to approve anything. Tools made with ``read_only=True``
                run, and a sub-agent's run is a dry run too. Hooks and context
                providers still run, and can read ``ctx.dry_run``. Nothing is
                written to the run log or the checkpoint store. It shows what
                the agent would try first, not what it would do with real
                results.

        Raises:
            SecurityBlockedError: The gate blocked the input or the final
                answer, or (with ``on_block="raise"``) a tool call or result.
            TruncatedResponseError: A model turn was cut off at the token
                limit; its tool calls were not run.
        """
        previous = messages_from_dicts(history)
        return run_to_completion(
            lambda: loop.run(
                self, input_data, previous, sync_model=True, deps=deps, dry_run=dry_run
            )
        )

    async def arun(
        self,
        input_data: Any,
        *,
        history: Iterable[Message | Mapping[str, Any]] = (),
        deps: Any = None,
        dry_run: bool = False,
    ) -> RunResult:
        """Async twin of :meth:`run`, using the provider's async client."""
        return await loop.run(
            self,
            input_data,
            messages_from_dicts(history),
            sync_model=False,
            deps=deps,
            dry_run=dry_run,
        )

    def astream(
        self,
        input_data: Any,
        *,
        history: Iterable[Message | Mapping[str, Any]] = (),
        deps: Any = None,
        dry_run: bool = False,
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
        raises them. ``history``, ``deps`` and ``dry_run`` are as for
        :meth:`run`; a dry run's calls get a ``ToolFinished`` with no
        ``ToolStarted``, as nothing started.

        A run that can pause (``approve=DEFER``, or a deferred tool, in the
        agent or in a sub-agent below it) streams only with a
        :attr:`checkpoints` store: the paused result a stream yields carries
        no checkpoint, which holds what the gate kept from view, so
        :meth:`resume` finds the paused state in the store by the run's id. A
        call that waits gets no ``ToolFinished`` in that stream. A dry run
        never pauses, so it needs no store.

        Raises:
            ValueError: The agent can pause and has no checkpoint store.
        """
        if not dry_run:
            self._check_streamable()
        return loop.stream(
            self, input_data, messages_from_dicts(history), deps=deps, dry_run=dry_run
        )

    def astream_resume(
        self,
        state: RunResult | Checkpoint | Mapping[str, Any],
        *,
        decisions: Mapping[str, bool] | None = None,
        results: Mapping[str, Any] | None = None,
        deps: Any = None,
    ) -> AsyncGenerator[Event, None]:
        """Carry on a paused or checkpointed run, as :meth:`aresume` does,
        yielding its events as :meth:`astream` does::

            async for event in agent.astream_resume(paused, decisions={"call_1": True}):
                ...

        The calls the run waited on come first, as they are answered (an
        approved call's :class:`~adapt_agent.harness.events.ToolStarted`, then
        each one's :class:`~adapt_agent.harness.events.ToolFinished`), then
        its turns. The last event is a
        :class:`~adapt_agent.harness.events.RunFinished` carrying the result
        without what the gate kept from view, whatever ``state`` was; a run
        that pauses again ends there, as a streamed pause does, and is
        resumed the same way. Leaving the loop early cancels the run.

        ``state``, ``decisions``, ``results`` and ``deps`` are as for
        :meth:`resume`. Everything is checked before the first event: a
        refusal is raised from the loop, before anything has run.

        Raises:
            ValueError: The agent can pause and has no checkpoint store (as for
                :meth:`astream`); or, from the loop, as for :meth:`resume`.
        """
        self._check_streamable()
        return loop.stream_resume(self, state, decisions=decisions, results=results, deps=deps)

    def _check_streamable(self) -> None:
        """Refuse to stream an agent that can pause for a person without a
        checkpoint store: the paused result a stream yields carries no
        checkpoint (it holds what the gate kept from view), so a resume finds
        the paused state in the store."""
        if self.checkpoints is None and self._can_pause():
            raise ValueError(
                f"agent {self.name!r} can pause for a person (approve=DEFER or a deferred "
                "tool, its own or a sub-agent's), so it streams only with a checkpoint store "
                "to resume from: pass checkpoints="
            )

    def resume(
        self,
        state: RunResult | Checkpoint | Mapping[str, Any],
        *,
        decisions: Mapping[str, bool] | None = None,
        results: Mapping[str, Any] | None = None,
        deps: Any = None,
    ) -> RunResult:
        """Carry on a paused or checkpointed run, and wait for the result.

        The run carries on as the same run: its id, turns, tool calls, spend
        and taint go on from where they were, and the result covers all of
        it. See :mod:`adapt_agent.harness.resume`.

        With a :attr:`checkpoints` store, a state is resumed once: the resume
        takes it up in the store before anything runs, so resuming the same
        state again, or one the store no longer keeps, raises ``ValueError``.
        Without one, resuming a state once is the caller's to see to.

        Args:
            state: A paused :class:`~adapt_agent.harness.result.RunResult`
                (``stop_reason="awaiting_approval"``), a
                :class:`~adapt_agent.harness.resume.Checkpoint`, or a
                checkpoint record (``Checkpoint.to_record()``, as kept in a
                store). A paused result a stream yielded is found in
                :attr:`checkpoints` by its run id.
            decisions: ``{call_id: True | False}`` for every call in
                :attr:`RunResult.pending <adapt_agent.harness.result.RunResult.pending>`
                of kind ``"approval"``: a person's decision. An approved call
                is still checked by the gate again before it runs.
            results: ``{call_id: value}`` for every pending call of kind
                ``"deferred"``: its tool's result, which goes through the
                ``after_tool`` hooks and the gate's result check.
            deps: Your own objects for this stretch of the run, as for
                :meth:`run`. They are never kept in a checkpoint.

        Raises:
            ValueError: ``state`` is not something this agent can resume (run
                by another agent, a tool it waits on is not offered, an
                unreadable record, a state its checkpoint store no longer
                keeps), or ``decisions`` and ``results`` do not answer exactly
                the calls it waits on. Nothing has run.
            SecurityBlockedError: The gate blocked the restored history, or as
                for :meth:`run`.
        """
        return run_to_completion(
            lambda: loop.resume(
                self, state, decisions=decisions, results=results, sync_model=True, deps=deps
            )
        )

    async def aresume(
        self,
        state: RunResult | Checkpoint | Mapping[str, Any],
        *,
        decisions: Mapping[str, bool] | None = None,
        results: Mapping[str, Any] | None = None,
        deps: Any = None,
    ) -> RunResult:
        """Async twin of :meth:`resume`, using the provider's async client."""
        return await loop.resume(
            self, state, decisions=decisions, results=results, sync_model=False, deps=deps
        )

    def load_checkpoint(self, run_id: str) -> Checkpoint | None:
        """The checkpoint :attr:`checkpoints` keeps for run ``run_id``, or
        ``None`` if there is none (the run finished, or never kept one).

        Raises:
            ValueError: The agent has no checkpoint store, or the record kept
                is not a checkpoint this release reads.
        """
        if self.checkpoints is None:
            raise ValueError(f"agent {self.name!r} has no checkpoint store (checkpoints=)")
        record = self.checkpoints.get(checkpoint_key(run_id))
        return None if record is None else Checkpoint(record)

    def session(
        self,
        *,
        messages: Iterable[Message | Mapping[str, Any]] = (),
        state: Mapping[str, Any] | None = None,
        store: Store | None = None,
        key: str | None = None,
    ) -> Session:
        """A :class:`~adapt_agent.harness.session.Session`: a conversation
        with this agent that carries on from run to run.

        Args:
            messages: The conversation so far, for a new session.
            state: The session's state to start with (see
                :attr:`Session.state <adapt_agent.harness.session.Session.state>`).
            store: Keep the session in this store, under ``key``: the session
                the store holds there is opened (a new one if it holds none),
                and it is saved after each successful run. Same as
                :meth:`Session.open <adapt_agent.harness.session.Session.open>`.
                A session in a store starts from what the store holds, so
                ``messages`` and ``state`` cannot be given with it.
            key: The session's key in ``store``.
        """
        if store is None and key is None:
            return Session(self, messages=messages, state=state)
        if store is None or key is None:
            raise TypeError("a session in a store needs both store= and key=")
        if list(messages) or state is not None:
            raise TypeError(
                "a session in a store starts from what the store holds: open it, then "
                "change its state"
            )
        return Session.open(store, key, self)

    def as_tool(self, name: str | None = None, description: str | None = None) -> AgentTool:
        """This agent as a tool another agent can use: a sub-agent.

        The model calls it with one argument, ``input`` (the task, as text),
        and this agent runs a fresh conversation from it. The tool result is
        this agent's final output as its gate screened it: its answer's text,
        or with an ``output_type`` its typed answer's JSON text. The calling
        run's gate checks that result like any other, counts this agent's
        spend against its budget, and bounds it by its remaining budget and
        time; see :mod:`adapt_agent.harness.subagents`.

        Args:
            name: The tool's name (default: this agent's name, which must then
                be a valid tool name).
            description: What the agent does and when to hand it a task: how
                the calling model chooses it. Tunable as the parent's
                ``<name>.tool.<tool>.description``. The default only names the
                agent.

        Raises:
            ValueError: This agent's sub-agents already include an agent that
                would be its own sub-agent.
            ToolDefinitionError: The name is not a valid tool name, or the
                description is empty.
        """
        return agent_tool(self, name=name, description=description)

    # -- what the loop reads ----------------------------------------------------

    def _can_pause(self) -> bool:
        """Whether a top-level run of this agent can pause for a person: it,
        or a sub-agent below it at any depth, has ``approve=DEFER`` or a
        deferred tool (a sub-agent's run pauses with its parent's)."""
        return any(
            each.approve is DEFER or any(item.deferred for item in each.run_tools())
            for each in (self, *below(self.run_tools()))
        )

    @property
    def approver(self) -> Approver | None:
        """The approver in force, or ``None`` when asks are refused."""
        if self.approve is True:
            return approve_all
        if self.approve is None or self.approve is False or isinstance(self.approve, _Defer):
            return None  # under DEFER, a call that needs approval waits instead
        return self.approve

    def run_tools(self) -> list[Tool]:
        """The tools offered in a run: :attr:`tools` (never a pooled tool not
        switched on), and ``load_skill`` when the agent has skills. The tools
        of :meth:`run_servers` and of the :attr:`tool_sources` join them at the
        run's start, as does ``load_skill`` when a run finds skills in the
        :attr:`skill_sources`."""
        return [*self.tools, skill_tool(self.skills)] if self.skills else list(self.tools)

    def run_servers(self) -> list[MCPServer]:
        """The MCP servers a run connects to: :attr:`mcp_servers`, less any
        whose allowlist is empty, as it would offer nothing."""
        return [s for s in self.mcp_servers if s.tools is None or s.tools]

    def run_tool_names(self) -> list[str]:
        """The names of the tools a run may offer, as known before it starts:
        those of :meth:`run_tools`, then ``load_skill`` for an agent whose
        runs only find skills, then each allowlisted MCP tool of
        :meth:`run_servers`. A server with no allowlist, or another source,
        adds its tools only when they load."""
        names = [t.name for t in self.run_tools()]
        if self.skill_sources and LOAD_SKILL not in names:
            names.append(LOAD_SKILL)
        for server in self.run_servers():
            names.extend(
                name
                for name in (mcp_tool_name(server.name, tool) for tool in server.tools or ())
                if name in self._mcp_tools and name not in names
            )
        return names

    def system_text(self, found: Sequence[Skill] = ()) -> str | None:
        """The system prompt sent: :attr:`system_prompt`, the skills section
        (with those a run ``found`` in the :attr:`skill_sources`), and a text
        block of examples. A run adds the text :attr:`instructions` returns for
        it after all of these, then the text of each of the
        :attr:`context_providers`."""
        parts = [self.system_prompt] if self.system_prompt else []
        if self.skills or found:
            parts.append(skills_prompt([*self.skills, *found]))
        if isinstance(self.few_shot, str) and self.few_shot.strip():
            parts.append(self.few_shot)
        return "\n\n".join(parts) or None

    def example_messages(self) -> list[Message]:
        """Example turns placed before a fresh conversation."""
        return [] if isinstance(self.few_shot, str) else list(self.few_shot)

    def request_settings(self, provider: ModelProvider | None = None) -> dict[str, Any]:
        """The settings sent with each call: :attr:`settings`, those the
        server-side context policies add, and the model id when tuned away.

        :attr:`settings` are written for :attr:`home_provider`'s API. A
        provider from another vendor (another :attr:`~ModelProvider.name`),
        whether ``<name>.model`` has switched the run to it or it is one of
        the :attr:`fallbacks`, is sent only :data:`PORTABLE_SETTINGS` of them,
        which every provider reads the same way (the rest could mean
        something else there, or be refused: by a fallback, just when it is
        needed); it is otherwise configured as it was made.

        For one of the :attr:`fallbacks` (``provider``), the context policies'
        settings are that provider's, and no model id is sent: a fallback
        answers with its own model.
        """
        target = self.provider if provider is None else provider
        out = dict(self.settings)
        if target.name != self.home_provider.name:
            # Another vendor's API: only the settings every provider reads alike.
            out = {key: out[key] for key in PORTABLE_SETTINGS if key in out}
        if target is not self.provider or target is not self.home_provider:
            # A fallback, or a candidate on a provider of its own, answers with its own model.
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

    def _check_context(self) -> None:
        """Refuse ``context_management`` set both in :attr:`settings` and by a
        context policy. A server-side policy :attr:`home_provider` cannot
        carry out is refused here too."""
        server = self._context_settings(self.home_provider)
        if "context_management" in self.settings and (
            server or any(self._context_settings(each) for each in self.fallbacks)
        ):
            raise ValueError(
                "context_management is set both in settings and by a context policy; use one"
            )

    def _context_settings(self, provider: ModelProvider) -> dict[str, Any]:
        """The settings the server-side context policies add for ``provider``.

        The provider the agent was built with must have server-side context
        management for such a policy (``ValueError`` otherwise); a fallback or
        a model candidate without it is sent none, and carries on without the
        policy.
        """
        if provider is self.home_provider:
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
        objective: Literal["score", "cost"] = "score",
        margin: float = 0.02,
        out: str | os.PathLike[str] | None = None,
        deps: Any = None,
        world: World | None = None,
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
        the agent's run log, nor to its sub-agents'. Do not serve from the
        agent while it is tuned: the search changes its settings as it goes.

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
                the agent can answer with (its model, each model candidate,
                each fallback, and each model a sub-agent can answer with), or
                it raises ``ValueError`` before anything runs.
            constraints: Limits a kept change must respect, ``{measure: (op,
                limit)}``, relative to the untuned agent:
                ``{"cost": ("<=", 1.0)}`` is "no dearer than now". A third
                element ``"absolute"`` makes the limit a plain number. A cost
                constraint needs known prices, as ``max_cost`` does.
            allow_small_sample: Keep a change on its point estimate when the
                rows are too few for any test to be significant. ``False`` (the
                default) keeps only significant gains.
            objective: ``"score"`` (the default) keeps a change whose score is
                significantly better. ``"cost"`` keeps one that is cheaper to
                run, when the same test shows its score is not worse than the
                untuned agent's by more than ``margin``: the way to tune a
                ``router``, whose gain is the price. It needs known prices, as
                ``max_cost`` does.
            margin: With ``objective="cost"``, the most the mean score may lose.
            out: Where to write the tuned config (``.yaml``, or ``.json``). It
                is written whether or not anything was kept, with the run's
                scores in its header.
            deps: Given to every run the search makes, as to :meth:`run`. They
                are never recorded.
            world: In place of ``deps``: a new world for every run, open until
                it has been scored (see :mod:`adapt_agent.optimization.worlds`).
            run_log: The run log whose records feed the run metrics
                (:class:`~adapt_agent.optimization.performance.AgentOptimizer`):
                a :class:`RunLog` or its path. ``None``: the agent's own log,
                if it has one.
            **options: Passed to ``make_default_optimizer``: ``alpha``,
                ``repeats``, ``holdout_fraction``, ``max_seconds``,
                ``max_tokens``, ``max_agent_calls``, ``proposer_judge``,
                ``suggest_tools``, ``seed``, ``verbose``, ``checkpoint_path``,
                ``on_trial``, ``agent_factory`` (it must build a harness Agent;
                each copy is given ``deps``, and neither it nor its sub-agents
                log their runs) and the rest.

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
            objective=objective,
            margin=margin,
            out=out,
            deps=deps,
            world=world,
            run_log=run_log,
            options=dict(options),
        )

    def parameters(self) -> list[Parameter]:
        """The knobs an optimizer may turn, bound to this agent's own fields.

        * ``<name>.system_prompt`` (prompt);
        * ``<name>.model``: a model id of :attr:`home_provider`, or one of the
          ``model_candidates`` on another provider as ``"provider:model"``,
          which switches the provider the run uses;
        * ``<name>.<setting>`` for each of :attr:`home_provider`'s
          :meth:`~adapt_agent.optimization.providers.ModelProvider.tunable_settings`;
        * ``<name>.max_turns``;
        * ``<name>.tools``: tool names, searched by dropping one at a time and
          by switching on one pooled tool (``enabled=False``) at a time. It
          covers the tools on each MCP server's allowlist too. It can never
          add a tool the agent was not given, or one beyond an allowlist;
        * ``<name>.tool.<tool>.description`` for each tool, pooled tools and
          allowlisted MCP tools included (an MCP tool's reads ``None`` while
          the server's own description is used). Like your own tools'
          descriptions, a description given for an MCP tool is your text, so
          the gate does not screen it; it still screens what the server sent
          when the tool loads, and a tool it blocks stays out;
        * ``<name>.skills``: skill names, searched the same way as the tools,
          and ``<name>.skill.<skill>.description`` for each skill, when the
          agent has skills;
        * ``<name>.few_shot``;
        * ``<name>.output_retries``, from 0 to 3, when the agent has an
          ``output_type``;
        * ``<name>.context.summarize.trigger_tokens``, from a quarter of the
          trigger to the trigger itself, when a
          :class:`~adapt_agent.harness.context.Summarize` policy is set;
        * ``<name>.context.max_tool_result_chars``, from a quarter of the
          limit to twice it, when ``max_tool_result_chars`` is set;
        * ``<name>.router.min_confidence``, and for each route
          ``<name>.router.<route>.description``, ``.model`` (one of
          ``model_candidates``, or its own; not with ``every="turn"``) and
          ``.effort`` (if its model takes one), when the agent has a ``router``;
        * ``<name>.<provider>.*`` for each of the ``context_providers``: the
          settings its :meth:`~adapt_agent.harness.context_providers.ContextProvider.parameters`
          declares, bound to the provider's own fields (its tools'
          descriptions are among the tools' above);
        * ``<name>.dotfetch.limit`` and ``<name>.dotfetch.threshold`` when the
          agent has a :class:`~adapt_agent.harness.dotfetch.DotFetchTools`;
        * ``<name>.agent.<child>.*`` for each sub-agent (see :meth:`as_tool`):
          the child's own parameters, bound to the child's fields, so one
          search tunes both.

        Nothing here connects to an MCP server: what is declared for one is
        what its allowlist names. Changing the tools between runs is safe:
        each run is a fresh conversation, and the tool set never changes
        within one.

        Raises:
            ValueError: A sub-agent would be its own sub-agent (a cycle made
                after the agents were built).
        """
        check_tree(self)  # a cycle would never end the recursion below
        name = self.name
        params: list[Parameter] = [
            attr(
                self,
                "system_prompt",
                f"{name}.system_prompt",
                ParameterKind.PROMPT,
                check=text,
                candidates=(
                    unique([self.system_prompt, *self.system_prompt_candidates])
                    if self.system_prompt_candidates
                    else None
                ),
            ),
            self._model_parameter(f"{name}.model"),
        ]
        # The settings are written for the home provider's API (request_settings).
        for spec in self.home_provider.tunable_settings():
            params.append(setting(self, spec.name, f"{name}.{spec.name}", spec))
        params.append(
            attr(
                self,
                "max_turns",
                f"{name}.max_turns",
                ParameterKind.HYPERPARAM,
                check=count,
                bounds=(1, max(2 * self.max_turns, 2)),
                step=1,
            )
        )
        params.append(self._tools_parameter(f"{name}.tools"))
        for tool_name, item in self.toolbox.items():
            params.append(
                attr(
                    item,
                    "description",
                    f"{name}.tool.{tool_name}.description",
                    ParameterKind.PROMPT,
                    check=description,
                )
            )
        for tool_name in self._mcp_tools:
            params.append(self._mcp_description(tool_name, f"{name}.tool.{tool_name}.description"))
        if self.skillbox:
            params.append(self._skills_parameter(f"{name}.skills"))
            for skill_name in self.skillbox:
                params.append(
                    self._skill_description(skill_name, f"{name}.skill.{skill_name}.description")
                )
        params.append(
            attr(self, "few_shot", f"{name}.few_shot", ParameterKind.FEW_SHOT, check=examples)
        )
        if self.output_type is not None:
            params.append(
                attr(
                    self,
                    "output_retries",
                    f"{name}.output_retries",
                    ParameterKind.HYPERPARAM,
                    check=retries,
                    bounds=(0, max(3, self.output_retries)),
                    step=1,
                )
            )
        policy = summarizer(self.context)
        if policy is not None:
            params.append(
                self._summary_trigger(
                    f"{name}.context.summarize.trigger_tokens", policy.trigger_tokens
                )
            )
        if self.max_tool_result_chars is not None:
            params.append(
                self._result_limit(
                    f"{name}.context.max_tool_result_chars", self.max_tool_result_chars
                )
            )
        params.extend(router_parameters(self, f"{name}.router"))
        for context_provider in self.context_providers:
            params.extend(context_provider.parameters(f"{name}.{context_provider.name}"))
        for source in self.tool_sources:
            params.extend(source.parameters(f"{name}.{source.name}"))
        for child in sub_agents(self.toolbox.values()):
            params.extend(child_parameters(child, f"{name}.agent.{child.name}"))
        for param in params:
            param.component = name
            param.metadata.setdefault("framework", "adapt_harness")
        return params

    # -- the model ----------------------------------------------------------------

    def _model_parameter(self, label: str) -> Parameter:
        current = self._model_label()
        candidates = (
            unique(
                [
                    current,
                    home_label(
                        self.home_provider, self.home_provider.model, self._candidate_providers
                    ),
                    *self.model_candidates,
                ]
            )
            if self.model_candidates
            else None
        )

        def set_value(value: Any) -> None:
            self.provider, self.model_id = self._resolve_model(value, label)

        return Parameter(
            name=label,
            kind=ParameterKind.MODEL,
            value=current,
            candidates=candidates,
            getter=self._model_label,
            setter=set_value,
            metadata={"source": "attr:model_id"},
        )

    def _model_label(self) -> str:
        """The value ``<name>.model`` reads: a plain model id on
        :attr:`home_provider`, ``"provider:model"`` on another."""
        provider = self.provider
        if provider is self.home_provider:
            return home_label(self.home_provider, self.model_id, self._candidate_providers)
        for label, candidate in self._candidate_providers.items():
            if candidate is provider and self.model_id == candidate.model:
                return label
        return f"{provider.name}:{self.model_id}"

    def _resolve_model(self, value: Any, label: str = "model") -> tuple[ModelProvider, str]:
        """``(provider, model id)`` for a value of ``<name>.model``.

        A ``"provider:model"`` value names one of the ``model_candidates``, or
        a model of :attr:`home_provider`; anything else is a model id of
        :attr:`home_provider`. A value naming any other provider is refused:
        a run moves to another vendor only when the code names it, never
        because a tuned config does.
        """
        if not isinstance(value, str) or not value:
            raise ValueError(f"{label} must be a model id or 'provider:model', not {value!r}")
        chosen = self._candidate_providers.get(value)
        if chosen is not None:
            return chosen, chosen.model
        home = self.home_provider
        prefix, sep, rest = value.partition(":")
        if sep and prefix.lower() == home.name.lower():
            return home, rest or home.model
        if sep and prefix.lower() in available_providers():
            raise ValueError(
                f"{label}: {value!r} names a provider that is not among the agent's "
                "model_candidates; a run moves to another provider only when the code names it"
            )
        return home, value

    # -- tools --------------------------------------------------------------------

    def _tools_parameter(self, label: str) -> Parameter:
        """``<name>.tools``. Its candidates start from what the agent offers
        as built (its enabled tools, then the MCP tools its servers'
        allowlists name); the pool is what may be switched on."""
        offered = [n for n, t in self.toolbox.items() if t.enabled] + list(self._mcp_tools)
        pool = [n for n, t in self.toolbox.items() if not t.enabled]
        subsets = tool_subset_candidates(offered)
        candidates = [*(subsets[:1] or ([offered] if pool else []))]
        candidates += [[*offered, extra] for extra in pool]
        candidates += subsets[1:]

        def set_value(value: Any) -> None:
            self._choose_tools(label, value)

        return Parameter(
            name=label,
            kind=ParameterKind.TOOL,
            value=self._tool_names(),
            candidates=candidates or None,
            getter=self._tool_names,
            setter=set_value,
            metadata={"source": "attr:tools"},
        )

    def _tool_names(self) -> list[str]:
        """The value ``<name>.tools`` reads: the tools runs offer, by name, in
        the order it was last written in while that still holds them all."""
        names = [t.name for t in self.tools]
        for server in self.mcp_servers:
            if server.tools is not None:
                names.extend(
                    tool
                    for tool in (mcp_tool_name(server.name, item) for item in server.tools)
                    if tool in self._mcp_tools
                )
        if sorted(self._tool_order) == sorted(names):
            return list(self._tool_order)
        return names

    def _choose_tools(self, label: str, value: Any) -> None:
        """Offer the tools ``value`` names, a value of ``<name>.tools``: of the
        agent's own tools, its pool and its MCP servers' allowlists only."""
        check_names(label, value, "tool")
        chosen = list(dict.fromkeys(value))
        unknown = [v for v in chosen if v not in self.toolbox and v not in self._mcp_tools]
        if unknown:
            raise ValueError(
                f"{label} may only choose among the agent's own tools, its pool and the "
                f"tools its MCP servers' allowlists name; unknown: {unknown!r}"
            )
        self.tools = [self.toolbox[v] for v in chosen if v in self.toolbox]
        picked: dict[str, list[str]] = {}
        for v in chosen:
            if v in self._mcp_tools:
                server, item = self._mcp_tools[v]
                picked.setdefault(server, []).append(item)
        self.mcp_servers = tuple(
            (
                dataclasses.replace(server, tools=tuple(picked.get(server.name, ())))
                if server.tools is not None
                else server
            )
            for server in self._declared_servers.values()
        )
        self._tool_order = chosen

    def _mcp_description(self, tool_name: str, label: str) -> Parameter:
        def get() -> str | None:
            return self.mcp_descriptions.get(tool_name)

        def set_value(value: Any) -> None:
            if value is None:
                self.mcp_descriptions.pop(tool_name, None)
                return
            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"{label} must be non-empty text, or None for the server's own description"
                )
            self.mcp_descriptions[tool_name] = value

        server, item = self._mcp_tools[tool_name]
        return Parameter(
            name=label,
            kind=ParameterKind.PROMPT,
            value=get(),
            getter=get,
            setter=set_value,
            metadata={"source": f"mcp:{server}.{item}.description"},
        )

    # -- context ------------------------------------------------------------------

    def _summary_trigger(self, label: str, trigger: int) -> Parameter:
        """``<name>.context.summarize.trigger_tokens``, from a quarter of
        ``trigger`` up to it, never above: the trigger is set below the
        model's context window, so the search only ever has the conversation
        summarised sooner."""
        quarter = max(1, trigger // 4)

        def get() -> int | None:
            policy = summarizer(self.context)
            return None if policy is None else policy.trigger_tokens

        def set_value(value: Any) -> None:
            positive_int(label, value)
            policy = summarizer(self.context)
            if policy is None:
                raise ValueError(f"{label}: the agent has no Summarize policy")
            changed = dataclasses.replace(policy, trigger_tokens=value)
            self.context = tuple(changed if p is policy else p for p in self.context)

        return Parameter(
            name=label,
            kind=ParameterKind.HYPERPARAM,
            value=trigger,
            bounds=(quarter, trigger),
            step=quarter,
            getter=get,
            setter=set_value,
            metadata={"source": "context:Summarize.trigger_tokens"},
        )

    def _result_limit(self, label: str, limit: int) -> Parameter:
        quarter = max(1, limit // 4)

        def set_value(value: Any) -> None:
            positive_int(label, value)
            self.max_tool_result_chars = value

        return Parameter(
            name=label,
            kind=ParameterKind.HYPERPARAM,
            value=limit,
            bounds=(quarter, 2 * limit),
            step=quarter,
            getter=lambda: self.max_tool_result_chars,
            setter=set_value,
            metadata={"source": "attr:max_tool_result_chars"},
        )

    def _skills_parameter(self, label: str) -> Parameter:
        subsets = tool_subset_candidates(list(self.skillbox))

        def get() -> list[str]:
            return [s.name for s in self.skills]

        def set_value(value: Any) -> None:
            check_names(label, value, "skill")
            unknown = [v for v in value if v not in self.skillbox]
            if unknown:
                raise ValueError(
                    f"{label} may only choose among the agent's own skills; unknown: {unknown!r}"
                )
            self.skills = [self.skillbox[v] for v in dict.fromkeys(value)]

        return Parameter(
            name=label,
            kind=ParameterKind.SKILL,
            value=get(),
            candidates=subsets or None,
            getter=get,
            setter=set_value,
            metadata={"source": "attr:skills"},
        )

    def _skill_description(self, skill_name: str, label: str) -> Parameter:
        def get() -> str:
            return self.skillbox[skill_name].description

        def set_value(value: Any) -> None:
            text = description(label, value)
            changed = dataclasses.replace(self.skillbox[skill_name], description=text)
            self.skillbox[skill_name] = changed
            self.skills = [changed if s.name == skill_name else s for s in self.skills]

        return Parameter(
            name=label,
            kind=ParameterKind.PROMPT,
            value=get(),
            getter=get,
            setter=set_value,
            metadata={"source": f"skill:{skill_name}.description"},
        )


async def approve_all(decision: ToolDecision, call: ToolUseBlock) -> bool:
    return True


def child_parameters(child: Agent, prefix: str) -> list[Parameter]:
    """``child``'s parameters renamed from ``<child>.*`` to ``<prefix>.*``,
    still bound to the child's own fields."""
    own = f"{child.name}."
    out: list[Parameter] = []
    for param in child.parameters():
        suffix = param.name[len(own) :] if param.name.startswith(own) else param.name
        out.append(
            dataclasses.replace(
                param, name=f"{prefix}.{suffix}", metadata={**param.metadata, "agent": child.name}
            )
        )
    return out


def warn_if_refused(gate: Any, tool_name: str) -> None:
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


def tool_provider(model: ModelProvider | str, *, label: str = "model") -> ModelProvider:
    """``model`` as a provider that can drive an Agent: one with tool calling."""
    provider = as_provider(model)
    if not provider.supports_tools:
        raise ToolCallingUnsupported(
            f"{type(provider).__name__} has no tool calling (respond), so it cannot "
            f"{'drive an Agent' if label == 'model' else 'be a ' + label}; use a provider "
            "whose supports_tools is True"
        )
    return provider


def fallback_providers(
    fallbacks: Iterable[ModelProvider | str] | ModelProvider | str,
) -> tuple[ModelProvider, ...]:
    """``fallbacks=`` as providers, each with tool calling."""
    if isinstance(fallbacks, (str, ModelProvider)):
        fallbacks = (fallbacks,)
    return tuple(tool_provider(item, label="fallback") for item in fallbacks)


def check_options(
    *,
    name: Any,
    on_block: Any,
    instructions: Any,
    run_log: Any,
    checkpoints: Any,
    max_turns: Any,
    max_pause_turns: Any,
    max_tool_calls: Any,
    max_tool_result_chars: Any,
    max_seconds: Any,
    output_retries: Any,
) -> None:
    """Refuse an :class:`Agent` option of the wrong type, or out of range."""
    if not isinstance(name, str) or not name:
        raise ValueError("name must be a non-empty string")
    if on_block not in ("continue", "raise"):
        raise ValueError(f"on_block must be 'continue' or 'raise', not {on_block!r}")
    if instructions is not None and not callable(instructions):
        raise TypeError(
            "instructions must be a function of the run's context, not "
            f"{type(instructions).__name__}; put fixed text in system_prompt"
        )
    check_type("run_log", run_log, RunLog)
    check_type("checkpoints", checkpoints, Store)
    positive_int("max_turns", max_turns)
    positive_int("max_pause_turns", max_pause_turns, allow_zero=True)
    if max_tool_calls is not None:
        positive_int("max_tool_calls", max_tool_calls, allow_zero=True)
    if max_tool_result_chars is not None:
        positive_int("max_tool_result_chars", max_tool_result_chars)
    check_seconds(max_seconds)
    positive_int("output_retries", output_retries, allow_zero=True)


def check_repeats(max_repeat_tool_calls: Any, on_repeat: Any) -> None:
    """Refuse a limit on repeated calls that is out of range, or says to do something else."""
    if max_repeat_tool_calls is not None:
        positive_int("max_repeat_tool_calls", max_repeat_tool_calls)
    if on_repeat not in ("warn", "stop"):
        raise ValueError(f"on_repeat must be 'warn' or 'stop', not {on_repeat!r}")


def output_checks(
    output_type: Any, output_validators: Iterable[OutputValidator]
) -> tuple[OutputValidator, ...]:
    """The ``output_validators``, which need an ``output_type``. A type with
    no schema is refused now, not at the first run."""
    validators = as_validators(output_validators)
    if output_type is None and validators:
        raise ValueError("output_validators check a typed answer, so they need an output_type")
    if output_type is not None:
        output_schema(output_type)
    return validators


def collect_tools(
    tools: Iterable[Tool | ToolSource | Callable[..., Any]],
    providers: Iterable[ContextProvider],
    *,
    typed: bool,
) -> tuple[dict[str, Tool], list[ToolSource]]:
    """The agent's own copies of ``tools`` and of the context providers'
    tools, by name, and the sources of tools (MCP servers, say) among
    ``tools``.

    Two tools, or two sources, with one name are refused, and so is an Agent
    (its :meth:`~Agent.as_tool` is the tool). For a ``typed`` answer, so is
    a tool named as the tool the answer is given through.
    """
    toolbox: dict[str, Tool] = {}
    sources: dict[str, ToolSource] = {}
    for item in tools:
        if isinstance(item, ToolSource):
            if item.prefix in sources:
                raise ValueError(f"two {item.kind}s are named {item.name!r}")
            sources[item.prefix] = item
        elif isinstance(item, Agent):
            raise TypeError(
                f"agent {item.name!r} is an Agent, not a tool; pass {item.name}.as_tool() "
                "to use it as a sub-agent"
            )
        else:
            add_copy(toolbox, as_tool(item))
    for each in provider_tools(providers):
        add_copy(toolbox, each)
    if typed and FINAL_RESULT in toolbox:
        raise ValueError(
            f"a tool is named {FINAL_RESULT!r}, the name of the tool a typed answer is given "
            "through"
        )
    return toolbox, list(sources.values())


def own_sources(
    sources: Iterable[ToolSource], providers: Iterable[ContextProvider]
) -> tuple[ToolSource, ...]:
    """The agent's own copies of the ``sources`` other than its MCP servers,
    so tuning one agent's leaves another's alone. One named as a context
    provider is refused, since their parameters would share names."""
    own = [copy.copy(source) for source in sources if not isinstance(source, MCPServer)]
    taken = {provider.name for provider in providers}
    for source in own:
        if source.name in taken:
            raise ValueError(
                f"a context provider cannot be named {source.name!r}: the agent has parameters "
                "of its own under that name"
            )
    return tuple(own)


def add_copy(toolbox: dict[str, Tool], item: Tool) -> None:
    """Add a copy of ``item`` to ``toolbox``, unless a tool there has its name."""
    copied = item.copy()
    if copied.name in toolbox:
        raise ValueError(f"two tools are named {copied.name!r}")
    toolbox[copied.name] = copied


def parse_model_candidates(
    values: Iterable[str | ModelProvider] | str | ModelProvider | None, home: ModelProvider
) -> tuple[list[str], dict[str, ModelProvider]]:
    """``model_candidates=`` as ``<name>.model`` values, and the providers
    behind those on another provider, by value (``"provider:model"``).

    A plain model id is ``home``'s, and so is ``"<home's name>:model"``. Text
    before the first ``:`` that names a registered provider makes the rest a
    model of that provider, which is built here: lazily, so nothing connects.
    Each such provider must have tool calling.
    """
    if values is None:
        return [], {}
    if isinstance(values, (str, ModelProvider)):
        values = (values,)
    entries: list[tuple[str, ModelProvider | None]] = []
    providers: dict[str, ModelProvider] = {}
    given: dict[str, ModelProvider] = {}  # the providers passed as objects
    for item in values:
        model = home_model(item, home)
        if model is not None:
            entries.append((model, None))
            continue
        provider = tool_provider(item, label="model candidate")
        label = f"{provider.name}:{provider.model}"
        if isinstance(item, ModelProvider):
            if given.get(label, item) is not item:
                raise ValueError(f"two model candidates are both {label!r}")
            given[label] = item
            providers[label] = item  # a provider you configured wins over a name
        else:
            providers.setdefault(label, provider)
        entries.append((label, providers[label]))
    labels = [
        home_label(home, value, providers) if provider is None else value
        for value, provider in entries
    ]
    return unique(labels), providers


def settle_routes(
    router: Router | None, home: ModelProvider, providers: dict[str, ModelProvider]
) -> Router | None:
    """``router``, with each route's model as a ``<name>.model`` value. The
    provider behind one on another provider joins ``providers``, which
    :meth:`Agent._resolve_model` reads."""
    if router is None:
        return None
    routes = []
    for route in router.routes:
        if route.model is not None:
            (label,), found = parse_model_candidates(route.model, home)
            known = providers.get(label)
            if known not in (None, route.model) and isinstance(route.model, ModelProvider):
                raise ValueError(f"route {route.name!r} and another model are both {label!r}")
            providers.update({name: found[name] for name in found if name not in providers})
            route = dataclasses.replace(route, model=label)
        routes.append(route)
    return dataclasses.replace(router, routes=routes)


def home_model(item: Any, home: ModelProvider) -> str | None:
    """The model id of ``home`` that the model candidate ``item`` names, or
    ``None`` for one on another provider. Anything but a provider or
    non-empty text is refused."""
    if isinstance(item, ModelProvider):
        return home.model if item is home else None
    if not isinstance(item, str) or not item:
        raise TypeError(
            "model_candidates must hold model ids, 'provider:model' names or providers, "
            f"not {type(item).__name__}"
        )
    prefix, sep, rest = item.partition(":")
    if sep and prefix.lower() == home.name.lower():
        return rest or home.model
    if sep and prefix.lower() in available_providers():
        return None
    return item


def home_label(home: ModelProvider, model: str, providers: Mapping[str, ModelProvider]) -> str:
    """``model``, a model id of ``home``, as ``<name>.model`` names it: as it
    is, unless it would read as another provider's (``providers`` are the
    candidates on other providers, by value), when ``home``'s name goes first."""
    prefix, sep, _ = model.partition(":")
    if model in providers or (
        sep and (prefix.lower() == home.name.lower() or prefix.lower() in available_providers())
    ):
        return f"{home.name}:{model}"
    return model


def allowlisted(
    servers: Iterable[MCPServer], *, taken: Mapping[str, Any]
) -> dict[str, tuple[str, str]]:
    """Each tool the servers' allowlists name, by the name a run would offer it
    under, with ``(server, the server's own name for it)``. A name a run would
    leave out (unusable, or taken by one of the agent's own tools or an
    earlier entry) is left out here too."""
    out: dict[str, tuple[str, str]] = {}
    for server in servers:
        for item in server.tools or ():
            name = mcp_tool_name(server.name, item)
            if usable_name(name) and name not in taken and name not in out:
                out[name] = (server.name, item)
    return out


def as_provider(model: ModelProvider | str) -> ModelProvider:
    if isinstance(model, ModelProvider):
        return model
    if isinstance(model, str) and model:
        provider_name, _, model_id = model.partition(":")
        kwargs = {"model": model_id} if model_id else {}
        return get_provider(provider_name, **kwargs)
    raise TypeError(f"model must be a ModelProvider or a provider name, not {type(model).__name__}")


def positive_int(label: str, value: Any, *, allow_zero: bool = False) -> None:
    low = 0 if allow_zero else 1
    if isinstance(value, bool) or not isinstance(value, int) or value < low:
        raise ValueError(f"{label} must be an integer >= {low}, not {value!r}")


def check_type(label: str, value: Any, kind: type) -> None:
    """Refuse ``value`` unless it is ``None`` or a ``kind``."""
    if value is not None and not isinstance(value, kind):
        raise TypeError(f"{label} must be a {kind.__name__}, not {type(value).__name__}")


def check_names(label: str, value: Any, kind: str) -> None:
    """Refuse ``value`` unless it is a list (or tuple) of names, of tools or
    skills (``kind``)."""
    if not isinstance(value, (list, tuple)) or not all(isinstance(v, str) for v in value):
        raise ValueError(f"{label} must be a list of {kind} names")


def check_seconds(max_seconds: Any) -> None:
    """Refuse a wall-clock limit that is neither ``None`` nor a positive number."""
    if max_seconds is not None and (
        isinstance(max_seconds, bool)
        or not isinstance(max_seconds, (int, float))
        or not max_seconds > 0
    ):
        raise ValueError(f"max_seconds must be a positive number, not {max_seconds!r}")


def unique(values: Iterable[Any]) -> list[Any]:
    out: list[Any] = []
    for value in values:
        if value not in out:
            out.append(value)
    return out


def attr(
    obj: Any,
    attr: str,
    label: str,
    kind: ParameterKind,
    *,
    check: Callable[[str, Any], Any],
    **kw: Any,
) -> Parameter:
    """A parameter bound to ``obj.attr``. ``check(label, value)`` returns the
    value to store, or raises ``ValueError`` for one of the wrong type or
    form: a tuned config is applied strictly, so a value the agent could not
    run with is refused when it is applied, not at the first run."""

    def set_value(value: Any) -> None:
        setattr(obj, attr, check(label, value))

    return Parameter(
        name=label,
        kind=kind,
        value=getattr(obj, attr),
        getter=lambda: getattr(obj, attr),
        setter=set_value,
        metadata={"source": f"attr:{attr}"},
        **kw,
    )


def text(label: str, value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{label} must be text, not {type(value).__name__}")
    return value


def description(label: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be non-empty text")
    return value


def count(label: str, value: Any) -> int:
    positive_int(label, value)
    return int(value)


def retries(label: str, value: Any) -> int:
    positive_int(label, value, allow_zero=True)
    return int(value)


def examples(label: str, value: Any) -> str | list[Message]:
    """Few-shot examples as the agent holds them: text, or messages (given
    as :class:`Message` objects or as dicts, as the constructor takes)."""
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)) and all(isinstance(v, (Message, Mapping)) for v in value):
        try:
            return messages_from_dicts(value)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{label} must be text or a list of messages: {exc}") from exc
    raise ValueError(f"{label} must be text or a list of messages, not {type(value).__name__}")


def setting(agent: Agent, key: str, label: str, spec: Any) -> Parameter:
    def get() -> Any:
        return agent.settings.get(key)

    def set_value(value: Any) -> None:
        if value is None:
            agent.settings.pop(key, None)
        else:
            agent.settings[key] = value

    return Parameter(
        name=label,
        kind=ParameterKind.HYPERPARAM,
        value=get(),
        candidates=list(spec.candidates) if spec.candidates else None,
        bounds=spec.bounds,
        step=spec.step,
        getter=get,
        setter=set_value,
        metadata={"source": f"settings[{key}]"},
    )


__all__ = ["Agent", "Approver", "Instructions"]
