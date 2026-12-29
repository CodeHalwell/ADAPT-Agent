"""Sub-agents: one harness agent as a tool of another, with ``agent.as_tool()``.

::

    from adapt_agent.harness import Agent

    researcher = Agent(name="researcher", model=..., tools=[search])
    writer = Agent(
        name="writer",
        model=...,
        tools=[researcher.as_tool(description="Finds sources for a claim.")],
    )

The model calls the tool with one argument, ``input``: the task, as text (see
:data:`INPUT_SCHEMA`). The child starts a fresh conversation from it, so it
sees nothing else of the parent's. What the parent's model gets back is the
child's final output, as the child's own gate screened it: the text of its
answer, or for a child with an ``output_type``, the JSON text of its typed
answer.

The two runs are governed and measured as one:

- **The gate.** The child's final output is the tool result, so the parent's
  gate checks it like any other result before the parent's model sees it.
  Inside, the child's run passes its own gate at every checkpoint, under the
  child's name, so the verdicts say which agent decided. A child built
  without a gate runs under its parent's gate (a child must not get round
  its parent's policy by having none). A gate ``ask`` inside the child goes to
  the child's approver, or to its parent's when the child was given none
  (``approve=False`` keeps the child refusing).
- **Pausing.** A child's call to a deferred tool waits, as a top-level run's
  does, and so does its ask when it would go up to an agent with
  ``approve=DEFER``: the parent's call to the agent tool waits, and the
  parent pauses with the child, holding its paused run in the parent's
  checkpoint and re-reporting its calls under the call's id (see
  :mod:`~adapt_agent.harness.resume`). Resuming the parent carries the child
  on as the same run, its answer then checked as any child's is.
- **Spend.** The child's tokens and cost are added to the parent's spend as
  they are spent, so they count against the parent's budget, show in the
  parent's :class:`~adapt_agent.harness.result.RunResult` and in its
  :class:`~adapt_agent.harness.run_context.RunContext`, whether the child
  finishes, stops early or fails. The parent's remaining budget and its time
  limit bound the child.
- **Taint.** The child starts with its parent's taint, since its task was
  written by a model that read what the parent read. The child's taint passes
  to the parent once the parent's result check passes the child's answer; a
  withheld answer, or a child that did not finish, brings back none. A child
  that can read untrusted content (:func:`reads_untrusted`) counts as an
  untrusted tool when its call is grouped with others and when a history is
  judged (see :mod:`~adapt_agent.harness.taint`).
- **Endings.** A child that does not finish normally (a limit, a refusal, no
  accepted typed answer) comes back as an error result saying how it ended,
  with none of its text. A child that raises comes back as a tool error, as
  any tool error does. A child whose gate blocked its input or its answer
  comes back as an error result naming the threats, or, when the parent runs
  with ``on_block="raise"``, ends the parent's run.
- **Tracing.** The child's ``invoke_agent`` trace sits under the parent's
  ``execute_tool`` span. A child without an observer of its own uses its
  parent's.
- **Tuning.** The child's parameters appear in the parent's
  :meth:`~adapt_agent.harness.Agent.parameters` under
  ``<name>.agent.<child>.*``, bound to the child's own fields.
- **Cycles.** An agent that would be its own sub-agent, directly or through
  others, is refused when the agent or the tool is built. Sub-agents nest at
  most :data:`MAX_DEPTH` deep at run time; a call past that is not run.
"""

from __future__ import annotations

import copy
import dataclasses
from collections.abc import Iterable, Iterator
from typing import TYPE_CHECKING, Any

from adapt_agent.harness.budget import Budget, Spend
from adapt_agent.harness.routing import Ask, models_asked
from adapt_agent.harness.tools import Tool, ToolDefinitionError, ToolFailed

if TYPE_CHECKING:
    from adapt_agent.core.governance import GovernanceGate
    from adapt_agent.harness.agent import Agent
    from adapt_agent.harness.result import RunResult
    from adapt_agent.harness.rollout import RolloutRecorder

#: How deep sub-agents nest (a top-level run is 0); a deeper call is not run, so no cycle loops.
MAX_DEPTH = 5

#: The arguments of an agent tool: the task, as text.
INPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "input": {
            "type": "string",
            "description": (
                "The task for the agent, with everything it needs: it sees nothing else of "
                "this conversation."
            ),
        }
    },
    "required": ["input"],
    "additionalProperties": False,
}

#: The stop reasons of a child that finished; any other comes back as an error.
FINISHED = frozenset({"end_turn", "stop_sequence"})

#: How a child that did not finish ended, in words, by stop reason.
_ENDINGS = {
    "refusal": "its model declined",
    "max_turns": "it reached its turn limit",
    "max_tool_calls": "it reached its tool-call limit",
    "max_repeat_tool_calls": "it kept making the same tool call",
    "timeout": "it ran out of time",
    "budget": "a budget was spent",
    "pause_turn": "its model paused too many times",
    "invalid_output": "it gave no answer its output type accepts",
    "max_tokens": "its reply was cut off at its token limit",
}


class SubAgentStopped(ToolFailed):
    """A sub-agent's call that comes back to the parent's model as an error
    result: the message, written by the harness, never carries the child's
    text. Internal."""


@dataclasses.dataclass(eq=False)
class AgentTool(Tool):
    """A harness :class:`~adapt_agent.harness.Agent` offered as a tool; made
    with :meth:`Agent.as_tool <adapt_agent.harness.Agent.as_tool>`.

    The parent's loop runs it as a nested run of its own (see the module
    docstring); calling it any other way raises, since nothing would count
    its spend.

    Attributes:
        agent: The child agent. Tool copies share it, so tuning it through
            one parent tunes it for every agent that uses it.
    """

    agent: Any = dataclasses.field(default=None, repr=False)

    def __post_init__(self) -> None:
        super().__post_init__()
        if not getattr(type(self.agent), "_adapt_harness_agent", False):
            raise ToolDefinitionError(
                f"an agent tool needs a harness Agent, not {type(self.agent).__name__}"
            )

    def __repr__(self) -> str:
        return f"AgentTool(name={self.name!r}, agent={self.agent.name!r})"


@dataclasses.dataclass(frozen=True)
class ParentRun:
    """What a sub-agent's run takes from the run whose tool it is. Internal.

    A :mod:`composition <adapt_agent.harness.composition>` gives each of its
    steps one too, so that a step shares the composition's spend, budget,
    deadline, approver, gate, observer and trace exactly as a sub-agent shares
    its parent's. Its depth is ``-1``: a step is a top-level run as far as
    nesting goes, and its own sub-agents may nest :data:`MAX_DEPTH` deep.

    Attributes:
        agent: The parent agent's name (a composition's name, for a step).
        run_id: The parent run's id.
        depth: The parent run's depth (0 for a top-level run, -1 for a composition).
        spend: The parent run's spend, which the child's adds to as it goes.
        limits: Every budget above the child, each with the spend it is
            checked against: the parent's own, then those above it.
        deadline: When the child's time is up (``time.monotonic()``): the
            parent run's, or sooner the agent tool's own ``timeout``; ``None``
            when there is no limit.
        approver: The approver in force in the parent run, or ``None``.
        gate: The gate the parent run uses, before it was relabelled with the
            parent's name.
        observer: The parent run's observer, or ``None``.
        span_id: The id of the parent's ``execute_tool`` span for the call
            (for a step, the composition's trace), or ``None`` without an
            observer.
        state: The parent run's state, by reference: the child's checks and
            tools use the same one (see
            :attr:`RunContext.state <adapt_agent.harness.run_context.RunContext.state>`).
        pausable: Whether the run above can pause for the child's waiting
            calls: the child's run may then pause (a call to a deferred tool
            waits), and the run above pauses with it, re-reporting each
            waiting call under its own part of the path (see
            :meth:`PendingCall.within
            <adapt_agent.harness.result.PendingCall.within>`). ``False`` (the
            default): the child's run cannot pause, so an ask with no approver
            is refused and a call to a deferred tool is answered as not run.
        defer: Whether the run above waits for a person's decision on an ask
            (``approve=DEFER`` above). With ``pausable``, a child left at
            ``approve=None`` with no approver above it then waits on an ask
            too, as under ``approve=DEFER``; without it, the child's ask with
            no approver is refused, as anywhere without ``DEFER``.
        dry_run: Whether the run above is a dry run: the child's is then one too.
        asks: The parent run's :class:`~adapt_agent.harness.routing.Ask`
            questions, which a child that runs under the parent's gate asks too.
        recorder: What the parent run records its policy's calls with, to train
            on, which the child's calls go to as well; ``None`` when nothing
            is recorded.
    """

    agent: str
    run_id: str
    depth: int
    spend: Spend
    limits: tuple[tuple[Spend, Budget], ...]
    deadline: float | None
    approver: Any
    gate: GovernanceGate
    observer: Any
    span_id: str | None
    state: dict[str, Any] = dataclasses.field(default_factory=dict)
    pausable: bool = False
    defer: bool = False
    dry_run: bool = False
    asks: tuple[Ask, ...] = ()
    recorder: RolloutRecorder | None = None


def outside_a_run(input: str) -> str:
    raise RuntimeError(
        "an agent tool runs only as a tool of a harness Agent, whose run counts its spend"
    )


def agent_tool(
    agent: Agent, *, name: str | None = None, description: str | None = None
) -> AgentTool:
    """``agent`` as a tool for another agent: see :meth:`Agent.as_tool
    <adapt_agent.harness.Agent.as_tool>`."""
    check_tree(agent)
    if description is None:
        description = f"Hand a task to the {agent.name!r} agent and get its answer."
    elif not isinstance(description, str) or not description.strip():
        raise ToolDefinitionError("an agent tool's description must be non-empty text")
    try:
        return AgentTool(
            fn=outside_a_run,
            name=agent.name if name is None else name,
            description=description,
            input_schema=copy.deepcopy(INPUT_SCHEMA),
            agent=agent,
        )
    except ToolDefinitionError as exc:
        if name is None:
            raise ToolDefinitionError(
                f"{exc}; the agent's name is not a valid tool name, so pass as_tool(name=...)"
            ) from None
        raise


def sub_agents(tools: Iterable[Tool]) -> list[Agent]:
    """The distinct agents behind the agent tools among ``tools``, in order."""
    found: dict[int, Agent] = {}
    for item in tools:
        if isinstance(item, AgentTool):
            found.setdefault(id(item.agent), item.agent)
    return list(found.values())


def children(agent: Agent) -> list[Agent]:
    return sub_agents([*agent.toolbox.values(), *agent.tools])


def check_tree(agent: Agent) -> None:
    """Refuse an agent whose sub-agents, at any depth, include an agent that
    would be its own sub-agent, directly or through others; and two different
    sub-agents of one agent with the same name, whose parameters would clash.

    Raises:
        ValueError: Naming the agents in the cycle, or the clashing name.
    """
    path: list[Agent] = []
    done: set[int] = set()

    def visit(node: Agent) -> None:
        if any(node is above for above in path):
            start = next(place for place, above in enumerate(path) if above is node)
            names = " -> ".join(a.name for a in [*path[start:], node])
            raise ValueError(
                f"agent {node.name!r} would be its own sub-agent ({names}); an agent cannot "
                "call itself, directly or through other agents"
            )
        if id(node) in done:
            return
        path.append(node)
        named: dict[str, Agent] = {}
        for child in children(node):
            if named.setdefault(child.name, child) is not child:
                raise ValueError(
                    f"agent {node.name!r} has two different sub-agents named {child.name!r}; "
                    "their parameters would share names, so give them different names"
                )
            visit(child)
        path.pop()
        done.add(id(node))

    visit(agent)


def below(tools: Iterable[Tool]) -> Iterator[Agent]:
    """Every agent behind the agent tools among ``tools``, at any depth, once each.

    Safe on a cycle made after the agents were built.
    """
    seen: set[int] = set()
    stack = list(reversed(sub_agents(tools)))
    while stack:
        node = stack.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        yield node
        stack.extend(reversed(children(node)))


def models_below(tools: Iterable[Tool], *, candidates: bool = False) -> list[str]:
    """Every model that can answer in the sub-agents among ``tools``, at any
    depth: each one's model as a run asks for it, and its fallbacks' models.
    With ``candidates``, each one's ``model_candidates`` too, which tuning its
    ``<name>.model`` may switch it to. The models of its routes, and of the
    decision models it asks, are among them. A cost budget above them needs a
    price for each."""
    return models(below(tools), candidates=candidates)


def models_of(agents: Iterable[Agent], *, candidates: bool = False) -> list[str]:
    """As :func:`models_below`, for ``agents`` themselves and every sub-agent
    below them: the models a budget above all of them (a composition's) needs
    a price for."""
    every: dict[int, Agent] = {}
    for agent in agents:
        every.setdefault(id(agent), agent)
        for each in below(agent.toolbox.values()):
            every.setdefault(id(each), each)
    return models(every.values(), candidates=candidates)


def models(agents: Iterable[Agent], *, candidates: bool) -> list[str]:
    models: dict[str, None] = {}
    for agent in agents:
        asked = agent.request_settings().get("model") or agent.model_id or agent.provider.model
        models[asked] = None
        for fallback in agent.fallbacks:
            models[fallback.model] = None
        models.update(dict.fromkeys(models_asked(agent)))
        if candidates:
            for label in agent.model_candidates:
                models[agent._resolve_model(label)[1]] = None
    return list(models)


def reads_untrusted(agent: Agent) -> bool:
    """Whether a run of ``agent`` can read untrusted content of its own: whether
    it, or an agent below it, has a tool marked ``untrusted`` (its pool
    included), an MCP server or other source whose tools are, or a context
    provider whose text is. Such an agent's answer can carry what it read, so
    it taints the run that reads it (see :mod:`adapt_agent.harness.taint`)."""
    for each in (agent, *below(agent.toolbox.values())):
        if any(item.untrusted for item in each.toolbox.values()):
            return True
        if any(source.untrusted for source in (*each.mcp_servers, *each.tool_sources)):
            return True
        if any(provider.untrusted for provider in each.context_providers):
            return True
    return False


def answer(tool_name: str, result: RunResult) -> str:
    """The tool result for a child's run: its output, if it finished.

    Raises:
        SubAgentStopped: The child did not finish; the message says how it
            ended, and carries none of its text.
    """
    if result.stop_reason in FINISHED:
        return result.output
    ending = _ENDINGS.get(result.stop_reason, "it stopped early")
    raise SubAgentStopped(
        f"Tool {tool_name!r} (a sub-agent) stopped before finishing: {ending} "
        f"(stop_reason={result.stop_reason!r})."
    )


__all__ = ["INPUT_SCHEMA", "MAX_DEPTH", "AgentTool"]
