"""What :meth:`Agent.astream <adapt_agent.harness.Agent.astream>` yields.

A streamed run yields events as it goes and ends with :class:`RunFinished`,
which carries the :class:`~adapt_agent.harness.result.RunResult` that
:meth:`~adapt_agent.harness.Agent.arun` would return, less what the gate kept
from view (below)::

    async for event in agent.astream("Where is order 1042?"):
        if isinstance(event, TextEvent):
            print(event.text)
        elif isinstance(event, ToolStarted):
            print(f"calling {event.call.name}...")
        elif isinstance(event, RunFinished):
            result = event.result

**Text arrives a turn at a time, and only after the gate has screened it.**
The final answer goes through the same output screen as in ``arun`` before it
is emitted. Text the model writes between tool calls, which an unstreamed run
shows nobody, is screened the same way before it is emitted; if the screen
blocks it, the run yields :class:`TextWithheld` instead and carries on (or
raises, with ``on_block="raise"``). Nothing the gate has not passed is ever
yielded, which is why there are no token-by-token deltas.

Every tool call the model makes gets exactly one :class:`ToolFinished`,
carrying the result the model was shown: the tool's answer, an error, a
refusal, or the ``[withheld by ADAPT-Agent ...]`` placeholder. A call the gate
lets through also gets a :class:`ToolStarted` just before the tool runs. A
call that did not run (an unknown tool, invalid arguments, a refusal, a limit)
is shown by its name and id only: the gate never passed its arguments.
Concurrent calls start and finish in whatever order they run; each event
carries its call's id.

When a :class:`~adapt_agent.harness.context.Summarize` policy replaces the
conversation with a summary, the run yields :class:`Summarized`, after the
gate's input screen has passed the summary.

**The records an event carries leave out what the gate kept from view.** The
run keeps the conversation as the model wrote it, since the model reads it
again, but in the messages, summaries and trajectory that :class:`RunFinished`
and :class:`Summarized` carry, the text of a turn the output screen withheld
reads ``[withheld by ADAPT-Agent: the gate blocked this text]`` (its provider
blocks dropped), and a call the gate never passed as the model wrote it (one
that did not run, or whose arguments a ``before_tool`` hook replaced) keeps
only its name and id. To carry a streamed conversation on, use a
:class:`~adapt_agent.harness.session.Session`: it keeps the full record.
"""

from __future__ import annotations

import dataclasses

from adapt_agent.core.messages import ToolResultBlock, ToolUseBlock
from adapt_agent.harness.result import RunResult, Summary


@dataclasses.dataclass(frozen=True)
class TextEvent:
    """A turn's text, emitted once the gate has screened it.

    Attributes:
        turn: The model call that wrote it, counting from 1.
        text: The text.
        final: ``True`` for the answer the run ends with.
    """

    turn: int
    text: str
    final: bool = False


@dataclasses.dataclass(frozen=True)
class TextWithheld:
    """A turn's text that the gate's output screen blocked; it is not shown.

    Attributes:
        turn: The model call that wrote it.
        threats: The gate's threat labels (never the text itself).
    """

    turn: int
    threats: tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class ToolStarted:
    """The gate let a call through and the tool is about to run.

    Attributes:
        turn: The model call that asked for it.
        call: The call, with the arguments it runs with (after any
            ``before_tool`` hooks).
    """

    turn: int
    call: ToolUseBlock


@dataclasses.dataclass(frozen=True)
class ToolFinished:
    """A call has been answered.

    Attributes:
        turn: The model call that asked for it.
        call: The call, with the arguments it ran with; for a call that did
            not run, its name and id only.
        result: What the model was shown.
    """

    turn: int
    call: ToolUseBlock
    result: ToolResultBlock


@dataclasses.dataclass(frozen=True)
class Summarized:
    """The conversation was replaced by a summary, which the gate passed.

    Attributes:
        turn: Model calls made before it.
        summary: The :class:`~adapt_agent.harness.result.Summary`, with the
            messages it replaced, less what the gate kept from view.
    """

    turn: int
    summary: Summary


@dataclasses.dataclass(frozen=True)
class RunFinished:
    """The last event of a run.

    Attributes:
        result: The run's result, as :meth:`Agent.arun
            <adapt_agent.harness.Agent.arun>` would have returned it, less
            what the gate kept from view (see above). When nothing was kept
            from view, it is the full result.
    """

    result: RunResult


#: Anything :meth:`Agent.astream <adapt_agent.harness.Agent.astream>` yields.
Event = TextEvent | TextWithheld | ToolStarted | ToolFinished | Summarized | RunFinished

__all__ = [
    "Event",
    "RunFinished",
    "Summarized",
    "TextEvent",
    "TextWithheld",
    "ToolFinished",
    "ToolStarted",
]
