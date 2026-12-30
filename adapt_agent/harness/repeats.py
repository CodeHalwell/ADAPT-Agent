"""Whether a run goes round in circles: :func:`repeated_turns`. Internal.

A small model that is given an error can answer it with the very call that caused
it, turn after turn, until its turns run out. ``Agent(max_repeat_tool_calls=2)``
lets it make the same call in two turns running. The next one is not run
(``on_repeat="warn"``: the model is told so, and carries on) or ends the run
(``on_repeat="stop"``).

**A turn repeats the one before it if it makes no call that one did not make:** the
same tools, with the same arguments. So an agent that edits a file and runs the tests
again is not repeating itself, though it runs the tests every time. What the calls gave
is not looked at. A tool that is right to call again and again, to see whether a job has
finished, needs a limit that leaves room for it.

It is worked out from the conversation, and not counted as the run goes, so a run that
paused and was resumed is held to the same limit. So is one whose conversation was
summarised: :func:`unsummarized` puts back the turns a summary replaced.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence

from adapt_agent.core.messages import Message, jsonable
from adapt_agent.harness.output import FINAL_RESULT

#: Why a call that repeats is not run, as the model is told it.
REPEATED = (
    "you made the same call, with the same arguments, in the turns before this one. Use the "
    "result you had, or try something different"
)


def repeated_turns(messages: Sequence[Message]) -> int:
    """How many turns in a row, up to the one ``messages`` ends with, made the same
    calls: 1 when it is not a repeat."""
    turns = 0
    later: frozenset[str] = frozenset()
    for message in reversed(messages):
        if message.role == "user":
            if message.tool_results:
                continue
            break  # a new question
        made = calls_of(message)
        if not made or not later <= made:
            break
        turns, later = turns + 1, made
    return turns


def unsummarized(
    messages: Sequence[Message], replaced: Iterable[Sequence[Message]], kept: int
) -> list[Message]:
    """A run's conversation as it would be had it never been summarised: each summary's
    ``replaced`` messages, oldest first, then ``messages``.

    Each conversation after the first opens with the ``kept`` messages that no summary
    replaces and then the summary, which are left out.
    """
    whole: list[Message] = []
    for part in (*replaced, messages):
        whole.extend(part[kept + 1 :] if whole else part)
    return whole


def calls_of(message: Message) -> frozenset[str]:
    """What tells ``message``'s calls from others, in no order. A turn that answers through
    ``final_result`` has none: the calls beside the answer were not run."""
    calls = message.tool_calls
    if any(call.name == FINAL_RESULT for call in calls):
        return frozenset()
    return frozenset(
        json.dumps([call.name, jsonable(dict(call.arguments))], sort_keys=True) for call in calls
    )


__all__ = ["REPEATED", "repeated_turns", "unsummarized"]
