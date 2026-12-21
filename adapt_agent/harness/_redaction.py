"""What the gate kept from view in a conversation, and copies that leave it out.

A streamed run yields only what the gate has passed (see
:mod:`adapt_agent.harness.events`), but the conversation it keeps for replay
stays as the model wrote it: the model reads its own turns again, and a
provider may refuse a history whose earlier turns were edited. So two things
stay in the replay record that a stream must not show:

* the text of a turn the gate's output screen withheld, and
* the arguments of a tool call the gate never passed as the model wrote them:
  a call that was unknown, invalid, refused or not run, or one whose arguments
  a ``before_tool`` hook replaced.

They are marked on the message itself, by identity and held weakly, so that
every copy a stream yields leaves them out: the run's own, and that of any
later run carrying the conversation as its history. A saved session writes
the marks down (see :class:`~adapt_agent.harness.session.Session`).
"""

from __future__ import annotations

import dataclasses
import weakref
from collections.abc import Mapping, Sequence
from typing import Any

from adapt_agent.core.messages import Block, Message, RawBlock, TextBlock, ToolUseBlock

#: What the text of a withheld turn reads in a copy a stream yields.
TEXT_WITHHELD = "[withheld by ADAPT-Agent: the gate blocked this text]"


@dataclasses.dataclass
class Hidden:
    """What a stream leaves out of one message.

    Attributes:
        text: The turn's text was withheld: its text blocks read
            :data:`TEXT_WITHHELD`, and its provider blocks (thinking and the
            like, never screened) are dropped.
        calls: The places in ``content`` of the calls shown by name and id only.
    """

    text: bool = False
    calls: set[int] = dataclasses.field(default_factory=set)


# id(message) -> (a weak reference to it, what is hidden). An id is reused only
# once its object is gone, and the entry goes with the object.
_MARKS: dict[int, tuple[weakref.ref[Message], Hidden]] = {}


def hidden(message: Message) -> Hidden | None:
    """What a stream leaves out of ``message``; ``None`` for nothing."""
    entry = _MARKS.get(id(message))
    if entry is None or entry[0]() is not message:
        return None
    return entry[1]


def marks_of(message: Message) -> Hidden:
    found = hidden(message)
    if found is not None:
        return found
    key = id(message)

    def forget(ref: weakref.ref[Message]) -> None:
        entry = _MARKS.get(key)
        if entry is not None and entry[0] is ref:
            _MARKS.pop(key, None)

    found = Hidden()
    _MARKS[key] = (weakref.ref(message, forget), found)
    return found


def hide_text(message: Message) -> None:
    """Mark ``message`` as a turn whose text the gate withheld."""
    marks_of(message).text = True


def hide_call(message: Message, call: ToolUseBlock) -> None:
    """Mark ``call``, one of ``message``'s blocks, to be shown by name and id only."""
    marks_of(message).calls.update(k for k, block in enumerate(message.content) if block is call)


def public(message: Message) -> Message:
    """``message`` without what a stream leaves out (``message`` itself if nothing)."""
    marks = hidden(message)
    if marks is None or not (marks.text or marks.calls):
        return message
    content: list[Block] = []
    for k, block in enumerate(message.content):
        if marks.text and isinstance(block, TextBlock):
            block = TextBlock(TEXT_WITHHELD)
        elif marks.text and isinstance(block, RawBlock):
            continue
        elif k in marks.calls and isinstance(block, ToolUseBlock):
            block = ToolUseBlock(block.id, block.name)
        content.append(block)
    return Message(message.role, tuple(content), message.provider)


def public_messages(messages: Sequence[Message]) -> list[Message] | None:
    """Copies of ``messages`` without what a stream leaves out; ``None`` when
    nothing is left out."""
    shown = [public(message) for message in messages]
    if all(new is old for new, old in zip(shown, messages, strict=True)):
        return None
    return shown


def to_marks(messages: Sequence[Message]) -> list[dict[str, Any]]:
    """The marks on ``messages``, by place, as JSON-safe data for :func:`restore`."""
    out: list[dict[str, Any]] = []
    for place, message in enumerate(messages):
        marks = hidden(message)
        if marks is None or not (marks.text or marks.calls):
            continue
        entry: dict[str, Any] = {"message": place}
        if marks.text:
            entry["text"] = True
        if marks.calls:
            entry["calls"] = sorted(marks.calls)
        out.append(entry)
    return out


def restore(messages: Sequence[Message], data: Any) -> None:
    """Put back on ``messages`` the marks :func:`to_marks` wrote.

    Raises:
        ValueError: ``data`` is not what :func:`to_marks` writes for messages
            like these.
    """
    if not isinstance(data, list):
        raise ValueError("a saved session's hidden marks must be a list")
    for entry in data:
        place = entry.get("message") if isinstance(entry, Mapping) else None
        if type(place) is not int or not 0 <= place < len(messages):
            raise ValueError(f"a saved session's hidden mark names no message: {entry!r}")
        text = entry.get("text", False)
        calls = entry.get("calls", [])
        message = messages[place]
        if (
            not isinstance(text, bool)
            or not isinstance(calls, list)
            or not all(
                type(k) is int
                and 0 <= k < len(message.content)
                and isinstance(message.content[k], ToolUseBlock)
                for k in calls
            )
        ):
            raise ValueError(f"a saved session's hidden mark is malformed: {entry!r}")
        marks = marks_of(message)
        marks.text = marks.text or text
        marks.calls.update(calls)


__all__ = [
    "TEXT_WITHHELD",
    "Hidden",
    "hidden",
    "hide_call",
    "hide_text",
    "public",
    "public_messages",
    "restore",
    "to_marks",
]
