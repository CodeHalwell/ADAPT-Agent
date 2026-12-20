"""Sessions: one conversation with an agent, carried on from run to run.

::

    session = agent.session()
    session.run("Where is order 1042?")
    session.run("And when will it arrive?")   # sees the first exchange
    session.save("support-1042.json")

    later = Session.load("support-1042.json", agent)
    later.run("Thanks. Can I change the address?")

Each run is an ordinary run with the conversation so far as its history, so
everything that holds for a run holds here: the gate screens the whole history
and the new message on the way in, and the history only grows, which keeps a
provider's prompt cache and any replayed thinking valid.

A session moves on only when a run succeeds. If a run raises -- the gate
blocked the input or the answer, a turn was truncated, the run was cancelled
-- the conversation is left exactly as it was, so the next run starts from the
last good state. A session runs one turn at a time; starting a second while
one is in progress raises :class:`SessionBusyError`.

**A saved session is trusted input.** Its messages go back to the model as
history, including provider blocks such as signed thinking, so keep session
files where only your application can write them. The input screen still
checks the history on every run.

A session keeps the full record of every run, streamed or not: what
:attr:`Session.messages`, :attr:`Session.last` and a saved session hold is
what the model will read again. A streamed run's
:class:`~adapt_agent.harness.events.RunFinished` carries a copy without what
the gate kept from view (see :mod:`adapt_agent.harness.events`), and the
session remembers those parts, through a save and a load too, so that no later
run's copy shows them either.

A session also carries its taint (see :mod:`adapt_agent.harness.taint`): the
untrusted content its earlier runs read is still in the history the next run
sends, so each run starts with the taint of the run before it, and a saved
session keeps it. Messages given to a new session, or a session saved without
a taint, have no record of what they read; the next run judges them from what
they hold, as it judges any ``history=``.
"""

from __future__ import annotations

import contextlib
import json
import os
import tempfile
import threading
from collections.abc import AsyncGenerator, Iterable, Mapping
from typing import TYPE_CHECKING, Any

from adapt_agent.core.messages import Message, messages_from_dicts
from adapt_agent.harness import loop
from adapt_agent.harness._redaction import restore, to_marks
from adapt_agent.harness.events import Event
from adapt_agent.harness.result import RunResult
from adapt_agent.harness.taint import CLEAN, Carried, from_data, to_data

if TYPE_CHECKING:
    from adapt_agent.harness.agent import Agent

#: The ``format`` field of a saved session.
SESSION_FORMAT = "adapt-agent.session"
#: The version of the saved format this release writes and reads.
SESSION_VERSION = 1


class SessionBusyError(RuntimeError):
    """A run was started while the session's previous run was still going."""


class Session:
    """A conversation with ``agent`` that carries on from run to run.

    Args:
        agent: The :class:`~adapt_agent.harness.Agent` to talk to.
        messages: The conversation so far (messages, or ``{"role",
            "content"}`` mappings); empty for a new one.
    """

    def __init__(self, agent: Agent, *, messages: Iterable[Message | Mapping[str, Any]] = ()):
        self.agent = agent
        self._messages: tuple[Message, ...] = tuple(messages_from_dicts(messages))
        self._last: RunResult | None = None
        self._lock = threading.Lock()
        # The taint the conversation carries (see adapt_agent.harness.taint).
        # ``None`` is unknown: messages given here have no record of what they
        # read, so the next run judges them from what they hold.
        self._taint: Carried | None = None if self._messages else CLEAN

    def __repr__(self) -> str:
        return f"Session(agent={self.agent.name!r}, messages={len(self._messages)})"

    @property
    def messages(self) -> list[Message]:
        """The conversation so far, oldest first (a copy)."""
        return list(self._messages)

    @property
    def last(self) -> RunResult | None:
        """The most recent successful run's result, or ``None``."""
        return self._last

    def reset(self) -> None:
        """Forget the conversation and start a new one."""
        with self._busy():
            self._messages = ()
            self._last = None
            self._taint = CLEAN

    # -- running ----------------------------------------------------------------

    def run(self, input_data: Any, *, deps: Any = None) -> RunResult:
        """Send ``input_data`` and wait for the answer; see :meth:`Agent.run
        <adapt_agent.harness.Agent.run>`. ``deps`` are this run's own: a
        session never keeps or saves them."""
        # Imported here: the agent module imports this one.
        from adapt_agent.harness.agent import _run_to_completion

        with self._busy():
            return self._keep(
                _run_to_completion(
                    lambda: loop.run(
                        self.agent,
                        input_data,
                        self._messages,
                        sync_model=True,
                        deps=deps,
                        taint=self._taint,
                    )
                )
            )

    async def arun(self, input_data: Any, *, deps: Any = None) -> RunResult:
        """Async twin of :meth:`run`."""
        with self._busy():
            return self._keep(
                await loop.run(
                    self.agent,
                    input_data,
                    self._messages,
                    sync_model=False,
                    deps=deps,
                    taint=self._taint,
                )
            )

    async def astream(self, input_data: Any, *, deps: Any = None) -> AsyncGenerator[Event, None]:
        """Send ``input_data`` and yield the run's events; see
        :meth:`Agent.astream <adapt_agent.harness.Agent.astream>`. The
        conversation moves on when :class:`~adapt_agent.harness.events.RunFinished`
        arrives, keeping the full record, not the copy the event carries.
        Closing the stream early cancels the run, and the session is free
        again only once the run has stopped."""
        with self._busy():
            # Closed here, inside the lock: left to the garbage collector, the
            # run would carry on (its tools included) after the lock was free.
            async with contextlib.aclosing(
                loop.stream(
                    self.agent,
                    input_data,
                    self._messages,
                    keep=self._keep,
                    deps=deps,
                    taint=self._taint,
                )
            ) as events:
                async for event in events:
                    yield event

    def _busy(self) -> _Held:
        if not self._lock.acquire(blocking=False):
            raise SessionBusyError(
                "this session is already running a turn; wait for it to finish, or start "
                "another Session"
            )
        return _Held(self._lock)

    def _keep(self, result: RunResult) -> RunResult:
        self._messages = tuple(result.messages)
        self._last = result
        self._taint = (result.taint_level, tuple(result.taint_sources))
        return result

    # -- saving -------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """The session as JSON-safe data (see :meth:`from_dict`).

        ``hidden`` lists, by place, what the gate kept from view, for a stream
        to go on leaving out once the session is loaded again. ``taint`` is
        the conversation's taint level and its sources, by tool name; it is
        left out while that is unknown (see the module docs).
        """
        data: dict[str, Any] = {
            "format": SESSION_FORMAT,
            "version": SESSION_VERSION,
            "agent": self.agent.name,
            "model": self.agent.model_id,
            "messages": [message.to_dict() for message in self._messages],
        }
        hidden = to_marks(self._messages)
        if hidden:
            data["hidden"] = hidden
        if self._taint is not None:
            data["taint"] = to_data(self._taint)
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], agent: Agent) -> Session:
        """Resume a session from :meth:`to_dict` data, talking to ``agent``.

        The agent is not saved -- its tools are code -- so pass the one to
        carry on with. It may be a different model: provider blocks from
        another provider are dropped when the history is sent.
        """
        if not isinstance(data, Mapping) or data.get("format") != SESSION_FORMAT:
            raise ValueError(f"not a saved session: expected format {SESSION_FORMAT!r}")
        version = data.get("version")
        if version != SESSION_VERSION:
            raise ValueError(
                f"saved session version {version!r} is not supported; this release reads "
                f"version {SESSION_VERSION}"
            )
        messages = data.get("messages")
        if not isinstance(messages, list):
            raise ValueError("a saved session needs a list of messages")
        restored = [Message.from_dict(item) for item in messages]
        restore(restored, data.get("hidden", []))
        session = cls(agent, messages=restored)
        if "taint" in data:
            session._taint = from_data(data["taint"])
        return session

    def save(self, path: str | os.PathLike[str]) -> None:
        """Write the session to ``path`` as JSON.

        The JSON is written in full to a new file beside ``path``, which then
        replaces it, so a save that fails part-way leaves the last one intact.
        A new file is readable by its owner only: a conversation can hold
        personal data.
        """
        text = json.dumps(self.to_dict(), ensure_ascii=False, indent=1)
        target = os.fspath(path)
        handle, temporary = tempfile.mkstemp(
            prefix=f".{os.path.basename(target)}.",
            suffix=".tmp",
            dir=os.path.dirname(target) or os.curdir,  # beside it, never in the temp folder
        )
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as file:
                file.write(text)
                file.flush()
                os.fsync(file.fileno())
            os.replace(temporary, target)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(temporary)
            raise

    @classmethod
    def load(cls, path: str | os.PathLike[str], agent: Agent) -> Session:
        """Read a session :meth:`save` wrote, to carry on with ``agent``."""
        with open(path, encoding="utf-8") as handle:
            return cls.from_dict(json.load(handle), agent)


class _Held:
    """Releases the session's lock when the run ends, however it ends."""

    def __init__(self, lock: threading.Lock):
        self._lock = lock

    def __enter__(self) -> None:
        return None

    def __exit__(self, *exc: Any) -> None:
        self._lock.release()


__all__ = ["SESSION_FORMAT", "SESSION_VERSION", "Session", "SessionBusyError"]
