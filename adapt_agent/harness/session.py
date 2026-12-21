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

**A session in a store** (see :mod:`adapt_agent.harness.stores`) is saved
after each successful run, and loaded when it is opened::

    store = FileStore("sessions")
    session = agent.session(store=store, key="support-1042")   # or Session.open
    session.run("Where is order 1042?")                         # saved

Saving is part of a run's success: if the save fails, the session does not
move on (it stays as the store holds it) and :class:`SessionSaveError` is
raised, carrying the run's result.

**A saved session is trusted input.** Its messages go back to the model as
history, including provider blocks such as signed thinking, so keep session
files, and stores, where only your application can write them. The input
screen still checks the history on every run.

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

**Session state.** :attr:`Session.state` is a dict of your own, of values JSON
can hold, saved with the session. The gate's checks in each of its runs see a
copy under ``state["session_state"]``, so a policy rule can read it, and tools
read and write it as :attr:`RunContext.state
<adapt_agent.harness.run_context.RunContext.state>`: a working copy that the
session takes on when the run succeeds.

:meth:`Session.fork` starts a new session from the conversation so far, or
from an earlier point in it.

**A paused run** (see :mod:`adapt_agent.harness.resume`): when a run pauses
for a person (``stop_reason="awaiting_approval"``), the session moves on to
where it paused -- its messages up to the last finished turn, its taint and
its state -- and holds the paused run, in :attr:`Session.pending` and, for a
session in a store or a saved one, in what is saved. Until the run is carried
on with :meth:`Session.resume`, the session takes no new input: a run raises
:class:`SessionBusyError`, so nothing can skip past the calls a person has yet
to decide. The resumed stretch works on a copy of :attr:`Session.state`, as
every run of the session does, and the session moves on as it ends (or pauses
again). Denying every call (``decisions={id: False}``) is how to move on
without running them. A session in a store resumes its paused run once, even
when the agent keeps no checkpoints: it takes the run up in its own record
first (see :meth:`Session.resume`).

**A failed run** (see :mod:`adapt_agent.harness.resume`): when a run of the
session raises and the agent keeps checkpoints (``Agent(checkpoints=...)``),
the session stays as it was before that run, and holds the run, by its id, in
:attr:`Session.failed` and in what is saved. :meth:`Session.resume`, with no
paused run held, carries it on from its last checkpoint, and the session moves
on when it ends, as after any run. A new run of the session that succeeds
forgets it. A run whose checkpoint still waits on calls (a resume that raised
before it answered them) is held as paused instead. Carrying a run on is at
least once: a call that was running when the run failed is in no checkpoint,
so it may run again.

A session carries on only a checkpoint that starts from the session as it
stands: each checkpoint of a session's run carries a digest of the session's
identity, conversation, taint and state as they were when that stretch
started, and a checkpoint whose digest is not the session's now (another
session's, or one from before the session moved on or its state changed) is
refused with ``ValueError``.
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import logging
import os
import tempfile
import threading
import uuid
from collections.abc import AsyncGenerator, Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from adapt_agent.core.messages import Message, ToolUseBlock, messages_from_dicts
from adapt_agent.harness import loop
from adapt_agent.harness._redaction import restore, to_marks
from adapt_agent.harness.events import Event
from adapt_agent.harness.result import PendingCall, RunResult
from adapt_agent.harness.resume import (
    AWAITING_APPROVAL,
    CLAIMED,
    Checkpoint,
    Origin,
    check_agent,
    check_answers,
    checkpoint_key,
    claimed,
    origin_of,
)
from adapt_agent.harness.stores import Store, check_key, encode, json_copy, swap
from adapt_agent.harness.taint import CLEAN, Carried, from_data, to_data

if TYPE_CHECKING:
    from adapt_agent.harness.agent import Agent

#: The ``format`` field of a saved session.
SESSION_FORMAT = "adapt-agent.session"
#: The version of the saved format this release writes and reads.
SESSION_VERSION = 1

#: How a session's state is named in what its checks report.
_STATE = "session.state"

logger = logging.getLogger(__name__)


class SessionBusyError(RuntimeError):
    """A run was started while the session's previous run was still going:
    running, or paused for a person (see :meth:`Session.resume`)."""


class SessionSaveError(RuntimeError):
    """A session in a store could not be saved, so it did not move on.

    Raised from the store's own error. The session is left as the store holds
    it, so you may run it again, or open it again from the store. After a
    resume, it also lets go of the run it carried on (paused or failed),
    which cannot be carried on again, and stays at the conversation it held:
    :meth:`Session.save` writes it as it now is.

    Attributes:
        result: The result of the run the session did not take on (the full
            record, as :meth:`Session.run` returns it); ``None`` when the save
            was for :meth:`Session.reset` or :meth:`Session.fork`.
    """

    def __init__(self, message: str, result: RunResult | None = None):
        super().__init__(message)
        self.result = result


class Session:
    """A conversation with ``agent`` that carries on from run to run.

    Args:
        agent: The :class:`~adapt_agent.harness.Agent` to talk to.
        messages: The conversation so far (messages, or ``{"role",
            "content"}`` mappings); empty for a new one.
        state: The session's state to start with (see :attr:`state`).
    """

    def __init__(
        self,
        agent: Agent,
        *,
        messages: Iterable[Message | Mapping[str, Any]] = (),
        state: Mapping[str, Any] | None = None,
    ):
        self.agent = agent
        self._messages: tuple[Message, ...] = tuple(messages_from_dicts(messages))
        self._last: RunResult | None = None
        self._lock = threading.Lock()
        # ``None`` when unknown: messages given here are judged by the next run from what they hold.
        self._taint: Carried | None = None if self._messages else CLEAN
        self._state: dict[str, Any] = checked_state(state)
        # The store the session is kept in, and its key there (see open).
        self._store: Store | None = None
        self._key: str | None = None
        # The record last read from the store or written there, as a resume expects it (_take_up).
        self._kept: dict[str, Any] | None = None
        # The run the session holds paused, waiting for a person (see resume).
        self._paused: Checkpoint | None = None
        # The id of a run that raised, whose checkpoint resume carries on (see _after_failure).
        self._failed: str | None = None
        # Which session this is: part of the digest its runs' checkpoints carry (see _digest).
        self._id = uuid.uuid4().hex

    def __repr__(self) -> str:
        where = "" if self._key is None else f", key={self._key!r}"
        return f"Session(agent={self.agent.name!r}, messages={len(self._messages)}{where})"

    @property
    def messages(self) -> list[Message]:
        """The conversation so far, oldest first (a copy)."""
        return list(self._messages)

    @property
    def last(self) -> RunResult | None:
        """The most recent successful run's result, or ``None``."""
        return self._last

    @property
    def pending(self) -> tuple[PendingCall, ...]:
        """The calls the session's paused run waits on, in call order; empty
        when no run is paused. Answer them with :meth:`resume`."""
        return () if self._paused is None else self._paused.pending

    @property
    def failed(self) -> str | None:
        """The id of the run of the session that raised and that it holds, to
        carry on with :meth:`resume`; ``None`` when it holds none. Only a run
        whose agent keeps checkpoints is held (see the module docs)."""
        return self._failed

    @property
    def state(self) -> dict[str, Any]:
        """The session's state: a dict of your own, saved with the session.

        Its values must be what JSON holds (``None``, booleans, numbers,
        strings, and lists and dicts of them, with string keys); anything else
        raises when a run starts or the session is saved. Never put deps in
        it, or a secret from them: it is saved, and policy rules read it.

        Change it between runs. Each run works on a copy, which its tools may
        change through :attr:`RunContext.state
        <adapt_agent.harness.run_context.RunContext.state>`; when the run
        succeeds the session takes the copy on, updating this dict in place.
        A session in a store saves it with the run; to save a change made
        between runs straight away, call :meth:`save`.
        """
        return self._state

    @property
    def store(self) -> Store | None:
        """The store the session is kept in, or ``None``."""
        return self._store

    @property
    def key(self) -> str | None:
        """The session's key in its store, or ``None``."""
        return self._key

    def reset(self) -> None:
        """Forget the conversation and start a new one.

        A paused or failed run is forgotten with it, its calls never
        answered. The state is kept; clear it with ``session.state.clear()``.
        A session in a store saves the new conversation; if that fails, it
        stays as it was and :class:`SessionSaveError` is raised.
        """
        with self._busy():
            if self._store is not None:
                self._put(self._data((), CLEAN, checked_state(self._state)), None)
            self._messages = ()
            self._last = None
            self._taint = CLEAN
            self._paused = None
            self._failed = None

    # -- running ----------------------------------------------------------------

    def run(self, input_data: Any, *, deps: Any = None) -> RunResult:
        """Send ``input_data`` and wait for the answer; see :meth:`Agent.run
        <adapt_agent.harness.Agent.run>`. ``deps`` are this run's own: a
        session never keeps or saves them.

        A run that raises leaves the session as it was; if the agent keeps
        checkpoints, the session holds the run to carry on with :meth:`resume`
        (see :attr:`failed`).

        Raises:
            SessionBusyError: Another run of the session is going, or one is
                paused (see :meth:`resume`).
            SessionSaveError: The session is in a store, and saving it after
                the run failed; the session has not moved on.
        """
        # Imported here: the agent module imports this one.
        from adapt_agent.harness.agent import run_to_completion

        with self._busy():
            self._not_paused()
            working = checked_state(self._state)
            origin = self._origin()
            try:
                result = run_to_completion(
                    lambda: loop.run(
                        self.agent,
                        input_data,
                        self._messages,
                        sync_model=True,
                        deps=deps,
                        taint=self._taint,
                        state=working,
                        origin=origin,
                    )
                )
            except BaseException:
                self._after_failure(origin)
                raise
            return self._keep(result, working)

    async def arun(self, input_data: Any, *, deps: Any = None) -> RunResult:
        """Async twin of :meth:`run`."""
        with self._busy():
            self._not_paused()
            working = checked_state(self._state)
            origin = self._origin()
            try:
                result = await loop.run(
                    self.agent,
                    input_data,
                    self._messages,
                    sync_model=False,
                    deps=deps,
                    taint=self._taint,
                    state=working,
                    origin=origin,
                )
            except BaseException:
                self._after_failure(origin)
                raise
            return self._keep(result, working)

    async def astream(self, input_data: Any, *, deps: Any = None) -> AsyncGenerator[Event, None]:
        """Send ``input_data`` and yield the run's events; see
        :meth:`Agent.astream <adapt_agent.harness.Agent.astream>`. The
        conversation moves on when :class:`~adapt_agent.harness.events.RunFinished`
        arrives, keeping the full record, not the copy the event carries.
        Closing the stream early cancels the run, and the session is free
        again only once the run has stopped. A session in a store is saved
        before ``RunFinished`` is yielded; if that fails,
        :class:`SessionSaveError` is raised from the loop instead. A run
        that pauses is held as :meth:`run` holds one, with its full record."""
        with self._busy():
            self._not_paused()
            working = checked_state(self._state)
            origin = self._origin()
            try:
                # Closed inside the lock: left to the collector, the run would outlive it.
                async with contextlib.aclosing(
                    loop.stream(
                        self.agent,
                        input_data,
                        self._messages,
                        keep=lambda result: self._keep(result, working),
                        deps=deps,
                        taint=self._taint,
                        state=working,
                        origin=origin,
                    )
                ) as events:
                    async for event in events:
                        yield event
            except SessionSaveError:
                raise  # the run ended; the session did not take it on
            except BaseException:
                self._after_failure(origin)
                raise

    def resume(
        self,
        checkpoint: Checkpoint | Mapping[str, Any] | None = None,
        *,
        decisions: Mapping[str, bool] | None = None,
        results: Mapping[str, Any] | None = None,
        deps: Any = None,
    ) -> RunResult:
        """Carry on the session's paused run, or its failed one, and wait for
        the result; see :meth:`Agent.resume <adapt_agent.harness.Agent.resume>`.

        ``decisions`` and ``results`` must answer exactly the calls the run
        waits on: :attr:`pending` for a paused run (a failed run's checkpoint
        usually waits on none). A paused run carries on with a copy of
        :attr:`state`, as every run of the session does: the state the run
        paused with, and any change made to it since. A failed run (see
        :attr:`failed`) carries on from its last checkpoint, with the state it
        held there. The session moves on when the run ends, as it does after
        any run, or holds the run again if it pauses again.

        If the resume raises, the session is left as it was. Where the agent
        keeps checkpoints, the resume has taken the run up by then (see
        :mod:`adapt_agent.harness.resume`), so the session holds what the
        store keeps of it: still paused if its calls are still waiting, else
        as a failed run. Without a checkpoint store the session stays paused,
        and resuming it again answers its calls again.

        A session in a store whose agent keeps no checkpoints takes its
        paused run up in its own record before anything runs: the store's
        record is replaced with one whose run is marked as taken up, only if
        it is still the record this object last read or wrote (see
        :func:`~adapt_agent.harness.stores.swap`). So of two sessions opened
        from one record, one carries the run on. A resume that raises puts
        the record back where it can.

        Args:
            checkpoint: A checkpoint of a run of this session to carry on in
                place of the one it holds, such as one a process that died
                left (``agent.load_checkpoint(run_id)``). It must start from
                the session as it stands (see the module docs).

        Raises:
            ValueError: The session holds no paused or failed run, the
                checkpoint does not start from the session as it stands, the
                agent's store no longer keeps the state, the session's store
                no longer keeps the session as this object holds it, or
                ``decisions`` and ``results`` do not answer exactly the calls
                it waits on. Nothing has run.
            SessionBusyError: Another run of the session is going.
            SessionSaveError: As for :meth:`run`.
        """
        # Imported here: the agent module imports this one.
        from adapt_agent.harness.agent import run_to_completion

        with self._busy():
            held, working = self._to_resume(checkpoint)
            origin = self._origin()
            kept = self._take_up(decisions, results)
            try:
                result = run_to_completion(
                    lambda: loop.resume(
                        self.agent,
                        held,
                        decisions=decisions,
                        results=results,
                        sync_model=True,
                        deps=deps,
                        run_state=working,
                        origin=origin,
                    )
                )
            except BaseException:
                self._put_back(kept, held)
                self._after_failure(origin)
                raise
            return self._keep_resumed(result, working)

    async def aresume(
        self,
        checkpoint: Checkpoint | Mapping[str, Any] | None = None,
        *,
        decisions: Mapping[str, bool] | None = None,
        results: Mapping[str, Any] | None = None,
        deps: Any = None,
    ) -> RunResult:
        """Async twin of :meth:`resume`."""
        with self._busy():
            held, working = self._to_resume(checkpoint)
            origin = self._origin()
            kept = self._take_up(decisions, results)
            try:
                result = await loop.resume(
                    self.agent,
                    held,
                    decisions=decisions,
                    results=results,
                    sync_model=False,
                    deps=deps,
                    run_state=working,
                    origin=origin,
                )
            except BaseException:
                self._put_back(kept, held)
                self._after_failure(origin)
                raise
            return self._keep_resumed(result, working)

    async def astream_resume(
        self,
        checkpoint: Checkpoint | Mapping[str, Any] | None = None,
        *,
        decisions: Mapping[str, bool] | None = None,
        results: Mapping[str, Any] | None = None,
        deps: Any = None,
    ) -> AsyncGenerator[Event, None]:
        """Carry on the session's paused or failed run, as :meth:`resume`
        does, yielding its events as :meth:`astream` does; see
        :meth:`Agent.astream_resume <adapt_agent.harness.Agent.astream_resume>`.

        The session moves on when :class:`~adapt_agent.harness.events.RunFinished`
        arrives, keeping the full record, not the copy the event carries, and
        holds the run again if it pauses again; it needs no checkpoint store
        for that. Closing the stream early cancels the run, as for
        :meth:`astream`. A refusal (see :meth:`resume`) is raised from the
        loop before the first event, with nothing run."""
        with self._busy():
            held, working = self._to_resume(checkpoint)
            origin = self._origin()
            kept = self._take_up(decisions, results)
            try:
                async with contextlib.aclosing(
                    loop.stream_resume(
                        self.agent,
                        held,
                        decisions=decisions,
                        results=results,
                        keep=lambda result: self._keep_resumed(result, working),
                        deps=deps,
                        run_state=working,
                        origin=origin,
                    )
                ) as events:
                    async for event in events:
                        yield event
            except SessionSaveError:
                raise  # the run ended; the session did not take it on
            except BaseException:
                self._put_back(kept, held)
                self._after_failure(origin)
                raise

    def _not_paused(self) -> None:
        """Refuse new input while a run is paused: its calls come first."""
        if self._paused is not None:
            names = ", ".join(repr(call.name) for call in self._paused.pending)
            raise SessionBusyError(
                f"this session's last run is paused, waiting on call(s) to {names}; carry it "
                "on with session.resume(decisions=..., results=...) before sending more"
            )

    def _to_resume(
        self, checkpoint: Checkpoint | Mapping[str, Any] | None
    ) -> tuple[Checkpoint, dict[str, Any]]:
        """What a resume of the session carries on, and the state the run
        works on: the paused run it holds, with a copy of its state now; or
        ``checkpoint``, or else the failed run it holds, with the state the
        checkpoint kept. A checkpoint the session does not hold must start
        from the session as it stands (see :meth:`_digest`).

        Raises:
            ValueError: There is nothing to resume, or the checkpoint is not
                one this session can carry on.
        """
        if checkpoint is None and self._paused is not None:
            return self._paused, checked_state(self._state)
        if checkpoint is None:
            if self._failed is None:
                raise ValueError("this session has no paused run, nor a failed one, to resume")
            checkpoint = self.agent.load_checkpoint(self._failed)
            if checkpoint is None:
                raise ValueError(
                    f"no checkpoint is kept for this session's failed run {self._failed}: it has "
                    "finished, or been carried on elsewhere"
                )
        elif isinstance(checkpoint, Mapping):
            checkpoint = Checkpoint(checkpoint)
        elif not isinstance(checkpoint, Checkpoint):
            raise TypeError(
                f"a session resumes a Checkpoint or a checkpoint record, not "
                f"{type(checkpoint).__name__}"
            )
        if self._paused is not None and checkpoint.run_id != self._paused.run_id:
            raise ValueError(
                f"this session's run {self._paused.run_id} is paused; carry it on before "
                f"run {checkpoint.run_id}"
            )
        if origin_of(checkpoint) != self._digest():
            raise ValueError(
                f"run {checkpoint.run_id}'s checkpoint does not start from this session as it "
                "stands: it is another session's, or this session has moved on (or its state "
                "has changed) since"
            )
        return checkpoint, checked_state(checkpoint.state().state)

    def _take_up(
        self, decisions: Mapping[str, bool] | None, results: Mapping[str, Any] | None
    ) -> dict[str, Any] | None:
        """Take the paused run the session holds up in the session's store,
        once, where nothing else does: when the agent keeps no checkpoints,
        the run is kept only in the session's own record. The record is
        replaced with one whose paused run is marked as taken up, only if the
        store still keeps the record this object last read or wrote (see
        :func:`~adapt_agent.harness.stores.swap`), so of two sessions opened
        from the same record, one carries the run on. The run, and the
        ``decisions`` and ``results`` that answer it, are checked first, as the
        resume checks them, so a resume refused for them changes nothing.

        Returns the record as it was, to put back if the resume raises (see
        :meth:`_put_back`); ``None`` when there is nothing to take up here:
        no paused run, no store, or an agent that keeps checkpoints, whose
        store takes the run up (see :mod:`adapt_agent.harness.resume`).

        Raises:
            ValueError: The run has been taken up already, or the store no
                longer keeps the session as this object holds it. Nothing has
                run.
        """
        held = self._paused
        if held is None or self._store is None or self._key is None:
            return None
        if self.agent.checkpoints is not None:
            return None
        restored = held.state()
        check_agent(self.agent, restored)
        check_answers(restored, decisions, results)
        record = held.to_record()
        kept = self._kept
        if record.get(CLAIMED) or kept is None:
            raise ValueError(
                f"session {self._key!r}'s paused run {held.run_id} has been taken up by a "
                "resume already; reset the session to move on"
            )
        taken = self._data(
            self._messages,
            self._taint,
            checked_state(self._state),
            Checkpoint(claimed(record, origin=None, state=None)),
        )
        if not swap(self._store, self._key, kept, taken):
            raise ValueError(
                f"session {self._key!r}'s paused run {held.run_id} cannot be resumed here: the "
                "store no longer keeps the session as this object holds it (the run has been "
                "resumed already, or the session has moved on since); open it again from the "
                "store"
            )
        self._kept = taken
        self._paused = Checkpoint(taken["paused"])  # no second resume from this object
        return kept

    def _put_back(self, kept: dict[str, Any] | None, held: Checkpoint) -> None:
        """After a resume that :meth:`_take_up` took up raised: put the
        session back in its store as it was, holding ``held`` paused, so it
        can be carried on again, as a session whose agent keeps no
        checkpoints can (at least once: a call that ran before the resume
        raised runs again). If the store has changed since, or the swap
        fails, the session stays as the store keeps it, its run taken up.
        Never raises: the resume's own error is what the caller sees."""
        if kept is None:
            return
        assert self._store is not None and self._key is not None and self._kept is not None
        try:
            if swap(self._store, self._key, self._kept, kept):
                self._kept, self._paused = kept, held
        except Exception as exc:  # noqa: BLE001 - the resume's own error is raised
            logger.warning(
                "session %s did not put its paused run %s back after a resume that raised: %s",
                self._key,
                held.run_id,
                type(exc).__name__,
            )

    def _digest(self) -> str:
        """The session as it stands, hashed: its id, conversation, taint and
        state. Each checkpoint of a run it starts carries it (see
        :class:`~adapt_agent.harness.resume.Origin`), so a checkpoint from
        another session, or from before this one moved on, is told apart."""
        data = {
            "id": self._id,
            "messages": [message.to_dict() for message in self._messages],
            "taint": None if self._taint is None else to_data(self._taint),
            "state": checked_state(self._state),
        }
        return hashlib.sha256(encode(data).encode("utf-8")).hexdigest()

    def _origin(self) -> Origin | None:
        """Where a run the session starts now starts from, for its
        checkpoints to carry; ``None`` when the agent keeps no checkpoints, or
        the conversation holds what JSON cannot (its checkpoints would fail
        anyway), so no checkpoint of the run can be carried on in the session."""
        if self.agent.checkpoints is None:
            return None
        try:
            return Origin(self._digest())
        except (TypeError, ValueError):
            return None

    def _after_failure(self, origin: Origin | None) -> None:
        """After a run of the session raised: if the agent's store keeps a
        checkpoint the run wrote in this stretch (it starts from the session
        as it stands), hold the run, to carry on with :meth:`resume`: as
        paused if it waits on calls, else as failed. A session in a store
        saves it first, and holds nothing if that fails. Never raises: the
        run's own error is what the caller sees."""
        store = self.agent.checkpoints
        if origin is None or origin.run_id is None or store is None:
            return
        try:
            record = store.get(checkpoint_key(origin.run_id))
            if record is None or record.get("origin") != origin.digest:
                return  # this stretch kept no checkpoint
            checkpoint = Checkpoint(record)
            paused = checkpoint if checkpoint.pending else None
            failed = None if paused is not None else checkpoint.run_id
            if self._store is not None and self._key is not None:
                state = checked_state(self._state)
                record = self._data(self._messages, self._taint, state, paused, failed)
                self._store.put(self._key, record)
                self._kept = record
            self._paused, self._failed = paused, failed
        except Exception as exc:  # noqa: BLE001 - the run's own error is raised
            logger.warning(
                "session %s did not keep run %s, which raised, to carry on: %s",
                self._key or self._id,
                origin.run_id,
                type(exc).__name__,
            )

    def _busy(self) -> _Held:
        if not self._lock.acquire(blocking=False):
            raise SessionBusyError(
                "this session is already running a turn; wait for it to finish, or start "
                "another Session"
            )
        return _Held(self._lock)

    def _keep(self, result: RunResult, working: dict[str, Any]) -> RunResult:
        """Move the session on to the end of a successful run, or to where a
        paused run stopped, holding it to resume.

        ``working`` is the run's copy of the state, as its tools left it. It
        is checked first, then a session in a store is saved; only then does
        the session take on the run, so it never holds what the store does not.
        """
        state = checked_state(working)  # a tool may have left a value JSON cannot hold
        paused = paused_in(result)
        if self._store is not None:
            carried = (result.taint_level, tuple(result.taint_sources))
            self._put(self._data(tuple(result.messages), carried, state, paused), result)
        self._messages = tuple(result.messages)
        self._last = result
        self._taint = (result.taint_level, tuple(result.taint_sources))
        self._state.clear()
        self._state.update(state)
        self._paused = paused
        self._failed = None  # a failed run no longer starts from the session as it is
        return result

    def _keep_resumed(self, result: RunResult, working: dict[str, Any]) -> RunResult:
        """:meth:`_keep` for a resumed run. If the session cannot be saved,
        it lets go of the run it carried on, paused or failed, which cannot be
        carried on again, and stays at the conversation it held; the
        :class:`SessionSaveError` carries the run's result."""
        try:
            return self._keep(result, working)
        except SessionSaveError:
            self._paused = None
            self._failed = None
            raise

    # -- forking ------------------------------------------------------------------

    def fork(self, at: int | None = None, *, key: str | None = None) -> Session:
        """A new session that carries on from this conversation, or from an
        earlier point in it; this session is not changed.

        Args:
            at: How many of :attr:`messages` the fork keeps, from the start:
                all of them by default. ``len(earlier.messages)``, for an
                earlier result of this session, forks from the end of that run
                (unless a summary has replaced the conversation since). A point
                that would leave a tool call without its answer is refused.
            key: Keep the fork in this session's store under ``key``, saved at
                once. By default the fork is in no store. A key the store
                already holds is refused.

        The fork keeps what the gate kept from view in the messages it keeps,
        a copy of the state, and the taint of the whole conversation, even when
        it is cut before the result that raised it: a session does not record
        where its taint came from, so a fork never starts lower.

        Raises:
            ValueError: ``at`` is not a place in the conversation, or would
                leave a tool call without its answer; or ``key`` is not one the
                fork can be kept under.
            SessionSaveError: Saving the fork to the store failed.
        """
        with self._busy():
            messages = self._messages
            end = len(messages) if at is None else at
            if type(end) is not int or not 0 <= end <= len(messages):
                raise ValueError(
                    f"a session can be forked at 0 to {len(messages)} messages, not at {at!r}"
                )
            kept = messages[:end]
            unanswered = unanswered_calls(kept)
            if unanswered:
                names = ", ".join(repr(call.name) for call in unanswered)
                raise ValueError(
                    f"cannot fork at {end} messages: the call(s) to {names} would be left "
                    "without their answers; fork before the calls or after their results"
                )
            store = self._store
            if key is not None:
                if store is None:
                    raise ValueError("only a session in a store can fork into it with key=")
                if key == self._key or store.get(check_key(key)) is not None:
                    raise ValueError(f"{store!r} already holds {key!r}; fork under a new key")
            copies = copy.deepcopy(list(kept))
            restore(copies, to_marks(kept))  # the marks are on the originals, by identity
            fork = Session(self.agent, messages=copies, state=self._state)
            fork._taint = self._taint  # never lower than the conversation it was cut from
            if key is not None:
                fork._store, fork._key = store, key
                fork._put(fork.to_dict(), None)
            return fork

    # -- saving -------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """The session as JSON-safe data (see :meth:`from_dict`).

        ``hidden`` lists, by place, what the gate kept from view, for a stream
        to go on leaving out once the session is loaded again. ``taint`` is
        the conversation's taint level and its sources, by tool name; it is
        left out while that is unknown (see the module docs). ``state`` is
        the session's state, left out while it is empty. ``paused`` is the
        checkpoint record of a run the session holds paused (see
        :meth:`resume`), left out when there is none, and ``failed`` the id
        of a failed run it holds (see :attr:`failed`). ``id`` says which
        session it is (see the module docs).

        Raises:
            TypeError: The state holds a value JSON cannot (``ValueError``
                for a number that is not finite).
        """
        return self._data(
            self._messages, self._taint, checked_state(self._state), self._paused, self._failed
        )

    def _data(
        self,
        messages: Sequence[Message],
        taint: Carried | None,
        state: dict[str, Any],
        paused: Checkpoint | None = None,
        failed: str | None = None,
    ) -> dict[str, Any]:
        """:meth:`to_dict` for these messages, taint, (checked) state, paused
        run and failed run."""
        data: dict[str, Any] = {
            "format": SESSION_FORMAT,
            "version": SESSION_VERSION,
            "id": self._id,
            "agent": self.agent.name,
            "model": self.agent.model_id,
            "messages": [message.to_dict() for message in messages],
        }
        hidden = to_marks(messages)
        if hidden:
            data["hidden"] = hidden
        if taint is not None:
            data["taint"] = to_data(taint)
        if state:
            data["state"] = state
        if paused is not None:
            data["paused"] = paused.to_record()
        if failed is not None:
            data["failed"] = failed
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], agent: Agent) -> Session:
        """Resume a session from :meth:`to_dict` data, talking to ``agent``.

        The agent is not saved -- its tools are code -- so pass the one to
        carry on with. It may be a different model: provider blocks from
        another provider are dropped when the history is sent.
        """
        messages = saved_messages(data)
        state = data.get("state", {})
        try:
            state = checked_state(state)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"a saved session's state is malformed: {exc}") from exc
        paused, failed = saved_runs(data)
        identity = data.get("id")
        if identity is not None and (not isinstance(identity, str) or not identity):
            raise ValueError("a saved session's id must be text")
        restored = [Message.from_dict(item) for item in messages]
        restore(restored, data.get("hidden", []))
        session = cls(agent, messages=restored, state=state)
        if "taint" in data:
            session._taint = from_data(data["taint"])
        session._paused = paused
        session._failed = failed
        if identity is not None:  # one saved before sessions had ids gets a new one
            session._id = identity
        return session

    def save(self, path: str | os.PathLike[str] | None = None) -> None:
        """Write the session to ``path`` as JSON, or with no ``path``, to its store.

        The JSON is written in full to a new file beside ``path``, which then
        replaces it, so a save that fails part-way leaves the last one intact.
        A new file is readable by its owner only: a conversation can hold
        personal data.

        With no ``path``, a session in a store is saved there, as it is after
        each run: use it to keep a change to :attr:`state` made between runs.
        The store's own error is raised if that fails.

        Raises:
            ValueError: No ``path`` was given, and the session is in no store.
        """
        if path is None:
            if self._store is None or self._key is None:
                raise ValueError(
                    "this session is in no store: pass a path, or open it with "
                    "Session.open(store, key, agent)"
                )
            with self._busy():
                record = self.to_dict()
                self._store.put(self._key, record)
                self._kept = record
            return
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

    @classmethod
    def open(cls, store: Store, key: str, agent: Agent) -> Session:
        """The session ``store`` keeps under ``key``, to carry on with ``agent``.

        A new, empty session if the store holds none. Either way the session
        is kept there: it is saved after each successful run (see the module
        docs). The record is :meth:`to_dict`, so :meth:`from_dict` reads it
        too. Keep the store where only your application can write: a saved
        session is trusted input.

        Raises:
            TypeError: ``store`` is not a :class:`~adapt_agent.harness.stores.Store`.
            ValueError: ``key`` is not a key a store accepts, or what the store
                holds under it is not a saved session.
        """
        if not isinstance(store, Store):
            raise TypeError(
                f"a session is kept in a Store (put, get, delete and keys), not "
                f"{type(store).__name__}"
            )
        data = store.get(check_key(key))
        session = cls(agent) if data is None else cls.from_dict(data, agent)
        session._store, session._key, session._kept = store, key, data
        return session

    def _put(self, record: dict[str, Any], result: RunResult | None) -> None:
        """Save ``record`` to the session's store; :class:`SessionSaveError` if
        that fails, so the caller leaves the session as it was."""
        assert self._store is not None and self._key is not None
        try:
            self._store.put(self._key, record)
        except Exception as exc:
            raise SessionSaveError(
                f"session {self._key!r} could not be saved to {self._store!r}, so it has not "
                f"moved on: {type(exc).__name__}: {exc}",
                result,
            ) from exc
        self._kept = record


def saved_messages(data: Any) -> list[Any]:
    """The messages of saved session ``data``, once its format and version are checked."""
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
    return messages


def saved_runs(data: Mapping[str, Any]) -> tuple[Checkpoint | None, str | None]:
    """The run saved session ``data`` holds paused, and the id of the run that
    raised in it, if either; it cannot hold both."""
    paused = None
    if "paused" in data:
        try:
            paused = Checkpoint(data["paused"])
        except ValueError as exc:
            raise ValueError(f"a saved session's paused run is malformed: {exc}") from exc
    failed = data.get("failed")
    if failed is not None and (not isinstance(failed, str) or not failed or paused):
        raise ValueError("a saved session's failed run must be a run id, with no paused run")
    return paused, failed


def paused_in(result: RunResult) -> Checkpoint | None:
    """The paused run ``result`` holds, for the session to hold; ``None`` for
    a run that ended."""
    if result.stop_reason != AWAITING_APPROVAL:
        return None
    if result.checkpoint is None:  # never so for the full record a session keeps
        raise ValueError("a paused run's result without its checkpoint cannot be held")
    return result.checkpoint


def checked_state(state: Mapping[str, Any] | None) -> dict[str, Any]:
    """A fresh copy of a session's state, checked to hold only what JSON can."""
    if state is None:
        return {}
    if not isinstance(state, Mapping):
        raise TypeError(f"a session's state is a dict, not {type(state).__name__}")
    checked: dict[str, Any] = json_copy(dict(state), _STATE)
    return checked


def unanswered_calls(messages: Sequence[Message]) -> list[ToolUseBlock]:
    """The tool calls in ``messages`` that no later message in it answers."""
    pending: list[ToolUseBlock] = []
    for message in messages:
        for result in message.tool_results:
            for place, call in enumerate(pending):
                if call.id == result.tool_use_id:
                    del pending[place]
                    break
        pending.extend(message.tool_calls)
    return pending


class _Held:
    """Releases the session's lock when the run ends, however it ends."""

    def __init__(self, lock: threading.Lock):
        self._lock = lock

    def __enter__(self) -> None:
        return None

    def __exit__(self, *exc: Any) -> None:
        self._lock.release()


__all__ = [
    "SESSION_FORMAT",
    "SESSION_VERSION",
    "Session",
    "SessionBusyError",
    "SessionSaveError",
]
