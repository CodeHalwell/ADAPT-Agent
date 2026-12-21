"""Taint tracking: what untrusted content a run has read.

A tool marked ``untrusted=True`` is a taint source; so is every MCP tool,
unless its server is said to be trusted. Once one of its results has passed
the gate's result check, the model reads it, and the run is *tainted*: from
then on, text the tool's owner did not write may be steering what the model
asks for. The policy rules the gate checks each tool call against see this in
the run state, so a rule can ask a person before mail goes out once the run
has read a web page::

    from adapt_agent.core import GovernanceGate, PolicyEnforcer

    policy = PolicyEnforcer()
    policy.add_rule(
        "approve_mail_after_untrusted_reads",
        "A person signs off email once the run has read untrusted content",
        "tool['name'] == 'send_email' and state['tainted']",
        action="require_approval",
    )
    gate = GovernanceGate(policy_enforcer=policy)

Every check that is given the run state sees three keys:

* ``tainted``: whether the run has read untrusted content;
* ``taint_level``: the name of its
  :class:`~adapt_agent.security.taint_tracker.TaintLevel`: ``"UNTAINTED"``,
  then ``"HIGH"`` (:data:`UNTRUSTED`) once an untrusted result is read.
  ``"CRITICAL"`` appears only when the tracker could not keep its records and
  failed closed;
* ``taint_sources``: the names of the tools whose results tainted the run
  (and of any untrusted context provider whose text did, see
  :mod:`~adapt_agent.harness.context_providers`), in the order they first
  did. Two labels that no tool can have stand for
  untrusted content whose tool cannot be told: :data:`UNKNOWN` and
  :data:`SUMMARY` (see below).

When taint is raised:

* **Only once the result check has passed a result.** A withheld result never
  reached the model, so it raises nothing; nor does a call that did not run,
  or a tool that failed or timed out, whose answer the harness wrote.
* **Before the next tool call is checked.** A call to an untrusted tool is
  always the last of a group of ``parallel_safe`` calls: the calls after it
  wait for its result, so each check sees the taint of every result before it,
  exactly as if the calls had run one after another.
* **It never goes down.** A summary does not clear it: the summary was written
  from what the model read.

Across runs:

* **A session carries it.** Each run of a
  :class:`~adapt_agent.harness.session.Session` starts with the taint of the
  run before it, and a saved session keeps it.
* **A sub-agent carries it both ways.** Its run starts with its parent's
  taint, since its task was written by a model that read what the parent
  read. Its own taint, sources and all, passes to the parent once the
  parent's result check passes its answer. A call to a sub-agent that can
  read untrusted content (it, or an agent below it, has an untrusted tool or
  MCP server) ends its group, as a call to an untrusted tool does.
* **A history passed with** ``history=`` **has no record of what was read, so
  it is judged from what it holds, failing closed.** Every tool result in it
  counts as untrusted content unless the call it answers names a tool this
  agent has and does not mark untrusted (a sub-agent that can read untrusted
  content counts as untrusted): a result from an untrusted tool, from
  a tool the agent no longer has, or answering no call in the history
  (:data:`UNKNOWN`), taints the run. So does a summary the harness wrote
  (:data:`SUMMARY`), since the turns it replaced cannot be seen. The history
  does not say which results were withheld, so every answer to such a call
  counts. The agent's example turns at the start of a history are its own,
  and are not judged.

Internally a run keeps its taint in one place, a :class:`Taint`, backed by a
:class:`~adapt_agent.security.taint_tracker.TaintTracker` whose single data
item is the conversation, marked tainted by one source per tool.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

from adapt_agent.core.messages import Message
from adapt_agent.harness.context import SUMMARY_FRAME
from adapt_agent.security.taint_tracker import TaintLevel, TaintTracker

#: The level a result from an untrusted tool taints the run at.
UNTRUSTED = TaintLevel.HIGH

#: A source label for a tool result, in a history of unknown provenance, that
#: answers no call in that history. No tool can be named this.
UNKNOWN = "<unknown>"

#: A source label for a summary the harness wrote, in a history of unknown
#: provenance: the turns it replaced, and what they read, cannot be seen. No
#: tool can be named this.
SUMMARY = "<summary>"

#: A run's taint as it is carried from run to run: its level and its sources.
Carried = tuple[TaintLevel, tuple[str, ...]]

#: The taint of a conversation that has read nothing untrusted.
CLEAN: Carried = (TaintLevel.UNTAINTED, ())

#: The one data item each run's tracker holds: the conversation the model reads.
CONVERSATION = "conversation"

#: What every summary the harness writes starts with.
_SUMMARY_OPENING = SUMMARY_FRAME.split("{summary}", 1)[0]

#: The tracker's own order of levels, so the two never disagree.
_RANK = TaintTracker._LEVEL_PRIORITY


class Taint:
    """What untrusted content one run has read.

    Internal. This is the one place a run keeps its taint: the loop records
    each untrusted result here once the gate's result check has passed it,
    and puts :meth:`state` into the state of every check that follows. A run
    that starts from another's taint (a session's next run, or, later, a
    sub-agent's run whose result its parent reads) adds it with :meth:`add`.
    Safe to use from tools that run concurrently.
    """

    def __init__(self) -> None:
        #: The registry behind it, one per run.
        self.tracker = TaintTracker()
        self._lock = threading.Lock()
        # Each source's name, with the highest level it was read at, in the
        # order the sources were first read.
        self._sources: dict[str, TaintLevel] = {}

    def __repr__(self) -> str:
        return f"Taint({self.level.name}, sources={list(self.sources)!r})"

    def read(self, source: str, level: TaintLevel = UNTRUSTED) -> None:
        """Record that the conversation now holds content from ``source``.

        ``source`` is a tool's name, an untrusted context provider's, or
        :data:`UNKNOWN` or :data:`SUMMARY`. A
        level lower than ``source`` already had leaves it where it was:
        taint only goes up. ``UNTAINTED`` records nothing.
        """
        if level is TaintLevel.UNTAINTED:
            return
        with self._lock:
            previous = self._sources.get(source)
            if previous is not None and _RANK[previous] >= _RANK[level]:
                level = previous
            source_id = f"source:{source}"
            if previous is not level:
                self.tracker.register_source(
                    source_id, "untrusted_result", level, metadata={"name": source}
                )
            self.tracker.mark_tainted(CONVERSATION, [source_id])
            self._sources[source] = level

    def add(self, level: TaintLevel, sources: Iterable[str]) -> None:
        """Add the taint another run reported: ``level`` and its ``sources``.

        Every source is recorded at ``level``. Sources with no level are taken
        as untrusted, and a level with no sources is recorded under
        :data:`UNKNOWN`, so a malformed report can only add taint.
        """
        names = list(sources)
        if names and level is TaintLevel.UNTAINTED:
            level = UNTRUSTED
        if not names and level is not TaintLevel.UNTAINTED:
            names = [UNKNOWN]
        for name in names:
            self.read(name, level)

    @property
    def level(self) -> TaintLevel:
        """The run's taint level: the highest of its sources'."""
        return self.tracker.get_taint_level(CONVERSATION)

    @property
    def sources(self) -> tuple[str, ...]:
        """The names of the sources that tainted the run, first read first."""
        with self._lock:
            return tuple(self._sources)

    def carried(self) -> Carried:
        """The run's level and sources, read together, to carry to another run."""
        with self._lock:
            return self.tracker.get_taint_level(CONVERSATION), tuple(self._sources)

    def state(self) -> dict[str, Any]:
        """The keys the run state gives policy rules (see the module docs)."""
        level, sources = self.carried()
        return {
            "tainted": level is not TaintLevel.UNTAINTED,
            "taint_level": level.name,
            "taint_sources": list(sources),
        }


def from_history(history: Sequence[Message], trusted: Callable[[str], bool]) -> list[str]:
    """The sources of the untrusted content a history of unknown provenance holds.

    ``trusted(name)`` says whether a result from the tool ``name`` can be
    taken as trusted. Every tool result that answers a call to a tool it does
    not trust, or answers no call in ``history``, counts, and so does every
    summary the harness wrote (see the module docs). Each source is listed
    once, in the order first found.
    """
    called: dict[str, str] = {}
    found: dict[str, None] = {}
    for message in history:
        if message.role == "user" and message.text.startswith(_SUMMARY_OPENING):
            found[SUMMARY] = None
        for result in message.tool_results:
            name = called.get(result.tool_use_id)
            if name is None:
                found[UNKNOWN] = None
            elif not trusted(name):
                found[name] = None
        for call in message.tool_calls:
            called[call.id] = call.name
    return list(found)


def to_data(carried: Carried) -> dict[str, Any]:
    """``carried`` as JSON-safe data, for a saved session (see :func:`from_data`)."""
    level, sources = carried
    return {"level": level.name, "sources": list(sources)}


def from_data(data: Any) -> Carried:
    """Read what :func:`to_data` wrote.

    Raises:
        ValueError: ``data`` is not what :func:`to_data` writes.
    """
    if not isinstance(data, Mapping):
        raise ValueError("a saved session's taint must be a mapping")
    level = data.get("level")
    sources = data.get("sources")
    if not isinstance(level, str) or level not in TaintLevel.__members__:
        raise ValueError(f"a saved session's taint level is not a TaintLevel name: {level!r}")
    if not isinstance(sources, list) or not all(isinstance(name, str) for name in sources):
        raise ValueError("a saved session's taint sources must be a list of names")
    return TaintLevel[level], tuple(sources)


__all__ = [
    "CLEAN",
    "SUMMARY",
    "UNKNOWN",
    "UNTRUSTED",
    "Carried",
    "Taint",
    "from_data",
    "from_history",
    "to_data",
]
