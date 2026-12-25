"""Sources: tools and skills a run finds as it starts, rather than ones its agent holds.

A source goes in an agent's ``tools`` or ``skills`` beside its own. There are
four: an :class:`~adapt_agent.harness.mcp.MCPServer` lists a server's tools,
:class:`~adapt_agent.harness.dotfetch.DotFetchTools` and
:class:`~adapt_agent.harness.dotfetch.DotFetchSkills` pick the few tools or
skills a run's input needs out of a large registry, and a
:class:`~adapt_agent.harness.interpreter.CodeInterpreter` opens a sandbox for
the run, and offers the one tool that runs code in it.

They all load the same way, through :func:`open_toolsets`, once the gate has
passed the run's input:

* the source gives an :class:`Offer` for each thing it has for the run;
* one whose name the run cannot use, or has already, is left out and logged;
* what the model would read about it goes through the gate's input check
  first, unless it is your own text. One the check blocks is left out (with
  ``on_block="raise"`` the run ends instead), logged, and recorded in
  :attr:`RunResult.decisions <adapt_agent.harness.result.RunResult.decisions>`
  with ``phase="description"``. A report-only gate keeps it and records what
  it found.

What is left is fixed for the run. A source that cannot answer raises, before
the first model call: a run never carries on quietly without its tools.
"""

from __future__ import annotations

import contextlib
import dataclasses
import logging
import re
from collections.abc import Callable, Collection, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from adapt_agent.core.governance import ALLOW, BLOCK, GovernanceGate, ToolDecision
from adapt_agent.exceptions import SecurityBlockedError
from adapt_agent.harness.result import GateVerdict, Offered, Retrieval
from adapt_agent.harness.tools import to_jsonable

if TYPE_CHECKING:
    from adapt_agent.optimization.parameters import Parameter

logger = logging.getLogger(__name__)

#: A harness tool name (see :class:`~adapt_agent.harness.tools.Tool`).
_TOOL_NAME = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


@dataclasses.dataclass(frozen=True)
class Offer:
    """A tool or skill a source has for a run, before the run takes it.

    Attributes:
        id: What the source calls it.
        shown: What the model would read about it. ``shown["name"]`` is the
            name the run would offer it under.
        build: Makes the tool or skill from ``shown``, once it has passed.
        screened: Whether the gate's input check reads ``shown`` first.
            ``False`` only for text the user wrote.
        problem: Why no run can offer it, if none can.
    """

    id: str
    shown: Mapping[str, Any]
    build: Callable[[Mapping[str, Any]], Any]
    screened: bool = True
    problem: str = ""


@dataclasses.dataclass
class Listing:
    """What a source has for one run, and for a source that chose it, how."""

    offers: Sequence[Offer]
    retrieval: Retrieval | None = None


@dataclasses.dataclass
class Opening:
    """One run opening its sources. Internal.

    Attributes:
        connections: Closes when the run's turns end, however they end.
        query: The run's input, as text.
        agent: The agent's name, for logs.
        earlier: For a resumed run, what its sources chose when it started;
            ``None`` for a new run.
        retrievals: What each source that chose for this run chose.
    """

    connections: contextlib.AsyncExitStack
    query: str = ""
    agent: str = ""
    earlier: tuple[Retrieval, ...] | None = None
    retrievals: list[Retrieval] = dataclasses.field(default_factory=list)

    def chosen(self, source: str) -> tuple[Offered, ...] | None:
        """What ``source`` offered the run when it started, which a resumed run
        must be offered again whatever the source would choose now; ``None``
        for a new run, which it chooses for."""
        if self.earlier is None:
            return None
        return tuple(
            each for past in self.earlier if past.source == source for each in past.offered
        )


class Source:
    """Where a run finds tools or skills as it starts.

    Attributes:
        name: The source's name.
        kind: What an error calls the source.
        noun: What a log calls one of the things it offers.
        untrusted: Whether what it offers may hold or return untrusted content.
    """

    name: str
    kind: str = "source"
    noun: str = "tool"
    untrusted: bool = True

    def offers(self, name: str) -> bool:
        """Whether a tool named ``name`` can only be one it gave a run."""
        raise NotImplementedError

    async def load(self, opening: Opening) -> Listing:
        """What it has for the run.

        Raises:
            AdaptError: It could not say.
        """
        raise NotImplementedError

    def trusts(self, name: str) -> bool:
        """Whether a result of its tool ``name``, in a history whose
        provenance is unknown, can be taken as trusted."""
        return not self.untrusted


class ToolSource(Source):
    """A source of tools: an item ``Agent(tools=...)`` takes."""

    @property
    def prefix(self) -> str:
        """What the name of every tool it offers starts with, and no other tool's does."""
        raise NotImplementedError

    def offers(self, name: str) -> bool:
        return name.startswith(self.prefix)

    def parameters(self, prefix: str) -> list[Parameter]:
        """Its tunable settings, each named ``f"{prefix}.<setting>"`` and bound
        to its own fields."""
        return []


class Screen:
    """The gate's input check on what the model would read about each tool or
    skill a run loads, with the verdicts where it found something."""

    def __init__(self, gate: GovernanceGate, on_block: str):
        self.gate = gate
        self.on_block = on_block
        self.agent = str(getattr(gate, "agent_id", "") or "")
        self.verdicts: list[GateVerdict] = []

    async def passes(self, noun: str, shown: Mapping[str, Any]) -> bool:
        """Whether ``shown`` may be offered. Raises the gate's
        :class:`SecurityBlockedError` when the run raises on a block."""
        name = shown["name"]
        try:
            threats = await self.gate.areview_input(shown)
        except SecurityBlockedError as exc:
            if self.on_block == "raise":
                raise
            found = tuple(dict.fromkeys(exc.threats))
            logger.warning(
                "%sleft out %s %r: the gate blocked its description (%s)",
                who(self.agent),
                noun,
                name,
                ", ".join(found) or "blocked",
            )
            self._note(ToolDecision(BLOCK, name, found, agent_id=self.agent))
            return False
        if threats:  # a report-only gate: it is kept, and what the gate found recorded
            found = tuple(dict.fromkeys(threats))
            self._note(ToolDecision(ALLOW, name, found, report_only=True, agent_id=self.agent))
        return True

    def _note(self, decision: ToolDecision) -> None:
        self.verdicts.append(GateVerdict("description", "", decision))


async def open_toolsets(
    sources: Sequence[Source],
    opening: Opening,
    gate: GovernanceGate,
    *,
    taken: Collection[str],
    on_block: str = "continue",
) -> tuple[list[Any], list[GateVerdict]]:
    """Load what ``sources`` have for one run.

    Returns the tools (or skills) to offer, in the sources' order, and the
    gate's verdicts on the descriptions it found something in. One whose name
    is ``taken``, or is already another's from a source, is left out. What
    each source that chose for this run offered goes in
    :attr:`Opening.retrievals`.

    Raises:
        AdaptError: A source could not say what it has.
        SecurityBlockedError: The gate blocked a description and ``on_block``
            is ``"raise"``.
    """
    screen = Screen(gate, on_block)
    names = set(taken)
    loaded: list[Any] = []
    for source in sources:
        listing = await source.load(opening)
        kept: set[str] = set()
        for offer in listing.offers:
            if await admits(source, offer, names, screen):
                names.add(offer.shown["name"])
                kept.add(offer.id)
                loaded.append(offer.build(offer.shown))
        if listing.retrieval is not None:
            offered = tuple(each for each in listing.retrieval.offered if each.id in kept)
            opening.retrievals.append(dataclasses.replace(listing.retrieval, offered=offered))
    return loaded, screen.verdicts


async def admits(source: Source, offer: Offer, names: Collection[str], screen: Screen) -> bool:
    """Whether a run that holds ``names`` already takes ``offer``."""
    name = offer.shown["name"]
    why = offer.problem
    if not why and name in names:
        why = f"the name {name!r} is already taken"
    if why:
        logger.warning(
            "%sleft out %s %r from %r: %s",
            who(screen.agent),
            source.noun,
            offer.id,
            source.name,
            why,
        )
        return False
    return not offer.screened or await screen.passes(source.noun, offer.shown)


def tool_offer(
    id: str,
    *,
    name: str,
    description: Any,
    input_schema: Any,
    build: Callable[[Mapping[str, Any]], Any],
    screened: bool = True,
) -> Offer:
    """The offer of a tool, which needs a usable name and an input schema."""
    problem = ""
    if not usable_name(name):
        problem = f"{name!r} is not a usable tool name (at most 64 letters, digits, '_' or '-')"
    elif not isinstance(input_schema, Mapping):
        problem = "it has no input schema"
    shown = {
        "name": name,
        "description": description if isinstance(description, str) else "",
        "input_schema": to_jsonable(input_schema),
    }
    return Offer(id, shown, build, screened, problem)


def usable_name(name: str) -> bool:
    """Whether ``name`` can be a tool's name (at most 64 letters, digits, ``_``
    or ``-``); a run leaves out a source's tool whose name cannot."""
    return bool(_TOOL_NAME.match(name))


def prefixed(*parts: str) -> str:
    """The name a run offers a source's tool under: ``parts`` joined with
    ``__``, with each character a tool name cannot hold made ``_``."""
    return re.sub(r"[^A-Za-z0-9_-]", "_", "__".join(parts))


def who(agent: str) -> str:
    return f"{agent}: " if agent else ""


__all__ = [
    "Listing",
    "Offer",
    "Opening",
    "Source",
    "ToolSource",
    "open_toolsets",
    "prefixed",
    "tool_offer",
    "usable_name",
]
