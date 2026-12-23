"""dotfetch as a source of tools and skills: the few a request needs, out of many.

`dotfetch <https://github.com/CodeHalwell/dotfetch>`_ keeps a registry of
tools, from any number of functions, MCP servers and A2A agents, and picks the
ones that fit a request. A :class:`DotFetchTools` puts it in an agent's
``tools``, beside the agent's own::

    from adapt_agent.core import GovernanceGate, ToolPolicy
    from adapt_agent.harness import Agent, DotFetchTools
    from dotfetch import DotFetch

    fetcher = DotFetch()

    @fetcher.register(namespace="shop")
    def lookup_order(order_id: str) -> str:
        \"\"\"The status of an order, by its number.\"\"\"
        return "shipped"

    agent = Agent(
        model="anthropic",
        tools=[DotFetchTools(fetcher, limit=5)],
        gate=GovernanceGate(tool_policy=ToolPolicy(deny=["dotfetch__shop__delete_*"])),
    )

At the start of each run, once the gate has passed the input, dotfetch is asked
for the tools that fit it. Each is offered as ``dotfetch__<namespace>__<tool>``
(see :mod:`adapt_agent.harness.sources` for how a run takes them), and the set
is then fixed for the run. A run that pauses is offered the same tools when it
is resumed, whatever dotfetch would choose by then.
:attr:`RunResult.retrieval <adapt_agent.harness.result.RunResult.retrieval>`
records the choice. dotfetch failing to choose raises :class:`DotFetchError`.

**dotfetch chooses and runs a tool; the gate decides.** Every call passes the
gate like any other, then goes through dotfetch's own ``execute()``, with its
timeouts, retries and security policy.

* A tool dotfetch would ask a person about (``requires_confirmation=True``, or
  a pattern of its ``SecurityPolicy``) needs approval here
  (:attr:`Tool.needs_approval <adapt_agent.harness.tools.Tool.needs_approval>`),
  so the agent's approver, ``DEFER`` and dry runs all work.
* dotfetch is told that a call is confirmed only when a person approved that
  very call (:attr:`RunContext.approved
  <adapt_agent.harness.run_context.RunContext.approved>`). Otherwise its own
  policy has the last word, and a call it holds back comes back as an error.

**Trust follows the source.** A function registered with
``@fetcher.register`` is your own: its description is not screened and its
results do not taint the run. Anything else (a tool from an MCP server, an A2A
agent, an OpenAPI document or another framework) is untrusted: the gate's input
check screens its description, and its results taint the run.

:class:`DotFetchSkills` does the same for the skills in the registry.

dotfetch is an optional extra (``pip install "adapt-agent[dotfetch]"``),
imported only when one of these is made.
"""

from __future__ import annotations

import dataclasses
import functools
import importlib
import logging
import re
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from typing import Any, TypeVar

from adapt_agent.exceptions import AdaptError, SecurityBlockedError
from adapt_agent.harness.mcp import render_result as render_mcp_result
from adapt_agent.harness.result import Offered, Retrieval
from adapt_agent.harness.run_context import RunContext
from adapt_agent.harness.skills import SkillLibrary
from adapt_agent.harness.sources import (
    Listing,
    Offer,
    Opening,
    ToolSource,
    prefixed,
    tool_offer,
)
from adapt_agent.harness.tools import Tool, ToolFailed
from adapt_agent.optimization.parameters import Parameter, ParameterKind
from adapt_agent.skills import SKILL_FILE, Skill

logger = logging.getLogger(__name__)

_T = TypeVar("_T")

#: The most tools dotfetch gives for one request (``ToolQuery.limit``).
MAX_LIMIT = 50

#: How many skills are read from dotfetch's store at a time.
_PAGE = 200

#: What a dotfetch tool from elsewhere names in its metadata, whatever its ``source`` says.
_ELSEWHERE = ("mcp_server", "a2a_agent")


class DotFetchError(AdaptError):
    """dotfetch could not choose the tools or skills for a run."""


def sdk() -> Any:
    try:
        return importlib.import_module("dotfetch")
    except ImportError as exc:
        raise ImportError(
            'DotFetchTools and DotFetchSkills need the "dotfetch" package: '
            'pip install "adapt-agent[dotfetch]"'
        ) from exc


def check_fetcher(fetcher: Any, methods: Sequence[str]) -> None:
    """Refuse anything but a ``DotFetch`` recent enough to work with, or
    something with the methods of one that are used."""
    sdk()
    missing = [name for name in methods if not callable(getattr(fetcher, name, None))]
    if missing:
        raise TypeError(
            "fetcher must be a DotFetch, from dotfetch 0.28 or later, not "
            f"{type(fetcher).__name__} (it has no {', '.join(missing)})"
        )


def check_limit(label: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= MAX_LIMIT:
        raise ValueError(f"{label} must be an integer from 1 to {MAX_LIMIT}, not {value!r}")
    return value


def check_threshold(label: str, value: Any) -> float | None:
    if value is not None and (
        isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1
    ):
        raise ValueError(f"{label} must be a number from 0 to 1, or None, not {value!r}")
    return value


def check_namespaces(value: Any) -> tuple[str, ...] | None:
    if value is None:
        return None
    named = () if isinstance(value, str) else tuple(dict.fromkeys(value))
    if not named or not all(isinstance(each, str) for each in named):
        raise ValueError("namespaces must be a list of dotfetch namespaces, or None for all")
    return named


# -- tools ------------------------------------------------------------------------


@dataclasses.dataclass(eq=False)
class DotFetchTools(ToolSource):
    """The tools a dotfetch registry has for each run: an item ``Agent(tools=...)`` takes.

    An agent keeps its own copy, so tuning one agent's leaves another's alone.
    The registry is shared.

    Args:
        fetcher: A ``dotfetch.DotFetch``.
        limit: The most tools a run is offered, from 1 to 50. Tunable as
            ``<name>.dotfetch.limit``.
        threshold: The lowest score a tool may have, from 0 to 1, or ``None``
            for no limit of its own. Scores are on the scale of whichever
            backend ``fetcher`` is configured with: a selector's are
            probabilities, a semantic search's are similarities. So it is not
            applied when the search has to stand in for the selector. A
            selector's own threshold comes first. Tunable as
            ``<name>.dotfetch.threshold``.
        namespaces: The dotfetch namespaces to choose from; ``None`` for all.

    Raises:
        ImportError: dotfetch is not installed.
    """

    fetcher: Any = dataclasses.field(repr=False)
    _: dataclasses.KW_ONLY
    limit: int = 5
    threshold: float | None = None
    namespaces: Iterable[str] | None = None

    name = "dotfetch"
    kind = "DotFetchTools source"
    noun = "dotfetch tool"

    def __post_init__(self) -> None:
        check_fetcher(
            self.fetcher,
            ("retrieve", "execute", "requires_confirmation", "ensure_synced", "list_tools_sync"),
        )
        check_limit("limit", self.limit)
        check_threshold("threshold", self.threshold)
        self.namespaces = check_namespaces(self.namespaces)

    @property
    def prefix(self) -> str:
        """What every one of its tools' names starts with: ``dotfetch__``."""
        return prefixed("dotfetch", "")

    async def load(self, opening: Opening) -> Listing:
        """The tools that fit the run's input, best first; for a resumed run,
        the ones it was offered when it started.

        Raises:
            DotFetchError: dotfetch raised.
        """
        chosen = opening.chosen(self.name)
        if chosen is None:
            return await self._choose(opening.query)
        return Listing(await self._again(chosen) if chosen else [])

    async def _choose(self, query: str) -> Listing:
        dotfetch = sdk()
        asked = dotfetch.ToolQuery(
            context=dotfetch.ConversationContext(query=query),
            limit=self.limit,
            score_threshold=0.0,
            namespaces=None if self.namespaces is None else list(self.namespaces),
        )
        found = await asking("choose the run's tools", self.fetcher.retrieve(asked))
        lowest = None if found.selector_fallback else self.threshold
        fits = [each for each in found.tools if lowest is None or each.final_score >= lowest]
        return Listing(
            [self._offer(each.tool) for each in fits],
            Retrieval(
                self.name,
                tuple(
                    Offered(tool_name(each.tool), each.final_score, registry_id(each.tool))
                    for each in fits
                ),
                found.backend,
                found.selector_fallback,
                without_message(found.selector_fallback_reason),
            ),
        )

    async def _again(self, chosen: Sequence[Offered]) -> list[Offer]:
        """The tools ``chosen`` when the run started, as the registry has them
        now; one it no longer has is left out and logged."""
        await asking("load its registry", self.fetcher.ensure_synced())
        registered = {registry_id(each): each for each in self.fetcher.list_tools_sync()}
        return [self._offer(registered[id]) for id in still_there(chosen, registered, self.noun)]

    def _offer(self, definition: Any) -> Offer:
        untrusted = not own(definition)
        return tool_offer(
            registry_id(definition),
            name=tool_name(definition),
            description=definition.description,
            input_schema=definition.parameters_schema,
            build=functools.partial(self._tool, definition, untrusted),
            screened=untrusted,
        )

    def _tool(self, definition: Any, untrusted: bool, shown: Mapping[str, Any]) -> Tool:
        return FetchedTool(
            fn=outside_a_run,
            name=shown["name"],
            description=shown["description"],
            input_schema=dict(shown["input_schema"]),
            untrusted=untrusted,
            foreign_schema=untrusted,
            needs_approval=bool(self.fetcher.requires_confirmation(definition)),
            fetcher=self.fetcher,
            definition=definition,
        )

    def trusts(self, name: str) -> bool:
        """Whether ``name`` is a function of your own in the registry, and
        nothing else there goes by that name."""
        named = [each for each in self.fetcher.list_tools_sync() if tool_name(each) == name]
        return bool(named) and all(own(each) for each in named)

    def parameters(self, prefix: str) -> list[Parameter]:
        """``<prefix>.limit`` and ``<prefix>.threshold``."""
        return [
            self._parameter(
                "limit",
                f"{prefix}.limit",
                check_limit,
                bounds=(1, min(MAX_LIMIT, max(10, 2 * self.limit))),
                step=1,
            ),
            self._parameter(
                "threshold", f"{prefix}.threshold", check_threshold, bounds=(0.0, 1.0), step=0.1
            ),
        ]

    def _parameter(
        self, field: str, label: str, check: Callable[[str, Any], Any], **search: Any
    ) -> Parameter:
        def set_value(value: Any) -> None:
            setattr(self, field, check(label, value))

        return Parameter(
            name=label,
            kind=ParameterKind.HYPERPARAM,
            value=getattr(self, field),
            getter=lambda: getattr(self, field),
            setter=set_value,
            metadata={"source": f"dotfetch:{field}"},
            **search,
        )


async def asking(what: str, answer: Awaitable[_T]) -> _T:
    """``answer``, dotfetch's; an error of its own is raised as :class:`DotFetchError`."""
    try:
        return await answer
    except Exception as exc:  # noqa: BLE001 - named, chained, and raised
        raise DotFetchError(f"dotfetch could not {what} ({type(exc).__name__})") from exc


def still_there(chosen: Sequence[Offered], registry: Mapping[str, Any], noun: str) -> list[str]:
    """The ids of what was ``chosen`` that ``registry`` still has; the rest are logged."""
    for each in chosen:
        if each.id not in registry:
            logger.warning(
                "left out %s %r: the registry no longer has it, though the run was offered it "
                "when it started",
                noun,
                each.id,
            )
    return [each.id for each in chosen if each.id in registry]


def without_message(reason: str | None) -> str | None:
    """``reason``, or only the class of the error where it is one, since an
    error's message can hold what it was handling."""
    error = re.match(r"([A-Za-z_]\w*): ", reason or "")
    return error[1] if error else reason


def registry_id(entry: Any) -> str:
    """What dotfetch calls a tool or skill: ``<namespace>.<name>``. A name
    holds no dot, so no two tools, and no two skills, share an id."""
    return f"{entry.namespace}.{entry.name}"


def tool_name(definition: Any) -> str:
    """The name a run offers a dotfetch tool under."""
    return prefixed("dotfetch", definition.namespace, definition.name)


def own(definition: Any) -> bool:
    """Whether a dotfetch tool is a function the user registered.

    A tool from anywhere else has another ``source``, a ``source_uri``, or its
    server's or agent's name in its metadata. All three are read, as the
    ``source`` of a definition made by hand is a Python function's by default.
    """
    metadata = definition.metadata or {}
    return (
        value_of(definition.source) == "python_function"
        and not definition.source_uri
        and not any(metadata.get(each) for each in _ELSEWHERE)
    )


def value_of(member: Any) -> str:
    """A dotfetch enum member as its text."""
    return str(getattr(member, "value", member))


async def outside_a_run(**arguments: Any) -> Any:
    raise RuntimeError(
        "a dotfetch tool runs only as a tool of a harness Agent, whose gate checks the call"
    )


@dataclasses.dataclass(eq=False)
class FetchedTool(Tool):
    """A tool from a dotfetch registry, run through its ``execute()``. Internal."""

    fetcher: Any = dataclasses.field(default=None, repr=False)
    definition: Any = dataclasses.field(default=None, repr=False)

    async def ainvoke(
        self, kwargs: Mapping[str, Any], context: RunContext[Any] | None = None
    ) -> Any:
        """Run the call. dotfetch is told it is confirmed only when
        ``context`` says a person approved it, and otherwise decides itself."""
        approved = context is not None and context.approved is True
        call = sdk().ToolCall(
            tool_name=self.definition.name,
            namespace=self.definition.namespace,
            arguments=dict(kwargs),
            require_confirmation=False if approved else None,
        )
        return self._value(await self.fetcher.execute(call))

    def _value(self, result: Any) -> Any:
        """What the tool returned.

        A failure is told to the model as any tool's is, by the class of the
        error and never its message, and an error of the gate's from inside
        the tool ends the run.
        """
        status = value_of(result.status)
        if status == "success":
            value = result.result
            from_mcp = value_of(self.definition.source) == "mcp_server" and hasattr(
                value, "content"
            )
            return render_mcp_result(value) if from_mcp else value
        if status == "pending_confirmation":
            raise ToolFailed(
                f"Tool call {self.name!r} was not run: dotfetch's own policy asks for a person's "
                "approval, and nobody has approved it."
            )
        if result.error_type == SecurityBlockedError.__name__:
            raise SecurityBlockedError(f"a security control blocked the tool {self.name!r}")
        raise ToolFailed(f"Tool {self.name!r} failed: {result.error_type or status}")


# -- skills -----------------------------------------------------------------------


@dataclasses.dataclass(eq=False)
class DotFetchSkills(SkillLibrary):
    """The skills a dotfetch registry has for each run: an item ``Agent(skills=...)`` takes.

    The skills that fit the run's input join the agent's own: their names and
    descriptions in the system prompt, and ``load_skill`` to read one (see
    :mod:`adapt_agent.harness.skills`). Each is named ``<namespace>.<name>``,
    as dotfetch names it. dotfetch keeps a skill's instructions only, so there
    are no other files to read.

    A skill has no source to tell whose it is, so the gate's input check
    screens each name and description before it is offered; ``load_skill``'s
    result is screened as any tool's is. Reading a skill does not taint a run:
    only your code puts one in a registry.

    Args:
        fetcher: A ``dotfetch.DotFetch``.
        limit: The most skills a run is offered, from 1 to 50.

    Raises:
        ImportError: dotfetch is not installed.
    """

    fetcher: Any = dataclasses.field(repr=False)
    _: dataclasses.KW_ONLY
    limit: int = 3

    name = "dotfetch_skills"
    kind = "DotFetchSkills source"
    noun = "dotfetch skill"

    def __post_init__(self) -> None:
        check_fetcher(self.fetcher, ("retrieve_skills", "list_skills"))
        check_limit("limit", self.limit)

    async def load(self, opening: Opening) -> Listing:
        """The skills that fit the run's input, best first; for a resumed run,
        the ones it was offered when it started.

        Raises:
            DotFetchError: dotfetch raised.
        """
        chosen = opening.chosen(self.name)
        if chosen is not None:
            stored = await asking("read its skills", self._stored(chosen))
            return Listing(
                [skill_offer(stored[id]) for id in still_there(chosen, stored, self.noun)]
            )
        found = await asking(
            "choose the run's skills",
            self.fetcher.retrieve_skills(opening.query, limit=self.limit),
        )
        offered = tuple(
            Offered(registry_id(each.skill), each.score, registry_id(each.skill)) for each in found
        )
        return Listing([skill_offer(each.skill) for each in found], Retrieval(self.name, offered))

    async def _stored(self, chosen: Sequence[Offered]) -> dict[str, Any]:
        """Every skill in the namespaces of those ``chosen``, by its id."""
        stored: dict[str, Any] = {}
        for namespace in dict.fromkeys(each.id.rpartition(".")[0] for each in chosen):
            offset, page = 0, None
            while page is None or len(page) == _PAGE:
                page = await self.fetcher.list_skills(namespace, limit=_PAGE, offset=offset)
                stored.update((registry_id(each), each) for each in page)
                offset += _PAGE
        return stored


@dataclasses.dataclass(frozen=True)
class FetchedSkill(Skill):
    """A skill from a dotfetch registry: its instructions, and no files. Internal."""

    content: str = dataclasses.field(default="", repr=False)

    @property
    def body(self) -> str:
        return self.content


def skill_offer(entry: Any) -> Offer:
    def build(shown: Mapping[str, Any]) -> FetchedSkill:
        return FetchedSkill(
            name=shown["name"],
            description=shown["description"],
            files=(SKILL_FILE,),
            metadata={},
            content=entry.content,
        )

    name = registry_id(entry)
    return Offer(name, {"name": name, "description": entry.description}, build)


__all__ = ["DotFetchError", "DotFetchSkills", "DotFetchTools"]
