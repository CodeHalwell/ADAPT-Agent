"""Fast and slow thinking: a small model decides how hard the agent should think.

An agent's own model and settings are its slow system. A :class:`Router` gives
it lighter routes and a :class:`~adapt_agent.harness.decisions.DecisionModel`
that picks one for each run::

    from adapt_agent.harness import Agent, Route, Router, SystemOne

    agent = Agent(
        model="anthropic:claude-opus-5-5",
        settings={"effort": "high"},
        router=Router(
            SystemOne(),
            routes=[
                Route("quick", "A greeting, or one simple lookup.", model="claude-haiku-5-5"),
                Route("standard", "A routine request.", settings={"effort": "low"}),
            ],
        ),
    )

**Doubt goes to the slow system.** The agent's own model is always one of the
choices (:data:`OWN`). It is also used when the decision model fails, takes too
long, is not sure enough or names a route that does not exist, so a run never
fails because of its router.

**Escalation.** A run on a lighter route moves to the agent's own model when
the light one struggles: its typed answer is rejected, its tool calls keep
failing (:data:`FAILED_TURNS` turns in a row in which every call failed), or,
with ``check_drafts=True``, the decision model does not think its draft answers
the request. That happens once a run and only in that direction.

**Advice to the gate.** An :class:`Ask` puts a yes/no question about each tool
call the gate has allowed, and a likely yes sends the call for approval. It
can only tighten: it never sees a call the gate refused, and an error asks too.

**What the decision model is sent**, and nothing else:

* at the start of a run, the user's input, once the gate has passed it;
* with ``every="turn"``, before each later turn: that input, the turn's number,
  and the names of the tools the last turn called with whether each failed;
* with ``check_drafts=True``, that input and the draft, once the gate's output
  check has passed it;
* for an ``Ask``, the call's tool name and arguments.

With each goes the question: the routes' names and descriptions, or the text
of the ``Ask``. The deps, the system prompt, a session's history and state, and
tool results are never sent.

What was decided is in :attr:`RunResult.routing
<adapt_agent.harness.result.RunResult.routing>`.
"""

from __future__ import annotations

import copy
import dataclasses
import fnmatch
import math
import re
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal

from adapt_agent.core.governance import ASK, ToolDecision
from adapt_agent.core.messages import Message, ToolUseBlock
from adapt_agent.harness.decisions import (
    Answer,
    Choice,
    ChoiceAnswer,
    DecisionModel,
    Question,
    YesNo,
    YesNoAnswer,
    as_yes_no,
    unit,
)
from adapt_agent.harness.result import RoutingDecision
from adapt_agent.harness.tools import to_jsonable
from adapt_agent.optimization.parameters import Parameter, ParameterKind
from adapt_agent.optimization.providers import ModelProvider

if TYPE_CHECKING:
    from adapt_agent.harness.agent import Agent

#: The route that is the agent's own model and settings.
OWN = "default"
#: How the decision model is told when to pick :data:`OWN`.
OWN_DESCRIPTION = (
    "Anything else: a request that needs several steps, care or judgement, or one that "
    "fits no other route."
)
#: Turns in a row in which every tool call failed before a lighter route is given up.
FAILED_TURNS = 2

#: Why a run escalated, as :attr:`RoutingDecision.reason` says it.
REJECTED_ANSWER = "the typed answer was rejected"
FAILING_TOOLS = "tool calls kept failing"
UNFIT_DRAFT = "the draft was not good enough"

_LOW_CONFIDENCE = "low confidence"
_UNKNOWN_ROUTE = "unknown route"
_NO_ANSWER = "no answer"
_TIMED_OUT = "timeout"

_ROUTE_QUESTION = "Which route should handle this request?"
_DRAFT_QUESTION = YesNo(
    "Does the draft answer the request?",
    yes="The draft gives what the request asked for.",
    no="The draft is wrong, incomplete or beside the point, or says it could not do it.",
)

#: A route's or an ask's name: one segment of a parameter name, or of a threat label.
_NAME = re.compile(r"[A-Za-z0-9_-]{1,40}")
#: The confidences a search tries for ``min_confidence``.
_CONFIDENCES = (0.5, 0.6, 0.7, 0.8, 0.9)

#: Puts one question to a decision model: ``(model, state, question, purpose, timeout)``.
Asker = Callable[[DecisionModel, Any, Question, str, float], Awaitable[Answer | None]]


class NotAsked(Exception):
    """A decision model was not asked, for the reason given (the run's budget is spent)."""


@dataclasses.dataclass(frozen=True)
class Route:
    """A lighter way to run an agent, for a :class:`Router` to choose.

    Args:
        name: What the decision model answers with, and the route's name in
            parameters (``<agent>.router.<name>.description``): letters,
            digits, ``_`` and ``-``. ``"default"`` is the agent's own.
        description: Which requests it is for. The decision model reads it.
        model: The model, as ``model_candidates`` takes one: a model id of the
            agent's own provider, ``"provider:model"`` or a provider. ``None``
            keeps the agent's own.
        settings: Request settings, over the agent's own ``settings``. With a
            ``model`` from another vendor, only the agent's portable settings
            (``max_tokens``) lie beneath them. ``None`` for one removes it:
            ``{"effort": None}``, for a model that takes no ``effort``.
    """

    name: str
    description: str
    model: ModelProvider | str | None = None
    settings: Mapping[str, Any] = dataclasses.field(default_factory=dict)

    def __post_init__(self) -> None:
        check_name("a route", self.name)
        if self.name == OWN:
            raise ValueError(f"a route cannot be named {OWN!r}: that is the agent's own model")
        if not isinstance(self.description, str) or not self.description.strip():
            raise ValueError(f"route {self.name!r} needs a description, to be chosen by")
        object.__setattr__(self, "settings", dict(self.settings or {}))
        if "model" in self.settings:
            raise ValueError(f"route {self.name!r}: give the model as model=, not in settings")


@dataclasses.dataclass(frozen=True)
class Router:
    """Picks a :class:`Route` for each run of an agent (``Agent(router=...)``).

    Args:
        model: The :class:`~adapt_agent.harness.decisions.DecisionModel` that picks.
        routes: The lighter routes it may pick, besides the agent's own model.
        min_confidence: How sure it must be, from 0 to 1, to take a lighter
            route, and to let one's draft stand. Below it the agent's own model
            is used.
        every: ``"run"`` picks once, at the start. ``"turn"`` picks again
            before each turn; such routes may set only ``effort``, as changing
            the model part-way loses its prompt cache and its thinking.
        check_drafts: Ask whether a lighter route's final answer does answer
            the request, before it is returned or streamed. If not, the
            agent's own model carries on from the turn before it.
        timeout: Seconds to wait for a decision. The run's own time limit
            still applies.
        default: What the decision model is told about the agent's own model.
    """

    model: DecisionModel
    routes: Sequence[Route]
    min_confidence: float = 0.7
    every: Literal["run", "turn"] = "run"
    check_drafts: bool = False
    timeout: float = 5.0
    default: str = OWN_DESCRIPTION

    def __post_init__(self) -> None:
        check_model("a Router", self.model)
        object.__setattr__(self, "routes", tuple(self.routes))
        if not self.routes or not all(isinstance(route, Route) for route in self.routes):
            raise TypeError("a Router needs routes: a list of Route objects")
        names = [route.name for route in self.routes]
        if len(set(names)) != len(names):
            raise ValueError(f"two routes share a name: {names}")
        object.__setattr__(self, "min_confidence", unit("min_confidence", self.min_confidence))
        check_timeout(self.timeout)
        if self.every not in ("run", "turn"):
            raise ValueError(f"every must be 'run' or 'turn', not {self.every!r}")
        if self.every == "turn":
            for route in self.routes:
                if route.model is not None or set(route.settings) - {"effort"}:
                    raise ValueError(
                        f"route {route.name!r} may set only effort: with every='turn' the "
                        "model and the other settings stay as they are"
                    )

    def find(self, name: str) -> Route | None:
        """The route called ``name``, or ``None`` for the agent's own."""
        return next((route for route in self.routes if route.name == name), None)

    def question(self) -> Choice:
        """What the decision model is asked: every route, and the agent's own model."""
        options = {route.name: route.description for route in self.routes}
        return Choice(_ROUTE_QUESTION, {**options, OWN: self.default})


@dataclasses.dataclass(frozen=True)
class Ask:
    """A question about each tool call, whose likely yes needs a person's
    approval (``Agent(ask=[...])``)::

        Ask(SystemOne(), "Would this call be hard to undo?", over=0.5, tools=["refund_*"])

    It is asked about calls the gate has allowed, and adds the threat
    ``ask:<name>`` to those it sends for approval, which then go to the
    agent's approver as any other ask does. An error or a timeout asks for
    approval too. A call a person has just approved on resume is not asked
    about again.

    Args:
        model: The :class:`~adapt_agent.harness.decisions.DecisionModel` asked.
        question: The question, or a :class:`~adapt_agent.harness.decisions.YesNo`
            that says what counts as yes and no.
        over: The probability of yes above which the call needs approval.
        tools: Name globs for the tools it is asked about (case-sensitive).
        name: The short name in the threat label; made from the question if omitted.
        timeout: Seconds to wait for the answer.
    """

    model: DecisionModel
    question: str | YesNo
    over: float = 0.5
    tools: Sequence[str] = ("*",)
    name: str = ""
    timeout: float = 5.0

    def __post_init__(self) -> None:
        check_model("an Ask", self.model)
        asked = as_yes_no(self.question)
        object.__setattr__(self, "question", asked)
        object.__setattr__(self, "over", unit("over", self.over))
        tools = (self.tools,) if isinstance(self.tools, str) else tuple(self.tools)
        if not tools or not all(isinstance(glob, str) for glob in tools):
            raise TypeError("an Ask's tools must be tool-name globs")
        object.__setattr__(self, "tools", tools)
        object.__setattr__(self, "name", self.name or short_name(asked.question))
        check_name("an Ask", self.name)
        check_timeout(self.timeout)

    @property
    def threat(self) -> str:
        """The label on a call it sends for approval."""
        return f"ask:{self.name}"

    def covers(self, tool_name: str) -> bool:
        return any(fnmatch.fnmatchcase(tool_name, glob) for glob in self.tools)


class Routing:
    """The routing of one run: its route, its asks and what was decided. Internal.

    The run gives it ``ask``, which puts a question to a decision model within
    the run's time and budget, and reads :attr:`light` to know which model and
    settings to use. The route is that of the last decision that set one, so
    the decisions are all a checkpoint has to keep.
    """

    def __init__(self, router: Router | None, asks: Sequence[Ask], ask: Asker) -> None:
        self.router = router
        self.asks = tuple(asks)
        self.decisions: list[RoutingDecision] = []
        #: The run's input as text, which its route, and its sources' tools, are picked for.
        self.request = ""
        self._ask = ask

    @property
    def route(self) -> str:
        """The name of the route the run is on."""
        return self.decisions[-1].route if self.decisions else OWN

    @property
    def light(self) -> Route | None:
        """The lighter route the run is on, or ``None`` for the agent's own
        model. A route that is no longer there (the agent was changed while
        the run was paused) is the agent's own model."""
        return None if self.router is None else self.router.find(self.route)

    @property
    def checks_drafts(self) -> bool:
        """Whether a final answer now would be put to :meth:`keeps`' question."""
        return self.router is not None and self.router.check_drafts and self.light is not None

    async def begin(self) -> None:
        """Pick the run's route, from its :attr:`request`."""
        if self.router is not None:
            await self._pick(self.router, "route", self.request)

    async def next_turn(self, turn: int, messages: Sequence[Message]) -> bool:
        """Pick the effort for turn number ``turn``, with ``every="turn"``;
        not once the run has escalated. Returns whether it was picked."""
        router = self.router
        if router is None or router.every != "turn" or self._escalated:
            return False
        state = {"request": self.request, "turn": turn, "last_calls": last_calls(messages)}
        await self._pick(router, "effort", state)
        return True

    @property
    def _escalated(self) -> bool:
        return any(decision.point == "escalate" for decision in self.decisions)

    async def _pick(self, router: Router, point: str, state: Any) -> None:
        question = router.question()
        confidence: float | None = None
        probabilities: dict[str, float] = {}
        try:
            answer = await self._ask(router.model, state, question, point, router.timeout)
            route, reason = chosen(router, answer)
            if isinstance(answer, ChoiceAnswer):
                confidence = answer.confidence
                given = answer.probabilities
                probabilities = {name: given[name] for name in question.options if name in given}
        except Exception as exc:  # noqa: BLE001 - a run never fails because of its router
            route, reason = OWN, why(exc)
        self.decisions.append(
            RoutingDecision(
                point,
                route,
                reason,
                fell_back=bool(reason),
                confidence=confidence,
                probabilities=probabilities,
                model=router.model.model,
            )
        )

    def escalate(self, reason: str) -> bool:
        """Move the run to the agent's own model, for ``reason``. ``False`` if
        it is on it already: a run escalates once, and never back."""
        if self.light is None:
            return False
        self.decisions.append(RoutingDecision("escalate", OWN, reason))
        return True

    async def keeps(self, draft: str) -> bool:
        """Whether ``draft``, a final answer the gate's output check has
        passed, stands: always, but for a lighter route's under
        ``check_drafts``."""
        router = self.router
        if router is None or not self.checks_drafts:
            return True
        probability = await self._yes(
            "draft",
            router.model,
            {"request": self.request, "draft": draft},
            _DRAFT_QUESTION,
            router.timeout,
        )
        return probability is not None and probability >= router.min_confidence

    async def advise(self, call: ToolUseBlock, decision: ToolDecision) -> ToolDecision:
        """The gate's ``decision`` on ``call``, tightened by the first
        :class:`Ask` whose answer calls for a person. A call the gate blocks or
        asks about already is left as it is, and no model hears of it."""
        for ask in self.asks:
            if not decision.allowed:
                break
            if ask.covers(call.name):
                decision = await self._advice(ask, call, decision)
        return decision

    async def _advice(self, ask: Ask, call: ToolUseBlock, decision: ToolDecision) -> ToolDecision:
        state = {"tool": call.name, "arguments": to_jsonable(dict(call.arguments))}
        probability = await self._yes(
            "ask", ask.model, state, as_yes_no(ask.question), ask.timeout, ask=ask, tool=call.name
        )
        if probability is not None and probability <= ask.over:
            return decision
        return needs_person(decision, ask.threat)

    async def _yes(
        self,
        point: str,
        model: DecisionModel,
        state: Any,
        question: YesNo,
        timeout: float,
        *,
        ask: Ask | None = None,
        tool: str = "",
    ) -> float | None:
        """The probability of yes, or ``None`` if there was no usable answer.
        Either way it is recorded, and leaves the route as it is."""
        probability: float | None = None
        reason = ""
        try:
            answer = await self._ask(model, state, question, point, timeout)
            if isinstance(answer, YesNoAnswer):
                probability = answer.probability
                reason = ask.threat if ask is not None and probability > ask.over else ""
            else:
                reason = _NO_ANSWER
        except Exception as exc:  # noqa: BLE001 - no answer is taken as the careful one
            reason = why(exc)
        self.decisions.append(
            RoutingDecision(
                point,
                self.route,
                reason,
                fell_back=probability is None,
                probabilities={} if probability is None else {"yes": probability},
                model=model.model,
                tool=tool,
            )
        )
        return probability


# -- one decision ---------------------------------------------------------------------


def chosen(router: Router, answer: Any) -> tuple[str, str]:
    """The route ``answer`` picks, and if that had to be the agent's own, why."""
    if not isinstance(answer, ChoiceAnswer):
        return OWN, _NO_ANSWER
    if answer.choice == OWN:
        return OWN, ""
    if router.find(answer.choice) is None:
        return OWN, _UNKNOWN_ROUTE
    if answer.confidence < router.min_confidence:
        return OWN, _LOW_CONFIDENCE
    return answer.choice, ""


def why(exc: Exception) -> str:
    """Why there was no decision: never the error's own text, which may quote the input."""
    if isinstance(exc, TimeoutError):
        return _TIMED_OUT
    return str(exc) if isinstance(exc, NotAsked) else f"error: {type(exc).__name__}"


def needs_person(decision: ToolDecision, threat: str) -> ToolDecision:
    """An allowed call's ``decision``, now needing approval because of
    ``threat``. That holds under a report-only gate too, as it is not the
    gate's own rule."""
    return dataclasses.replace(
        decision, action=ASK, threats=(*decision.threats, threat), report_only=False
    )


def last_calls(messages: Sequence[Message]) -> list[dict[str, Any]]:
    """The tools called in the turn ``messages`` ends with, and whether each call failed."""
    if len(messages) < 2:
        return []
    answered = zip(messages[-2].tool_calls, messages[-1].tool_results, strict=False)
    return [{"tool": call.name, "failed": result.is_error} for call, result in answered]


def failed_turns(messages: Sequence[Message]) -> int:
    """How many turns in a row, up to the end of ``messages``, had every tool call fail."""
    turns = 0
    for message in reversed(messages):
        if message.role != "user":
            continue
        results = message.tool_results
        if not results or not all(result.is_error for result in results):
            break
        turns += 1
    return turns


# -- what a route means for an agent ----------------------------------------------------


def request_for(agent: Agent, route: Route) -> tuple[ModelProvider, dict[str, Any], str]:
    """The provider, request settings and model of ``agent`` on ``route``: the
    route's settings over the agent's own, of which another vendor's model gets
    only the portable ones (see :meth:`Agent.request_settings
    <adapt_agent.harness.Agent.request_settings>`)."""
    if route.model is None:
        provider, settings = agent.provider, agent.request_settings()
    else:
        provider, model = agent._resolve_model(route.model, f"route {route.name!r}")
        settings = agent.request_settings(provider)
        settings.pop("model", None)
        if model != provider.model:
            settings["model"] = model
    for key, value in route.settings.items():
        if value is None:
            settings.pop(key, None)
        else:
            settings[key] = value
    return provider, settings, settings.get("model") or provider.model


def models_asked(agent: Agent) -> list[str]:
    """Every model ``agent``'s routes and decisions may ask, for its prices to
    be checked."""
    router = agent.router
    if router is None:
        return [ask.model.model for ask in agent.ask]
    routed = [request_for(agent, route)[2] for route in router.routes]
    return [*routed, router.model.model, *(ask.model.model for ask in agent.ask)]


def router_parameters(agent: Agent, prefix: str) -> list[Parameter]:
    """``<prefix>.min_confidence``, and for each route its ``.description``,
    its ``.model`` (unless its router picks one every turn) and its ``.effort``
    (if its model takes one), bound to ``agent.router``."""
    if agent.router is None:
        return []
    label = f"{prefix}.min_confidence"
    now = agent.router.min_confidence

    def set_confidence(value: Any) -> None:
        agent.router = dataclasses.replace(router_of(agent), min_confidence=unit(label, value))

    params = [
        Parameter(
            name=label,
            kind=ParameterKind.ROUTING,
            value=now,
            candidates=sorted({*_CONFIDENCES, now}),
            bounds=(0.0, 1.0),
            getter=lambda: router_of(agent).min_confidence,
            setter=set_confidence,
            metadata={"source": "router.min_confidence"},
        )
    ]
    for route in agent.router.routes:
        params.extend(route_parameters(agent, route, f"{prefix}.{route.name}"))
    return params


def route_parameters(agent: Agent, route: Route, prefix: str) -> list[Parameter]:
    """What ``route`` may be tuned in (see :func:`router_parameters`)."""
    name = route.name

    def bound(field: str, kind: ParameterKind, candidates: Any, get: Any, put: Any) -> Parameter:
        return Parameter(
            name=f"{prefix}.{field}",
            kind=kind,
            value=get(),
            candidates=candidates,
            getter=get,
            setter=put,
            metadata={"source": f"router.{name}.{field}"},
        )

    def get_effort() -> Any:
        return route_of(agent, name).settings.get("effort")

    def set_effort(value: Any) -> None:
        settings = {**route_of(agent, name).settings, "effort": value}
        if value is None:
            del settings["effort"]
        change_route(agent, name, settings=settings)

    def set_model(value: Any) -> None:
        if value is not None:
            agent._resolve_model(value, f"{prefix}.model")
        change_route(agent, name, model=value)

    params = [
        bound(
            "description",
            ParameterKind.PROMPT,
            None,
            lambda: route_of(agent, name).description,
            lambda value: change_route(agent, name, description=value),
        )
    ]
    if router_of(agent).every == "run":
        models = list(dict.fromkeys(m for m in (route.model, *agent.model_candidates) if m))
        params.append(
            bound(
                "model",
                ParameterKind.MODEL,
                models if agent.model_candidates else None,
                lambda: route_of(agent, name).model,
                set_model,
            )
        )
    levels = effort_levels(agent, route)
    if levels:
        params.append(
            bound("effort", ParameterKind.HYPERPARAM, list(levels), get_effort, set_effort)
        )
    return params


def effort_levels(agent: Agent, route: Route) -> Sequence[Any]:
    """The ``effort`` levels ``route``'s model takes; none for a route that
    takes the setting away."""
    if route.settings.get("effort", "") is None:
        return ()
    provider, _, model = request_for(agent, route)
    asked = copy.copy(provider)  # what a provider offers depends on its model
    asked.model = model
    specs = (spec.candidates for spec in asked.tunable_settings() if spec.name == "effort")
    return next(specs, None) or ()


def router_of(agent: Agent) -> Router:
    if agent.router is None:
        raise ValueError(f"agent {agent.name!r} has no router")
    return agent.router


def route_of(agent: Agent, name: str) -> Route:
    route = router_of(agent).find(name)
    if route is None:
        raise ValueError(f"agent {agent.name!r} has no route {name!r}")
    return route


def change_route(agent: Agent, name: str, **changes: Any) -> None:
    changed = dataclasses.replace(route_of(agent, name), **changes)
    router = router_of(agent)
    routes = [changed if route.name == name else route for route in router.routes]
    agent.router = dataclasses.replace(router, routes=routes)


# -- checks -----------------------------------------------------------------------------


def as_asks(value: Ask | Iterable[Ask] | None) -> tuple[Ask, ...]:
    """``Agent(ask=...)`` as a tuple."""
    items = () if value is None else (value,) if isinstance(value, Ask) else tuple(value)
    for item in items:
        if not isinstance(item, Ask):
            raise TypeError(f"ask must hold Ask objects, not {type(item).__name__}")
    return items


def short_name(question: str) -> str:
    """A name for a threat label, made of the words of ``question``."""
    words = re.sub(r"[^a-z0-9]+", "_", question.lower()).strip("_")
    return words[:40].rstrip("_")


def check_name(what: str, name: Any) -> None:
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        raise ValueError(
            f"{what} needs a name of up to 40 letters, digits, '_' and '-', not {name!r}"
        )


def check_model(what: str, model: Any) -> None:
    if not isinstance(model, DecisionModel):
        raise TypeError(f"{what} needs a DecisionModel, not {type(model).__name__}")


def check_timeout(timeout: Any) -> None:
    number = isinstance(timeout, (int, float)) and not isinstance(timeout, bool)
    if not number or not 0 < timeout < math.inf:
        raise ValueError(f"timeout must be a positive number of seconds, not {timeout!r}")


__all__ = ["FAILED_TURNS", "OWN", "Ask", "Route", "Router"]
