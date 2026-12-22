"""Small, fast models that decide and write no text: :class:`DecisionModel`.

A decision model is given some state (text, or JSON data) and typed questions,
and answers each with a probability::

    from adapt_agent.harness import Choice, SystemOne, YesNo

    model = SystemOne()  # the typesafe-sdk package; its key is in TYPESAFE_API_KEY
    decision = model.decide(
        "I was charged twice. Please help.",
        {
            "billing": YesNo("Is this about billing?"),
            "tone": Choice("What is the tone?", {"calm": None, "angry": None}),
        },
    )
    decision.answers["billing"].probability, decision.answers["tone"].choice

An :class:`~adapt_agent.harness.Agent` uses one to pick the model or effort for
a run (:class:`~adapt_agent.harness.routing.Router`) and to send a doubtful tool
call to a person (:class:`~adapt_agent.harness.routing.Ask`), and
:meth:`DecisionModel.probability` turns one question into a classifier for the
adversarial defence.

:class:`SystemOne` asks TypeSafe's System One models. Any classifier can stand
in for it: subclass :class:`DecisionModel` and implement
:meth:`~DecisionModel.decide`. :class:`ScriptedDecisions` replays answers, for
offline tests.
"""

from __future__ import annotations

import abc
import asyncio
import dataclasses
import importlib
import numbers
import os
import threading
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from adapt_agent.harness.hooks import on_own_thread
from adapt_agent.harness.testing import ScriptExhausted
from adapt_agent.optimization.providers import TokenUsage

#: The model :class:`SystemOne` asks when neither it nor the environment names one.
SYSTEM_ONE_DEFAULT_MODEL = "jev-latest"

#: How far past 0 or 1 rounding may leave a probability.
_ROUNDING = 1e-6


# -- questions ------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class YesNo:
    """A question answered yes or no, with the probability of yes.

    Attributes:
        question: The question, or a statement that is true or not.
        yes: What counts as yes, if the question alone does not say.
        no: What counts as no.
    """

    question: str
    yes: str | None = None
    no: str | None = None

    def __post_init__(self) -> None:
        check_question(self.question)


@dataclasses.dataclass(frozen=True)
class Choice:
    """A question answered with one of several labels.

    Attributes:
        question: What is being chosen.
        options: Each label, with a description of when it applies, or ``None``.
    """

    question: str
    options: Mapping[str, str | None]

    def __post_init__(self) -> None:
        check_question(self.question)
        if not isinstance(self.options, Mapping) or not self.options:
            raise ValueError("a Choice needs options: a mapping of labels to descriptions")


@dataclasses.dataclass(frozen=True)
class Score:
    """A question answered with a level on a scale.

    Attributes:
        question: What is being rated.
        levels: What each level means, from 0 up.
    """

    question: str
    levels: Sequence[str]

    def __post_init__(self) -> None:
        check_question(self.question)
        if isinstance(self.levels, str) or not self.levels:
            raise ValueError("a Score needs levels: a list of descriptions, from 0 up")


#: Any question a :class:`DecisionModel` answers.
Question = YesNo | Choice | Score


# -- answers --------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class YesNoAnswer:
    """The answer to a :class:`YesNo`: how likely yes is, from 0 to 1."""

    probability: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "probability", unit("probability", self.probability))


@dataclasses.dataclass(frozen=True)
class ChoiceAnswer:
    """The answer to a :class:`Choice`.

    Attributes:
        choice: The label chosen.
        confidence: How sure the model is of it, from 0 to 1.
        probabilities: The probability of each label, where the model gives them.
    """

    choice: str
    confidence: float
    probabilities: Mapping[str, float] = dataclasses.field(default_factory=dict)

    def __post_init__(self) -> None:
        settle_answer(self)


@dataclasses.dataclass(frozen=True)
class ScoreAnswer:
    """The answer to a :class:`Score`.

    Attributes:
        score: The level, which may fall between two: the average of the
            levels, weighted by their probabilities.
        confidence: How sure the model is of it, from 0 to 1.
        probabilities: The probability of each level, where the model gives them.
    """

    score: float
    confidence: float
    probabilities: Mapping[int, float] = dataclasses.field(default_factory=dict)

    def __post_init__(self) -> None:
        settle_answer(self)


#: The answer to any :data:`Question`.
Answer = YesNoAnswer | ChoiceAnswer | ScoreAnswer


@dataclasses.dataclass(frozen=True)
class Decision:
    """What a :class:`DecisionModel` returned for one request.

    Attributes:
        answers: The answer to each question, by the question's name.
        model: The model that answered, if it differs from the one asked for.
        usage: The tokens the request used. ``None`` means the model did not
            say, and a budget then counts as reached, as it does for any model
            call with no usage. A model that uses none returns ``TokenUsage()``.
    """

    answers: Mapping[str, Answer]
    model: str = ""
    usage: TokenUsage | None = None


# -- the interface --------------------------------------------------------------------


class DecisionModel(abc.ABC):
    """A model that answers typed questions about some state.

    Implement :meth:`decide`. :meth:`adecide` runs it on a worker thread unless
    you have an async client to use.

    Attributes:
        model: The model asked, as traces show it. Its calls are priced under
            this name (see
            :func:`~adapt_agent.optimization.pricing.set_model_prices`).
    """

    model: str = "decision-model"

    @abc.abstractmethod
    def decide(self, state: Any, questions: Mapping[str, Question]) -> Decision:
        """Answer ``questions``, each under its name, about ``state``: text, or
        JSON data (a mapping or a list)."""

    async def adecide(self, state: Any, questions: Mapping[str, Question]) -> Decision:
        """Async twin of :meth:`decide`.

        By default it runs :meth:`decide` on a thread of its own, which a
        caller that stops waiting leaves behind.
        """
        decision: Decision = await on_own_thread(self.decide, state, questions)
        return decision

    def probability(self, question: str | YesNo) -> Callable[[str], float]:
        """``question`` as a function of a text, returning the probability of yes.

        It is what :class:`~adapt_agent.adversarial.AdversarialDefense` takes
        as its ``classifier``: an error is raised, not hidden, and the defence
        then treats the text as unsafe. Its tokens are not part of any run's
        spend.
        """
        asked = as_yes_no(question)

        def probability_of_yes(text: str) -> float:
            answer = self.decide(text, {"answer": asked}).answers.get("answer")
            if not isinstance(answer, YesNoAnswer):
                raise ValueError(f"{self.model} gave no yes/no answer")
            return answer.probability

        return probability_of_yes


class SystemOne(DecisionModel):
    """TypeSafe's System One models, through the ``typesafe-sdk`` package.

    Everything given to :meth:`decide` is sent to TypeSafe. The package comes
    with the ``system-one`` extra.

    Args:
        model: The model to ask; ``None`` uses ``TYPESAFE_DEFAULT_MODEL``, else
            :data:`SYSTEM_ONE_DEFAULT_MODEL`.
        api_key: The key; ``None`` uses ``TYPESAFE_API_KEY``.
        timeout: Seconds each request may take; ``None`` uses the SDK's default.
        client: A ``typesafe_sdk.TypeSafeClient`` to use, or a stand-in for one.
        async_client: An ``AsyncTypeSafeClient`` for :meth:`adecide`. With only
            a ``client`` given, :meth:`adecide` uses that on a worker thread.

    Raises:
        ImportError: The package is not installed, and no client was given.
        typesafe_sdk.TypeSafeError: There is no key, and no client was given.
    """

    def __init__(
        self,
        model: str | None = None,
        *,
        api_key: str | None = None,
        timeout: float | None = None,
        client: Any = None,
        async_client: Any = None,
    ) -> None:
        self.model = model or os.environ.get("TYPESAFE_DEFAULT_MODEL") or SYSTEM_ONE_DEFAULT_MODEL
        self.timeout = timeout
        self._api_key = api_key
        self._client_injected = client is not None
        self._client = client
        self._async_client = async_client
        # The async client made here, and the event loop it was made on.
        self._made: tuple[Any, Any] = (None, None)
        if client is None and async_client is None:
            # Now, not at the first decision: a router would take the error for an outage.
            self._get_client()

    def __repr__(self) -> str:
        return f"SystemOne(model={self.model!r})"

    def decide(self, state: Any, questions: Mapping[str, Question]) -> Decision:
        client = self._get_client()
        return self._read(client.system_one(*self._request(state, questions), **self._options()))

    async def adecide(self, state: Any, questions: Mapping[str, Question]) -> Decision:
        client = self._get_async_client()
        if client is None:
            return await super().adecide(state, questions)
        response = await client.system_one(*self._request(state, questions), **self._options())
        return self._read(response)

    def _get_client(self) -> Any:
        if self._client is None:
            self._client = typesafe_sdk().TypeSafeClient(api_key=self._api_key)
        return self._client

    def _get_async_client(self) -> Any:
        """The async client, or ``None`` when only a sync one was given.

        One made here serves the running event loop. Its open connections
        cannot be used on another, and the error would pass for an outage.
        """
        if self._async_client is not None or self._client_injected:
            return self._async_client
        loop = asyncio.get_running_loop()
        made_on, client = self._made
        if made_on is not loop:
            client = typesafe_sdk().AsyncTypeSafeClient(api_key=self._api_key)
            self._made = (loop, client)
        return client

    def _request(self, state: Any, questions: Mapping[str, Question]) -> tuple[Any, dict[str, Any]]:
        return state, {name: to_wire(question) for name, question in questions.items()}

    def _options(self) -> dict[str, Any]:
        options: dict[str, Any] = {"model": self.model}
        if self.timeout is not None:
            options["timeout"] = self.timeout
        return options

    def _read(self, response: Any) -> Decision:
        """The SDK's response as a :class:`Decision`. A count the API did not
        report leaves the usage unknown."""
        given, received = response.usage.input_tokens, response.usage.output_tokens
        known = given is not None and received is not None
        return Decision(
            {name: from_wire(answer) for name, answer in response.answers.items()},
            model=response.model,
            usage=TokenUsage(given, received, calls=1) if known else None,
        )


def typesafe_sdk() -> Any:
    """The SDK, imported only when a client is needed."""
    try:
        return importlib.import_module("typesafe_sdk")
    except ImportError as exc:
        raise ImportError(
            'SystemOne needs the "typesafe-sdk" package: pip install "adapt-agent[system-one]"'
        ) from exc


def to_wire(question: Question) -> dict[str, Any]:
    """``question`` as the SDK's own dictionary form of it."""
    if isinstance(question, YesNo):
        wire: dict[str, Any] = {"type": "noul", "instructions": question.question}
        described = {"true": question.yes, "false": question.no}
        criteria = {key: text for key, text in described.items() if text is not None}
        return {**wire, "criteria": criteria} if criteria else wire
    if isinstance(question, Choice):
        return {
            "type": "choice",
            "instructions": question.question,
            "criteria": dict(question.options),
        }
    return {"type": "score", "instructions": question.question, "criteria": list(question.levels)}


def from_wire(answer: Any) -> Answer:
    """One of the SDK's answers as ours."""
    if answer.type == "noul":
        return YesNoAnswer(answer.noul)
    if answer.type == "choice":
        return ChoiceAnswer(answer.choice, answer.confidence, dict(answer.probabilities))
    if answer.type == "score":
        return ScoreAnswer(answer.score, answer.confidence, dict(answer.probabilities))
    raise ValueError(f"unexpected answer type {answer.type!r}")


# -- offline --------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class DecisionRequest:
    """One request a :class:`ScriptedDecisions` received."""

    state: Any
    questions: Mapping[str, Question]


#: What a :class:`ScriptedDecisions` entry may be.
DecisionItem = Decision | Answer | str | float | Exception


class ScriptedDecisions(DecisionModel):
    """A decision model that replays a script and records what it was asked.

    A script entry answers every question in its request: an answer object; a
    label, for a :class:`ChoiceAnswer` with confidence 1; a number, for a
    :class:`YesNoAnswer`; a whole :class:`Decision`; or an exception, which is
    raised, to stand for an outage.

    Args:
        script: The entries to replay, in order, or one function called with
            each :class:`DecisionRequest` and returning an entry.
        model: The model name reported and priced.
        usage: ``(input tokens, output tokens)`` reported for each request.

    Attributes:
        requests: Every request received, in order.

    A request after the last entry raises
    :class:`~adapt_agent.harness.testing.ScriptExhausted`, which a router takes
    for an outage like any other error: ``result.routing`` shows it.
    """

    def __init__(
        self,
        script: Sequence[DecisionItem] | Callable[[DecisionRequest], DecisionItem] = (),
        *,
        model: str = "scripted-decisions",
        usage: tuple[int, int] = (0, 0),
    ) -> None:
        self.model = model
        self.usage = usage
        self.requests: list[DecisionRequest] = []
        self._function = script if callable(script) else None
        self._script: list[DecisionItem] = [] if callable(script) else list(script)
        self._lock = threading.Lock()

    def decide(self, state: Any, questions: Mapping[str, Question]) -> Decision:
        request = DecisionRequest(state, dict(questions))
        with self._lock:
            self.requests.append(request)
            made = len(self.requests)
            if self._function is None and made > len(self._script):
                raise ScriptExhausted(
                    f"the script has {len(self._script)} entries but decision {made} was asked for"
                )
        item = self._script[made - 1] if self._function is None else self._function(request)
        if isinstance(item, Exception):
            raise item
        if isinstance(item, Decision):
            return item
        answer = as_answer(item)
        return Decision(dict.fromkeys(questions, answer), self.model, TokenUsage(*self.usage, 1))


def as_answer(item: Any) -> Answer:
    if isinstance(item, str):
        return ChoiceAnswer(item, 1.0, {item: 1.0})
    if isinstance(item, (YesNoAnswer, ChoiceAnswer, ScoreAnswer)):
        return item
    return YesNoAnswer(item)


# -- checks -------------------------------------------------------------------------


def as_yes_no(question: Any) -> YesNo:
    """``question`` as a :class:`YesNo`: text, or one already."""
    return question if isinstance(question, YesNo) else YesNo(question)


def settle_answer(answer: ChoiceAnswer | ScoreAnswer) -> None:
    """Check ``answer``'s numbers, and keep them as plain floats."""
    object.__setattr__(answer, "confidence", unit("confidence", answer.confidence))
    checked = {label: unit("a probability", p) for label, p in answer.probabilities.items()}
    object.__setattr__(answer, "probabilities", checked)


def check_question(question: Any) -> None:
    if not isinstance(question, str) or not question.strip():
        raise ValueError("a question must be non-empty text")


def unit(label: str, value: Any) -> float:
    """``value`` as a number from 0 to 1, give or take rounding."""
    real = isinstance(value, numbers.Real) and not isinstance(value, bool)
    if not real or not -_ROUNDING <= value <= 1 + _ROUNDING:  # NaN fails the comparison
        raise ValueError(f"{label} must be a number from 0 to 1, not {value!r}")
    return min(max(float(value), 0.0), 1.0)


__all__ = [
    "SYSTEM_ONE_DEFAULT_MODEL",
    "Answer",
    "Choice",
    "ChoiceAnswer",
    "Decision",
    "DecisionModel",
    "DecisionRequest",
    "Question",
    "Score",
    "ScoreAnswer",
    "ScriptedDecisions",
    "SystemOne",
    "YesNo",
    "YesNoAnswer",
]
