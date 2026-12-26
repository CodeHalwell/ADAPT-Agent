"""An API key that ends in a line break works, and no key is shown in an error.

A key read from a file, a mounted secret say, often ends in a line break. A
request header cannot hold one, and an HTTP client that refuses a header quotes
it: the key was then printed, logged and written into the evaluation's reports.
"""

from __future__ import annotations

import asyncio
import http.client
import logging
import sys
import traceback
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from adapt_agent.core.messages import Message
from adapt_agent.exceptions import FatalEvaluationError
from adapt_agent.optimization import CallableProvider, EvaluationHarness, LLMJudge, exact_match
from adapt_agent.optimization._credentials import read_key, refused_header
from adapt_agent.optimization.dataset import Example, GoldenDataset
from adapt_agent.optimization.metrics import Metric
from adapt_agent.optimization.providers import (
    AnthropicProvider,
    AzureOpenAIProvider,
    CohereProvider,
    GeminiProvider,
    GroqProvider,
    HuggingFaceProvider,
    MistralProvider,
    ModelProvider,
    OpenAIProvider,
    OpenRouterProvider,
    TogetherProvider,
)
from adapt_agent.optimization.reporting import to_json, to_junit

KEY = "made-up-key-0123456789"


# -- a key is read without the white space around it ---------------------------------


@pytest.mark.parametrize("found", [f"{KEY}\n", f"{KEY}\r\n", f"  {KEY}\t", KEY])
def test_white_space_around_a_key_is_dropped(monkeypatch: Any, found: str) -> None:
    monkeypatch.setenv("SOME_API_KEY", found)
    assert read_key(None, "SOME_API_KEY") == KEY
    assert read_key(found) == KEY


def test_the_first_key_that_is_set_is_used(monkeypatch: Any) -> None:
    monkeypatch.setenv("EMPTY_API_KEY", "\n")
    monkeypatch.setenv("SOME_API_KEY", KEY)
    monkeypatch.delenv("NO_API_KEY", raising=False)
    assert read_key("given", "SOME_API_KEY") == "given"
    assert read_key(" ", "NO_API_KEY", "EMPTY_API_KEY", "SOME_API_KEY") == KEY
    assert read_key(None, "NO_API_KEY", "EMPTY_API_KEY") is None


def test_a_key_that_is_not_text_is_left_as_it_is() -> None:
    def fetched() -> str:
        return KEY

    assert read_key(fetched) is fetched
    assert read_key(True) is True


def module(name: str, **contents: Any) -> ModuleType:
    made = ModuleType(name)
    vars(made).update(contents)
    return made


@pytest.mark.parametrize(
    ("provider", "settings", "variable", "sdk", "client", "keyword"),
    [
        (AnthropicProvider, {}, "ANTHROPIC_API_KEY", "anthropic", "Anthropic", "api_key"),
        (OpenAIProvider, {}, "OPENAI_API_KEY", "openai", "OpenAI", "api_key"),
        (GroqProvider, {"model": "m"}, "GROQ_API_KEY", "openai", "OpenAI", "api_key"),
        (TogetherProvider, {"model": "m"}, "TOGETHER_API_KEY", "openai", "OpenAI", "api_key"),
        (OpenRouterProvider, {"model": "m"}, "OPENROUTER_API_KEY", "openai", "OpenAI", "api_key"),
        (
            AzureOpenAIProvider,
            {"model": "m"},
            "AZURE_OPENAI_API_KEY",
            "openai",
            "AzureOpenAI",
            "api_key",
        ),
        (GeminiProvider, {}, "GEMINI_API_KEY", "google.genai", "Client", "api_key"),
        (GeminiProvider, {}, "GOOGLE_API_KEY", "google.genai", "Client", "api_key"),
        (MistralProvider, {}, "MISTRAL_API_KEY", "mistralai.client", "Mistral", "api_key"),
        (CohereProvider, {}, "COHERE_API_KEY", "cohere", "ClientV2", "api_key"),
        (CohereProvider, {}, "CO_API_KEY", "cohere", "ClientV2", "api_key"),
        (
            HuggingFaceProvider,
            {"model": "m"},
            "HF_TOKEN",
            "huggingface_hub",
            "InferenceClient",
            "token",
        ),
        (
            HuggingFaceProvider,
            {"model": "m"},
            "HUGGINGFACEHUB_API_TOKEN",
            "huggingface_hub",
            "InferenceClient",
            "token",
        ),
    ],
)
def test_every_provider_gives_its_sdk_the_key_alone(
    monkeypatch: Any,
    provider: type[ModelProvider],
    settings: dict[str, Any],
    variable: str,
    sdk: str,
    client: str,
    keyword: str,
) -> None:
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "COHERE_API_KEY", "CO_API_KEY", "HF_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    built: list[Any] = []

    def build(**given: Any) -> Any:
        built.append(given[keyword])
        return SimpleNamespace(**given)

    stand_in = module(sdk, **{client: build})
    monkeypatch.setitem(sys.modules, sdk, stand_in)
    if sdk == "google.genai":
        monkeypatch.setitem(sys.modules, "google", module("google", genai=stand_in))

    monkeypatch.setenv(variable, f"{KEY}\n")
    LLMJudge(provider(**settings)).check_ready()
    monkeypatch.delenv(variable)
    LLMJudge(provider(api_key=f"{KEY}\r\n", **settings)).check_ready()
    assert built == [KEY, KEY]


# -- an error that quotes a header is replaced ---------------------------------------


def refusal() -> Exception:
    """What http.client says of a header with a line break in it. Nothing is sent."""
    try:
        http.client.HTTPConnection("127.0.0.1", 9).request(
            "POST", "/", headers={"Authorization": f"Bearer {KEY}\n"}
        )
    except ValueError as exc:
        return exc
    raise AssertionError("the header was not refused")


def test_the_refusal_of_each_http_client_is_recognised() -> None:
    assert KEY in str(refusal())
    assert refused_header(refusal()) is not None

    h11 = pytest.importorskip("h11")  # what httpx, and so most of the SDKs, use
    with pytest.raises(h11.LocalProtocolError) as caught:
        h11.Request(method="POST", target="/", headers=[("authorization", f"Bearer {KEY}\n")])
    assert KEY in str(caught.value)
    assert refused_header(caught.value) is not None

    requests = pytest.importorskip("requests")
    for value in (f"Bearer {KEY}\n", f" {KEY}", f"Bearer {KEY}\n".encode()):
        with pytest.raises(requests.exceptions.InvalidHeader) as refused:
            requests.Request("POST", "http://x", headers={"Authorization": value}).prepare()
        assert KEY in str(refused.value)
        assert refused_header(refused.value) is not None


@pytest.mark.parametrize(
    "text",
    [
        "Connection error.",
        "401 Unauthorized: invalid API key",
        "Invalid value for the anthropic-beta header",
        "row 3 has an invalid header; value 7 was expected",
    ],
)
def test_another_error_is_not_taken_for_one(text: str) -> None:
    assert refused_header(ValueError(text)) is None


def shown(exc: BaseException) -> str:
    """Everything that a report, a log or a traceback would show of ``exc``."""
    return f"{exc} {exc!r} {''.join(traceback.format_exception(exc))}"


def raises(*args: Any, **kwargs: Any) -> Any:
    """As the Cohere, Mistral and Hugging Face SDKs do: the client's own error comes out."""
    raise refusal()


def raises_wrapped(*args: Any, **kwargs: Any) -> Any:
    """As the OpenAI SDK does: its own error says nothing, and the cause quotes the header."""
    raise ConnectionError("Connection error.") from refusal()


async def araises_wrapped(*args: Any, **kwargs: Any) -> Any:
    raises_wrapped()


def openai_client(create: Any) -> Any:
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


CALLS = {
    "complete": lambda p: p.complete("hi"),
    "complete_json": lambda p: p.complete_json("hi", {"type": "object"}),
    "respond": lambda p: p.respond([Message.user("hi")]),
    "acomplete": lambda p: asyncio.run(p.acomplete("hi")),
    "arespond": lambda p: asyncio.run(p.arespond([Message.user("hi")])),
}


@pytest.mark.parametrize("call", CALLS)
def test_no_call_of_a_provider_shows_the_header(call: str) -> None:
    provider = OpenAIProvider(
        "m", client=openai_client(raises_wrapped), async_client=openai_client(araises_wrapped)
    )
    with pytest.raises(ValueError, match="The request was not sent") as caught:
        CALLS[call](provider)
    assert KEY not in shown(caught.value)
    assert caught.value.__cause__ is None and caught.value.__context__ is None


@pytest.mark.parametrize("call", CALLS)
def test_any_other_error_of_a_provider_comes_out_as_it_is(call: str) -> None:
    error = ConnectionError("Connection error.")

    def fails(*args: Any, **kwargs: Any) -> Any:
        raise error

    async def afails(*args: Any, **kwargs: Any) -> Any:
        raise error

    provider = OpenAIProvider("m", client=openai_client(fails), async_client=openai_client(afails))
    with pytest.raises(ConnectionError) as caught:
        CALLS[call](provider)
    assert caught.value is error


# -- an evaluation --------------------------------------------------------------------


ROWS = GoldenDataset([Example("q1", "a"), Example("q2", "a")])


BAD_JUDGES = [raises, raises_wrapped, CallableProvider(raises), CallableProvider(raises_wrapped)]


@pytest.mark.parametrize("complete", BAD_JUDGES)
def test_a_judge_whose_key_cannot_be_sent_says_so(complete: Any, caplog: Any) -> None:
    """An error verdict, which it used to return, reads as a low grade."""
    with caplog.at_level(logging.DEBUG), pytest.raises(ValueError) as caught:
        LLMJudge(complete).score("q", "a")
    assert "The request was not sent" in str(caught.value)
    assert KEY not in shown(caught.value) + caplog.text


@pytest.mark.parametrize("complete", BAD_JUDGES)
def test_a_judge_whose_key_cannot_be_sent_stops_the_evaluation(complete: Any, caplog: Any) -> None:
    answered: list[str] = []
    harness = EvaluationHarness([LLMJudge(complete).as_metric()])
    with caplog.at_level(logging.DEBUG), pytest.raises(FatalEvaluationError) as caught:
        harness.evaluate(lambda q: answered.append(q) or "a", ROWS)
    assert "The request was not sent" in str(caught.value)
    assert KEY not in shown(caught.value) + caplog.text
    assert answered == ["q1"]


def test_so_does_a_metric_of_your_own(caplog: Any) -> None:
    harness = EvaluationHarness([Metric(name="mine", fn=raises_wrapped)])
    with caplog.at_level(logging.DEBUG), pytest.raises(FatalEvaluationError) as caught:
        harness.evaluate(lambda q: "a", ROWS)
    assert KEY not in shown(caught.value) + caplog.text


@pytest.mark.parametrize("asynchronous", [False, True])
def test_a_report_does_not_show_the_header_of_an_agents_request(
    asynchronous: bool, caplog: Any
) -> None:
    async def aagent(question: str) -> str:
        return raises()

    harness = EvaluationHarness([exact_match()])
    with caplog.at_level(logging.DEBUG):
        if asynchronous:
            report = asyncio.run(harness.aevaluate(aagent, ROWS))
        else:
            report = harness.evaluate(raises, ROWS)
    assert [row.error.startswith("The request was not sent") for row in report.results] == [
        True
    ] * 2
    written = to_json(report) + to_junit(report)
    assert "The request was not sent" in written
    assert KEY not in written + caplog.text + repr(report)
