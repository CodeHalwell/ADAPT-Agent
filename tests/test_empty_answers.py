"""An agent that gives no answer is graded as one, not on what its tools were asked and returned.

``{"output": "", "tool_calls": [...]}`` used to count as unreadable and was graded whole. The
result of a search often holds the expected words, so the agent scored without saying anything.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import pytest

from adapt_agent.adapters._governed import GovernedEnvelope
from adapt_agent.evaluation import evaluate_agent, extract_output_text, register_extractor
from adapt_agent.optimization import extractors
from adapt_agent.optimization.extractors import extract_output_payload

FOUND = [{"name": "search", "arguments": {"q": "France"}, "result": "The capital is Paris."}]
CALL = {
    "id": "1",
    "type": "function",
    "function": {"name": "search", "arguments": '{"q": "Paris"}'},
}
USE = {"type": "tool_use", "id": "1", "name": "search", "input": {"q": "Paris"}}


@dataclass
class Result:
    output: Any
    tool_calls: list[Any] = field(default_factory=lambda: list(FOUND))


@dataclass
class Message:
    """A declared model, as every SDK's message is."""

    content: Any
    role: str = "assistant"
    tool_calls: Any = None
    refusal: str | None = None
    audio: Any = None


class PausedRun:
    """An OpenAI Agents ``RunResult`` that waits for an approval."""

    final_output = None

    def __str__(self) -> str:
        return "RunResult: 0 new items"


def score(result: object, expected: str = "Paris") -> float:
    rows = [{"input": "Capital of France?", "expected": expected}]
    return evaluate_agent(lambda _: result, rows, metrics="contains").score


@pytest.mark.parametrize(
    "result",
    [
        {"output": "", "tool_calls": FOUND},
        {"output": None, "tool_calls": FOUND},
        {"answer": "", "tool_calls": FOUND, "model": "Paris-1"},
        {"tool_calls": FOUND, "steps": 2},
        {"output": "", "error": "Paris timed out"},
        {"final_output": None, "log": ["Paris"]},
        {"response": ""},
        GovernedEnvelope(result=""),
        Result(""),
        Result(None),
        SimpleNamespace(output="", tool_calls=FOUND),
        SimpleNamespace(output="", log="Paris"),
        {"role": "assistant", "content": None, "tool_calls": [CALL]},
        {"role": "assistant", "tool_calls": [CALL]},
        {"role": "assistant", "content": [USE]},
        {"role": "model", "parts": [{"function_call": {"name": "search", "args": {"q": "Paris"}}}]},
        Message(None, tool_calls=[CALL]),
        Message([USE]),
        Message([SimpleNamespace(**USE)]),
        SimpleNamespace(parts=[SimpleNamespace(function_call="Paris", text=None)]),
        SimpleNamespace(text="", messages=[SimpleNamespace(text="", contents=["Paris"])]),
        SimpleNamespace(output=None, all_messages=lambda: ["Paris"]),
        PausedRun(),
    ],
)
def test_no_answer_is_graded_as_none(result: object) -> None:
    assert extract_output_text(result) == ""
    assert score(result) == 0.0


def test_a_governed_run_with_metadata_beside_no_answer() -> None:
    envelope = GovernedEnvelope(result="")
    envelope["updates"] = ["Searching for Paris"]
    assert extract_output_text(envelope) == ""


@pytest.mark.parametrize(
    "make", [Result, lambda text: SimpleNamespace(output=text, tool_calls=FOUND)]
)
def test_what_a_tool_returned_is_not_what_the_agent_said(make: Any) -> None:
    assert [score(make("London")), score(make("Paris"))] == [0.0, 1.0]
    rows = [{"input": "Capital of France?", "expected_tools": ["search"]}]
    assert evaluate_agent(lambda _: make("London"), rows, metrics="tool_called").score == 1.0


def test_an_earlier_turn_is_no_answer_when_the_last_only_calls_a_tool() -> None:
    """``model_dump(exclude_none=True)`` drops the empty ``content`` of such a message."""
    started = {"role": "assistant", "content": "I will look up Paris.", "tool_calls": [CALL]}
    found = {"role": "tool", "content": "Paris", "tool_call_id": "1"}
    assert extract_output_text([started, found, {"role": "assistant", "tool_calls": [CALL]}]) == ""


@pytest.mark.parametrize(
    "record",
    [
        {"text": "", "label": "spam"},
        {"answer": None, "lane": "NOS"},
        {"lane": "NOS", "tool_calls": []},
        {},
        SimpleNamespace(label="spam"),
    ],
    ids=str,
)
def test_a_record_is_still_handed_back_whole(record: Any) -> None:
    assert extract_output_text(record) is record


@pytest.mark.parametrize(
    "message",
    [
        Message(None, refusal="I cannot say"),
        Message(None, audio={"transcript": "I cannot say"}),
        vars(Message(None, refusal="I cannot say")),
    ],
)
def test_a_refusal_or_a_spoken_answer_is_not_lost(message: Any) -> None:
    assert "I cannot say" in str(extract_output_text(message))


@pytest.mark.parametrize(
    "result", [Result("London"), Message(None, tool_calls=[CALL]), {"output": "", "tool_calls": []}]
)
def test_a_structured_check_still_gets_the_whole_result(result: Any) -> None:
    whole = extract_output_payload(result)
    assert whole == (result if isinstance(result, dict) else vars(result))


def test_an_extractor_of_your_own_comes_first(monkeypatch: pytest.MonkeyPatch) -> None:
    """An agent may answer through a tool call, which only its author can know."""
    monkeypatch.setattr(extractors, "_CUSTOM_EXTRACTORS", [])
    register_extractor("submitted", lambda v: hasattr(v, "tool_calls"), lambda v: v.tool_calls[0])
    assert extract_output_text(Message(None, tool_calls=["Paris"])) == "Paris"
    assert extract_output_text(Result("", tool_calls=["Paris"])) == "Paris"


def openai_message(**said: Any) -> Any:
    from openai.types.chat import ChatCompletionMessage

    return ChatCompletionMessage.model_validate({"role": "assistant", "content": None, **said})


def anthropic_message(*content: Any) -> Any:
    from anthropic.types import Message as Reply

    reply = {"id": "m", "type": "message", "role": "assistant", "model": "claude"}
    usage = {"input_tokens": 1, "output_tokens": 1}
    return Reply.model_validate({**reply, "content": content, "stop_reason": None, "usage": usage})


def gemini_response(**part: Any) -> Any:
    from google.genai import types

    content = types.Content(role="model", parts=[types.Part(**part)])
    return types.GenerateContentResponse(candidates=[types.Candidate(content=content)])


@pytest.mark.parametrize(
    ("sdk", "called", "said"),
    [
        (
            "openai",
            lambda: openai_message(tool_calls=[CALL]),
            lambda: openai_message(content="Paris"),
        ),
        (
            "anthropic",
            lambda: anthropic_message(USE),
            lambda: anthropic_message({"type": "text", "text": "Paris"}, USE),
        ),
        (
            "google.genai",
            lambda: gemini_response(function_call={"name": "search", "args": {"q": "Paris"}}),
            lambda: gemini_response(text="Paris"),
        ),
    ],
)
def test_the_reply_of_a_real_sdk(sdk: str, called: Any, said: Any) -> None:
    pytest.importorskip(sdk)
    assert [extract_output_text(called()), extract_output_text(said())] == ["", "Paris"]
