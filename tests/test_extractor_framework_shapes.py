"""Output extraction against each framework's *real* result types.

``extract_output_text`` returns the final assistant turn. That rule has to
survive every shape a framework hands back -- and must not turn a legitimate
answer into ``""`` or a list of records into a "conversation". Each section
builds the framework's own objects and is skipped when the framework is not
installed; the plain-dict sections at the end always run.
"""

from __future__ import annotations

import dataclasses
import inspect
import json

import pytest

from adapt_agent.optimization.extractors import extract_output_payload, extract_output_text

# -- plain shapes (always run) -------------------------------------------------


@pytest.mark.parametrize(
    "value",
    [
        [{"role": "user", "content": "q"}, {"role": "assistant", "content": "Paris"}],
        [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": [{"type": "text", "text": "Paris"}]},
        ],
        [
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "the capital of France..."},
                    {"type": "text", "text": "Paris"},
                ],
            }
        ],
        # Gemini: ``parts`` rather than ``content``, role ``model``.
        [
            {"role": "user", "parts": [{"text": "q"}]},
            {"role": "model", "parts": [{"text": "Paris"}]},
        ],
        [{"role": "human", "content": "q"}, {"role": "ai", "content": "Paris"}],
        [{"type": "human", "content": "q"}, {"type": "ai", "content": "Paris"}],
        # OpenAI Responses output items.
        [
            {"type": "reasoning", "summary": []},
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Paris"}],
            },
        ],
        {"role": "assistant", "content": [{"type": "text", "text": "Paris"}]},
        {"role": "model", "parts": [{"text": "hmm", "thought": True}, {"text": "Paris"}]},
    ],
)
def test_dict_conversations_yield_the_final_assistant_text(value):
    assert extract_output_text(value) == "Paris"


@pytest.mark.parametrize(
    "value",
    [
        # The run stopped on a tool call: interim text is not the answer.
        [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "let me check"},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "1"}]},
            {"role": "tool", "content": "42"},
        ],
        [
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Let me check"}],
            },
            {"type": "function_call", "name": "f", "arguments": "{}", "call_id": "c"},
        ],
        [
            {"role": "user", "content": "q"},
            {"type": "function_call", "name": "f", "arguments": "{}", "call_id": "c"},
            {"type": "function_call_output", "call_id": "c", "output": "42"},
        ],
        [{"role": "user", "content": "q"}],
    ],
)
def test_a_conversation_with_no_final_answer_is_empty(value):
    assert extract_output_text(value) == ""


@pytest.mark.parametrize(
    "records",
    [
        # A ``role`` or ``type`` field does not make a record a chat message.
        [{"name": "Ann", "role": "developer"}, {"name": "Bob", "role": "user"}],
        [{"type": "tool", "name": "hammer"}, {"type": "function", "name": "saw"}],
        [{"type": "system", "id": "s1", "status": "ok"}],
        [{"id": "1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}],
    ],
)
def test_records_with_a_role_or_type_field_are_not_a_conversation(records):
    assert extract_output_text(records) == records
    assert extract_output_payload(records) == records


def test_record_objects_with_a_role_field_are_returned_unchanged():
    @dataclasses.dataclass
    class Step:
        role: str
        text: str

    steps = [Step("user", "q"), Step("assistant", "Paris")]
    assert extract_output_text(steps) == steps


def test_an_assistant_turn_that_cannot_be_read_falls_back_to_the_scan():
    # ``content`` is a shape this module does not know; the earlier readable
    # turn is used rather than declaring the answer empty.
    value = [
        {"role": "assistant", "content": "first"},
        {"role": "assistant", "content": {"blob": 1}},
    ]
    assert extract_output_text(value) == "first"


# -- Claude Agent SDK ----------------------------------------------------------


def _claude():
    sdk = pytest.importorskip("claude_agent_sdk")

    def result(**overrides):
        fields = {
            "subtype": "success",
            "duration_ms": 1,
            "duration_api_ms": 1,
            "is_error": False,
            "num_turns": 1,
            "session_id": "s",
        }
        fields.update(overrides)
        accepted = inspect.signature(sdk.ResultMessage).parameters
        return sdk.ResultMessage(**{k: v for k, v in fields.items() if k in accepted})

    def assistant(*blocks):
        return sdk.AssistantMessage(content=list(blocks), model="m")

    return sdk, assistant, result


def test_claude_stream_with_and_without_a_result_message():
    sdk, assistant, result = _claude()
    init = sdk.SystemMessage(subtype="init", data={})
    text = sdk.TextBlock(text="Paris")
    assert extract_output_text([init, assistant(text), result(result="Paris")]) == "Paris"
    # A stream cut before its ResultMessage still has the assistant's text.
    thinking = sdk.ThinkingBlock(thinking="t", signature="s")
    assert extract_output_text([init, assistant(thinking, text)]) == "Paris"
    assert extract_output_text(assistant(text)) == "Paris"
    trailing = sdk.SystemMessage(subtype="compact_boundary", data={})
    assert extract_output_text([init, assistant(text), trailing]) == "Paris"


def test_claude_tool_round_trip_and_error_result():
    sdk, assistant, result = _claude()
    stream = [
        assistant(sdk.TextBlock(text="checking"), sdk.ToolUseBlock(id="1", name="f", input={})),
        sdk.UserMessage(content=[sdk.ToolResultBlock(tool_use_id="1", content="42")]),
        assistant(sdk.TextBlock(text="Paris")),
    ]
    assert extract_output_text(stream) == "Paris"
    failed = [
        assistant(sdk.TextBlock(text="partial")),
        result(subtype="error_max_turns", is_error=True, result=None),
    ]
    assert extract_output_text(failed) == ""
    assert extract_output_payload(failed) == ""


# -- Pydantic AI ---------------------------------------------------------------


def test_pydantic_ai_message_history():
    messages = pytest.importorskip("pydantic_ai.messages")
    request = messages.ModelRequest(parts=[messages.UserPromptPart(content="q")])
    plain = messages.ModelResponse(parts=[messages.TextPart(content="Paris")])
    assert extract_output_text([request, plain]) == "Paris"
    thought = messages.ModelResponse(
        parts=[messages.ThinkingPart(content="hmm"), messages.TextPart(content="Paris")]
    )
    assert extract_output_text([request, thought]) == "Paris"


def test_pydantic_ai_structured_output_is_read_from_the_output_tool():
    messages = pytest.importorskip("pydantic_ai.messages")
    history = [
        messages.ModelRequest(parts=[messages.UserPromptPart(content="q")]),
        messages.ModelResponse(
            parts=[
                messages.ToolCallPart(
                    tool_name="final_result", args={"city": "Paris"}, tool_call_id="1"
                )
            ]
        ),
        messages.ModelRequest(
            parts=[
                messages.ToolReturnPart(
                    tool_name="final_result", content="Final result processed.", tool_call_id="1"
                )
            ]
        ),
    ]
    assert json.loads(extract_output_text(history)) == {"city": "Paris"}
    assert extract_output_payload(history) == {"city": "Paris"}


def test_pydantic_ai_run_result(monkeypatch):
    monkeypatch.setenv("PYDANTIC_AI_NO_BANNER", "1")
    pydantic_ai = pytest.importorskip("pydantic_ai")
    test_model = pytest.importorskip("pydantic_ai.models.test")
    result = pydantic_ai.Agent(test_model.TestModel(custom_output_text="Paris")).run_sync("q")
    assert extract_output_text(result) == "Paris"
    assert extract_output_text(result.all_messages()) == "Paris"


# -- Google ADK / google-genai -------------------------------------------------


def _adk():
    events = pytest.importorskip("google.adk.events")
    types = pytest.importorskip("google.genai.types")

    def event(author, role, *parts):
        return events.Event(author=author, content=types.Content(role=role, parts=list(parts)))

    return events, types, event


def test_adk_event_streams():
    events, types, event = _adk()
    question = event("user", "user", types.Part(text="q"))
    answer = event("agent", "model", types.Part(text="Paris"))
    assert extract_output_text([question, answer]) == "Paris"
    assert extract_output_text([answer, events.Event(author="agent")]) == "Paris"
    # ``content.role`` is optional on an agent's event.
    assert (
        extract_output_text([question, event("agent", None, types.Part(text="Paris"))]) == "Paris"
    )


def test_adk_thought_parts_and_tool_endings():
    _events, types, event = _adk()
    thought = event(
        "agent", "model", types.Part(text="thinking..", thought=True), types.Part(text="Paris")
    )
    assert extract_output_text([thought]) == "Paris"
    call = types.Part(function_call=types.FunctionCall(name="f", args={}))
    response = types.Part(function_response=types.FunctionResponse(name="f", response={"r": 42}))
    stopped_on_tool = [
        event("user", "user", types.Part(text="q")),
        event("agent", "model", types.Part(text="Paris so far")),
        event("agent", "model", call),
        event("agent", "user", response),
    ]
    assert extract_output_text(stopped_on_tool) == ""


def test_genai_content_objects():
    types = pytest.importorskip("google.genai.types")
    model = types.Content(role="model", parts=[types.Part(text="Paris")])
    user = types.Content(role="user", parts=[types.Part(text="q")])
    assert extract_output_text(model) == "Paris"
    assert extract_output_text([user, model]) == "Paris"


# -- OpenAI SDK / OpenAI Agents SDK --------------------------------------------


def _responses_message(text="Paris"):
    responses = pytest.importorskip("openai.types.responses")
    return responses.ResponseOutputMessage(
        id="m",
        type="message",
        role="assistant",
        status="completed",
        content=[responses.ResponseOutputText(type="output_text", text=text, annotations=[])],
    )


def test_openai_sdk_messages_and_response_items():
    chat = pytest.importorskip("openai.types.chat")
    responses = pytest.importorskip("openai.types.responses")
    message = chat.ChatCompletionMessage(role="assistant", content="Paris")
    assert extract_output_text(message) == "Paris"
    output = _responses_message()
    assert extract_output_text([output]) == "Paris"
    call = responses.ResponseFunctionToolCall(
        type="function_call", name="f", arguments="{}", call_id="c"
    )
    assert extract_output_text([_responses_message("Let me check"), call]) == ""


def test_openai_agents_run_items_and_input_list():
    agents = pytest.importorskip("agents")
    items = pytest.importorskip("agents.items")
    message = _responses_message()
    run_item = items.MessageOutputItem(agent=agents.Agent(name="x"), raw_item=message)
    assert extract_output_text([run_item]) == "Paris"
    assert extract_output_text([{"role": "user", "content": "q"}, message.model_dump()]) == "Paris"


# -- LangChain / LangGraph -----------------------------------------------------


def test_langchain_messages_and_graph_state():
    lc = pytest.importorskip("langchain_core.messages")
    human, ai = lc.HumanMessage("q"), lc.AIMessage("Paris")
    assert extract_output_text({"messages": [human, ai]}) == "Paris"
    blocks = lc.AIMessage(content=[{"type": "text", "text": "Paris"}])
    assert extract_output_text({"messages": [human, blocks]}) == "Paris"
    assert extract_output_text(blocks) == "Paris"
    thinking = lc.AIMessage(
        content=[{"type": "thinking", "thinking": "x"}, {"type": "text", "text": "Paris"}]
    )
    assert extract_output_text([human, thinking]) == "Paris"
    with_tool_block = lc.AIMessage(
        content=[
            {"type": "text", "text": "Paris"},
            {"type": "tool_use", "id": "1", "name": "f", "input": {}},
        ]
    )
    assert extract_output_text([human, with_tool_block]) == "Paris"


def test_langchain_run_that_ends_on_a_tool_message_has_no_answer():
    lc = pytest.importorskip("langchain_core.messages")
    state = {
        "messages": [
            lc.HumanMessage("q"),
            lc.AIMessage("", tool_calls=[{"name": "f", "args": {}, "id": "1"}]),
            lc.ToolMessage("42", tool_call_id="1"),
        ]
    }
    assert extract_output_text(state) == ""


# -- CrewAI --------------------------------------------------------------------


def test_crewai_task_output():
    tasks = pytest.importorskip("crewai.tasks.task_output")
    output = tasks.TaskOutput(description="d", raw="task raw", agent="writer")
    assert extract_output_text(output) == "task raw"
