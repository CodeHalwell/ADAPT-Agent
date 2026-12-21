"""Tool calling (``respond`` / ``arespond``) on Bedrock and Hugging Face.

Two kinds of test:

* SDK-free ones, which always run: the conversion between the neutral
  messages and each wire format, stop reasons, settings and tunable settings,
  against stand-in clients.
* Contract ones, against the real SDKs with no network: boto3's client under
  botocore's ``Stubber``, which validates every request and every response
  against the Converse service model, and huggingface_hub's clients on an
  in-process mock transport. Each SDK is ``importorskip``-ed.
"""

from __future__ import annotations

import asyncio
import base64
import copy
import importlib
import json
import threading
from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any

import pytest

from adapt_agent.core.messages import (
    Message,
    RawBlock,
    TextBlock,
    ToolResultBlock,
    ToolSpec,
    ToolUseBlock,
)
from adapt_agent.harness import Agent, tool
from adapt_agent.optimization.providers import (
    BedrockProvider,
    HuggingFaceProvider,
    ProviderResponseError,
    get_provider,
)

LOOKUP = ToolSpec(
    "lookup",
    "Look up an order.",
    {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]},
)

#: A redacted reasoning block's content, as boto3 returns it.
REDACTED = b"\x00\x01opaque\xff"


@tool
def lookup(order_id: str) -> str:
    """Look up an order.

    Args:
        order_id: The order number.
    """
    return f"order {order_id} shipped"


# -- Bedrock: stand-in client ----------------------------------------------------------


class FakeConverse:
    """A Converse client that records each request and plays back replies."""

    def __init__(self, *replies: Any) -> None:
        self.replies = list(replies)
        self.calls: list[dict[str, Any]] = []
        self.threads: list[int] = []

    def converse(self, **kwargs: Any) -> Any:
        self.calls.append(copy.deepcopy(kwargs))
        self.threads.append(threading.get_ident())
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def _converse_reply(
    content: list[dict[str, Any]], stop: str | None = "end_turn", usage: tuple[int, int] = (9, 2)
) -> dict[str, Any]:
    reply: dict[str, Any] = {
        "output": {"message": {"role": "assistant", "content": content}},
        "usage": {"inputTokens": usage[0], "outputTokens": usage[1], "totalTokens": sum(usage)},
        "metrics": {"latencyMs": 1},
    }
    if stop is not None:
        reply["stopReason"] = stop
    return reply


#: A Claude turn with thinking on: signed reasoning, a redacted block, text, a call.
BEDROCK_TOOL_TURN: list[dict[str, Any]] = [
    {"reasoningContent": {"reasoningText": {"text": "Check the order.", "signature": "sig-1"}}},
    {"reasoningContent": {"redactedContent": REDACTED}},
    {"text": "Let me look."},
    {"toolUse": {"toolUseId": "tooluse_1", "name": "lookup", "input": {"order_id": "7"}}},
]


def _bedrock(*replies: Any, model: str = "global.anthropic.claude-opus-5-5", **kw: Any) -> Any:
    fake = FakeConverse(*replies)
    return BedrockProvider(model, client=fake, **kw), fake


def test_both_providers_have_tool_calling() -> None:
    assert BedrockProvider(client=FakeConverse()).supports_tools
    assert get_provider("bedrock", client=FakeConverse()).supports_tools
    assert HuggingFaceProvider("org/model", client=object()).supports_tools
    assert get_provider("huggingface", model="org/model", client=object()).supports_tools


def test_bedrock_round_trips_a_tool_call_and_its_reasoning() -> None:
    provider, fake = _bedrock(
        _converse_reply(copy.deepcopy(BEDROCK_TOOL_TURN), "tool_use"),
        _converse_reply([{"text": "It shipped."}]),
    )
    first = provider.respond([Message.user("Where is order 7?")], tools=[LOOKUP], system="Help.")
    assert first.stop_reason == "tool_use" and first.provider == "bedrock"
    assert first.text == "Let me look."
    (call,) = first.tool_calls
    assert (call.id, call.name, dict(call.arguments)) == ("tooluse_1", "lookup", {"order_id": "7"})
    redacted = first.content[1]
    assert isinstance(redacted, RawBlock) and redacted.provider == "bedrock"
    # Stored as base64 text, so the transcript stays JSON.
    assert redacted.payload == {
        "reasoningContent": {"redactedContent": base64.b64encode(REDACTED).decode()}
    }
    assert (first.usage.input_tokens, first.usage.output_tokens) == (9, 2)
    sent = fake.calls[0]
    assert sent["modelId"] == "global.anthropic.claude-opus-5-5"
    assert sent["system"] == [{"text": "Help."}]
    assert sent["messages"] == [{"role": "user", "content": [{"text": "Where is order 7?"}]}]
    assert sent["toolConfig"] == {
        "tools": [
            {
                "toolSpec": {
                    "name": "lookup",
                    "description": "Look up an order.",
                    "inputSchema": {"json": dict(LOOKUP.input_schema)},
                }
            }
        ]
    }
    # Current Claude models refuse sampling parameters, so none are sent.
    assert sent["inferenceConfig"] == {"maxTokens": provider.max_tokens}

    # The history goes through JSON, as a saved session does.
    turn = Message.from_dict(json.loads(json.dumps(first.to_message().to_dict())))
    second = provider.respond(
        [
            Message.user("Where is order 7?"),
            turn,
            Message("user", (ToolResultBlock("tooluse_1", "shipped"),)),
        ],
        tools=[LOOKUP],
    )
    assert second.text == "It shipped." and second.stop_reason == "end_turn"
    _, assistant, results = fake.calls[1]["messages"]
    # Every block goes back exactly as it arrived, the redacted bytes included.
    assert assistant == {"role": "assistant", "content": BEDROCK_TOOL_TURN}
    assert results == {
        "role": "user",
        "content": [{"toolResult": {"toolUseId": "tooluse_1", "content": [{"text": "shipped"}]}}],
    }
    assert provider.usage.calls == 2


def test_bedrock_rebuilds_another_providers_turn_and_drops_its_raw_blocks() -> None:
    anthropic_turn = Message(
        "assistant",
        (
            RawBlock("anthropic", {"type": "thinking", "thinking": "", "signature": "x"}),
            TextBlock("Let me look.", raw={"type": "text", "text": "Let me look."}),
            ToolUseBlock("toolu_1", "lookup", {"order_id": "1"}, raw={"type": "tool_use"}),
        ),
        provider="anthropic",
    )
    history = [
        Message.user("q"),
        anthropic_turn,
        Message("user", (ToolResultBlock("toolu_1", "Tool 'lookup' failed: boom", True),)),
    ]
    provider, fake = _bedrock(_converse_reply([{"text": "ok"}]))
    provider.respond(history, tools=[LOOKUP])
    _, assistant, results = fake.calls[0]["messages"]
    assert assistant == {
        "role": "assistant",
        "content": [
            {"text": "Let me look."},
            {"toolUse": {"toolUseId": "toolu_1", "name": "lookup", "input": {"order_id": "1"}}},
        ],
    }
    # Claude takes a result's status...
    assert results["content"][0]["toolResult"]["status"] == "error"

    # ...a model Bedrock does not document it for is not sent one.
    provider, fake = _bedrock(_converse_reply([{"text": "ok"}]), model="meta.llama4-maverick")
    provider.respond(history, tools=[LOOKUP])
    result = fake.calls[0]["messages"][2]["content"][0]["toolResult"]
    assert "status" not in result and result["content"] == [{"text": "Tool 'lookup' failed: boom"}]


def test_bedrock_joins_neighbouring_messages_with_the_same_role() -> None:
    provider, fake = _bedrock(_converse_reply([{"text": "ok"}]))
    only_foreign = Message("assistant", (RawBlock("gemini", {"thought": True}),), "gemini")
    provider.respond(
        [Message.user("a"), Message.user("b"), only_foreign, Message.user("c")], tools=[LOOKUP]
    )
    assert fake.calls[0]["messages"] == [
        {"role": "user", "content": [{"text": "a"}, {"text": "b"}, {"text": "c"}]}
    ]


@pytest.mark.parametrize(
    ("stop", "expected"),
    [
        ("end_turn", "end_turn"),
        ("tool_use", "tool_use"),
        ("max_tokens", "max_tokens"),
        ("stop_sequence", "stop_sequence"),
        ("model_context_window_exceeded", "context_window_exceeded"),
        ("content_filtered", "refusal"),
        ("guardrail_intervened", "refusal"),
        (None, "end_turn"),
    ],
)
def test_bedrock_stop_reasons(stop: str | None, expected: str) -> None:
    provider, _ = _bedrock(_converse_reply([{"text": "partial"}], stop))
    response = provider.respond([Message.user("q")])
    assert response.stop_reason == expected and response.text == "partial"


@pytest.mark.parametrize("stop", ["malformed_model_output", "malformed_tool_use", "new_reason"])
def test_a_bedrock_turn_that_went_wrong_raises(stop: str) -> None:
    provider, _ = _bedrock(_converse_reply([{"text": "half"}], stop))
    with pytest.raises(ProviderResponseError) as raised:
        provider.respond([Message.user("q")])
    assert raised.value.stop_reason == stop and raised.value.partial_text == "half"
    # The call was billed all the same: the error carries what it reported.
    usage = raised.value.usage
    assert usage is not None and (usage.input_tokens, usage.output_tokens) == (9, 2)


def test_a_bedrock_server_tool_call_is_kept_and_never_run() -> None:
    server_call = {
        "toolUse": {"toolUseId": "s1", "name": "web", "input": {}, "type": "server_tool_use"}
    }
    provider, _ = _bedrock(_converse_reply([server_call, {"text": "Found it."}]))
    response = provider.respond([Message.user("q")], tools=[LOOKUP])
    assert response.tool_calls == ()
    assert response.content[0] == RawBlock("bedrock", server_call)


def test_bedrock_settings_reach_the_request() -> None:
    provider, fake = _bedrock(_converse_reply([{"text": "ok"}]), model="amazon.nova-pro-v1:0")
    provider.respond(
        [Message.user("q")],
        model="amazon.nova-premier-v1:0",
        max_tokens=50,
        temperature=0.3,
        top_p=0.9,
        effort="high",
        inferenceConfig={"stopSequences": ["END"], "maxTokens": 10},
        outputConfig={"textFormat": {"type": "json_schema"}},
        additionalModelRequestFields={"top_k": 5},
    )
    sent = fake.calls[0]
    assert sent["modelId"] == "amazon.nova-premier-v1:0"
    assert sent["inferenceConfig"] == {
        "stopSequences": ["END"],
        "maxTokens": 50,
        "temperature": 0.3,
        "topP": 0.9,
    }
    assert sent["outputConfig"] == {"textFormat": {"type": "json_schema"}, "effort": "high"}
    assert sent["additionalModelRequestFields"] == {"top_k": 5}
    assert "toolConfig" not in sent and "system" not in sent

    # A given maxTokens stands when max_tokens is not set.
    fake.replies.append(_converse_reply([{"text": "ok"}]))
    provider.respond([Message.user("q")], inferenceConfig={"maxTokens": 10})
    assert fake.calls[1]["inferenceConfig"]["maxTokens"] == 10


@pytest.mark.parametrize("field", ["modelId", "toolConfig"])
def test_bedrock_refuses_settings_that_would_replace_its_own_fields(field: str) -> None:
    provider, fake = _bedrock()
    with pytest.raises(ValueError, match=field):
        provider.respond([Message.user("q")], **{field: []})
    assert fake.calls == []


def test_a_bedrock_tool_without_a_description_sends_none() -> None:
    provider, fake = _bedrock(_converse_reply([{"text": "ok"}]))
    bare = ToolSpec("ping", "", {"type": "object", "properties": {}}, strict=True)
    provider.respond([Message.user("q")], tools=[bare])
    assert fake.calls[0]["toolConfig"]["tools"] == [
        {
            "toolSpec": {
                "name": "ping",
                "inputSchema": {"json": {"type": "object", "properties": {}}},
                "strict": True,
            }
        }
    ]


def test_bedrock_rejected_sampling_is_dropped_and_remembered() -> None:
    rejected = RuntimeError("ValidationException: 400 temperature is not supported by this model")
    provider, fake = _bedrock(
        rejected,
        _converse_reply([{"text": "ok"}]),
        _converse_reply([{"text": "ok"}]),
        model="amazon.nova-pro-v1:0",
        temperature=0.5,
    )
    assert [s.name for s in provider.tunable_settings()] == ["temperature"]
    provider.respond([Message.user("q")], inferenceConfig={"stopSequences": ["END"]})
    first, retry = fake.calls
    assert first["inferenceConfig"]["temperature"] == 0.5
    assert retry["inferenceConfig"] == {"stopSequences": ["END"], "maxTokens": provider.max_tokens}
    provider.respond([Message.user("q")])
    assert "temperature" not in fake.calls[2]["inferenceConfig"]
    assert provider.tunable_settings() == []


def test_bedrock_errors_other_than_sampling_propagate() -> None:
    provider, fake = _bedrock(
        RuntimeError("400 temperature?"), model="global.anthropic.claude-opus-5-5"
    )
    # Nothing to strip (the model takes no sampling), so the error is not retried.
    with pytest.raises(RuntimeError):
        provider.respond([Message.user("q")])
    assert len(fake.calls) == 1


def test_bedrock_arespond_runs_on_a_worker_thread() -> None:
    provider, fake = _bedrock(_converse_reply([{"text": "ok"}]))
    response = asyncio.run(provider.arespond([Message.user("q")], tools=[LOOKUP]))
    assert response.text == "ok"
    assert fake.threads[0] != threading.get_ident()


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("global.anthropic.claude-opus-5-5", ("effort", ("low", "medium", "high"))),
        ("us.anthropic.claude-opus-4-5-20251101-v1:0", ("effort", ("low", "medium", "high"))),
        ("anthropic.claude-3-5-sonnet-20240620-v1:0", ("temperature", None)),
        ("amazon.nova-pro-v1:0", ("temperature", None)),
        ("meta.llama4-maverick-17b-instruct-v1:0", ("temperature", None)),
    ],
)
def test_bedrock_tunable_settings_follow_the_model(model: str, expected: tuple[Any, Any]) -> None:
    (setting,) = BedrockProvider(model, client=FakeConverse()).tunable_settings()
    assert (setting.name, setting.candidates) == expected
    if setting.name == "temperature":
        assert setting.bounds == (0.0, 1.0)


def test_a_bedrock_provider_drives_an_agent() -> None:
    provider, fake = _bedrock(
        _converse_reply(copy.deepcopy(BEDROCK_TOOL_TURN), "tool_use"),
        _converse_reply([{"text": "Order 7 shipped."}]),
    )
    result = Agent(model=provider, tools=[lookup]).run("Where is order 7?")
    assert result.output == "Order 7 shipped." and result.stop_reason == "end_turn"
    assert result.trajectory.tool_names == ["lookup"]
    answer = fake.calls[1]["messages"][2]["content"][0]["toolResult"]
    assert answer == {"toolUseId": "tooluse_1", "content": [{"text": "order 7 shipped"}]}


# -- Hugging Face: stand-in clients ------------------------------------------------------


def _hf_reply(
    content: str | None = None,
    calls: Sequence[tuple[Any, str, Any]] = (),
    finish: str | None = "stop",
    model: str = "org/model",
) -> Any:
    tool_calls = [
        SimpleNamespace(id=call_id, type="function", function=SimpleNamespace(name=n, arguments=a))
        for call_id, n, a in calls
    ]
    message = SimpleNamespace(role="assistant", content=content, tool_calls=tool_calls or None)
    return SimpleNamespace(
        model=model,
        choices=[SimpleNamespace(index=0, finish_reason=finish, message=message)],
        usage=SimpleNamespace(prompt_tokens=12, completion_tokens=4, total_tokens=16),
    )


class FakeChat:
    """A chat completion client: records each request, plays back replies."""

    def __init__(self, *replies: Any) -> None:
        self.replies = list(replies)
        self.calls: list[dict[str, Any]] = []
        self.threads: list[int] = []

    def chat_completion(
        self,
        messages: Any,
        *,
        model: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        tools: Any = None,
        tool_choice: Any = None,
        seed: int | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> Any:
        sent = {"messages": messages, "model": model, "max_tokens": max_tokens}
        given = {
            "temperature": temperature,
            "top_p": top_p,
            "tools": tools,
            "tool_choice": tool_choice,
            "seed": seed,
            "extra_body": extra_body,
        }
        sent.update({k: v for k, v in given.items() if v is not None})
        self.calls.append(copy.deepcopy(sent))
        self.threads.append(threading.get_ident())
        return self.replies.pop(0)


class FakeAsyncChat(FakeChat):
    async def chat_completion(self, messages: Any, **kwargs: Any) -> Any:  # type: ignore[override]
        return FakeChat.chat_completion(self, messages, **kwargs)


def test_huggingface_round_trips_a_tool_call() -> None:
    fake = FakeChat(
        # Text Generation Inference: arguments as an object, "eos_token" with a call.
        _hf_reply(None, [("0", "lookup", {"order_id": "7"})], "eos_token"),
        _hf_reply("It shipped."),
    )
    provider = HuggingFaceProvider("org/model", client=fake, system="Help.")
    first = provider.respond([Message.user("Where is order 7?")], tools=[LOOKUP])
    assert first.stop_reason == "tool_use" and first.provider == "huggingface"
    (call,) = first.tool_calls
    assert (call.id, call.name, dict(call.arguments)) == ("0", "lookup", {"order_id": "7"})
    assert (first.usage.input_tokens, first.usage.output_tokens) == (12, 4)
    sent = fake.calls[0]
    assert sent["model"] == "org/model" and sent["tool_choice"] == "auto"
    assert sent["messages"] == [
        {"role": "system", "content": "Help."},
        {"role": "user", "content": "Where is order 7?"},
    ]
    assert sent["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "Look up an order.",
                "parameters": dict(LOOKUP.input_schema),
            },
        }
    ]
    assert sent["temperature"] == 0.0 and sent["max_tokens"] == provider.max_tokens

    second = provider.respond(
        [
            Message.user("Where is order 7?"),
            first.to_message(),
            Message("user", (ToolResultBlock("0", "shipped"),)),
        ],
        tools=[LOOKUP],
    )
    assert second.text == "It shipped." and second.stop_reason == "end_turn"
    assert fake.calls[1]["messages"][2:] == [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "0",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": '{"order_id": "7"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "0", "content": "shipped"},
    ]


def test_huggingface_sends_back_its_own_argument_text_verbatim() -> None:
    text = '{ "order_id" : "7" }'
    fake = FakeChat(_hf_reply(None, [("c1", "lookup", text)], "tool_calls"), _hf_reply("ok"))
    provider = HuggingFaceProvider("org/model", client=fake)
    first = provider.respond([Message.user("q")], tools=[LOOKUP])
    openai_turn = Message(
        "assistant", (ToolUseBlock("c2", "lookup", {"order_id": "8"}, raw=text),), "openai"
    )
    provider.respond(
        [
            Message.user("q"),
            first.to_message(),
            Message("user", (ToolResultBlock("c1", "shipped"),)),
            openai_turn,
            Message("user", (ToolResultBlock("c2", "shipped"),)),
        ],
        tools=[LOOKUP],
    )
    sent = fake.calls[1]["messages"]
    assert sent[1]["tool_calls"][0]["function"]["arguments"] == text
    # Another provider's argument text is rebuilt from the arguments the harness holds.
    assert sent[3]["tool_calls"][0]["function"]["arguments"] == '{"order_id": "8"}'


def test_huggingface_gives_a_missing_or_repeated_call_id_a_fresh_one() -> None:
    calls = [("0", "lookup", "{}"), ("0", "lookup", "{}"), ("", "lookup", "{}"), (None, "x", "{}")]
    provider = HuggingFaceProvider("org/model", client=FakeChat(_hf_reply(None, calls)))
    ids = [call.id for call in provider.respond([Message.user("q")], tools=[LOOKUP]).tool_calls]
    assert ids[0] == "0"
    assert len(set(ids)) == 4 and all(ids)


@pytest.mark.parametrize(
    ("finish", "calls", "expected"),
    [
        ("stop", [], "end_turn"),
        ("eos_token", [], "end_turn"),
        ("stop", [("c", "lookup", "{}")], "tool_use"),
        ("tool_calls", [("c", "lookup", "{}")], "tool_use"),
        ("length", [], "max_tokens"),
        ("stop_sequence", [], "stop_sequence"),
        ("content_filter", [], "refusal"),
        (None, [], "end_turn"),
        (None, [("c", "lookup", "{}")], "tool_use"),
    ],
)
def test_huggingface_finish_reasons(finish: str | None, calls: list[Any], expected: str) -> None:
    provider = HuggingFaceProvider("org/model", client=FakeChat(_hf_reply("t", calls, finish)))
    assert provider.respond([Message.user("q")]).stop_reason == expected


def test_huggingface_rejects_an_unknown_finish_reason() -> None:
    provider = HuggingFaceProvider("org/model", client=FakeChat(_hf_reply("half", [], "new")))
    with pytest.raises(ProviderResponseError) as raised:
        provider.respond([Message.user("q")])
    assert raised.value.stop_reason == "new" and raised.value.partial_text == "half"
    usage = raised.value.usage
    assert usage is not None and (usage.input_tokens, usage.output_tokens) == (12, 4)


def test_huggingface_settings_reach_the_request() -> None:
    fake = FakeChat(_hf_reply("ok"), _hf_reply("ok"))
    provider = HuggingFaceProvider("org/model", client=fake)
    provider.respond(
        [Message.user("q")],
        tools=[LOOKUP],
        model="org/other",
        max_tokens=40,
        top_p=0.5,
        seed=3,
        tool_choice="none",
        repetition_penalty=1.1,
    )
    sent = fake.calls[0]
    assert sent["model"] == "org/other" and sent["max_tokens"] == 40
    assert (sent["top_p"], sent["seed"], sent["tool_choice"]) == (0.5, 3, "none")
    # What chat_completion does not take goes in extra_body.
    assert sent["extra_body"] == {"repetition_penalty": 1.1}
    # No tools, no tool_choice.
    provider.respond([Message.user("q")])
    assert "tool_choice" not in fake.calls[1] and "tools" not in fake.calls[1]


def test_huggingface_rebuilds_another_providers_turn_and_drops_its_raw_blocks() -> None:
    fake = FakeChat(_hf_reply("ok"))
    anthropic_turn = Message(
        "assistant",
        (
            RawBlock("anthropic", {"type": "thinking", "thinking": "", "signature": "x"}),
            TextBlock("Let me look.", raw={"type": "text", "text": "Let me look."}),
            ToolUseBlock("toolu_1", "lookup", {"order_id": "1"}, raw={"type": "tool_use"}),
        ),
        provider="anthropic",
    )
    HuggingFaceProvider("org/model", client=fake).respond(
        [Message.user("q"), anthropic_turn, Message("user", (ToolResultBlock("toolu_1", "ok"),))]
    )
    assert fake.calls[0]["messages"][1] == {
        "role": "assistant",
        "content": "Let me look.",
        "tool_calls": [
            {
                "id": "toolu_1",
                "type": "function",
                "function": {"name": "lookup", "arguments": '{"order_id": "1"}'},
            }
        ],
    }


def test_huggingface_tunable_settings() -> None:
    (setting,) = HuggingFaceProvider("org/model", client=object()).tunable_settings()
    assert (setting.name, setting.bounds) == ("temperature", (0.0, 1.0))


def test_huggingface_arespond_uses_the_async_client() -> None:
    sync, async_ = FakeChat(), FakeAsyncChat(_hf_reply("ok"))
    provider = HuggingFaceProvider("org/model", client=sync, async_client=async_)
    assert asyncio.run(provider.arespond([Message.user("q")], tools=[LOOKUP])).text == "ok"
    assert sync.calls == [] and async_.calls[0]["tool_choice"] == "auto"


def test_huggingface_arespond_with_only_a_sync_client_uses_a_worker_thread() -> None:
    fake = FakeChat(_hf_reply("ok"))
    provider = HuggingFaceProvider("org/model", client=fake)
    assert asyncio.run(provider.arespond([Message.user("q")])).text == "ok"
    assert fake.threads[0] != threading.get_ident()


def test_a_huggingface_provider_drives_an_agent() -> None:
    fake = FakeChat(
        _hf_reply(None, [("0", "lookup", '{"order_id": "7"}')], "tool_calls"),
        _hf_reply("Order 7 shipped."),
    )
    result = Agent(model=HuggingFaceProvider("org/model", client=fake), tools=[lookup]).run(
        "Where is order 7?"
    )
    assert result.output == "Order 7 shipped." and result.trajectory.tool_names == ["lookup"]
    assert fake.calls[1]["messages"][-1] == {
        "role": "tool",
        "tool_call_id": "0",
        "content": "order 7 shipped",
    }


# -- Bedrock: the real boto3 client under botocore's Stubber -------------------------------


def _real_bedrock(monkeypatch: pytest.MonkeyPatch, model: str, **kw: Any) -> Any:
    pytest.importorskip("boto3")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")
    return BedrockProvider(model, region_name="us-east-1", **kw)


def test_bedrock_respond_validates_against_the_service_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("botocore")
    from botocore.stub import Stubber

    model = "global.anthropic.claude-opus-5-5"
    provider = _real_bedrock(monkeypatch, model, max_tokens=256)
    client = provider._get_client()
    tool_config = {
        "tools": [
            {
                "toolSpec": {
                    "name": "lookup",
                    "description": "Look up an order.",
                    "inputSchema": {"json": dict(LOOKUP.input_schema)},
                }
            }
        ]
    }
    question = {"role": "user", "content": [{"text": "Where is order 7?"}]}
    with Stubber(client) as stub:
        # The stubber checks both the request and the reply against botocore's
        # Converse model, so a renamed field or a wrong block shape fails here.
        stub.add_response(
            "converse",
            _converse_reply(copy.deepcopy(BEDROCK_TOOL_TURN), "tool_use"),
            {
                "modelId": model,
                "messages": [question],
                "system": [{"text": "Help."}],
                "inferenceConfig": {"maxTokens": 256},
                "toolConfig": tool_config,
                "outputConfig": {"effort": "low"},
            },
        )
        first = provider.respond(
            [Message.user("Where is order 7?")], tools=[LOOKUP], system="Help.", effort="low"
        )
        stub.add_response(
            "converse",
            _converse_reply([{"text": "It shipped."}]),
            {
                "modelId": model,
                "messages": [
                    question,
                    {"role": "assistant", "content": BEDROCK_TOOL_TURN},
                    {
                        "role": "user",
                        "content": [
                            {
                                "toolResult": {
                                    "toolUseId": "tooluse_1",
                                    "content": [{"text": "Tool 'lookup' failed: boom"}],
                                    "status": "error",
                                }
                            }
                        ],
                    },
                ],
                "inferenceConfig": {"maxTokens": 256},
                "toolConfig": tool_config,
                "additionalModelRequestFields": {"thinking": {"type": "adaptive"}},
            },
        )
        history = [
            Message.user("Where is order 7?"),
            first.to_message(),
            Message("user", (ToolResultBlock("tooluse_1", "Tool 'lookup' failed: boom", True),)),
        ]
        second = provider.respond(
            history,
            tools=[LOOKUP],
            additionalModelRequestFields={"thinking": {"type": "adaptive"}},
        )
        stub.assert_no_pending_responses()
    assert first.tool_calls[0].arguments == {"order_id": "7"}
    assert second.text == "It shipped."
    assert provider.usage.calls == 2 and provider.usage.input_tokens == 18


def test_bedrock_arespond_through_the_real_client(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("botocore")
    from botocore.stub import Stubber

    provider = _real_bedrock(monkeypatch, "amazon.nova-pro-v1:0", temperature=0.2)
    client = provider._get_client()
    with Stubber(client) as stub:
        stub.add_response(
            "converse",
            _converse_reply([{"text": "ok"}]),
            {
                "modelId": "amazon.nova-pro-v1:0",
                "messages": [{"role": "user", "content": [{"text": "q"}]}],
                "inferenceConfig": {"maxTokens": provider.max_tokens, "temperature": 0.2},
            },
        )
        response = asyncio.run(provider.arespond([Message.user("q")]))
    assert response.text == "ok" and response.stop_reason == "end_turn"


def test_bedrock_settings_are_checked_against_the_real_service_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("botocore")
    from botocore.stub import Stubber

    provider = _real_bedrock(monkeypatch, "amazon.nova-pro-v1:0")
    with Stubber(provider._get_client()):
        # Refused before any request: the stubber has no reply to give.
        with pytest.raises(ValueError, match="top_k") as raised:
            provider.respond([Message.user("q")], top_k=5)
    assert "additionalModelRequestFields" in str(raised.value)


def test_bedrock_stop_reasons_cover_botocores_list(monkeypatch: pytest.MonkeyPatch) -> None:
    from adapt_agent.optimization.providers import _BEDROCK_STOP_REASONS

    client = _real_bedrock(monkeypatch, "amazon.nova-pro-v1:0")._get_client()
    shape = client.meta.service_model.operation_model("Converse").output_shape
    raising = {"malformed_model_output", "malformed_tool_use"}
    assert set(shape.members["stopReason"].enum) == set(_BEDROCK_STOP_REASONS) | raising


# -- Hugging Face: the real clients on a mock transport ------------------------------------


@pytest.fixture
def hf_transport() -> Any:
    """Point huggingface_hub's HTTP clients at an in-process handler.

    Yields ``install(handler)``; the default clients are put back afterwards.
    """
    pytest.importorskip("huggingface_hub")
    hub_http = importlib.import_module("huggingface_hub.utils._http")
    probe = hub_http.default_client_factory()
    http = importlib.import_module(type(probe).__module__.split(".")[0])
    probe.close()

    def install(handler: Any) -> None:
        transport = http.MockTransport(handler)
        hub_http.set_client_factory(lambda: http.Client(transport=transport))
        hub_http.set_async_client_factory(lambda: http.AsyncClient(transport=transport))

    try:
        yield install, http
    finally:
        hub_http.set_client_factory(hub_http.default_client_factory)
        hub_http.set_async_client_factory(hub_http.default_async_client_factory)


def _hf_handler(http: Any, seen: list[dict[str, Any]], replies: list[dict[str, Any]]) -> Any:
    def handler(request: Any) -> Any:
        seen.append({"url": str(request.url), "body": json.loads(request.content)})
        body = {
            "id": "c",
            "created": 1,
            "model": seen[-1]["body"]["model"],
            "system_fingerprint": "f",
            "usage": {"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16},
            "choices": [{"index": 0, **replies.pop(0)}],
        }
        return http.Response(200, json=body)

    return handler


_HF_CALL = {
    "finish_reason": "tool_calls",
    "message": {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "lookup", "arguments": '{"order_id": "7"}'},
            }
        ],
    },
}
_HF_TEXT = {"finish_reason": "stop", "message": {"role": "assistant", "content": "It shipped."}}


def test_huggingface_respond_through_the_real_client(hf_transport: Any) -> None:
    install, http = hf_transport
    seen: list[dict[str, Any]] = []
    install(_hf_handler(http, seen, [copy.deepcopy(_HF_CALL), copy.deepcopy(_HF_TEXT)]))
    provider = HuggingFaceProvider("org/model", api_key="hf_test", max_tokens=64)
    first = provider.respond([Message.user("Where is order 7?")], tools=[LOOKUP], system="Help.")
    assert first.stop_reason == "tool_use" and first.tool_calls[0].id == "call_1"
    second = provider.respond(
        [
            Message.user("Where is order 7?"),
            first.to_message(),
            Message("user", (ToolResultBlock("call_1", "shipped"),)),
        ],
        tools=[LOOKUP],
        system="Help.",
        model="org/other",
    )
    assert second.text == "It shipped." and second.model == "org/other"
    assert seen[0]["url"].endswith("/v1/chat/completions")
    assert seen[0]["body"] == {
        "model": "org/model",
        "messages": [
            {"role": "system", "content": "Help."},
            {"role": "user", "content": "Where is order 7?"},
        ],
        "max_tokens": 64,
        "temperature": 0.0,
        "tool_choice": "auto",
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "lookup",
                    "description": "Look up an order.",
                    "parameters": dict(LOOKUP.input_schema),
                },
            }
        ],
        "stream": False,
    }
    # The model a request names is the one sent, not one the client was built with.
    assert seen[1]["body"]["model"] == "org/other"
    assert seen[1]["body"]["messages"][2:] == [
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": '{"order_id": "7"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "shipped"},
    ]
    assert provider.usage.calls == 2


def test_huggingface_arespond_through_the_real_async_client(hf_transport: Any) -> None:
    install, http = hf_transport
    seen: list[dict[str, Any]] = []
    install(_hf_handler(http, seen, [copy.deepcopy(_HF_CALL)]))
    provider = HuggingFaceProvider("org/model", api_key="hf_test")

    async def go() -> Any:
        try:
            return await provider.arespond([Message.user("q")], tools=[LOOKUP])
        finally:
            await provider._get_async_client().close()

    response = asyncio.run(go())
    assert type(provider._get_async_client()).__name__ == "AsyncInferenceClient"
    assert response.tool_calls[0].arguments == {"order_id": "7"}
    assert seen[0]["body"]["tool_choice"] == "auto" and seen[0]["body"]["model"] == "org/model"
