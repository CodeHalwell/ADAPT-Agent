"""Contract tests: providers against the *real* installed SDK classes, offline.

The provider unit tests use permissive fakes (``def create(**kwargs)``), which
accept any keyword and so cannot notice that an SDK release removed one. That
is exactly how an ``anthropic`` upgrade without ``temperature`` turned every
judged row into a silent zero. These tests build the real SDK client on an
in-process mock transport and check two things for each provider whose SDK is
importable:

* every keyword the provider sends binds to the SDK method's signature (and the
  request then goes through the SDK unchanged);
* every response attribute the provider reads exists on the SDK's response type.

No network is used: the transport answers in-process. Each SDK is
``importorskip``-ed, so a dev environment without it stays green.
"""

from __future__ import annotations

import asyncio
import contextlib
import importlib
import inspect
import json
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
from adapt_agent.optimization.providers import (
    ANTHROPIC_DEFAULT_MODEL,
    GEMINI_DEFAULT_MODEL,
    OPENAI_DEFAULT_MODEL,
    AnthropicProvider,
    GeminiProvider,
    GroqProvider,
    OpenAIProvider,
    OpenAIResponsesProvider,
    ProviderResponseError,
    RefusedResponseError,
    TruncatedResponseError,
    _model_rejects_sampling,
)


def _http_module(sdk: Any) -> Any:
    """The HTTP library (``httpx`` or ``httpx2``) this SDK version is built on."""
    base = next(cls for cls in sdk.DefaultHttpxClient.__mro__[1:] if cls.__name__ == "Client")
    return importlib.import_module(base.__module__.split(".")[0])


def _bind(fn: Any, kwargs: dict[str, Any]) -> None:
    """Fail unless ``kwargs`` binds to ``fn``'s real signature."""
    inspect.signature(fn).bind(**kwargs)


# -- anthropic ---------------------------------------------------------------------

#: Every current Anthropic model family, and older ones still served.
ANTHROPIC_MODELS = [
    ANTHROPIC_DEFAULT_MODEL,
    "claude-opus-5-5",
    "claude-sonnet-5-5",
    "claude-haiku-5-5",
    "claude-fable-5-2",
    "claude-opus-4-8",
    "claude-sonnet-4-6",
    "claude-haiku-4-5",
]


def _anthropic_client(sdk: Any, body: dict[str, Any], seen: list[dict[str, Any]]) -> Any:
    http = _http_module(sdk)

    def handler(request: Any) -> Any:
        sent = json.loads(request.content)
        seen.append(sent)
        message = {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": sent["model"],
            "stop_sequence": None,
            "usage": {"input_tokens": 11, "output_tokens": 7},
            **body,
        }
        return http.Response(200, json=message)

    return sdk.Anthropic(
        api_key="test",
        max_retries=0,
        http_client=http.Client(transport=http.MockTransport(handler)),
    )


@pytest.mark.parametrize("model", ANTHROPIC_MODELS)
@pytest.mark.parametrize("structured", [False, True])
def test_anthropic_request_binds_to_real_sdk(model: str, structured: bool) -> None:
    sdk = pytest.importorskip("anthropic")
    seen: list[dict[str, Any]] = []
    body = {"content": [{"type": "text", "text": '{"score": 9}'}], "stop_reason": "end_turn"}
    client = _anthropic_client(sdk, body, seen)
    provider = AnthropicProvider(model, client=client, temperature=0.3)

    create, kwargs = provider._request("hi", {"system": "rubric"})
    _bind(create, kwargs)
    if structured:
        out = provider.complete_json("hi", {"type": "object"}, system="rubric")
        assert seen[-1]["output_config"]["format"]["type"] == "json_schema"
    else:
        out = provider.complete("hi", system="rubric")
    assert out == '{"score": 9}'
    assert len(seen) == 1  # one HTTP call, no local TypeError and no retry
    accepted = inspect.signature(client.messages.create).parameters
    # A sampling key goes out only if this SDK takes it and the model allows it.
    for key in ("temperature", "top_p", "top_k"):
        expected = key == "temperature" and key in accepted and not _model_rejects_sampling(model)
        assert (key in seen[0]) == expected, key
    assert provider.last_usage is not None
    assert (provider.last_usage.input_tokens, provider.last_usage.output_tokens) == (11, 7)


def test_anthropic_response_attributes_exist_on_sdk_types() -> None:
    pytest.importorskip("anthropic")
    from anthropic.types import Message, TextBlock, Usage

    for field in ("content", "stop_reason", "stop_details", "usage"):
        assert field in Message.model_fields, field
    assert "text" in TextBlock.model_fields and "type" in TextBlock.model_fields
    assert {"input_tokens", "output_tokens"} <= set(Usage.model_fields)
    stop_reasons = str(Message.model_fields["stop_reason"].annotation)
    for reason in ("max_tokens", "refusal", "end_turn"):
        assert reason in stop_reasons


@pytest.mark.parametrize(
    ("body", "error"),
    [
        (
            {
                "content": [{"type": "thinking", "thinking": "", "signature": "s"}],
                "stop_reason": "max_tokens",
            },
            TruncatedResponseError,
        ),
        (
            {
                "content": [],
                "stop_reason": "refusal",
                "stop_details": {"type": "refusal", "category": "cyber", "explanation": "x"},
            },
            RefusedResponseError,
        ),
    ],
)
def test_anthropic_stop_reasons_through_real_sdk(body: dict[str, Any], error: type) -> None:
    sdk = pytest.importorskip("anthropic")
    provider = AnthropicProvider(client=_anthropic_client(sdk, body, []))
    with pytest.raises(error):
        provider.complete("hi")


def test_anthropic_thinking_and_text_blocks_join_only_text() -> None:
    sdk = pytest.importorskip("anthropic")
    body = {
        "content": [
            {"type": "thinking", "thinking": "secret", "signature": "s"},
            {"type": "text", "text": "answer"},
        ],
        "stop_reason": "end_turn",
    }
    assert AnthropicProvider(client=_anthropic_client(sdk, body, [])).complete("q") == "answer"


def test_anthropic_client_built_without_sdk_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    sdk = pytest.importorskip("anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    assert AnthropicProvider()._get_client().max_retries == 0
    injected = sdk.Anthropic(api_key="test")  # SDK default: 2
    assert AnthropicProvider(client=injected)._get_client().max_retries == 0
    assert AnthropicProvider(client=injected, sdk_max_retries=None)._get_client() is injected


# -- openai ------------------------------------------------------------------------


def _openai_client(sdk: Any, message: dict[str, Any], finish: str, seen: list[Any]) -> Any:
    http = _http_module(sdk)

    def handler(request: Any) -> Any:
        sent = json.loads(request.content)
        seen.append(sent)
        return http.Response(
            200,
            json={
                "id": "c",
                "object": "chat.completion",
                "created": 1,
                "model": sent["model"],
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": finish,
                        "message": {"role": "assistant", **message},
                    }
                ],
                "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
            },
        )

    return sdk.OpenAI(
        api_key="test",
        max_retries=0,
        http_client=http.Client(transport=http.MockTransport(handler)),
    )


@pytest.mark.parametrize("cls", [OpenAIProvider, GroqProvider])
@pytest.mark.parametrize("structured", [False, True])
def test_openai_request_binds_to_real_sdk(cls: type, structured: bool) -> None:
    sdk = pytest.importorskip("openai")
    seen: list[Any] = []
    client = _openai_client(sdk, {"content": "hello"}, "stop", seen)
    provider = cls("some-model", client=client) if cls is GroqProvider else cls(client=client)
    create, kwargs = provider._request("hi", {"system": "rubric"})
    _bind(create, kwargs)
    if structured and cls is OpenAIProvider:
        assert provider.complete_json("hi", {"type": "object"}) == "hello"
        assert seen[-1]["response_format"]["type"] == "json_schema"
    else:
        assert provider.complete("hi", system="rubric") == "hello"
    assert len(seen) == 1
    accepted = inspect.signature(client.chat.completions.create).parameters
    if cls is OpenAIProvider and "max_completion_tokens" in accepted:
        assert "max_completion_tokens" in seen[0] and "max_tokens" not in seen[0]
    else:
        assert "max_tokens" in seen[0]
    assert provider.last_usage is not None and provider.last_usage.output_tokens == 2


@pytest.mark.parametrize(
    ("message", "finish", "error"),
    [
        ({"content": None}, "length", TruncatedResponseError),
        ({"content": None, "refusal": "I can't help with that"}, "stop", RefusedResponseError),
        ({"content": None}, "content_filter", RefusedResponseError),
    ],
)
def test_openai_finish_reasons_through_real_sdk(
    message: dict[str, Any], finish: str, error: type
) -> None:
    sdk = pytest.importorskip("openai")
    provider = OpenAIProvider(client=_openai_client(sdk, message, finish, []))
    with pytest.raises(error):
        provider.complete("hi")


def test_openai_response_attributes_exist_on_sdk_types() -> None:
    pytest.importorskip("openai")
    from openai.types import CompletionUsage
    from openai.types.chat import ChatCompletion, ChatCompletionMessage
    from openai.types.chat.chat_completion import Choice

    assert {"choices", "usage"} <= set(ChatCompletion.model_fields)
    assert {"finish_reason", "message"} <= set(Choice.model_fields)
    assert {"content", "refusal"} <= set(ChatCompletionMessage.model_fields)
    assert {"prompt_tokens", "completion_tokens"} <= set(CompletionUsage.model_fields)
    finish = str(Choice.model_fields["finish_reason"].annotation)
    assert "length" in finish and "content_filter" in finish


def test_openai_client_built_without_sdk_retries() -> None:
    sdk = pytest.importorskip("openai")
    assert OpenAIProvider(api_key="test")._get_client().max_retries == 0
    assert OpenAIProvider(client=sdk.OpenAI(api_key="test"))._get_client().max_retries == 0


def test_default_openai_model_is_known_to_the_sdk() -> None:
    pytest.importorskip("openai")
    chat_model = pytest.importorskip("openai.types.shared.chat_model")
    if OPENAI_DEFAULT_MODEL not in str(chat_model.ChatModel):
        pytest.skip("installed openai SDK predates the default model")
    assert OPENAI_DEFAULT_MODEL in str(chat_model.ChatModel)


# -- google-genai ------------------------------------------------------------------


def _gemini_fake(types: Any, response: Any) -> Any:
    """A client whose ``generate_content`` validates config like the real SDK."""

    class Models:
        last: dict[str, Any] = {}

        def generate_content(self, *, model: str, contents: Any, config: Any = None) -> Any:
            types.GenerateContentConfig.model_validate(config)
            Models.last = {"model": model, "contents": contents, "config": config}
            return response

    class Client:
        models = Models()

    return Client()


@pytest.mark.parametrize("structured", [False, True])
def test_gemini_request_binds_to_real_sdk(structured: bool) -> None:
    genai = pytest.importorskip("google.genai")
    from google.genai import types

    real = genai.Client(api_key="test").models.generate_content
    response = types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                finish_reason="STOP",
                content=types.Content(role="model", parts=[types.Part(text="ok")]),
            )
        ],
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=4, candidates_token_count=1
        ),
    )
    client = _gemini_fake(types, response)
    provider = GeminiProvider(client=client)
    if structured:
        assert provider.complete_json("data", {"type": "object"}, system="rubric") == "ok"
    else:
        assert provider.complete("data", system="rubric") == "ok"
    sent = client.models.last
    _bind(real, {"model": sent["model"], "contents": sent["contents"], "config": sent["config"]})
    assert sent["model"] == GEMINI_DEFAULT_MODEL
    assert sent["contents"] == "data"  # rubric NOT concatenated into the data
    assert sent["config"]["system_instruction"] == "rubric"
    assert provider.last_usage is not None and provider.last_usage.input_tokens == 4


def test_gemini_max_tokens_is_truncation() -> None:
    pytest.importorskip("google.genai")
    from google.genai import types

    response = types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                finish_reason="MAX_TOKENS", content=types.Content(role="model", parts=[])
            )
        ]
    )
    with pytest.raises(TruncatedResponseError):
        GeminiProvider(client=_gemini_fake(types, response)).complete("q")


def test_gemini_response_attributes_exist_on_sdk_types() -> None:
    pytest.importorskip("google.genai")
    from google.genai import types

    assert {"candidates", "prompt_feedback", "usage_metadata"} <= set(
        types.GenerateContentResponse.model_fields
    )
    assert "finish_reason" in types.Candidate.model_fields
    assert "block_reason" in types.GenerateContentResponsePromptFeedback.model_fields
    usage = set(types.GenerateContentResponseUsageMetadata.model_fields)
    assert {"prompt_token_count", "candidates_token_count", "thoughts_token_count"} <= usage
    assert {"MAX_TOKENS", "SAFETY"} <= set(types.FinishReason.__members__)
    config = set(types.GenerateContentConfig.model_fields)
    assert {"system_instruction", "response_mime_type", "response_json_schema"} <= config


# -- request timeouts (anthropic / openai / google-genai) ---------------------------


def test_anthropic_timeout_reaches_the_sdk_client(monkeypatch: pytest.MonkeyPatch) -> None:
    sdk = pytest.importorskip("anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    assert AnthropicProvider(timeout=12.5)._get_client().timeout == 12.5
    injected = sdk.Anthropic(api_key="test")
    assert AnthropicProvider(client=injected, timeout=7)._get_client().timeout == 7


def test_openai_timeout_reaches_the_sdk_client() -> None:
    sdk = pytest.importorskip("openai")
    assert OpenAIProvider(api_key="test", timeout=12.5)._get_client().timeout == 12.5
    injected = sdk.OpenAI(api_key="test")
    assert OpenAIProvider(client=injected, timeout=7)._get_client().timeout == 7


def test_gemini_timeout_is_sent_in_milliseconds() -> None:
    pytest.importorskip("google.genai")
    from google.genai import types

    assert "timeout" in types.HttpOptions.model_fields
    client = GeminiProvider(api_key="test", timeout=12.5)._get_client()
    assert client._api_client._http_options.timeout == 12500


# -- mistralai ---------------------------------------------------------------------


def _mistral_sdk() -> Any:
    """The module holding ``Mistral`` (``mistralai.client`` from 2.0, top level before)."""
    pytest.importorskip("mistralai")
    try:
        module = importlib.import_module("mistralai.client")
        module.Mistral  # noqa: B018
        return module
    except (ImportError, AttributeError):
        return importlib.import_module("mistralai")


def _mistral_client(sdk: Any, message: dict[str, Any], finish: str, seen: list[Any]) -> Any:
    transport_owner = inspect.signature(sdk.Mistral.__init__).parameters["client"]
    http = importlib.import_module("httpx2" if "httpx2" in str(transport_owner) else "httpx")

    def handler(request: Any) -> Any:
        sent = json.loads(request.content)
        seen.append(sent)
        return http.Response(
            200,
            json={
                "id": "c",
                "object": "chat.completion",
                "created": 1,
                "model": sent["model"],
                "choices": [{"index": 0, "finish_reason": finish, "message": message}],
                "usage": {"prompt_tokens": 9, "completion_tokens": 2, "total_tokens": 11},
            },
        )

    return sdk.Mistral(api_key="test", client=http.Client(transport=http.MockTransport(handler)))


def test_mistral_request_and_response_through_real_sdk() -> None:
    from adapt_agent.optimization.providers import MistralProvider

    sdk = _mistral_sdk()
    seen: list[Any] = []
    client = _mistral_client(sdk, {"role": "assistant", "content": "ok"}, "stop", seen)
    provider = MistralProvider(client=client, temperature=0.2, max_tokens=64)
    assert provider.complete("hi", system="rubric") == "ok"
    assert seen[0]["messages"][0] == {"role": "system", "content": "rubric"}
    assert seen[0]["max_tokens"] == 64 and seen[0]["temperature"] == 0.2
    assert provider.last_usage is not None
    assert (provider.last_usage.input_tokens, provider.last_usage.output_tokens) == (9, 2)


def test_mistral_thinking_chunks_are_not_the_answer_and_length_is_truncation() -> None:
    from adapt_agent.optimization.providers import MistralProvider

    sdk = _mistral_sdk()
    content = [
        {"type": "thinking", "thinking": [{"type": "text", "text": "private reasoning"}]},
        {"type": "text", "text": "final"},
    ]
    client = _mistral_client(sdk, {"role": "assistant", "content": content}, "stop", [])
    assert MistralProvider(client=client).complete("q") == "final"
    cut = _mistral_client(sdk, {"role": "assistant", "content": "par"}, "length", [])
    with pytest.raises(TruncatedResponseError):
        MistralProvider(client=cut).complete("q")


def test_mistral_client_is_built_with_the_sdk_constructor(monkeypatch: pytest.MonkeyPatch) -> None:
    from adapt_agent.optimization.providers import MistralProvider

    sdk = _mistral_sdk()
    monkeypatch.setenv("MISTRAL_API_KEY", "test")
    client = MistralProvider(timeout=12.5)._get_client()
    assert isinstance(client, sdk.Mistral)
    assert client.sdk_configuration.timeout_ms == 12500
    # The SDK retries only when given a retry config, so nothing stacks.
    assert not isinstance(client.sdk_configuration.retry_config, sdk.utils.RetryConfig)
    finish = str(sdk.models.ChatCompletionChoice.model_fields["finish_reason"].annotation)
    assert "length" in finish and "model_length" in finish and "error" in finish


# -- cohere ------------------------------------------------------------------------


def _cohere_client(sdk: Any, body: dict[str, Any], seen: list[Any]) -> Any:
    import httpx

    def handler(request: Any) -> Any:
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"id": "c", **body})

    return sdk.ClientV2(
        api_key="test", httpx_client=httpx.Client(transport=httpx.MockTransport(handler))
    )


def test_cohere_request_and_response_through_real_sdk() -> None:
    from adapt_agent.optimization.providers import CohereProvider

    sdk = pytest.importorskip("cohere")
    seen: list[Any] = []
    body = {
        "finish_reason": "COMPLETE",
        "message": {"role": "assistant", "content": [{"type": "text", "text": "ok"}]},
        "usage": {"tokens": {"input_tokens": 9, "output_tokens": 2}},
    }
    provider = CohereProvider(client=_cohere_client(sdk, body, seen), temperature=0.2)
    assert provider.complete("hi", system="rubric", max_tokens=64) == "ok"
    assert seen[0]["max_tokens"] == 64 and seen[0]["temperature"] == 0.2
    assert seen[0]["messages"][0] == {"role": "system", "content": "rubric"}
    assert provider.last_usage is not None
    assert (provider.last_usage.input_tokens, provider.last_usage.output_tokens) == (9, 2)

    cut = {**body, "finish_reason": "MAX_TOKENS"}
    with pytest.raises(TruncatedResponseError):
        CohereProvider(client=_cohere_client(sdk, cut, [])).complete("q")


def test_cohere_client_options_and_types() -> None:
    from adapt_agent.optimization.providers import CohereProvider

    sdk = pytest.importorskip("cohere")
    accepted = inspect.signature(sdk.ClientV2.__init__).parameters
    assert {"api_key", "timeout", "max_retries"} <= set(accepted)
    assert isinstance(CohereProvider(api_key="test", timeout=12.5)._get_client(), sdk.ClientV2)
    from cohere.v2.client import V2Client

    assert {"model", "messages", "max_tokens", "temperature"} <= set(
        inspect.signature(V2Client.chat).parameters
    )
    finish = str(sdk.types.ChatFinishReason)
    assert "MAX_TOKENS" in finish and "ERROR" in finish and "TIMEOUT" in finish
    assert {"input_tokens", "output_tokens"} <= set(sdk.types.UsageTokens.model_fields)


# -- boto3 (Bedrock Converse) ------------------------------------------------------


def _bedrock(monkeypatch: pytest.MonkeyPatch, model: str | None = None, **kw: Any) -> Any:
    from adapt_agent.optimization.providers import BEDROCK_DEFAULT_MODEL, BedrockProvider

    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")
    return BedrockProvider(model or BEDROCK_DEFAULT_MODEL, region_name="us-east-1", **kw)


def test_bedrock_request_and_response_validate_against_the_service_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("boto3")
    from botocore.stub import Stubber

    # A model that takes sampling parameters (current Claude models do not).
    provider = _bedrock(
        monkeypatch, model="amazon.nova-pro-v1:0", temperature=0.2, max_tokens=64, timeout=12.5
    )
    client = provider._get_client()
    assert client.meta.config.read_timeout == 12.5
    assert client.meta.config.retries["total_max_attempts"] == 1
    expected = {
        "modelId": provider.model,
        "messages": [{"role": "user", "content": [{"text": "hi"}]}],
        "inferenceConfig": {"maxTokens": 64, "temperature": 0.2},
        "system": [{"text": "rubric"}],
    }
    response = {
        "output": {"message": {"role": "assistant", "content": [{"text": "ok"}]}},
        "stopReason": "end_turn",
        "usage": {"inputTokens": 9, "outputTokens": 2, "totalTokens": 11},
        "metrics": {"latencyMs": 1},
    }
    # The stubber validates the request and the response against botocore's
    # Converse model, so a renamed parameter or field fails here.
    with Stubber(client) as stub:
        stub.add_response("converse", response, expected)
        assert provider.complete("hi", system="rubric") == "ok"
        stub.add_response("converse", {**response, "stopReason": "max_tokens"}, expected)
        with pytest.raises(TruncatedResponseError):
            provider.complete("hi", system="rubric")
        stub.add_response("converse", {**response, "stopReason": "content_filtered"}, expected)
        with pytest.raises(RefusedResponseError):
            provider.complete("hi", system="rubric")
    assert provider.usage.input_tokens == 27


def test_bedrock_stop_reasons_and_error_statuses_match_botocore(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("boto3")
    from botocore.exceptions import ClientError

    from adapt_agent.optimization.retry import _status_of, is_transient_error

    client = _bedrock(monkeypatch)._get_client()
    converse = client.meta.service_model.operation_model("Converse")
    handled = {
        "max_tokens",
        "model_context_window_exceeded",
        "content_filtered",
        "guardrail_intervened",
        "malformed_model_output",
        "malformed_tool_use",
    }
    normal = {"end_turn", "stop_sequence", "tool_use"}
    assert set(converse.output_shape.members["stopReason"].enum) == handled | normal

    def error(code: str, status: int) -> ClientError:
        body = {"Error": {"Code": code}, "ResponseMetadata": {"HTTPStatusCode": status}}
        return ClientError(body, "Converse")

    # ClientError keeps its status in a dict; it used to read as "no status".
    assert _status_of(error("ServiceUnavailableException", 503)) == 503
    for code, status, transient in [
        ("ThrottlingException", 429, True),
        ("ServiceUnavailableException", 503, True),
        ("ModelNotReadyException", 429, True),
        ("InternalServerException", 500, True),
        ("AccessDeniedException", 403, False),
        ("ValidationException", 400, False),
    ]:
        assert is_transient_error(error(code, status)) is transient, code


# -- huggingface_hub ---------------------------------------------------------------


def test_huggingface_request_binds_and_response_fields_exist() -> None:
    import dataclasses

    from adapt_agent.optimization.providers import HuggingFaceProvider

    hub = pytest.importorskip("huggingface_hub")
    provider = HuggingFaceProvider("org/model", api_key="test", timeout=12.5, temperature=0.2)
    client = provider._get_client()
    assert isinstance(client, hub.InferenceClient) and client.timeout == 12.5

    captured: dict[str, Any] = {}
    real = hub.InferenceClient.chat_completion

    def fake(self: Any, messages: Any, **kwargs: Any) -> Any:
        inspect.signature(real).bind(self, messages, **kwargs)
        captured.update(kwargs, messages=messages)
        return hub.ChatCompletionOutput.parse_obj_as_instance(
            {
                "id": "c",
                "created": 1,
                "model": "m",
                "system_fingerprint": "f",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": captured.get("_finish", "stop"),
                        "message": {"role": "assistant", "content": "ok"},
                    }
                ],
                "usage": {"prompt_tokens": 9, "completion_tokens": 2, "total_tokens": 11},
            }
        )

    fake.__signature__ = inspect.signature(real)  # type: ignore[attr-defined]
    client.chat_completion = fake.__get__(client)
    assert provider.complete("hi", system="rubric", max_tokens=64) == "ok"
    assert captured["max_tokens"] == 64 and captured["temperature"] == 0.2
    assert captured["messages"][0] == {"role": "system", "content": "rubric"}
    assert (provider.last_usage.input_tokens, provider.last_usage.output_tokens) == (9, 2)
    captured["_finish"] = "length"
    with pytest.raises(TruncatedResponseError):
        provider.complete("hi")
    fields = {f.name for f in dataclasses.fields(hub.ChatCompletionOutputComplete)}
    assert {"finish_reason", "message"} <= fields


# -- second pass: streaming fallback, finish reasons, credentials ---------------


def _sse(events: list[dict[str, Any]]) -> bytes:
    lines = [f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events]
    return "".join(lines).encode()


def test_anthropic_large_max_tokens_falls_back_to_the_real_streaming_api() -> None:
    """The real SDK refuses a long non-streaming request; the provider streams it."""
    sdk = pytest.importorskip("anthropic")
    http = _http_module(sdk)
    seen: list[dict[str, Any]] = []

    def handler(request: Any) -> Any:
        sent = json.loads(request.content)
        seen.append(sent)
        message = {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": sent["model"],
            "content": [],
            "stop_reason": None,
            "stop_sequence": None,
            "usage": {"input_tokens": 11, "output_tokens": 1},
        }
        events = [
            {"type": "message_start", "message": message},
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "text", "text": ""},
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": "long "},
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": "answer"},
            },
            {"type": "content_block_stop", "index": 0},
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                "usage": {"output_tokens": 9},
            },
            {"type": "message_stop"},
        ]
        return http.Response(
            200, content=_sse(events), headers={"content-type": "text/event-stream"}
        )

    client = sdk.Anthropic(
        api_key="test",
        max_retries=0,
        http_client=http.Client(transport=http.MockTransport(handler)),
    )
    with pytest.raises(ValueError, match="(?i)streaming is required"):
        client.messages.create(
            model=ANTHROPIC_DEFAULT_MODEL,
            max_tokens=64000,
            messages=[{"role": "user", "content": "q"}],
        )
    assert seen == []  # refused before anything was sent
    provider = AnthropicProvider(client=client, max_tokens=64000)
    assert provider.complete("q") == "long answer"
    assert seen[-1]["stream"] is True and seen[-1]["max_tokens"] == 64000
    assert provider.last_usage.output_tokens == 9


def test_gemini_finish_reason_allow_list_against_the_real_enum() -> None:
    """Every ``FinishReason`` the SDK defines, bar ``STOP``, is an error."""
    pytest.importorskip("google.genai")
    from google.genai import types

    for reason in types.FinishReason:
        response = types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    content=types.Content(role="model", parts=[types.Part(text="partial")]),
                    finish_reason=reason,
                )
            ]
        )
        provider = GeminiProvider(client=_gemini_fake(types, response))
        if reason.name == "STOP":
            assert provider.complete("q") == "partial"
        else:
            with pytest.raises(ProviderResponseError):
                provider.complete("q")


def test_gemini_default_model_is_named_by_the_installed_sdk() -> None:
    genai = pytest.importorskip("google.genai")
    import pathlib

    root = pathlib.Path(genai.__file__).parent
    assert any(
        GEMINI_DEFAULT_MODEL in path.read_text(encoding="utf-8", errors="ignore")
        for path in root.rglob("*.py")
    )


def test_gateway_provider_does_not_hand_the_openai_key_to_the_real_sdk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With ``api_key=None`` the real SDK would read ``OPENAI_API_KEY``."""
    sdk = pytest.importorskip("openai")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-secret")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    assert sdk.OpenAI(base_url="https://api.groq.com/openai/v1").api_key == "sk-openai-secret"
    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        GroqProvider("some-model")._get_client()
    monkeypatch.setenv("GROQ_API_KEY", "gsk-groq")
    client = GroqProvider("some-model")._get_client()
    assert client.api_key == "gsk-groq"
    assert str(client.base_url).startswith("https://api.groq.com/")


# -- tool calling: respond() / arespond() ---------------------------------------------
#
# The harness drives these. Two turns each: the model asks for a tool, then
# answers once it has the result. The second request is the one that matters:
# it must carry the first turn back exactly as the SDK expects it.

_LOOKUP = ToolSpec(
    "lookup",
    "Look up an order.",
    {
        "type": "object",
        "properties": {"order_id": {"type": "string"}},
        "required": ["order_id"],
        "additionalProperties": False,
    },
    strict=True,
)


def _turns(
    sdk: Any, replies: list[dict[str, Any]], seen: list[dict[str, Any]], *, async_: bool
) -> Any:
    """A mock transport answering each request with the next reply."""
    http = _http_module(sdk)
    queue = list(replies)

    def handler(request: Any) -> Any:
        sent = json.loads(request.content)
        seen.append(sent)
        return http.Response(200, json={"model": sent["model"], **queue.pop(0)})

    client = http.AsyncClient if async_ else http.Client
    return client(transport=http.MockTransport(handler))


def _anthropic_reply(content: list[dict[str, Any]], stop: str | None) -> dict[str, Any]:
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "stop_sequence": None,
        "usage": {"input_tokens": 11, "output_tokens": 7},
        "content": content,
        "stop_reason": stop,
    }


_ANTHROPIC_TOOL_TURN = [
    {"type": "thinking", "thinking": "", "signature": "c2ln"},
    {"type": "text", "text": "Let me look.", "citations": None},
    {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {"order_id": "1042"}},
]


def _anthropic_round_trip(provider: Any, respond: Any) -> tuple[Any, Any]:
    messages = [Message.user("where is 1042?")]
    first = respond(messages, tools=[_LOOKUP], system="be brief")
    messages += [first.to_message(), Message("user", (ToolResultBlock("toolu_1", "shipped"),))]
    second = respond(messages, tools=[_LOOKUP])
    return first, second


def _check_anthropic(first: Any, second: Any, seen: list[dict[str, Any]], model: str) -> None:
    assert first.stop_reason == "tool_use" and first.provider == "anthropic"
    (call,) = first.tool_calls
    assert (call.id, call.name, call.arguments) == ("toolu_1", "lookup", {"order_id": "1042"})
    assert first.usage is not None and first.usage.input_tokens == 11
    assert (second.stop_reason, second.text) == ("end_turn", "Shipped.")

    request = seen[0]
    assert request["system"] == "be brief"
    assert request["tools"] == [
        {
            "name": "lookup",
            "description": "Look up an order.",
            "input_schema": _LOOKUP.input_schema,
            "strict": True,
        }
    ]
    assert "tool_choice" not in request  # current models reject a forced choice
    assert "temperature" not in request and "top_p" not in request
    # The assistant turn goes back verbatim -- the thinking block and its
    # signature included -- and the result answers the call by id.
    assistant, result = seen[1]["messages"][1:]
    assert assistant == {"role": "assistant", "content": _ANTHROPIC_TOOL_TURN}
    assert result == {
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "shipped"}],
    }
    assert seen[1]["model"] == model


@pytest.mark.parametrize("model", ANTHROPIC_MODELS)
def test_anthropic_respond_round_trips_a_tool_call_through_the_real_sdk(model: str) -> None:
    sdk = pytest.importorskip("anthropic")
    seen: list[dict[str, Any]] = []
    replies = [
        _anthropic_reply(_ANTHROPIC_TOOL_TURN, "tool_use"),
        _anthropic_reply([{"type": "text", "text": "Shipped."}], "end_turn"),
    ]
    client = sdk.Anthropic(
        api_key="test", max_retries=0, http_client=_turns(sdk, replies, seen, async_=False)
    )
    provider = AnthropicProvider(model, client=client)
    kwargs, _ = provider._respond_request(
        client.messages.create, [Message.user("q")], [_LOOKUP], "s", {"effort": "high"}
    )
    _bind(client.messages.create, kwargs)
    first, second = _anthropic_round_trip(provider, provider.respond)
    _check_anthropic(first, second, seen, model)


def test_anthropic_arespond_uses_the_async_sdk_client() -> None:
    sdk = pytest.importorskip("anthropic")
    seen: list[dict[str, Any]] = []
    replies = [
        _anthropic_reply(_ANTHROPIC_TOOL_TURN, "tool_use"),
        _anthropic_reply([{"type": "text", "text": "Shipped."}], "end_turn"),
    ]
    async_client = sdk.AsyncAnthropic(
        api_key="test", max_retries=0, http_client=_turns(sdk, replies, seen, async_=True)
    )
    provider = AnthropicProvider("claude-opus-5-5", async_client=async_client)

    def respond(messages: Any, **kw: Any) -> Any:
        return asyncio.run(provider.arespond(messages, **kw))

    first, second = _anthropic_round_trip(provider, respond)
    _check_anthropic(first, second, seen, "claude-opus-5-5")


def test_anthropic_effort_and_unknown_settings_reach_the_request() -> None:
    sdk = pytest.importorskip("anthropic")
    seen: list[dict[str, Any]] = []
    replies = [_anthropic_reply([{"type": "text", "text": "ok"}], "end_turn")]
    client = sdk.Anthropic(
        api_key="test", max_retries=0, http_client=_turns(sdk, replies, seen, async_=False)
    )
    provider = AnthropicProvider("claude-opus-5-5", client=client)
    assert [s.name for s in provider.tunable_settings()] == ["effort"]
    provider.respond(
        [Message.user("q")], effort="low", max_tokens=99, model="claude-sonnet-5-5", speed="fast"
    )
    sent = seen[0]
    assert sent["output_config"] == {"effort": "low"}
    assert (sent["max_tokens"], sent["model"], sent["speed"]) == (99, "claude-sonnet-5-5", "fast")


@pytest.mark.parametrize(
    ("stop", "content", "expected"),
    [
        ("end_turn", [{"type": "text", "text": "a"}], "end_turn"),
        ("stop_sequence", [{"type": "text", "text": "a"}], "stop_sequence"),
        ("pause_turn", [{"type": "text", "text": "a"}], "pause_turn"),
        ("refusal", [], "refusal"),
        ("max_tokens", [{"type": "text", "text": "a"}], "max_tokens"),
        ("model_context_window_exceeded", [], "context_window_exceeded"),
        (None, _ANTHROPIC_TOOL_TURN, "tool_use"),
    ],
)
def test_anthropic_respond_stop_reasons(
    stop: str | None, content: list[dict[str, Any]], expected: str
) -> None:
    sdk = pytest.importorskip("anthropic")
    client = sdk.Anthropic(
        api_key="test",
        max_retries=0,
        http_client=_turns(sdk, [_anthropic_reply(content, stop)], [], async_=False),
    )
    response = AnthropicProvider("claude-opus-5-5", client=client).respond([Message.user("q")])
    # respond() reports a stop; the harness decides what it means. It never raises
    # for a truncated or refused turn the way complete() does.
    assert response.stop_reason == expected


def test_anthropic_respond_rejects_an_unknown_stop_reason() -> None:
    sdk = pytest.importorskip("anthropic")
    reply = _anthropic_reply([{"type": "text", "text": "a"}], "something_new")
    client = sdk.Anthropic(
        api_key="test", max_retries=0, http_client=_turns(sdk, [reply], [], async_=False)
    )
    with pytest.raises(ProviderResponseError, match="something_new"):
        AnthropicProvider("claude-opus-5-5", client=client).respond([Message.user("q")])


_COMPACTION_SETTINGS: dict[str, Any] = {
    "betas": ["compact-2026-01-12"],
    "context_management": {"edits": [{"type": "compact_20260112"}]},
}

#: A turn the API compacted before answering: a ``compaction`` block first,
#: and the compaction's own tokens reported apart from the top-level usage.
_COMPACTED_REPLY = {
    **_anthropic_reply(
        [
            {"type": "compaction", "content": "Earlier: order 1042 was looked up."},
            {"type": "text", "text": "Shipped."},
        ],
        "end_turn",
    ),
    "usage": {
        "input_tokens": 11,
        "output_tokens": 7,
        "iterations": [
            {
                "type": "compaction",
                "input_tokens": 1000,
                "output_tokens": 100,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 0,
            },
            {
                "type": "message",
                "input_tokens": 11,
                "output_tokens": 7,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 0,
            },
        ],
    },
}


def _recording(sdk: Any, replies: list[dict[str, Any]], seen: list[Any], *, async_: bool) -> Any:
    """Like :func:`_turns`, but records ``(url, headers, body)`` for each request."""
    http = _http_module(sdk)
    queue = list(replies)

    def handler(request: Any) -> Any:
        sent = json.loads(request.content)
        seen.append((str(request.url), dict(request.headers), sent))
        return http.Response(200, json={"model": sent["model"], **queue.pop(0)})

    client = http.AsyncClient if async_ else http.Client
    return client(transport=http.MockTransport(handler))


def _check_compaction(response: Any, seen: list[Any], provider: Any) -> None:
    _, headers, body = seen[0]
    # The beta Messages API, where compaction lives, sends the betas as a header.
    assert headers["anthropic-beta"] == "compact-2026-01-12"
    assert body["context_management"] == {"edits": [{"type": "compact_20260112"}]}
    assert "betas" not in body
    compaction, text = response.content
    assert isinstance(compaction, RawBlock) and compaction.payload == {
        "type": "compaction",
        "content": "Earlier: order 1042 was looked up.",
    }
    assert text.text == "Shipped."
    # The compaction's tokens are billed, so they count.
    assert response.usage is not None
    assert (response.usage.input_tokens, response.usage.output_tokens) == (1011, 107)
    assert provider.last_usage.input_tokens == 1011


def test_anthropic_betas_send_the_request_to_the_real_beta_api() -> None:
    sdk = pytest.importorskip("anthropic")
    seen: list[Any] = []
    replies = [_COMPACTED_REPLY, _anthropic_reply([{"type": "text", "text": "ok"}], "end_turn")]
    client = sdk.Anthropic(
        api_key="test", max_retries=0, http_client=_recording(sdk, replies, seen, async_=False)
    )
    provider = AnthropicProvider("claude-opus-5-5", client=client)
    kwargs, _ = provider._respond_request(
        client.beta.messages.create, [Message.user("q")], [_LOOKUP], None, _COMPACTION_SETTINGS
    )
    _bind(client.beta.messages.create, kwargs)
    messages = [Message.user("where is 1042?")]
    response = provider.respond(messages, tools=[_LOOKUP], **_COMPACTION_SETTINGS)
    _check_compaction(response, seen, provider)
    # The compaction block goes back verbatim, as the API requires.
    provider.respond(
        [*messages, response.to_message(), Message.user("thanks")], **_COMPACTION_SETTINGS
    )
    assert seen[1][2]["messages"][1]["content"][0] == {
        "type": "compaction",
        "content": "Earlier: order 1042 was looked up.",
    }


def test_anthropic_betas_use_the_async_beta_api() -> None:
    sdk = pytest.importorskip("anthropic")
    seen: list[Any] = []
    async_client = sdk.AsyncAnthropic(
        api_key="test",
        max_retries=0,
        http_client=_recording(sdk, [_COMPACTED_REPLY], seen, async_=True),
    )
    provider = AnthropicProvider("claude-opus-5-5", async_client=async_client)
    response = asyncio.run(
        provider.arespond([Message.user("q")], tools=[_LOOKUP], **_COMPACTION_SETTINGS)
    )
    _check_compaction(response, seen, provider)


def test_without_betas_the_request_stays_on_the_messages_api() -> None:
    sdk = pytest.importorskip("anthropic")
    seen: list[Any] = []
    replies = [_anthropic_reply([{"type": "text", "text": "ok"}], "end_turn")]
    client = sdk.Anthropic(
        api_key="test", max_retries=0, http_client=_recording(sdk, replies, seen, async_=False)
    )
    AnthropicProvider("claude-opus-5-5", client=client).respond([Message.user("q")])
    _, headers, _ = seen[0]
    assert "anthropic-beta" not in headers


def test_a_client_without_the_beta_api_sends_betas_as_a_header() -> None:
    seen: list[dict[str, Any]] = []

    class Messages:  # an SDK whose messages.create has no betas keyword
        def create(
            self,
            *,
            model: str,
            max_tokens: int,
            messages: Any,
            extra_headers: Any = None,
            extra_body: Any = None,
        ) -> Any:
            seen.append({"extra_headers": extra_headers, "extra_body": extra_body or {}})
            return {"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn"}

    class Client:
        messages = Messages()

    provider = AnthropicProvider("claude-opus-5-5", client=Client())
    provider.respond([Message.user("q")], betas="compact-2026-01-12", extra_headers={"x-a": "1"})
    (sent,) = seen
    assert sent["extra_headers"] == {"x-a": "1", "anthropic-beta": "compact-2026-01-12"}
    assert "betas" not in sent["extra_body"]


def test_betas_must_be_names() -> None:
    provider = AnthropicProvider("claude-opus-5-5", client=object())
    with pytest.raises(ValueError, match="betas"):
        provider._respond_request(lambda **kw: None, [Message.user("q")], [], None, {"betas": [1]})


def test_a_large_beta_request_streams_through_the_real_beta_api() -> None:
    """The streaming fallback stays on the API the request was made for."""
    sdk = pytest.importorskip("anthropic")
    http = _http_module(sdk)
    seen: list[Any] = []

    def handler(request: Any) -> Any:
        sent = json.loads(request.content)
        seen.append((dict(request.headers), sent))
        message = {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": sent["model"],
            "content": [],
            "stop_reason": None,
            "stop_sequence": None,
            "usage": {"input_tokens": 11, "output_tokens": 1},
        }
        events = [
            {"type": "message_start", "message": message},
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "text", "text": ""},
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": "ok"},
            },
            {"type": "content_block_stop", "index": 0},
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                "usage": {"output_tokens": 2},
            },
            {"type": "message_stop"},
        ]
        return http.Response(
            200, content=_sse(events), headers={"content-type": "text/event-stream"}
        )

    client = sdk.Anthropic(
        api_key="test",
        max_retries=0,
        http_client=http.Client(transport=http.MockTransport(handler)),
    )
    provider = AnthropicProvider("claude-opus-5-5", client=client, max_tokens=64000)
    response = provider.respond([Message.user("q")], **_COMPACTION_SETTINGS)
    assert response.text == "ok"
    headers, body = seen[-1]
    assert body["stream"] is True and body["context_management"]
    assert headers["anthropic-beta"] == "compact-2026-01-12"


def test_a_compaction_pause_is_a_paused_turn() -> None:
    sdk = pytest.importorskip("anthropic")
    reply = _anthropic_reply([{"type": "compaction", "content": "summary"}], "compaction")
    client = sdk.Anthropic(
        api_key="test", max_retries=0, http_client=_recording(sdk, [reply], [], async_=False)
    )
    response = AnthropicProvider("claude-opus-5-5", client=client).respond(
        [Message.user("q")], **_COMPACTION_SETTINGS
    )
    assert response.stop_reason == "pause_turn"


def _openai_reply(message: dict[str, Any], finish: str | None) -> dict[str, Any]:
    return {
        "id": "c",
        "object": "chat.completion",
        "created": 1,
        "choices": [
            {"index": 0, "finish_reason": finish, "message": {"role": "assistant", **message}}
        ],
        "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
    }


#: Arguments exactly as a model writes them -- the spacing must survive.
_OPENAI_ARGS = '{"order_id":  "1042"}'
_OPENAI_TOOL_TURN = {
    "content": "Let me look.",
    "tool_calls": [
        {
            "id": "call_1",
            "type": "function",
            "function": {"name": "lookup", "arguments": _OPENAI_ARGS},
        }
    ],
}


def _check_openai(first: Any, second: Any, seen: list[dict[str, Any]]) -> None:
    assert first.stop_reason == "tool_use" and first.provider == "openai"
    (call,) = first.tool_calls
    assert (call.id, call.name, call.arguments, call.raw) == (
        "call_1",
        "lookup",
        {"order_id": "1042"},
        _OPENAI_ARGS,
    )
    assert (second.stop_reason, second.text) == ("end_turn", "Shipped.")
    assert seen[0]["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "Look up an order.",
                "parameters": _LOOKUP.input_schema,
                "strict": True,
            },
        }
    ]
    system, user, assistant, tool = seen[1]["messages"]
    assert system == {"role": "system", "content": "be brief"}
    assert user == {"role": "user", "content": "where is 1042?"}
    assert assistant["role"] == "assistant" and assistant["content"] == "Let me look."
    assert assistant["tool_calls"] == _OPENAI_TOOL_TURN["tool_calls"]
    assert tool == {"role": "tool", "tool_call_id": "call_1", "content": "shipped"}


def _openai_round_trip(respond: Any) -> tuple[Any, Any]:
    messages = [Message.user("where is 1042?")]
    first = respond(messages, tools=[_LOOKUP], system="be brief")
    messages += [first.to_message(), Message("user", (ToolResultBlock("call_1", "shipped"),))]
    return first, respond(messages, tools=[_LOOKUP], system="be brief")


def test_openai_respond_round_trips_a_tool_call_through_the_real_sdk() -> None:
    sdk = pytest.importorskip("openai")
    seen: list[dict[str, Any]] = []
    replies = [
        _openai_reply(_OPENAI_TOOL_TURN, "tool_calls"),
        _openai_reply({"content": "Shipped."}, "stop"),
    ]
    client = sdk.OpenAI(
        api_key="test", max_retries=0, http_client=_turns(sdk, replies, seen, async_=False)
    )
    provider = OpenAIProvider(client=client)
    kwargs, _ = provider._respond_request(
        client.chat.completions.create, [Message.user("q")], [_LOOKUP], "s", {}
    )
    _bind(client.chat.completions.create, kwargs)
    first, second = _openai_round_trip(provider.respond)
    _check_openai(first, second, seen)


def test_openai_arespond_uses_the_async_sdk_client() -> None:
    sdk = pytest.importorskip("openai")
    seen: list[dict[str, Any]] = []
    replies = [
        _openai_reply(_OPENAI_TOOL_TURN, "tool_calls"),
        _openai_reply({"content": "Shipped."}, "stop"),
    ]
    async_client = sdk.AsyncOpenAI(
        api_key="test", max_retries=0, http_client=_turns(sdk, replies, seen, async_=True)
    )
    provider = OpenAIProvider(async_client=async_client)
    first, second = _openai_round_trip(
        lambda messages, **kw: asyncio.run(provider.arespond(messages, **kw))
    )
    _check_openai(first, second, seen)


@pytest.mark.parametrize(
    ("message", "finish", "expected"),
    [
        ({"content": "a"}, "stop", "end_turn"),
        (_OPENAI_TOOL_TURN, "tool_calls", "tool_use"),
        (_OPENAI_TOOL_TURN, "stop", "tool_use"),  # some servers say "stop" with calls
        ({"content": "a"}, "length", "max_tokens"),
        ({"content": None}, "content_filter", "refusal"),
        ({"content": None, "refusal": "I can't help with that."}, "stop", "refusal"),
    ],
)
def test_openai_respond_finish_reasons(message: dict[str, Any], finish: str, expected: str) -> None:
    sdk = pytest.importorskip("openai")
    client = sdk.OpenAI(
        api_key="test",
        max_retries=0,
        http_client=_turns(sdk, [_openai_reply(message, finish)], [], async_=False),
    )
    response = OpenAIProvider(client=client).respond([Message.user("q")])
    assert response.stop_reason == expected
    if expected == "refusal" and message.get("refusal"):
        assert response.text == "I can't help with that."


def test_a_provider_without_tool_calling_says_so() -> None:
    from adapt_agent.optimization.providers import EchoProvider, ToolCallingUnsupported

    provider = EchoProvider()
    assert not provider.supports_tools
    with pytest.raises(ToolCallingUnsupported):
        provider.respond([Message.user("q")])
    with pytest.raises(ToolCallingUnsupported):
        asyncio.run(provider.arespond([Message.user("q")]))
    assert AnthropicProvider("claude-opus-5-5", client=object()).supports_tools


# -- Gemini: respond() through the real google-genai client ---------------------------
#
# The real client on a mock transport, so the SDK's own converters build the
# wire request and parse the reply: a thought signature has to survive both.


def _genai_http() -> Any:
    """The HTTP library google-genai is using (``httpx``, else ``httpx2``)."""
    api = importlib.import_module("google.genai._api_client")
    http = getattr(api, "httpx", None) or getattr(api, "httpx2", None)
    if http is None:  # pragma: no cover - only with neither installed
        pytest.skip("google-genai has no httpx client here")
    return http


def _gemini_client(
    replies: list[dict[str, Any]], seen: list[dict[str, Any]], *, async_: bool
) -> Any:
    genai = pytest.importorskip("google.genai")
    http = _genai_http()
    queue = list(replies)

    def handler(request: Any) -> Any:
        seen.append({"url": str(request.url), **json.loads(request.content)})
        return http.Response(200, json=queue.pop(0))

    transport = http.MockTransport(handler)
    key = "httpx_async_client" if async_ else "httpx_client"
    client_cls = http.AsyncClient if async_ else http.Client
    return genai.Client(api_key="test", http_options={key: client_cls(transport=transport)})


def _gemini_reply(parts: list[dict[str, Any]], finish: str | None = "STOP") -> dict[str, Any]:
    candidate: dict[str, Any] = {"content": {"role": "model", "parts": parts}}
    if finish is not None:
        candidate["finishReason"] = finish
    return {
        "candidates": [candidate],
        "usageMetadata": {
            "promptTokenCount": 11,
            "toolUsePromptTokenCount": 2,
            "candidatesTokenCount": 7,
            "thoughtsTokenCount": 5,
        },
        "modelVersion": "gemini-3.8-flash-001",
    }


#: A Gemini 3 tool turn: a thought summary, then a call carrying its signature.
_GEMINI_TOOL_TURN = [
    {"text": "Looking it up.", "thought": True},
    {
        "functionCall": {"id": "c1", "name": "lookup", "args": {"order_id": "1042"}},
        "thoughtSignature": "c2lnMQ==",
    },
]


def _gemini_round_trip(respond: Any) -> tuple[Any, Any]:
    messages = [Message.user("where is 1042?")]
    first = respond(messages, tools=[_LOOKUP], system="be brief", thinking_level="low")
    call = first.tool_calls[0]
    messages += [first.to_message(), Message("user", (ToolResultBlock(call.id, "shipped"),))]
    return first, respond(messages, tools=[_LOOKUP])


def _check_gemini(first: Any, second: Any, seen: list[dict[str, Any]]) -> None:
    assert first.stop_reason == "tool_use" and first.provider == "gemini"
    assert first.model == "gemini-3.8-flash-001"
    thought, call = first.content
    assert isinstance(thought, RawBlock) and thought.payload["thought"] is True  # never shown
    assert first.text == ""
    assert (call.id, call.name, call.arguments) == ("c1", "lookup", {"order_id": "1042"})
    # Tool results count as input, thinking as output.
    assert first.usage is not None
    assert (first.usage.input_tokens, first.usage.output_tokens) == (13, 12)
    assert (second.stop_reason, second.text) == ("end_turn", "Shipped.")

    request = seen[0]
    assert request["url"].endswith(f"/models/{GEMINI_DEFAULT_MODEL}:generateContent")
    assert request["systemInstruction"]["parts"] == [{"text": "be brief"}]
    (declaration,) = request["tools"][0]["functionDeclarations"]
    assert declaration["name"] == "lookup"
    assert declaration["description"] == "Look up an order."
    schema = declaration.get("parametersJsonSchema", declaration.get("parameters_json_schema"))
    assert schema == _LOOKUP.input_schema
    config = request["generationConfig"]
    thinking = config["thinkingConfig"]
    assert thinking.get("thinkingLevel", thinking.get("thinking_level")) == "LOW"
    assert "temperature" not in config  # Gemini 3 keeps its own default
    # The model's parts go back exactly as they came, signature included, and
    # the result answers the call by id and name.
    user, model, result = seen[1]["contents"]
    assert user == {"role": "user", "parts": [{"text": "where is 1042?"}]}
    assert model == {"role": "model", "parts": _GEMINI_TOOL_TURN}
    assert result == {
        "role": "user",
        "parts": [
            {"functionResponse": {"id": "c1", "name": "lookup", "response": {"output": "shipped"}}}
        ],
    }


def _gemini_sorted(value: Any) -> Any:
    """``value`` with dict keys in a fixed order, for comparing wire JSON."""
    if isinstance(value, dict):
        return {key: _gemini_sorted(value[key]) for key in sorted(value)}
    if isinstance(value, list):
        return [_gemini_sorted(item) for item in value]
    return value


def test_gemini_respond_round_trips_a_tool_call_through_the_real_sdk() -> None:
    seen: list[dict[str, Any]] = []
    replies = [_gemini_reply(_GEMINI_TOOL_TURN), _gemini_reply([{"text": "Shipped."}])]
    provider = GeminiProvider(client=_gemini_client(replies, seen, async_=False))
    first, second = _gemini_round_trip(provider.respond)
    _check_gemini(first, second, _gemini_sorted(seen))


def test_gemini_arespond_uses_the_async_sdk_client() -> None:
    seen: list[dict[str, Any]] = []
    replies = [_gemini_reply(_GEMINI_TOOL_TURN), _gemini_reply([{"text": "Shipped."}])]
    provider = GeminiProvider(client=_gemini_client(replies, seen, async_=True))
    first, second = _gemini_round_trip(
        lambda messages, **kw: asyncio.run(provider.arespond(messages, **kw))
    )
    _check_gemini(first, second, _gemini_sorted(seen))


def test_a_gemini_call_without_an_id_is_answered_by_name() -> None:
    seen: list[dict[str, Any]] = []
    turn = [{"functionCall": {"name": "lookup", "args": {"order_id": "7"}}}]
    replies = [_gemini_reply(turn), _gemini_reply([{"text": "ok"}])]
    provider = GeminiProvider(client=_gemini_client(replies, seen, async_=False))
    first = provider.respond([Message.user("q")], tools=[_LOOKUP])
    (call,) = first.tool_calls
    assert call.id.startswith("gemini_call_")  # the harness needs an id; Gemini sent none
    failed = ToolResultBlock(call.id, "Tool 'lookup' failed: KeyError", is_error=True)
    provider.respond([Message.user("q"), first.to_message(), Message("user", (failed,))])
    (answer,) = seen[1]["contents"][2]["parts"]
    assert answer == {
        "functionResponse": {
            "name": "lookup",
            "response": {"error": "Tool 'lookup' failed: KeyError"},
        }
    }


@pytest.mark.parametrize(
    "reply, expected",
    [
        (_gemini_reply([{"text": "half"}], "MAX_TOKENS"), "max_tokens"),
        (_gemini_reply([{"text": ""}], "SAFETY"), "refusal"),
        (_gemini_reply([{"text": "x"}], "RECITATION"), "refusal"),
        (_gemini_reply([{"text": "done"}], None), "end_turn"),
        ({"promptFeedback": {"blockReason": "PROHIBITED_CONTENT"}}, "refusal"),
    ],
)
def test_gemini_respond_finish_reasons(reply: dict[str, Any], expected: str) -> None:
    provider = GeminiProvider(client=_gemini_client([reply], [], async_=False))
    assert provider.respond([Message.user("q")]).stop_reason == expected


@pytest.mark.parametrize(
    "finish", ["MALFORMED_FUNCTION_CALL", "MISSING_THOUGHT_SIGNATURE", "OTHER"]
)
def test_a_gemini_turn_that_went_wrong_raises(finish: str) -> None:
    genai = pytest.importorskip("google.genai")
    reply = _gemini_reply([{"text": "partial"}], finish)
    provider = GeminiProvider(client=_gemini_client([reply], [], async_=False))
    # A reason newer than the installed SDK (MISSING_THOUGHT_SIGNATURE before
    # google-genai knew it): the SDK warns and passes it on, and it still raises.
    newer = finish not in genai.types.FinishReason.__members__
    warns = (
        pytest.warns(UserWarning, match="not a valid FinishReason")
        if newer
        else contextlib.nullcontext()
    )
    with warns, pytest.raises(ProviderResponseError, match=finish) as caught:
        provider.respond([Message.user("q")])
    assert caught.value.partial_text == "partial"


def test_gemini_settings_go_into_the_config_and_strangers_are_refused() -> None:
    seen: list[dict[str, Any]] = []
    provider = GeminiProvider(
        client=_gemini_client([_gemini_reply([{"text": "ok"}])], seen, async_=False)
    )
    provider.respond([Message.user("q")], seed=7, stop_sequences=["END"], max_tokens=99)
    config = seen[0]["generationConfig"]
    assert (config["seed"], config["stopSequences"], config["maxOutputTokens"]) == (7, ["END"], 99)
    with pytest.raises(ValueError, match="effort"):
        provider.respond([Message.user("q")], effort="high")  # an Anthropic setting


def test_gemini_rebuilds_another_providers_turn_and_drops_its_raw_blocks() -> None:
    seen: list[dict[str, Any]] = []
    provider = GeminiProvider(
        client=_gemini_client([_gemini_reply([{"text": "ok"}])], seen, async_=False)
    )
    anthropic_turn = Message(
        "assistant",
        (
            RawBlock("anthropic", {"type": "thinking", "thinking": "", "signature": "x"}),
            TextBlock("Let me look.", raw={"type": "text", "text": "Let me look."}),
            ToolUseBlock("toolu_1", "lookup", {"order_id": "1"}, raw={"type": "tool_use"}),
        ),
        provider="anthropic",
    )
    provider.respond(
        [
            Message.user("q"),
            anthropic_turn,
            Message("user", (ToolResultBlock("toolu_1", "shipped"),)),
        ]
    )
    _, model, result = _gemini_sorted(seen[0]["contents"])
    assert model == {
        "role": "model",
        "parts": [
            {"text": "Let me look."},
            {"functionCall": {"args": {"order_id": "1"}, "id": "toolu_1", "name": "lookup"}},
        ],
    }
    assert result["parts"][0]["functionResponse"]["id"] == "toolu_1"


def test_gemini_tunable_settings_follow_the_model() -> None:
    assert [
        s.name for s in GeminiProvider("gemini-3.8-flash", client=object()).tunable_settings()
    ] == ["thinking_level"]
    assert [
        s.name for s in GeminiProvider("gemini-2.5-pro", client=object()).tunable_settings()
    ] == ["temperature"]


# -- OpenAI Responses API: respond() through the real openai client ------------------


def _responses_reply(
    output: list[dict[str, Any]], status: str = "completed", **extra: Any
) -> dict[str, Any]:
    return {
        "id": "resp_1",
        "object": "response",
        "created_at": 1,
        "status": status,
        "output": output,
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "usage": {
            "input_tokens": 9,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens": 6,
            "output_tokens_details": {"reasoning_tokens": 4},
            "total_tokens": 15,
        },
        **extra,
    }


_RESPONSES_REASONING = {
    "type": "reasoning",
    "id": "rs_1",
    "summary": [],
    "encrypted_content": "ZW5jcnlwdGVk",
}
_RESPONSES_COMMENTARY = {
    "type": "message",
    "id": "msg_1",
    "role": "assistant",
    "status": "completed",
    "phase": "commentary",
    "content": [{"type": "output_text", "text": "Let me look.", "annotations": []}],
}
_RESPONSES_CALL = {
    "type": "function_call",
    "id": "fc_1",
    "call_id": "call_1",
    "name": "lookup",
    "arguments": _OPENAI_ARGS,
    "status": "completed",
}
_RESPONSES_TOOL_TURN = [_RESPONSES_REASONING, _RESPONSES_COMMENTARY, _RESPONSES_CALL]


def _responses_text(text: str) -> dict[str, Any]:
    return {
        "type": "message",
        "id": "msg_2",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }


def _check_responses(first: Any, second: Any, seen: list[dict[str, Any]]) -> None:
    assert first.stop_reason == "tool_use" and first.provider == "openai_responses"
    reasoning, text, call = first.content
    assert isinstance(reasoning, RawBlock) and reasoning.payload == _RESPONSES_REASONING
    assert first.text == "Let me look."
    assert (call.id, call.name, call.arguments) == ("call_1", "lookup", {"order_id": "1042"})
    assert first.usage is not None and (first.usage.input_tokens, first.usage.output_tokens) == (
        9,
        6,
    )
    assert (second.stop_reason, second.text) == ("end_turn", "Shipped.")

    request = seen[0]
    assert request["model"] == OPENAI_DEFAULT_MODEL
    assert request["instructions"] == "be brief"
    assert request["store"] is False  # stateless: the harness keeps the history
    assert request["include"] == ["reasoning.encrypted_content"]
    assert request["tools"] == [
        {
            "type": "function",
            "name": "lookup",
            "description": "Look up an order.",
            "parameters": _LOOKUP.input_schema,
            "strict": True,
        }
    ]
    assert "tool_choice" not in request
    # Every output item goes back verbatim -- the reasoning with its encrypted
    # content, the message with its phase -- and the result answers by call id.
    assert seen[1]["input"] == [
        {"role": "user", "content": "where is 1042?"},
        *_RESPONSES_TOOL_TURN,
        {"type": "function_call_output", "call_id": "call_1", "output": "shipped"},
    ]


def test_responses_respond_round_trips_a_tool_call_through_the_real_sdk() -> None:
    sdk = pytest.importorskip("openai")
    seen: list[dict[str, Any]] = []
    replies = [
        _responses_reply(_RESPONSES_TOOL_TURN),
        _responses_reply([_responses_text("Shipped.")]),
    ]
    client = sdk.OpenAI(
        api_key="test", max_retries=0, http_client=_turns(sdk, replies, seen, async_=False)
    )
    provider = OpenAIResponsesProvider(client=client)
    kwargs, _ = provider._respond_request(
        client.responses.create, [Message.user("q")], [_LOOKUP], "s", {"effort": "low"}
    )
    _bind(client.responses.create, kwargs)
    first, second = _openai_round_trip(provider.respond)
    _check_responses(first, second, seen)


def test_responses_arespond_uses_the_async_sdk_client() -> None:
    sdk = pytest.importorskip("openai")
    seen: list[dict[str, Any]] = []
    replies = [
        _responses_reply(_RESPONSES_TOOL_TURN),
        _responses_reply([_responses_text("Shipped.")]),
    ]
    async_client = sdk.AsyncOpenAI(
        api_key="test", max_retries=0, http_client=_turns(sdk, replies, seen, async_=True)
    )
    provider = OpenAIResponsesProvider(async_client=async_client)
    first, second = _openai_round_trip(
        lambda messages, **kw: asyncio.run(provider.arespond(messages, **kw))
    )
    _check_responses(first, second, seen)


@pytest.mark.parametrize(
    "reply, expected",
    [
        (_responses_reply([_responses_text("done")]), "end_turn"),
        (
            _responses_reply(
                [_responses_text("hal")],
                "incomplete",
                incomplete_details={"reason": "max_output_tokens"},
            ),
            "max_tokens",
        ),
        (
            _responses_reply([], "incomplete", incomplete_details={"reason": "content_filter"}),
            "refusal",
        ),
        (
            _responses_reply(
                [
                    {
                        "type": "message",
                        "id": "m",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "refusal", "refusal": "I can't help with that."}],
                    }
                ]
            ),
            "refusal",
        ),
    ],
)
def test_responses_stop_reasons(reply: dict[str, Any], expected: str) -> None:
    sdk = pytest.importorskip("openai")
    client = sdk.OpenAI(
        api_key="test", max_retries=0, http_client=_turns(sdk, [reply], [], async_=False)
    )
    response = OpenAIResponsesProvider(client=client).respond([Message.user("q")])
    assert response.stop_reason == expected


@pytest.mark.parametrize(
    "reply, detail",
    [
        (_responses_reply([], "failed", error={"code": "server_error", "message": "boom"}), "boom"),
        (_responses_reply([], "in_progress"), "in_progress"),
    ],
)
def test_a_failed_or_unfinished_response_raises(reply: dict[str, Any], detail: str) -> None:
    sdk = pytest.importorskip("openai")
    client = sdk.OpenAI(
        api_key="test", max_retries=0, http_client=_turns(sdk, [reply], [], async_=False)
    )
    with pytest.raises(ProviderResponseError, match=detail):
        OpenAIResponsesProvider(client=client).respond([Message.user("q")])


def test_a_model_that_refuses_encrypted_reasoning_is_asked_without_it() -> None:
    sdk = pytest.importorskip("openai")
    http = _http_module(sdk)
    seen: list[dict[str, Any]] = []

    def handler(request: Any) -> Any:
        sent = json.loads(request.content)
        seen.append(sent)
        if "include" in sent:
            error = {
                "message": "Encrypted content is not supported with this model.",
                "type": "invalid_request_error",
                "param": "include",
                "code": None,
            }
            return http.Response(400, json={"error": error})
        return http.Response(200, json=_responses_reply([_responses_text("ok")]))

    client = sdk.OpenAI(
        api_key="test",
        max_retries=0,
        http_client=http.Client(transport=http.MockTransport(handler)),
    )
    provider = OpenAIResponsesProvider("gpt-4.1", client=client)
    assert provider.respond([Message.user("q")]).text == "ok"
    assert provider.respond([Message.user("q")]).text == "ok"
    assert ["include" in sent for sent in seen] == [True, False, False]  # remembered


def test_responses_settings_store_effort_and_completion() -> None:
    sdk = pytest.importorskip("openai")
    seen: list[dict[str, Any]] = []
    replies = [_responses_reply([_responses_text(text)]) for text in ("a", "b", '{"x": 1}')]
    client = sdk.OpenAI(
        api_key="test", max_retries=0, http_client=_turns(sdk, replies, seen, async_=False)
    )
    provider = OpenAIResponsesProvider(client=client)
    provider.respond([Message.user("q")], store=True, effort="high")
    assert seen[0]["store"] is True and "include" not in seen[0]
    assert seen[0]["reasoning"] == {"effort": "high"}
    assert provider.complete("q", system="rubric") == "b"
    assert seen[1]["instructions"] == "rubric" and seen[1]["input"] == [
        {"role": "user", "content": "q"}
    ]
    assert provider.complete_json("q", {"type": "object"}) == '{"x": 1}'
    assert seen[2]["text"]["format"]["type"] == "json_schema"


def test_responses_completion_raises_for_a_refusal() -> None:
    sdk = pytest.importorskip("openai")
    reply = _responses_reply([], "incomplete", incomplete_details={"reason": "content_filter"})
    client = sdk.OpenAI(
        api_key="test", max_retries=0, http_client=_turns(sdk, [reply], [], async_=False)
    )
    with pytest.raises(RefusedResponseError):
        OpenAIResponsesProvider(client=client).complete("q")


def test_responses_rebuilds_a_chat_completions_turn() -> None:
    sdk = pytest.importorskip("openai")
    seen: list[dict[str, Any]] = []
    client = sdk.OpenAI(
        api_key="test",
        max_retries=0,
        http_client=_turns(sdk, [_responses_reply([_responses_text("ok")])], seen, async_=False),
    )
    chat_turn = Message(
        "assistant",
        (
            TextBlock("Let me look."),
            ToolUseBlock("call_9", "lookup", {"order_id": "1"}, raw=_OPENAI_ARGS),
        ),
        provider="openai",
    )
    OpenAIResponsesProvider(client=client).respond(
        [Message.user("q"), chat_turn, Message("user", (ToolResultBlock("call_9", "shipped"),))]
    )
    assert seen[0]["input"][1:] == [
        {"role": "assistant", "content": "Let me look."},
        {
            "type": "function_call",
            "call_id": "call_9",
            "name": "lookup",
            "arguments": '{"order_id": "1"}',
        },
        {"type": "function_call_output", "call_id": "call_9", "output": "shipped"},
    ]


def test_responses_rebuilds_an_anthropic_turn_and_drops_its_raw_blocks() -> None:
    sdk = pytest.importorskip("openai")
    seen: list[dict[str, Any]] = []
    client = sdk.OpenAI(
        api_key="test",
        max_retries=0,
        http_client=_turns(sdk, [_responses_reply([_responses_text("ok")])], seen, async_=False),
    )
    claude_turn = Message(
        "assistant",
        (
            RawBlock("anthropic", {"type": "thinking", "thinking": "", "signature": "x"}),
            TextBlock("Let me look.", raw={"type": "text", "text": "Let me look."}),
            ToolUseBlock(
                "toolu_1",
                "lookup",
                {"order_id": "1"},
                raw={"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {}},
            ),
        ),
        provider="anthropic",
    )
    OpenAIResponsesProvider(client=client).respond(
        [Message.user("q"), claude_turn, Message("user", (ToolResultBlock("toolu_1", "shipped"),))]
    )
    assert seen[0]["input"][1:] == [
        {"role": "assistant", "content": "Let me look."},
        {
            "type": "function_call",
            "call_id": "toolu_1",
            "name": "lookup",
            "arguments": '{"order_id": "1"}',
        },
        {"type": "function_call_output", "call_id": "toolu_1", "output": "shipped"},
    ]


def test_responses_provider_is_registered_and_tunes_effort() -> None:
    from adapt_agent.optimization.providers import get_provider

    provider = get_provider("openai_responses", client=object())
    assert isinstance(provider, OpenAIResponsesProvider) and provider.supports_tools
    assert [s.name for s in provider.tunable_settings()] == ["effort"]
    assert [
        s.name for s in OpenAIResponsesProvider("gpt-4.1", client=object()).tunable_settings()
    ] == ["temperature"]
