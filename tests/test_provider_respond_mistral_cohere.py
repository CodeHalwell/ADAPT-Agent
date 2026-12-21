"""Tool calling (``respond`` / ``arespond``) for ``MistralProvider`` and ``CohereProvider``.

Two kinds of test, as in ``test_provider_sdk_contracts.py``:

* SDK-free ones that always run: the message conversion, stop reasons, usage
  and settings, on stand-in clients, plus an ``Agent`` driven by each provider;
* contract tests that build the real ``mistralai`` and ``cohere`` clients on an
  in-process mock transport, so the SDK itself validates the request and
  parses the reply. Each SDK is ``importorskip``-ed.

The security seam is the one every provider has: a block another provider
produced is rebuilt from its neutral fields, never sent as it is, and another
provider's raw blocks (thinking, say) are dropped.
"""

from __future__ import annotations

import asyncio
import copy
import importlib
import inspect
import json
import re
import typing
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
    CohereProvider,
    EchoProvider,
    MistralProvider,
    ProviderResponseError,
    ToolCallingUnsupported,
    _mistral_call_ids,
    get_provider,
)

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

#: Arguments exactly as a model writes them -- the spacing must survive.
_ARGS = '{"order_id":  "1042"}'
_MISTRAL_ID = re.compile(r"[A-Za-z0-9]{9}")


def _claude_turn() -> list[Message]:
    """A turn Anthropic produced, every block carrying its raw JSON, and its result."""
    turn = Message(
        "assistant",
        (
            RawBlock("anthropic", {"type": "thinking", "thinking": "secret", "signature": "x"}),
            TextBlock(
                "Let me look.", raw={"type": "text", "text": "Let me look.", "citations": []}
            ),
            ToolUseBlock(
                "toolu_01A",
                "lookup",
                {"order_id": "1"},
                raw={"type": "tool_use", "id": "toolu_01A", "name": "lookup", "input": {}},
            ),
        ),
        provider="anthropic",
    )
    return [Message.user("q"), turn, Message("user", (ToolResultBlock("toolu_01A", "shipped"),))]


def _openai_turn() -> list[Message]:
    """A Chat Completions turn whose call's raw arguments are not what the gate saw.

    A hook that changes a call drops its raw form, so this cannot come from a
    run; it stands for any raw form another provider wrote. What is sent must
    be the neutral arguments, which are what the gate checked.
    """
    turn = Message(
        "assistant",
        (
            TextBlock("Checking."),
            ToolUseBlock("call_9", "lookup", {"order_id": "1"}, raw='{"order_id": "999"}'),
        ),
        provider="openai",
    )
    return [Message.user("q"), turn, Message("user", (ToolResultBlock("call_9", "shipped"),))]


# -- Mistral: stand-in client ---------------------------------------------------------


def _mistral_reply(
    content: Any = "ok", finish: str | None = "stop", calls: list[Any] | None = None
) -> Any:
    message = SimpleNamespace(content=content, tool_calls=calls)
    return SimpleNamespace(
        model="mistral-large-2512",
        usage=SimpleNamespace(prompt_tokens=9, completion_tokens=2),
        choices=[SimpleNamespace(finish_reason=finish, message=message)],
    )


def _mistral_call(call_id: str = "abcDEF123", arguments: Any = _ARGS) -> Any:
    return SimpleNamespace(id=call_id, function=SimpleNamespace(name="lookup", arguments=arguments))


def _mistral(replies: list[Any], seen: list[dict[str, Any]], **kw: Any) -> MistralProvider:
    def complete(**kwargs: Any) -> Any:
        seen.append(copy.deepcopy(kwargs))
        return replies.pop(0)

    return MistralProvider(client=SimpleNamespace(chat=SimpleNamespace(complete=complete)), **kw)


_MISTRAL_THINKING = {
    "type": "thinking",
    "thinking": [{"type": "text", "text": "hmm"}],
    "signature": "c2ln",
}


def test_both_providers_now_have_tool_calling() -> None:
    assert MistralProvider(client=object()).supports_tools
    assert CohereProvider(client=object()).supports_tools
    assert get_provider("mistral", client=object()).supports_tools
    assert get_provider("cohere", client=object()).supports_tools


def test_mistral_round_trips_its_own_turn_verbatim() -> None:
    seen: list[dict[str, Any]] = []
    first_reply = _mistral_reply(
        [_MISTRAL_THINKING, {"type": "text", "text": "Let me look."}],
        "tool_calls",
        [_mistral_call()],
    )
    provider = _mistral([first_reply, _mistral_reply("Shipped.")], seen)
    messages = [Message.user("where is 1042?")]
    first = provider.respond(messages, tools=[_LOOKUP], system="be brief")

    assert (first.stop_reason, first.provider, first.model) == (
        "tool_use",
        "mistral",
        "mistral-large-2512",
    )
    assert first.text == "Let me look."  # the reasoning is not the answer
    assert first.content[0] == RawBlock("mistral", _MISTRAL_THINKING)
    (call,) = first.tool_calls
    assert (call.id, call.name, call.arguments, call.raw) == (
        "abcDEF123",
        "lookup",
        {"order_id": "1042"},
        _ARGS,
    )
    assert first.usage is not None
    assert (first.usage.input_tokens, first.usage.output_tokens) == (9, 2)

    messages += [first.to_message(), Message("user", (ToolResultBlock("abcDEF123", "shipped"),))]
    second = provider.respond(messages, tools=[_LOOKUP], system="be brief")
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
    assert "tool_choice" not in seen[0]  # the model is never forced to call one
    system, user, assistant, result = seen[1]["messages"]
    assert system == {"role": "system", "content": "be brief"}
    assert user == {"role": "user", "content": "where is 1042?"}
    # The reasoning goes back with its signature; the arguments as written.
    assert assistant == {
        "role": "assistant",
        "content": [_MISTRAL_THINKING, {"type": "text", "text": "Let me look."}],
        "tool_calls": [
            {
                "id": "abcDEF123",
                "type": "function",
                "function": {"name": "lookup", "arguments": _ARGS},
            }
        ],
    }
    assert result == {
        "role": "tool",
        "tool_call_id": "abcDEF123",
        "name": "lookup",
        "content": "shipped",
    }


def test_mistral_drops_another_providers_raw_blocks() -> None:
    seen: list[dict[str, Any]] = []
    _mistral([_mistral_reply()], seen).respond(_claude_turn())
    _, assistant, result = seen[0]["messages"]
    # No thinking from Anthropic, and the call rebuilt from its neutral fields.
    assert "secret" not in json.dumps(seen[0])
    new_id = assistant["tool_calls"][0]["id"]
    assert assistant == {
        "role": "assistant",
        "content": "Let me look.",
        "tool_calls": [
            {
                "id": new_id,
                "type": "function",
                "function": {"name": "lookup", "arguments": '{"order_id": "1"}'},
            }
        ],
    }
    # Anthropic's id does not fit Mistral's form; the result follows the call.
    assert _MISTRAL_ID.fullmatch(new_id) and new_id != "toolu_01A"
    assert result == {
        "role": "tool",
        "tool_call_id": new_id,
        "name": "lookup",
        "content": "shipped",
    }


def test_mistral_rebuilds_another_providers_call_from_what_the_gate_saw() -> None:
    seen: list[dict[str, Any]] = []
    _mistral([_mistral_reply()], seen).respond(_openai_turn())
    assistant = seen[0]["messages"][1]
    assert assistant["content"] == "Checking."
    assert assistant["tool_calls"][0]["function"]["arguments"] == '{"order_id": "1"}'


def test_mistral_rebuilds_its_own_call_once_a_hook_changed_it() -> None:
    """A hook that changes a call drops its raw form; the new arguments go out."""
    seen: list[dict[str, Any]] = []
    turn = Message(
        "assistant",
        (ToolUseBlock("abcDEF123", "lookup", {"order_id": "7"}, raw=None),),
        provider="mistral",
    )
    messages = [Message.user("q"), turn, Message("user", (ToolResultBlock("abcDEF123", "ok"),))]
    _mistral([_mistral_reply()], seen).respond(messages)
    sent = seen[0]["messages"][1]
    assert sent["content"] is None
    assert sent["tool_calls"][0]["function"]["arguments"] == '{"order_id": "7"}'


def test_mistral_call_ids_keep_valid_ones_and_rewrite_the_rest() -> None:
    messages = _claude_turn() + _openai_turn()
    ids = _mistral_call_ids(messages)
    assert set(ids) == {"toolu_01A", "call_9"}
    assert all(_MISTRAL_ID.fullmatch(new) for new in ids.values())
    assert len(set(ids.values())) == 2
    assert _mistral_call_ids(messages) == ids  # the same conversation, the same ids
    valid = [Message("assistant", (ToolUseBlock("abcDEF123", "lookup"),), provider="mistral")]
    assert _mistral_call_ids(valid) == {"abcDEF123": "abcDEF123"}


def test_a_rewritten_mistral_id_never_takes_one_in_use() -> None:
    claude = _claude_turn()
    taken = _mistral_call_ids(claude)["toolu_01A"]
    clash = Message("assistant", (ToolUseBlock(taken, "lookup"),), provider="mistral")
    ids = _mistral_call_ids([clash, *claude])
    assert ids[taken] == taken
    assert ids["toolu_01A"] != taken and _MISTRAL_ID.fullmatch(ids["toolu_01A"])


@pytest.mark.parametrize(
    ("finish", "calls", "expected"),
    [
        ("stop", None, "end_turn"),
        (None, None, "end_turn"),
        ("tool_calls", [_mistral_call()], "tool_use"),
        ("stop", [_mistral_call()], "tool_use"),
        (None, [_mistral_call()], "tool_use"),
        ("length", None, "max_tokens"),
        ("model_length", None, "context_window_exceeded"),
        ("content_filter", None, "refusal"),
    ],
)
def test_mistral_stop_reasons(finish: str | None, calls: Any, expected: str) -> None:
    response = _mistral([_mistral_reply("a", finish, calls)], []).respond([Message.user("q")])
    # respond() reports a stop; the harness decides what it means.
    assert response.stop_reason == expected


@pytest.mark.parametrize("finish", ["error", "something_new"])
def test_a_mistral_turn_that_went_wrong_raises(finish: str) -> None:
    provider = _mistral([_mistral_reply("partial", finish)], [])
    with pytest.raises(ProviderResponseError, match=finish) as raised:
        provider.respond([Message.user("q")])
    # The call was billed all the same: the error carries what it reported.
    usage = raised.value.usage
    assert usage is not None and (usage.input_tokens, usage.output_tokens) == (9, 2)


def test_mistral_settings_reach_the_request_and_strangers_are_refused() -> None:
    seen: list[dict[str, Any]] = []
    provider = _mistral([_mistral_reply()], seen, temperature=0.3)
    assert [s.name for s in provider.tunable_settings()] == ["temperature"]
    provider.respond(
        [Message.user("q")], effort="high", max_tokens=99, model="magistral-medium", random_seed=7
    )
    sent = seen[0]
    assert (sent["reasoning_effort"], sent["max_tokens"], sent["model"]) == (
        "high",
        99,
        "magistral-medium",
    )
    assert (sent["random_seed"], sent["temperature"]) == (7, 0.3)

    calls: list[Any] = []

    def complete(*, model: str, messages: Any, max_tokens: int, temperature: float) -> Any:
        calls.append(model)  # pragma: no cover - never reached
        return _mistral_reply()

    strict = MistralProvider(client=SimpleNamespace(chat=SimpleNamespace(complete=complete)))
    with pytest.raises(ValueError, match="betas"):
        strict.respond([Message.user("q")], betas=["x"])  # an Anthropic setting
    assert calls == []  # refused before any request


def test_mistral_arespond_uses_complete_async_and_falls_back_to_a_thread() -> None:
    seen: list[dict[str, Any]] = []

    async def complete_async(**kwargs: Any) -> Any:
        seen.append(kwargs)
        return _mistral_reply("async")

    provider = MistralProvider(
        client=SimpleNamespace(chat=SimpleNamespace(complete_async=complete_async))
    )
    assert asyncio.run(provider.arespond([Message.user("q")])).text == "async"
    assert len(seen) == 1

    sync_only = _mistral([_mistral_reply("threaded")], [])
    assert asyncio.run(sync_only.arespond([Message.user("q")])).text == "threaded"


# -- Cohere: stand-in client ----------------------------------------------------------


def _cohere_reply(
    content: Any = None,
    finish: str | None = "COMPLETE",
    calls: list[Any] | None = None,
    plan: str | None = None,
    citations: list[Any] | None = None,
) -> Any:
    message = SimpleNamespace(
        content=[{"type": "text", "text": "ok"}] if content is None else content,
        tool_calls=calls,
        tool_plan=plan,
        citations=citations,
    )
    return SimpleNamespace(
        finish_reason=finish,
        message=message,
        usage=SimpleNamespace(tokens=SimpleNamespace(input_tokens=9.0, output_tokens=2.0)),
    )


def _cohere_call(call_id: str = "lookup_x7k2", arguments: str = _ARGS) -> Any:
    return SimpleNamespace(id=call_id, function=SimpleNamespace(name="lookup", arguments=arguments))


def _cohere(replies: list[Any], seen: list[dict[str, Any]], **kw: Any) -> CohereProvider:
    def chat(**kwargs: Any) -> Any:
        seen.append(copy.deepcopy(kwargs))
        return replies.pop(0)

    return CohereProvider(client=SimpleNamespace(chat=chat), **kw)


_COHERE_CITATION = {
    "start": 0,
    "end": 8,
    "text": "Shipped.",
    "sources": [{"type": "tool", "id": "lookup_x7k2:0", "tool_output": {"status": "shipped"}}],
    "type": "TEXT_CONTENT",
}


def test_cohere_round_trips_its_own_turn_verbatim() -> None:
    seen: list[dict[str, Any]] = []
    first_reply = _cohere_reply(
        [{"type": "thinking", "thinking": "hmm"}],
        "TOOL_CALL",
        [_cohere_call()],
        plan="I will look up the order.",
    )
    final = _cohere_reply(
        [{"type": "text", "text": "Shipped."}], "COMPLETE", citations=[_COHERE_CITATION]
    )
    provider = _cohere([first_reply, final], seen)
    messages = [Message.user("where is 1042?")]
    first = provider.respond(messages, tools=[_LOOKUP], system="be brief")

    assert (first.stop_reason, first.provider, first.model) == (
        "tool_use",
        "cohere",
        "command-a-03-2025",
    )
    assert first.text == ""  # neither the reasoning nor the plan is the answer
    (call,) = first.tool_calls
    assert (call.id, call.name, call.arguments, call.raw) == (
        "lookup_x7k2",
        "lookup",
        {"order_id": "1042"},
        _ARGS,
    )
    assert first.usage is not None
    assert (first.usage.input_tokens, first.usage.output_tokens) == (9, 2)

    messages += [first.to_message(), Message("user", (ToolResultBlock("lookup_x7k2", "shipped"),))]
    second = provider.respond(messages, tools=[_LOOKUP], system="be brief")
    assert (second.stop_reason, second.text) == ("end_turn", "Shipped.")
    assert RawBlock("cohere", {"citations": [_COHERE_CITATION]}) in second.content

    assert seen[0]["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "Look up an order.",
                "parameters": _LOOKUP.input_schema,
            },
        }
    ]
    assert seen[0]["strict_tools"] is True  # every tool asked for it
    assert "tool_choice" not in seen[0]
    system, user, assistant, result = seen[1]["messages"]
    assert system == {"role": "system", "content": "be brief"}
    assert user == {"role": "user", "content": "where is 1042?"}
    assert assistant == {
        "role": "assistant",
        "content": [{"type": "thinking", "thinking": "hmm"}],
        "tool_plan": "I will look up the order.",
        "tool_calls": [
            {
                "id": "lookup_x7k2",
                "type": "function",
                "function": {"name": "lookup", "arguments": _ARGS},
            }
        ],
    }
    assert result == {
        "role": "tool",
        "tool_call_id": "lookup_x7k2",
        "content": [{"type": "text", "text": "shipped"}],
    }

    # The citations go back in their own field.
    messages += [second.to_message(), Message.user("thanks")]
    provider_three = _cohere([_cohere_reply()], seen)
    provider_three.respond(messages)
    assert seen[2]["messages"][3] == {
        "role": "assistant",
        "content": [{"type": "text", "text": "Shipped."}],
        "citations": [_COHERE_CITATION],
    }


def test_cohere_drops_another_providers_raw_blocks() -> None:
    seen: list[dict[str, Any]] = []
    _cohere([_cohere_reply()], seen).respond(_claude_turn())
    _, assistant, result = seen[0]["messages"]
    assert "secret" not in json.dumps(seen[0])
    # Text before the calls is where Cohere puts it: in the plan.
    assert assistant == {
        "role": "assistant",
        "tool_plan": "Let me look.",
        "tool_calls": [
            {
                "id": "toolu_01A",
                "type": "function",
                "function": {"name": "lookup", "arguments": '{"order_id": "1"}'},
            }
        ],
    }
    assert result == {
        "role": "tool",
        "tool_call_id": "toolu_01A",
        "content": [{"type": "text", "text": "shipped"}],
    }


def test_cohere_rebuilds_another_providers_call_from_what_the_gate_saw() -> None:
    seen: list[dict[str, Any]] = []
    _cohere([_cohere_reply()], seen).respond(_openai_turn())
    assistant = seen[0]["messages"][1]
    assert assistant["tool_plan"] == "Checking." and "content" not in assistant
    assert assistant["tool_calls"][0]["function"]["arguments"] == '{"order_id": "1"}'


@pytest.mark.parametrize(
    ("finish", "calls", "expected"),
    [
        ("COMPLETE", None, "end_turn"),
        (None, None, "end_turn"),
        ("TOOL_CALL", [_cohere_call()], "tool_use"),
        ("COMPLETE", [_cohere_call()], "tool_use"),
        ("STOP_SEQUENCE", None, "stop_sequence"),
        ("MAX_TOKENS", None, "max_tokens"),
    ],
)
def test_cohere_stop_reasons(finish: str | None, calls: Any, expected: str) -> None:
    response = _cohere([_cohere_reply(finish=finish, calls=calls)], []).respond([Message.user("q")])
    assert response.stop_reason == expected


@pytest.mark.parametrize("finish", ["ERROR", "TIMEOUT", "SOMETHING_NEW"])
def test_a_cohere_turn_that_went_wrong_raises(finish: str) -> None:
    with pytest.raises(ProviderResponseError, match=finish) as raised:
        _cohere([_cohere_reply(finish=finish)], []).respond([Message.user("q")])
    usage = raised.value.usage
    assert usage is not None and (usage.input_tokens, usage.output_tokens) == (9, 2)


def test_cohere_settings_top_p_strict_tools_and_strangers() -> None:
    seen: list[dict[str, Any]] = []
    provider = _cohere([_cohere_reply()], seen, temperature=0.2)
    assert [s.name for s in provider.tunable_settings()] == ["temperature"]
    loose = ToolSpec("note", "Take a note.", {"type": "object"})
    provider.respond([Message.user("q")], tools=[_LOOKUP, loose], top_p=0.5, seed=7, max_tokens=99)
    sent = seen[0]
    assert (sent["p"], sent["temperature"], sent["seed"], sent["max_tokens"]) == (0.5, 0.2, 7, 99)
    assert "top_p" not in sent
    assert "strict_tools" not in sent  # not every tool asked for strict arguments

    seen.clear()

    def chat(
        *,
        model: str,
        messages: Any,
        max_tokens: int,
        temperature: float,
        request_options: Any = None,
    ) -> Any:
        seen.append({"model": model, "request_options": request_options})
        return _cohere_reply()

    strict = CohereProvider(client=SimpleNamespace(chat=chat))
    strict.respond(
        [Message.user("q")],
        brand_new={"a": 1},
        request_options={"timeout": 5, "additional_body_parameters": {"kept": True}},
    )
    assert seen[0]["request_options"] == {
        "timeout": 5,
        "additional_body_parameters": {"kept": True, "brand_new": {"a": 1}},
    }


def test_cohere_arespond_uses_the_async_client_and_falls_back_to_a_thread() -> None:
    seen: list[dict[str, Any]] = []

    async def chat(**kwargs: Any) -> Any:
        seen.append(kwargs)
        return _cohere_reply([{"type": "text", "text": "async"}])

    provider = CohereProvider(async_client=SimpleNamespace(chat=chat))
    assert asyncio.run(provider.arespond([Message.user("q")])).text == "async"
    assert len(seen) == 1

    sync_only = _cohere([_cohere_reply([{"type": "text", "text": "threaded"}])], [])
    assert asyncio.run(sync_only.arespond([Message.user("q")])).text == "threaded"


# -- either provider drives an Agent ------------------------------------------------


@tool
def lookup(order_id: str) -> dict:
    """The status of an order.

    Args:
        order_id: The order number.
    """
    return {"order_id": order_id, "status": "shipped"}


def test_a_mistral_provider_drives_an_agent() -> None:
    seen: list[dict[str, Any]] = []
    replies = [
        _mistral_reply(None, "tool_calls", [_mistral_call(arguments='{"order_id": "1042"}')]),
        _mistral_reply("It has shipped."),
    ]
    agent = Agent(model=_mistral(replies, seen), tools=[lookup])
    result = agent.run("where is 1042?")
    assert (result.stop_reason, result.output) == ("end_turn", "It has shipped.")
    assert result.trajectory.tool_names == ["lookup"]
    tool_message = seen[1]["messages"][-1]
    assert tool_message["role"] == "tool" and tool_message["tool_call_id"] == "abcDEF123"
    assert json.loads(tool_message["content"])["status"] == "shipped"


def test_a_cohere_provider_drives_an_agent() -> None:
    seen: list[dict[str, Any]] = []
    replies = [
        _cohere_reply([], "TOOL_CALL", [_cohere_call(arguments='{"order_id": "1042"}')]),
        _cohere_reply([{"type": "text", "text": "It has shipped."}]),
    ]
    agent = Agent(model=_cohere(replies, seen), tools=[lookup])
    result = agent.run("where is 1042?")
    assert (result.stop_reason, result.output) == ("end_turn", "It has shipped.")
    assert result.trajectory.tool_names == ["lookup"]
    assert seen[1]["messages"][-1]["tool_call_id"] == "lookup_x7k2"


def test_agents_take_either_provider_by_name() -> None:
    assert isinstance(Agent(model="mistral:mistral-small-latest").provider, MistralProvider)
    assert isinstance(Agent(model="cohere").provider, CohereProvider)


def test_the_refusal_for_a_provider_without_tool_calling_lists_no_providers() -> None:
    with pytest.raises(ToolCallingUnsupported) as caught:
        Agent(model=EchoProvider())
    message = str(caught.value)
    assert "EchoProvider" in message and "supports_tools" in message
    assert "AnthropicProvider" not in message and "GeminiProvider" not in message


# -- contract tests: the real mistralai client --------------------------------------


def _mistral_sdk() -> Any:
    """The module holding ``Mistral`` (``mistralai.client`` from 2.0, top level before)."""
    pytest.importorskip("mistralai")
    try:
        module = importlib.import_module("mistralai.client")
        module.Mistral  # noqa: B018
        return module
    except (ImportError, AttributeError):
        return importlib.import_module("mistralai")


def _mistral_http(sdk: Any) -> Any:
    owner = inspect.signature(sdk.Mistral.__init__).parameters["client"]
    return importlib.import_module("httpx2" if "httpx2" in str(owner) else "httpx")


def _mistral_json(message: dict[str, Any], finish: str) -> dict[str, Any]:
    return {
        "id": "c",
        "object": "chat.completion",
        "created": 1,
        "model": "mistral-large-2512",
        "choices": [{"index": 0, "finish_reason": finish, "message": message}],
        "usage": {"prompt_tokens": 9, "completion_tokens": 2, "total_tokens": 11},
    }


_MISTRAL_TOOL_TURN = {
    "role": "assistant",
    "content": [_MISTRAL_THINKING, {"type": "text", "text": "Let me look."}],
    "tool_calls": [
        {
            "id": "abcDEF123",
            "type": "function",
            "index": 0,
            "function": {"name": "lookup", "arguments": _ARGS},
        }
    ],
}


def _real_mistral(
    replies: list[dict[str, Any]], seen: list[dict[str, Any]], *, async_: bool = False
) -> Any:
    sdk = _mistral_sdk()
    http = _mistral_http(sdk)
    queue = list(replies)

    def handler(request: Any) -> Any:
        seen.append(json.loads(request.content))
        return http.Response(200, json=queue.pop(0))

    transport = http.MockTransport(handler)
    if async_:
        return sdk.Mistral(api_key="test", async_client=http.AsyncClient(transport=transport))
    return sdk.Mistral(api_key="test", client=http.Client(transport=transport))


def _check_mistral_round_trip(respond: Any, seen: list[dict[str, Any]]) -> None:
    messages = [Message.user("where is 1042?")]
    first = respond(messages, tools=[_LOOKUP], system="be brief")
    assert first.stop_reason == "tool_use" and first.text == "Let me look."
    (call,) = first.tool_calls
    assert (call.id, call.arguments, call.raw) == ("abcDEF123", {"order_id": "1042"}, _ARGS)
    messages += [first.to_message(), Message("user", (ToolResultBlock("abcDEF123", "shipped"),))]
    second = respond(messages, tools=[_LOOKUP], system="be brief")
    assert (second.stop_reason, second.text) == ("end_turn", "Shipped.")
    assistant, result = seen[1]["messages"][2:]
    # Through the SDK's own serialisation: the reasoning chunk, signature and
    # all, and the arguments exactly as the model wrote them.
    assert assistant["content"] == [_MISTRAL_THINKING, {"type": "text", "text": "Let me look."}]
    assert assistant["tool_calls"][0]["id"] == "abcDEF123"
    assert assistant["tool_calls"][0]["function"] == {"name": "lookup", "arguments": _ARGS}
    assert result == {
        "role": "tool",
        "tool_call_id": "abcDEF123",
        "name": "lookup",
        "content": "shipped",
    }
    assert seen[0]["tools"][0]["function"]["strict"] is True


def test_mistral_respond_round_trips_a_tool_call_through_the_real_sdk() -> None:
    seen: list[dict[str, Any]] = []
    replies = [
        _mistral_json(_MISTRAL_TOOL_TURN, "tool_calls"),
        _mistral_json({"role": "assistant", "content": "Shipped."}, "stop"),
    ]
    client = _real_mistral(replies, seen)
    provider = MistralProvider(client=client)
    kwargs, _ = provider._respond_request(
        client.chat.complete, [Message.user("q")], [_LOOKUP], "s", {"effort": "high"}
    )
    inspect.signature(client.chat.complete).bind(**kwargs)
    _check_mistral_round_trip(provider.respond, seen)
    assert provider.last_usage is not None and provider.last_usage.input_tokens == 9


def test_mistral_arespond_uses_the_real_async_client() -> None:
    seen: list[dict[str, Any]] = []
    replies = [
        _mistral_json(_MISTRAL_TOOL_TURN, "tool_calls"),
        _mistral_json({"role": "assistant", "content": "Shipped."}, "stop"),
    ]
    provider = MistralProvider(client=_real_mistral(replies, seen, async_=True))
    _check_mistral_round_trip(
        lambda messages, **kw: asyncio.run(provider.arespond(messages, **kw)), seen
    )


def test_another_providers_turn_passes_the_real_mistral_sdk() -> None:
    seen: list[dict[str, Any]] = []
    replies = [_mistral_json({"role": "assistant", "content": "ok"}, "stop")]
    MistralProvider(client=_real_mistral(replies, seen)).respond(_claude_turn())
    _, assistant, result = seen[0]["messages"]
    assert "secret" not in json.dumps(seen[0])
    new_id = assistant["tool_calls"][0]["id"]
    assert _MISTRAL_ID.fullmatch(new_id) and result["tool_call_id"] == new_id


def test_mistral_respond_rejects_a_setting_the_real_sdk_does_not_take() -> None:
    seen: list[dict[str, Any]] = []
    provider = MistralProvider(client=_real_mistral([], seen))
    with pytest.raises(ValueError, match="output_config"):
        provider.respond([Message.user("q")], output_config={"effort": "high"})
    assert seen == []


def _literals(annotation: Any) -> set[str]:
    """The string literals anywhere in a type annotation."""
    if typing.get_origin(annotation) is typing.Literal:
        return {arg for arg in typing.get_args(annotation) if isinstance(arg, str)}
    found: set[str] = set()
    for arg in typing.get_args(annotation):
        found |= _literals(arg)
    return found


def test_mistral_response_fields_exist_on_the_sdk_types() -> None:
    from adapt_agent.optimization.providers import _MISTRAL_FINISH_REASONS

    sdk = _mistral_sdk()
    models = sdk.models
    finish = _literals(models.ChatCompletionChoice.model_fields["finish_reason"].annotation)
    assert {"stop", "tool_calls", "length", "model_length", "error"} <= finish
    # Every finish reason the SDK lists is mapped, except ``error``, which raises.
    assert finish - {"error"} <= set(_MISTRAL_FINISH_REASONS)
    assert "error" not in _MISTRAL_FINISH_REASONS
    assert {"content", "tool_calls"} <= set(models.AssistantMessage.model_fields)
    assert {"id", "function"} <= set(models.ToolCall.model_fields)
    assert {"name", "arguments"} <= set(models.FunctionCall.model_fields)
    assert {"thinking", "signature"} <= set(models.ThinkChunk.model_fields)
    assert {"tool_call_id", "name", "content"} <= set(models.ToolMessage.model_fields)
    assert "strict" in models.Function.model_fields
    assert {"prompt_tokens", "completion_tokens"} <= set(models.UsageInfo.model_fields)
    accepted = inspect.signature(sdk.Mistral(api_key="test").chat.complete_async).parameters
    assert {"tools", "reasoning_effort", "max_tokens"} <= set(accepted)


# -- contract tests: the real cohere client ------------------------------------------


def _cohere_json(message: dict[str, Any], finish: str) -> dict[str, Any]:
    return {
        "id": "c",
        "finish_reason": finish,
        "message": {"role": "assistant", **message},
        "usage": {"tokens": {"input_tokens": 9, "output_tokens": 2}},
    }


_COHERE_TOOL_TURN = {
    "tool_plan": "I will look up the order.",
    "content": [{"type": "thinking", "thinking": "hmm"}],
    "tool_calls": [
        {
            "id": "lookup_x7k2",
            "type": "function",
            "function": {"name": "lookup", "arguments": _ARGS},
        }
    ],
}


def _real_cohere(
    replies: list[dict[str, Any]], seen: list[dict[str, Any]], *, async_: bool = False
) -> Any:
    sdk = pytest.importorskip("cohere")
    import httpx

    queue = list(replies)

    def handler(request: Any) -> Any:
        seen.append(json.loads(request.content))
        return httpx.Response(200, json=queue.pop(0))

    transport = httpx.MockTransport(handler)
    if async_:
        return sdk.AsyncClientV2(
            api_key="test", httpx_client=httpx.AsyncClient(transport=transport)
        )
    return sdk.ClientV2(api_key="test", httpx_client=httpx.Client(transport=transport))


def _check_cohere_round_trip(respond: Any, seen: list[dict[str, Any]]) -> None:
    messages = [Message.user("where is 1042?")]
    first = respond(messages, tools=[_LOOKUP], system="be brief")
    assert first.stop_reason == "tool_use" and first.text == ""
    (call,) = first.tool_calls
    assert (call.id, call.arguments, call.raw) == ("lookup_x7k2", {"order_id": "1042"}, _ARGS)
    messages += [first.to_message(), Message("user", (ToolResultBlock("lookup_x7k2", "shipped"),))]
    second = respond(messages, tools=[_LOOKUP], system="be brief")
    assert (second.stop_reason, second.text) == ("end_turn", "Shipped.")
    assistant, result = seen[1]["messages"][2:]
    assert assistant == {"role": "assistant", **_COHERE_TOOL_TURN}
    assert result == {
        "role": "tool",
        "tool_call_id": "lookup_x7k2",
        "content": [{"type": "text", "text": "shipped"}],
    }
    assert seen[0]["strict_tools"] is True


def test_cohere_respond_round_trips_a_tool_call_through_the_real_sdk() -> None:
    seen: list[dict[str, Any]] = []
    replies = [
        _cohere_json(_COHERE_TOOL_TURN, "TOOL_CALL"),
        _cohere_json({"content": [{"type": "text", "text": "Shipped."}]}, "COMPLETE"),
    ]
    client = _real_cohere(replies, seen)
    provider = CohereProvider(client=client)
    # The SDK wraps ``chat`` on the client in a function that takes anything,
    # so the request is bound to the method the class declares.
    declared = type(client).chat
    kwargs, _ = provider._respond_request(
        declared, [Message.user("q")], [_LOOKUP], "s", {"top_p": 0.5, "brand_new": 1}
    )
    inspect.signature(declared).bind(client, **kwargs)
    assert kwargs["request_options"] == {"additional_body_parameters": {"brand_new": 1}}
    _check_cohere_round_trip(provider.respond, seen)
    assert provider.last_usage is not None and provider.last_usage.input_tokens == 9


def test_cohere_arespond_uses_the_real_async_client() -> None:
    seen: list[dict[str, Any]] = []
    replies = [
        _cohere_json(_COHERE_TOOL_TURN, "TOOL_CALL"),
        _cohere_json({"content": [{"type": "text", "text": "Shipped."}]}, "COMPLETE"),
    ]
    provider = CohereProvider(async_client=_real_cohere(replies, seen, async_=True))
    _check_cohere_round_trip(
        lambda messages, **kw: asyncio.run(provider.arespond(messages, **kw)), seen
    )


def test_cohere_settings_the_sdk_does_not_take_reach_the_real_request_body() -> None:
    seen: list[dict[str, Any]] = []
    replies = [_cohere_json({"content": [{"type": "text", "text": "ok"}]}, "COMPLETE")]
    provider = CohereProvider(client=_real_cohere(replies, seen))
    provider.respond([Message.user("q")], brand_new={"a": 1}, thinking={"type": "disabled"})
    assert seen[0]["brand_new"] == {"a": 1}
    assert seen[0]["thinking"] == {"type": "disabled"}


def test_cohere_builds_the_real_async_client_and_reads_the_sdk_types() -> None:
    sdk = pytest.importorskip("cohere")
    provider = CohereProvider(api_key="test", timeout=12.5)
    assert isinstance(provider._get_async_client(), sdk.AsyncClientV2)
    injected = CohereProvider(client=object())
    assert injected._get_async_client() is None  # a sync client injected: a thread instead
    from adapt_agent.optimization.providers import _COHERE_FINISH_REASONS

    finish = _literals(sdk.types.ChatFinishReason)
    assert {"COMPLETE", "TOOL_CALL", "STOP_SEQUENCE", "MAX_TOKENS", "ERROR", "TIMEOUT"} <= finish
    # Every finish reason the SDK lists is mapped, except the two that raise.
    assert finish - {"ERROR", "TIMEOUT"} <= set(_COHERE_FINISH_REASONS)
    fields = sdk.types.AssistantMessageResponse.model_fields
    assert {"content", "tool_plan", "tool_calls", "citations"} <= set(fields)
    assert {"tool_plan", "tool_calls", "content", "citations"} <= set(
        sdk.types.AssistantChatMessageV2.model_fields
    )
    assert {"tool_call_id", "content"} <= set(sdk.types.ToolChatMessageV2.model_fields)
    accepted = inspect.signature(sdk.AsyncClientV2.chat).parameters
    assert {"tools", "strict_tools", "p", "request_options"} <= set(accepted)
    # What the provider reads for a real client is that declared method.
    from adapt_agent.optimization.providers import _cohere_chat_signature

    assert _cohere_chat_signature(provider._get_async_client()) is sdk.AsyncClientV2.chat
