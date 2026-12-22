"""An offline model for testing agents: :class:`ScriptedProvider`.

``ScriptedProvider`` replays a script of model turns and records every request
it receives, so a test can drive the whole loop -- tools, the gate, stop
reasons, limits -- with no network and no key, and then check exactly what the
model was sent::

    from adapt_agent.harness import Agent, ScriptedProvider, tool
    from adapt_agent.harness.testing import call_tool, reply, tool_calls

    model = ScriptedProvider([
        tool_calls(call_tool("lookup_order", {"order_id": "1042"})),
        reply("Order 1042 has shipped."),
    ])
    agent = Agent(model=model, tools=[lookup_order])
    result = agent.run("Where is order 1042?")
    assert result.trajectory.tool_names == ["lookup_order"]
    assert model.requests[1].messages[-1].tool_results[0].content == '{"status": "shipped"}'

A script entry is a :class:`~adapt_agent.core.messages.ModelResponse`, a
string (a plain answer), a :class:`~adapt_agent.core.messages.ToolUseBlock`
(one tool call), or a function of the request returning one of those. The
whole script may also be a single such function, called for every request.

:class:`ScriptedPolicy` plays the same scripts as a model being trained, whose
runs return a :class:`~adapt_agent.harness.rollout.Rollout`.
"""

from __future__ import annotations

import dataclasses
import itertools
import json
import threading
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from adapt_agent.core.messages import (
    TRUNCATED_STOP_REASONS,
    Block,
    Message,
    ModelResponse,
    TextBlock,
    ToolSpec,
    ToolUseBlock,
)
from adapt_agent.harness.policy import Sample, SampledPolicy
from adapt_agent.optimization.providers import ModelProvider, TokenUsage

_call_ids = itertools.count(1)


@dataclasses.dataclass(frozen=True)
class RecordedRequest:
    """One request a :class:`ScriptedProvider` received.

    Attributes:
        messages: The conversation as sent, oldest first.
        tools: The tools offered.
        system: The system prompt.
        settings: The other request settings (``effort``, ``model``, ...).
    """

    messages: tuple[Message, ...]
    tools: tuple[ToolSpec, ...]
    system: str | None
    settings: dict[str, Any]

    @property
    def tool_names(self) -> list[str]:
        """The names of the tools offered."""
        return [spec.name for spec in self.tools]


#: What a script entry may be.
ScriptItem = ModelResponse | str | ToolUseBlock | Callable[[RecordedRequest], ModelResponse | str]


class ScriptExhausted(AssertionError):
    """The agent made more model calls than the script has turns."""


class ScriptedProvider(ModelProvider):
    """A model that replays a script and records what it was asked.

    Args:
        script: The turns to replay, in order, or one function called with
            each :class:`RecordedRequest`.
        model: The model name reported (``"scripted"``). Usage is priced
            for it like any other model, so a price set for it with
            :func:`~adapt_agent.optimization.pricing.set_model_prices` applies.

    Attributes:
        requests: Every request received, in order.
    """

    name = "scripted"
    #: Takes Anthropic's context settings, to test them against: it records them, never acts.
    context_editing = "anthropic"

    def __init__(
        self,
        script: Sequence[ScriptItem] | Callable[[RecordedRequest], Any] = (),
        *,
        model: str = "scripted",
        **kw: Any,
    ):
        kw.setdefault("temperature", None)
        super().__init__(model, **kw)
        self._function = script if callable(script) else None
        self._script: list[Any] = [] if callable(script) else list(script)
        self._position = 0
        self._lock = threading.Lock()
        self.requests: list[RecordedRequest] = []

    @property
    def remaining(self) -> int:
        """Script turns not yet used (0 for a function script)."""
        return max(len(self._script) - self._position, 0)

    def respond(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[ToolSpec] = (),
        system: str | None = None,
        **settings: Any,
    ) -> ModelResponse:
        request = RecordedRequest(tuple(messages), tuple(tools), system, dict(settings))
        with self._lock:
            self.requests.append(request)
            if self._function is not None:
                item: Any = self._function
            elif self._position < len(self._script):
                item = self._script[self._position]
                self._position += 1
            else:
                raise ScriptExhausted(
                    f"the script has {len(self._script)} turn(s) but model call "
                    f"{len(self.requests)} was made"
                )
        if callable(item) and not isinstance(item, (ModelResponse, ToolUseBlock)):
            item = item(request)
        response = as_response(item)
        usage = response.usage
        model = settings.get("model") or self.model
        recorded = self._record_usage(
            usage.input_tokens if usage is not None else 0,
            usage.output_tokens if usage is not None else 0,
            model=model,
        )
        return dataclasses.replace(
            response, usage=recorded, model=response.model or model, provider="scripted"
        )

    def complete(self, prompt: str, **overrides: Any) -> str:
        """The next turn's text, for code that uses the plain completion API."""
        return self.respond([Message.user(prompt)], system=overrides.get("system")).text


class ScriptedPolicy(SampledPolicy):
    """A model being trained, played from a script: a
    :class:`~adapt_agent.harness.policy.SampledPolicy` that needs no trainer.

    Its tokens are characters: a prompt is the system prompt and tools, then
    each message, as lines of JSON, so ``"".join(map(chr, segment.tokens))``
    reads as the conversation. A reply scripted with
    ``stop_reason="max_tokens"``, or longer than the agent's ``max_tokens``,
    is cut off.

    Args:
        script: As for :class:`ScriptedProvider`.

    Attributes:
        requests: Every request received, in order.
    """

    #: The log-probability given to every sampled token.
    LOGPROB = -0.5

    def __init__(
        self,
        script: Sequence[ScriptItem] | Callable[[RecordedRequest], Any] = (),
        *,
        model: str = "scripted-policy",
    ):
        super().__init__(render_lines, self._play, parse_line, model=model)
        self._scripted = ScriptedProvider(script)
        self._sample_ids = itertools.count(1)

    @property
    def requests(self) -> list[RecordedRequest]:
        return self._scripted.requests

    def _play(self, prompt: Sequence[int], max_tokens: int | None) -> Sample:
        head, *lines = "".join(map(chr, prompt)).splitlines()
        opening = json.loads(head)
        response = self._scripted.respond(
            [Message.from_dict(json.loads(line)) for line in lines],
            tools=[ToolSpec(**spec) for spec in opening["tools"]],
            system=opening["system"],
        )
        ids = list(map(ord, message_line(response.to_message())))
        limit = len(ids) if max_tokens is None else max_tokens
        return Sample(
            ids[:limit],
            [self.LOGPROB] * len(ids[:limit]),
            f"sample_{next(self._sample_ids)}",
            len(ids) > limit or response.stop_reason in TRUNCATED_STOP_REASONS,
        )


def message_line(message: Message) -> str:
    content = [block.to_dict() for block in message.content]
    return json.dumps({"role": message.role, "content": content}) + "\n"


def render_lines(
    system: str | None, messages: Sequence[Message], tools: Sequence[ToolSpec]
) -> list[int]:
    """A :class:`ScriptedPolicy`'s prompt, as character codes."""
    specs = [
        {"name": t.name, "description": t.description, "input_schema": dict(t.input_schema)}
        for t in tools
    ]
    head = json.dumps({"system": system, "tools": specs}) + "\n"
    return list(map(ord, head + "".join(map(message_line, messages))))


def parse_line(sampled: Sequence[int], tools: Sequence[ToolSpec]) -> tuple[Block, ...]:
    """A :class:`ScriptedPolicy`'s reply; one that was cut off is its text."""
    text = "".join(map(chr, sampled))
    try:
        return Message.from_dict(json.loads(text)).content
    except ValueError:
        return (TextBlock(text),)


def reply(
    text: str,
    *,
    stop_reason: str = "end_turn",
    usage: TokenUsage | tuple[int, int] | None = None,
) -> ModelResponse:
    """A model turn that answers with ``text``.

    Args:
        stop_reason: Any :data:`~adapt_agent.core.messages.STOP_REASONS`
            value, to script a truncated or refused turn.
        usage: ``(input_tokens, output_tokens)`` or a ``TokenUsage``.
    """
    content = (TextBlock(text),) if text else ()
    return ModelResponse(content, stop_reason, usage=as_usage(usage))


def call_tool(
    name: str, arguments: Mapping[str, Any] | None = None, *, id: str | None = None
) -> ToolUseBlock:
    """One tool call for :func:`tool_calls`; the id is generated when omitted."""
    return ToolUseBlock(
        id=id if id is not None else f"call_{next(_call_ids)}",
        name=name,
        arguments=dict(arguments or {}),
    )


def tool_calls(
    *calls: ToolUseBlock | tuple[str, Mapping[str, Any]],
    text: str = "",
    stop_reason: str = "tool_use",
    usage: TokenUsage | tuple[int, int] | None = None,
) -> ModelResponse:
    """A model turn that asks for ``calls`` (blocks, or ``(name, arguments)`` pairs)."""
    blocks: list[Any] = [TextBlock(text)] if text else []
    for call in calls:
        blocks.append(call if isinstance(call, ToolUseBlock) else call_tool(call[0], call[1]))
    return ModelResponse(tuple(blocks), stop_reason, usage=as_usage(usage))


def as_response(item: Any) -> ModelResponse:
    if isinstance(item, ModelResponse):
        return item
    if isinstance(item, str):
        return reply(item)
    if isinstance(item, ToolUseBlock):
        return tool_calls(item)
    raise TypeError(
        f"a script turn must be a ModelResponse, a str or a ToolUseBlock, not {type(item).__name__}"
    )


def as_usage(value: TokenUsage | tuple[int, int] | None) -> TokenUsage | None:
    if value is None or isinstance(value, TokenUsage):
        return value
    input_tokens, output_tokens = value
    return TokenUsage(input_tokens, output_tokens, 1)


__all__ = [
    "RecordedRequest",
    "ScriptExhausted",
    "ScriptItem",
    "ScriptedPolicy",
    "ScriptedProvider",
    "call_tool",
    "reply",
    "tool_calls",
]
