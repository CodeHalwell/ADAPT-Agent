"""Provider-neutral conversation messages for tool-calling models.

These types are the common language between :meth:`ModelProvider.respond
<adapt_agent.optimization.providers.ModelProvider.respond>` and the agent
harness in :mod:`adapt_agent.harness`. A conversation is a sequence of
:class:`Message` objects, each holding content blocks: text, a tool call the
model asked for, a tool result sent back, or a provider block the harness does
not interpret (thinking, server-tool calls and so on).

**History is append-only and verbatim.** A block a provider produced keeps
``raw``, the provider's own JSON for it, and that provider sends ``raw`` back
unchanged on the next request. Anthropic's thinking blocks, for example, must
be returned exactly as they were received. A message records the provider that
produced it in :attr:`Message.provider`, so ``raw`` is only ever sent back to
the API it came from. Sent to a different provider, the neutral fields are used
instead and :class:`RawBlock` content is dropped.

Everything here is a frozen dataclass with a JSON-safe ``to_dict()`` and a
matching ``from_dict()``, so a transcript can be logged and reloaded.

:data:`StopReason` says why a model stopped, normalised across providers:

* ``end_turn`` -- finished its answer.
* ``tool_use`` -- wants the tool calls in this response run.
* ``pause_turn`` -- a long server-side turn was paused; send the history back
  unchanged to let it continue.
* ``max_tokens`` -- cut off at the output-token limit.
* ``context_window_exceeded`` -- cut off at the context window.
* ``refusal`` -- the model, or the vendor's safety system, declined.
* ``stop_sequence`` -- stopped at a caller-supplied stop sequence.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, get_args

if TYPE_CHECKING:
    from adapt_agent.optimization.providers import TokenUsage

#: Why a model stopped, normalised across providers (the values are listed in the module docstring).
StopReason = Literal[
    "end_turn",
    "tool_use",
    "pause_turn",
    "max_tokens",
    "context_window_exceeded",
    "refusal",
    "stop_sequence",
]

#: Every :data:`StopReason` value.
STOP_REASONS: frozenset[str] = frozenset(get_args(StopReason))

#: Stop reasons that mean the response was cut off.
TRUNCATED_STOP_REASONS: frozenset[str] = frozenset({"max_tokens", "context_window_exceeded"})

Role = Literal["user", "assistant"]


@dataclass(frozen=True)
class TextBlock:
    """Text written by the model, or by the user.

    Args:
        text: The text.
        raw: The provider's own JSON for this block, sent back verbatim to the
            provider that produced it. ``None`` for text the caller wrote.
    """

    text: str
    raw: Any = field(default=None, compare=False, repr=False)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"type": "text", "text": self.text}
        if self.raw is not None:
            out["raw"] = self.raw
        return out


@dataclass(frozen=True)
class ToolUseBlock:
    """A tool call the model asked for.

    Args:
        id: The provider's id for the call, echoed by its result.
        name: The tool's name.
        arguments: The arguments, parsed from JSON. Text that would not parse
            as a JSON object is kept under ``"_raw"`` (see :func:`parse_arguments`).
        raw: The provider's own form of the call (Anthropic: the block's JSON;
            OpenAI: the arguments exactly as sent), returned verbatim.
    """

    id: str
    name: str
    arguments: Mapping[str, Any] = field(default_factory=dict)
    raw: Any = field(default=None, compare=False, repr=False)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "type": "tool_use",
            "id": self.id,
            "name": self.name,
            "arguments": jsonable(dict(self.arguments)),
        }
        if self.raw is not None:
            out["raw"] = self.raw
        return out


@dataclass(frozen=True)
class ToolResultBlock:
    """The answer to one :class:`ToolUseBlock`.

    Args:
        tool_use_id: The ``id`` of the call this answers.
        content: What the model is shown, as text.
        is_error: ``True`` when the call failed, was refused or was not run.
            The model is still answered, so it can recover.
    """

    tool_use_id: str
    content: str
    is_error: bool = False

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "type": "tool_result",
            "tool_use_id": self.tool_use_id,
            "content": self.content,
        }
        if self.is_error:
            out["is_error"] = True
        return out


@dataclass(frozen=True)
class RawBlock:
    """A provider block the harness does not interpret, kept so it can be returned.

    Thinking and redacted-thinking blocks, server-tool calls and their results,
    compaction blocks: each must go back to its own API unchanged, and means
    nothing to any other.

    Args:
        provider: The wire format that produced it (``"anthropic"``, ...).
        payload: The block's JSON, as received.
    """

    provider: str
    payload: Any

    def to_dict(self) -> dict[str, Any]:
        return {"type": "raw", "provider": self.provider, "payload": self.payload}


#: Any content block.
Block = TextBlock | ToolUseBlock | ToolResultBlock | RawBlock


@dataclass(frozen=True)
class Message:
    """One turn of a conversation.

    Args:
        role: ``"user"`` or ``"assistant"``. Tool results travel in a user
            message, as they do on the Anthropic API.
        content: The blocks, in order.
        provider: For a message a provider produced, its wire format; ``raw``
            on the blocks is sent back only to that provider. ``None`` for
            messages the caller or the harness wrote.
    """

    role: Role
    content: tuple[Block, ...]
    provider: str | None = None

    def __post_init__(self) -> None:
        if self.role not in ("user", "assistant"):
            raise ValueError(f"Message.role must be 'user' or 'assistant', not {self.role!r}")
        if not isinstance(self.content, tuple):
            object.__setattr__(self, "content", tuple(self.content))

    @classmethod
    def user(cls, text: str) -> Message:
        """A user message holding ``text``."""
        return cls("user", (TextBlock(text),))

    @classmethod
    def assistant(cls, text: str) -> Message:
        """An assistant message holding ``text`` (for few-shot examples and history)."""
        return cls("assistant", (TextBlock(text),))

    @property
    def text(self) -> str:
        """The text blocks joined together."""
        return "".join(block.text for block in self.content if isinstance(block, TextBlock))

    @property
    def tool_calls(self) -> tuple[ToolUseBlock, ...]:
        """The tool calls in this message, in order."""
        return tuple(block for block in self.content if isinstance(block, ToolUseBlock))

    @property
    def tool_results(self) -> tuple[ToolResultBlock, ...]:
        """The tool results in this message, in order."""
        return tuple(block for block in self.content if isinstance(block, ToolResultBlock))

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "role": self.role,
            "content": [block.to_dict() for block in self.content],
        }
        if self.provider is not None:
            out["provider"] = self.provider
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Message:
        """Rebuild a message from :meth:`to_dict` output.

        A plain ``{"role": ..., "content": "text"}`` mapping is accepted too.
        """
        role = data.get("role")
        content = data.get("content")
        if isinstance(content, str):
            blocks: tuple[Block, ...] = (TextBlock(content),)
        elif isinstance(content, Iterable):
            blocks = tuple(block_from_dict(block) for block in content)
        else:
            raise ValueError("a message needs a 'content' string or list of blocks")
        provider = data.get("provider")
        return cls(role, blocks, provider if isinstance(provider, str) else None)  # type: ignore[arg-type]


def block_from_dict(data: Mapping[str, Any]) -> Block:
    """Rebuild one block from its ``to_dict()`` form."""
    if not isinstance(data, Mapping):
        raise ValueError(f"a content block must be a mapping, not {type(data).__name__}")
    kind = data.get("type")
    if kind == "text":
        return TextBlock(str(data.get("text", "")), raw=data.get("raw"))
    if kind == "tool_use":
        arguments = data.get("arguments")
        return ToolUseBlock(
            id=str(data.get("id", "")),
            name=str(data.get("name", "")),
            arguments=dict(arguments) if isinstance(arguments, Mapping) else {},
            raw=data.get("raw"),
        )
    if kind == "tool_result":
        return ToolResultBlock(
            tool_use_id=str(data.get("tool_use_id", "")),
            content=str(data.get("content", "")),
            is_error=bool(data.get("is_error", False)),
        )
    if kind == "raw":
        return RawBlock(str(data.get("provider", "")), data.get("payload"))
    raise ValueError(f"unknown content block type {kind!r}")


@dataclass(frozen=True)
class ToolSpec:
    """A tool as the model is told about it.

    Args:
        name: The tool's name.
        description: When and how to use it. The model reads this to decide
            whether to call the tool, so it is worth writing (and tuning).
        input_schema: A JSON Schema object for the arguments.
        strict: Ask the provider to guarantee arguments that match the schema,
            where it supports that.
    """

    name: str
    description: str
    input_schema: Mapping[str, Any]
    strict: bool = False


@dataclass(frozen=True)
class CallTokens:
    """The exact tokens of one model call, for training the model that made it
    (see :mod:`adapt_agent.harness.rollout`).

    They are the ones the model was given and gave back. Text turned into
    tokens again afterwards can come out different, so they are never worked
    out from a message.

    Args:
        prompt: The ids the model was given: the whole conversation so far.
        sampled: The ids it wrote.
        logprobs: The log-probability of each sampled id, as it was sampled.
        sample_id: The sampler's own name for the sample, if it gives one.
        cached: How many of the prompt's ids the sampler had cached, which
            cost less.

    Raises:
        ValueError: There is not one finite log-probability for each sampled
            id.
    """

    prompt: tuple[int, ...]
    sampled: tuple[int, ...]
    logprobs: tuple[float, ...]
    sample_id: str | None = None
    cached: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "prompt", tuple(self.prompt))
        object.__setattr__(self, "sampled", tuple(self.sampled))
        object.__setattr__(self, "logprobs", tuple(self.logprobs))
        if len(self.logprobs) != len(self.sampled):
            raise ValueError(
                f"{len(self.sampled)} sampled tokens came with {len(self.logprobs)} "
                "log-probabilities; training needs one for each"
            )
        if not all(math.isfinite(logprob) for logprob in self.logprobs):
            raise ValueError("a sampled token's log-probability is not a finite number")

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt": list(self.prompt),
            "sampled": list(self.sampled),
            "logprobs": list(self.logprobs),
            "sample_id": self.sample_id,
            "cached": self.cached,
        }


@dataclass(frozen=True)
class ModelResponse:
    """One model turn, as :meth:`ModelProvider.respond` returns it.

    Args:
        content: The blocks the model produced, in order.
        stop_reason: Why it stopped; one of :data:`STOP_REASONS`.
        usage: Token usage for this call, or ``None`` when unreported.
        model: The model that answered.
        provider: The wire format that produced it; carried onto the
            assistant message so ``raw`` goes back only to its own API.
        tokens: The call's exact tokens, from a provider that records them
            (:class:`~adapt_agent.harness.policy.SampledPolicy`); ``None``
            from any other.
    """

    content: tuple[Block, ...]
    stop_reason: str
    usage: TokenUsage | None = None
    model: str = ""
    provider: str = ""
    tokens: CallTokens | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.content, tuple):
            object.__setattr__(self, "content", tuple(self.content))
        if self.stop_reason not in STOP_REASONS:
            raise ValueError(
                f"unknown stop_reason {self.stop_reason!r}; expected one of "
                f"{sorted(STOP_REASONS)}"
            )

    @property
    def text(self) -> str:
        """The text blocks joined together."""
        return "".join(block.text for block in self.content if isinstance(block, TextBlock))

    @property
    def tool_calls(self) -> tuple[ToolUseBlock, ...]:
        """The tool calls the model asked for, in order."""
        return tuple(block for block in self.content if isinstance(block, ToolUseBlock))

    def to_message(self) -> Message:
        """This response as the assistant message to append to the history."""
        return Message("assistant", self.content, self.provider or None)


def parse_arguments(value: Any) -> dict[str, Any]:
    """Tool-call arguments as a dict.

    A mapping is copied. A JSON string is parsed. Anything that does not come
    out as a JSON object -- invalid JSON, an array, a bare number -- is kept
    under ``"_raw"`` so nothing the model sent is lost, and so argument
    validation can report it rather than the call failing later.
    """
    if isinstance(value, Mapping):
        return dict(value)
    if value is None or value == "":
        return {}
    if isinstance(value, (str, bytes, bytearray)):
        text = value.decode("utf-8", "replace") if isinstance(value, (bytes, bytearray)) else value
        try:
            parsed = json.loads(text)
        except (ValueError, RecursionError):
            return {"_raw": text}
        return parsed if isinstance(parsed, dict) else {"_raw": text}
    return {"_raw": value}


def messages_to_dicts(messages: Sequence[Message]) -> list[dict[str, Any]]:
    """``[m.to_dict() for m in messages]``."""
    return [message.to_dict() for message in messages]


def messages_from_dicts(data: Iterable[Mapping[str, Any] | Message]) -> list[Message]:
    """Rebuild messages from dicts; :class:`Message` objects pass through."""
    return [item if isinstance(item, Message) else Message.from_dict(item) for item in data]


def jsonable(value: Any) -> Any:
    """``value`` with anything JSON cannot hold turned into text."""
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, Mapping):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    return str(value)


__all__ = [
    "STOP_REASONS",
    "TRUNCATED_STOP_REASONS",
    "Block",
    "CallTokens",
    "Message",
    "ModelResponse",
    "RawBlock",
    "Role",
    "StopReason",
    "TextBlock",
    "ToolResultBlock",
    "ToolSpec",
    "ToolUseBlock",
    "block_from_dict",
    "messages_from_dicts",
    "messages_to_dicts",
    "parse_arguments",
]
