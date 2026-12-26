"""A model that is being trained, as a provider: :class:`SampledPolicy`.

A trainer samples its model from token ids, not from messages. ``SampledPolicy``
turns the harness's messages into ids, has the trainer sample the reply, and
turns the ids back into a reply, so the tokens it records are exactly the ones
the model was given and gave back (see :mod:`~adapt_agent.harness.rollout`)::

    policy = SampledPolicy(render, sample, parse)
    agent = Agent(model=policy, tools=[refund_order])
    agent.run("Refund order 7.").rollout

It is three functions, and a trainer's library has all three:

- ``render(system, messages, tools)`` returns the prompt's token ids. A message
  that spells out a control token, such as ``<|im_end|>``, must not come out as
  that token: a web page could then end its turn and write the next;
- ``sample(prompt, max_tokens)`` returns a :class:`Sample`, or an awaitable of
  one. ``max_tokens`` is the agent's own setting, or ``None`` for the trainer's;
- ``parse(sampled, tools)`` returns the reply's content blocks.

:mod:`adapt_agent.harness.tinker` fills them in for Tinker, and
:class:`~adapt_agent.harness.testing.ScriptedPolicy` plays a script, offline.
"""

from __future__ import annotations

import dataclasses
import inspect
import itertools
import json
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from typing import Any, NamedTuple

from adapt_agent.core.messages import (
    Block,
    CallTokens,
    Message,
    ModelResponse,
    ToolSpec,
    ToolUseBlock,
)
from adapt_agent.harness._waiting import run_to_completion
from adapt_agent.optimization.providers import ModelProvider


@dataclasses.dataclass(frozen=True)
class Sample:
    """One reply, as a trainer's sampler gives it.

    Args:
        ids: The sampled token ids.
        logprobs: The log-probability of each.
        id: The sampler's own name for the sample, if it gives one.
        truncated: Whether it was cut off at the token limit.
        cached: How many of the prompt's ids the sampler had cached.
    """

    ids: Sequence[int]
    logprobs: Sequence[float]
    id: str | None = None
    truncated: bool = False
    cached: int = 0


#: The sampled ids, and the tools on offer, to the reply's blocks.
Parse = Callable[[Sequence[int], Sequence[ToolSpec]], Iterable[Block]]


class Prompt(NamedTuple):
    """What ``render`` may return in place of the ids alone, where how a reply is
    read depends on the prompt it answers."""

    ids: Sequence[int]
    parse: Parse


#: Messages and tools to the prompt's token ids.
Render = Callable[[str | None, Sequence[Message], Sequence[ToolSpec]], Sequence[int] | Prompt]
#: The prompt's ids, and the most tokens to sample, to the reply.
Sampler = Callable[[Sequence[int], int | None], Sample | Awaitable[Sample]]


class SampledPolicy(ModelProvider):
    """The model being trained, sampled a token at a time (see the module docstring).

    Each reply carries its exact tokens, so an agent that runs on it returns a
    :attr:`RunResult.rollout <adapt_agent.harness.RunResult.rollout>`.

    The trainer decides how the model is sampled. A request setting other than
    ``max_tokens`` (a temperature, an effort) raises ``ValueError``: ignoring
    it would record probabilities for a model that was sampled another way.

    A tool call written as plain text has no types, so a parser has to guess
    them, and reads the order number ``7`` as a number. Where the tool's schema
    asks for a string, such a value is put back into text.

    Args:
        render: Messages and tools to token ids.
        sample: Token ids to a :class:`Sample`; may be a coroutine function.
        parse: Sampled ids to content blocks. A tool call may leave its ``id``
            empty. Not needed if ``render`` returns a :class:`Prompt`.
        model: The model's name, for its price and for the record.
    """

    name = "policy"
    returns_tokens = True

    def __init__(
        self, render: Render, sample: Sampler, parse: Parse | None = None, *, model: str = "policy"
    ):
        super().__init__(model, temperature=None)
        self._render = render
        self._sample = sample
        self._parse = parse
        self._call_ids = itertools.count(1)

    def respond(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[ToolSpec] = (),
        system: str | None = None,
        **settings: Any,
    ) -> ModelResponse:
        return run_to_completion(
            lambda: self.arespond(messages, tools=tools, system=system, **settings)
        )

    async def arespond(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[ToolSpec] = (),
        system: str | None = None,
        **settings: Any,
    ) -> ModelResponse:
        refused = sorted(set(settings) - {"max_tokens"})
        if refused:
            raise ValueError(
                f"the trainer decides how its model is sampled, so {type(self).__name__} "
                f"takes no {', '.join(refused)}; set it in the trainer"
            )
        prompt, parse = self._prompt(system, messages, tools)
        sampled = self._sample(prompt, settings.get("max_tokens"))
        sample = await sampled if inspect.isawaitable(sampled) else sampled
        content, stop_reason = self._reply(sample, parse(sample.ids, tools), tools)
        return ModelResponse(
            content,
            stop_reason,
            usage=self._record_usage(len(prompt), len(sample.ids)),
            model=self.model,
            provider=self.name,
            tokens=CallTokens(
                prompt, tuple(sample.ids), tuple(sample.logprobs), sample.id, sample.cached
            ),
        )

    def _prompt(
        self, system: str | None, messages: Sequence[Message], tools: Sequence[ToolSpec]
    ) -> tuple[tuple[int, ...], Parse]:
        """The prompt's ids, and what reads the reply to it."""
        rendered = self._render(system, messages, tools)
        if isinstance(rendered, Prompt):
            return tuple(rendered.ids), rendered.parse
        if self._parse is None:
            raise TypeError(f"{type(self).__name__} needs `parse`, as `render` returned only ids")
        return tuple(rendered), self._parse

    def _reply(
        self, sample: Sample, parsed: Iterable[Block], tools: Sequence[ToolSpec]
    ) -> tuple[tuple[Block, ...], str]:
        """The reply's blocks and stop reason. A call in a reply that was cut
        off is left out: it may be cut off too."""
        blocks = tuple(parsed)
        if sample.truncated:
            whole = tuple(block for block in blocks if not isinstance(block, ToolUseBlock))
            return whole, "max_tokens"
        schemas = {tool.name: tool.input_schema for tool in tools}
        content = tuple(
            (
                self._call(block, schemas.get(block.name, {}))
                if isinstance(block, ToolUseBlock)
                else block
            )
            for block in blocks
        )
        called = any(isinstance(block, ToolUseBlock) for block in content)
        return content, "tool_use" if called else "end_turn"

    def _call(self, call: ToolUseBlock, schema: Mapping[str, Any]) -> ToolUseBlock:
        """``call`` with an id of its own and its text arguments as text."""
        return dataclasses.replace(
            call,
            id=call.id or f"call_{next(self._call_ids)}",
            arguments=text_arguments(call.arguments, schema),
        )

    def complete(self, prompt: str, **overrides: Any) -> str:
        """The reply to one prompt, as text."""
        return self.respond([Message.user(prompt)], **overrides).text


def text_arguments(arguments: Mapping[str, Any], schema: Mapping[str, Any]) -> dict[str, Any]:
    """``arguments`` with each value that ``schema`` says is a string put back
    into text (``7`` to ``"7"``, ``True`` to ``"true"``)."""
    properties = schema.get("properties", {})
    return {
        name: (
            json.dumps(value, ensure_ascii=False)
            if not isinstance(value, str) and wants_text(properties.get(name, {}), value)
            else value
        )
        for name, value in arguments.items()
    }


def wants_text(schema: Mapping[str, Any], value: Any) -> bool:
    """Whether a parameter with ``schema`` takes text, so that ``value`` should
    have been left as text. An optional one takes ``None`` as well."""
    kinds = {option.get("type") for option in schema.get("anyOf", [schema])}
    if value is None and "null" in kinds:
        return False
    return "string" in kinds and kinds <= {"string", "null"}


__all__ = ["Sample", "SampledPolicy"]
