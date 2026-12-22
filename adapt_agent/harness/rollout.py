"""A record to train on: the exact tokens of a run, as :class:`Rollout`.

Reinforcement learning changes a model's weights from the runs it made, so a
trainer needs what the model was given and what it wrote, token by token, with
the probability it gave each token it wrote. An agent whose provider records
them (:class:`~adapt_agent.harness.policy.SampledPolicy`) returns them with
each run::

    result = agent.run("Refund order 7.")
    for segment in result.rollout.segments:
        segment.tokens, segment.sampled, segment.logprobs

- **What is kept.** The calls the *policy*, the model being trained, answered,
  and whose reply the run used as the model wrote it. A sub-agent on the same
  provider is the same policy. A call the gate blocked is kept: the model
  wrote it, and has to learn from it.
- **What is left out.** A call answered by anything else (a fallback, a routed
  model), one whose reply a hook changed or threw away, and one the harness
  turned down (a summary it could not use). What followed came from other
  words. :attr:`Rollout.left_out` counts them; the calls after them still show
  what the run used instead, as context.
- **Segments.** Calls join up while each prompt starts with exactly the tokens
  so far. A summary, a sub-agent or a prompt that writes the history
  differently starts a new segment, and :attr:`Rollout.breaks` says how often
  and why: a run in many pieces costs more to train on.
- **Private.** A rollout holds everything the model read and wrote, what the
  gate withheld included. The harness never writes it to disk: run logs,
  sessions, checkpoints and streamed results leave it out.
"""

from __future__ import annotations

import dataclasses
from collections import Counter
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from adapt_agent.harness.hooks import differs
from adapt_agent.optimization.providers import ProviderResponseError

if TYPE_CHECKING:
    from adapt_agent.core.messages import CallTokens, ModelResponse
    from adapt_agent.optimization.providers import ModelProvider

#: Why a segment starts: the run's first call, or a sub-agent's.
START = "start"
SUB_AGENT = "sub_agent"
#: Why a segment starts: a summary replaced the conversation, or the history was written differently.
SUMMARY = "summary"
REWRITTEN = "rewritten"


@dataclasses.dataclass(frozen=True)
class SampledCall:
    """One model call the policy answered.

    Attributes:
        tokens: Its exact tokens.
        agent: The name of the agent that made it (a sub-agent's own).
        turn: Which of that agent's turns it was made in, from 1.
        purpose: ``"turn"``, or ``"summary"`` for a call that summarised the
            conversation.
    """

    tokens: CallTokens
    agent: str
    turn: int
    purpose: str = "turn"

    @property
    def length(self) -> int:
        """How many tokens the prompt and the reply hold."""
        return len(self.tokens.prompt) + len(self.tokens.sampled)

    def follows(self, other: SampledCall) -> bool:
        """Whether this call's prompt starts with all of ``other``'s tokens."""
        seen = len(other.tokens.prompt)
        prompt = self.tokens.prompt
        return (
            prompt[:seen] == other.tokens.prompt
            and prompt[seen : other.length] == other.tokens.sampled
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent": self.agent,
            "turn": self.turn,
            "purpose": self.purpose,
            **self.tokens.to_dict(),
        }


@dataclasses.dataclass(frozen=True)
class Segment:
    """Calls that make one unbroken sequence of tokens, in order.

    Attributes:
        calls: The calls, each one's prompt starting with all of the last one's
            tokens.
        why: Why the segment starts: ``"start"``, ``"sub_agent"``,
            ``"summary"`` or ``"rewritten"``.
    """

    calls: tuple[SampledCall, ...]
    why: str = START

    @property
    def tokens(self) -> tuple[int, ...]:
        """The whole sequence: the last prompt, and the reply to it."""
        last = self.calls[-1].tokens
        return last.prompt + last.sampled

    @property
    def sampled(self) -> tuple[bool, ...]:
        """For each of :attr:`tokens`, whether the policy wrote it: only those
        are trained on."""
        return tuple(logprob is not None for logprob in self._logprobs())

    @property
    def logprobs(self) -> tuple[float, ...]:
        """For each of :attr:`tokens`, the log-probability the policy gave it;
        ``0.0`` for one it did not write."""
        return tuple(0.0 if logprob is None else logprob for logprob in self._logprobs())

    def _logprobs(self) -> list[float | None]:
        out: list[float | None] = []
        for call in self.calls:
            out += [None] * (len(call.tokens.prompt) - len(out))
            out += call.tokens.logprobs
        return out

    def to_dict(self) -> dict[str, Any]:
        return {"why": self.why, "calls": [call.to_dict() for call in self.calls]}


@dataclasses.dataclass(frozen=True)
class Rollout:
    """What a trainer is given of a run (see the module docstring).

    Attributes:
        run_id: The run's id.
        segments: The policy's calls, joined where they follow on: the run's
            own segments, then each sub-agent run's, one after another.
        left_out: Model calls that are not in :attr:`segments`.
        complete: Whether it covers the whole run. ``False`` for a run that is
            paused or was resumed: the rest is with the other stretch, so it
            should not be trained on.
    """

    run_id: str
    segments: tuple[Segment, ...] = ()
    left_out: int = 0
    complete: bool = True

    @property
    def calls(self) -> tuple[SampledCall, ...]:
        """Every call, a segment at a time."""
        return tuple(call for segment in self.segments for call in segment.calls)

    @property
    def breaks(self) -> Counter[str]:
        """How often a new segment had to start, by :attr:`Segment.why`."""
        return Counter(segment.why for segment in self.segments if segment.why != START)

    def to_dict(self) -> dict[str, Any]:
        """The rollout as JSON-safe data. It holds the whole conversation, so
        where it is written is for the caller to decide."""
        return {
            "run_id": self.run_id,
            "segments": [segment.to_dict() for segment in self.segments],
            "left_out": self.left_out,
            "complete": self.complete,
        }


class RolloutRecorder:
    """Keeps the policy's calls as a run makes them. Internal: one is shared by
    a run and the sub-agents below it.

    Each run's calls are kept apart (its *lane*), as sub-agents can run beside
    one another.
    """

    def __init__(self, policy: ModelProvider):
        self.policy = policy
        #: The id of the run the recorder belongs to, which that run sets.
        self.run_id = ""
        self.left_out = 0
        self._lanes: dict[str, list[SampledCall]] = {}
        # The runs whose latest model call was kept, which is the one drop() takes back.
        self._kept: set[str] = set()

    def add(
        self,
        lane: str,
        agent: str,
        turn: int,
        purpose: str,
        used: ModelResponse,
        replies: Sequence[tuple[ModelProvider, ModelResponse]],
    ) -> None:
        """Keep the call among ``replies`` (each with the provider that gave
        it) whose reply is the one ``used``, word for word.

        Raises:
            ProviderResponseError: The policy gave that reply with no tokens.
        """
        kept = None
        for provider, reply in replies:
            if provider is self.policy and as_written(reply, used):
                kept = self._tokens(reply)
        self.left_out += len(replies) - (kept is not None)
        self._kept.discard(lane)
        if kept is not None:
            self._lanes.setdefault(lane, []).append(SampledCall(kept, agent, turn, purpose))
            self._kept.add(lane)

    def _tokens(self, reply: ModelResponse) -> CallTokens:
        if reply.tokens is None:
            raise ProviderResponseError(
                "the policy's reply came without its tokens, so the run cannot be trained on",
                provider=self.policy.name,
                model=self.policy.model,
                stop_reason=reply.stop_reason,
            )
        return reply.tokens

    def drop(self, lane: str) -> None:
        """Take back the run's latest call, if it was kept: the harness turned its
        reply down."""
        if lane in self._kept:
            self._kept.discard(lane)
            self._lanes[lane].pop()
            self.left_out += 1

    def rollout(self, complete: bool = True) -> Rollout:
        """What has been recorded."""
        found = [
            segment
            for lane, calls in self._lanes.items()
            for segment in segments_of(calls, START if lane == self.run_id else SUB_AGENT)
        ]
        return Rollout(self.run_id, tuple(found), self.left_out, complete)


def as_written(reply: ModelResponse, used: ModelResponse) -> bool:
    """Whether the run used ``reply`` as the model wrote it."""
    return (
        reply.stop_reason == used.stop_reason
        and len(reply.content) == len(used.content)
        and not any(map(differs, reply.content, used.content))
    )


def segments_of(calls: Sequence[SampledCall], why: str) -> list[Segment]:
    """One run's ``calls`` as segments, the first of which starts because of ``why``."""
    joined: list[tuple[str, list[SampledCall]]] = []
    for call in calls:
        last = joined[-1][1][-1] if joined else None
        if last is None:
            joined.append((why, [call]))
        elif call.follows(last):
            joined[-1][1].append(call)
        else:
            joined.append((SUMMARY if last.purpose == "summary" else REWRITTEN, [call]))
    return [Segment(tuple(group), reason) for reason, group in joined]


__all__ = ["Rollout", "SampledCall", "Segment"]
