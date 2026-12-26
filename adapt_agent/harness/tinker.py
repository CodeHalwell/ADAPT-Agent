"""Training on Tinker, with an agent's own runs.

`Tinker <https://thinkingmachines.ai/tinker/>`_ is a hosted service that samples
and updates a model for you, so the training loop runs on your own computer with
no GPU. It is paid for by the token. The loop is the Tinker cookbook's; this
module gives it the runs::

    from tinker_cookbook.rl import train
    from tml_renderers.renderers import Qwen35
    from adapt_agent.harness.tinker import AgentTasks, Training

    setup = Training(build_agent, tasks, reward=reward, world=shop, runs=8, test=held_out)
    renderer = Qwen35(strip_thinking_from_history=False)
    dataset = AgentTasks(setup=setup, model_name=MODEL, renderer=renderer, batch_size=16)
    print(dataset.estimate(steps=50, max_tokens=1024))
    asyncio.run(train.main(train.Config(model_name=MODEL, dataset_builder=dataset, ...)))

It needs the ``tinker`` extra, and importing it without raises ``ImportError``.
It is not imported by ``adapt_agent.harness``, as it brings in PyTorch.

- **The renderer is one of** ``tml_renderers.renderers``: it turns messages into the
  model's tokens and back. Some drop the model's earlier reasoning when the user says
  something more, as Qwen3.5's does by default. The history is then written
  differently, so what follows is trained on by itself, which costs more. Tool calls
  do not have that effect.
- **What the model wrote goes back as it was sampled,** token for token, however it
  was spaced and whether or not its tool calls could be read. Only what the history
  no longer says as the model said it is written out again.
- **A run with no reward is left out** and reported as a rollout error. When
  every run of a task goes that way, training stops, unless the cookbook's
  ``catch_group_errors=True`` says to carry on: a broken world would
  otherwise be paid for and teach nothing.
- **Everything the model reads and writes goes to Tinker.** The cookbook also
  writes the full text of a few runs to its log for every batch. It has no
  setting for that, but this keeps them out::

      logging.getLogger("tinker_cookbook.rl.train").setLevel(logging.WARNING)
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from collections import OrderedDict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

try:
    import chz
    import tinker
    from tinker_cookbook.completers import (
        TinkerTokenCompleter,
        TokenCompleter,
        TokensWithLogprobs,
    )
    from tinker_cookbook.messages import ToolCall
    from tinker_cookbook.rl.types import (
        RLDataset,
        RLDatasetBuilder,
        RolloutError,
        RolloutLoop,
        Trajectory,
        TrajectoryGroup,
        Transition,
    )
    from tinker_cookbook.third_party.tml_renderers_compat import (
        conversation_prefix_with_tools,
        message_list_to_tinker_messages,
        tinker_messages_to_message_list,
    )
    from tinker_cookbook.utils.cost_estimation import TokenUsage, fetch_model_pricing
    from tml_renderers import chat
    from tml_renderers.parse_errors import ParseError
    from tml_renderers.renderer import Parser, Renderer
    from tml_renderers.tinker import token_spans_to_tinker_model_input
except ImportError as exc:
    raise ImportError(
        'adapt_agent.harness.tinker needs the Tinker cookbook: pip install "adapt-agent[tinker]"',
        name=exc.name,
    ) from exc

from adapt_agent.core.messages import (
    Block,
    Message,
    RawBlock,
    TextBlock,
    ToolResultBlock,
    ToolSpec,
    ToolUseBlock,
)
from adapt_agent.exceptions import AdaptError
from adapt_agent.harness._waiting import run_to_completion
from adapt_agent.harness.collecting import (
    BuildAgent,
    Collected,
    Group,
    ScoredRun,
    acollect,
    checked_tasks,
    require_trainable,
)
from adapt_agent.harness.policy import Prompt, Sample, SampledPolicy, text_arguments
from adapt_agent.harness.rewards import Reward
from adapt_agent.harness.rollout import SampledCall
from adapt_agent.harness.testing import ScriptedProvider
from adapt_agent.optimization.dataset import Example, GoldenDataset
from adapt_agent.optimization.worlds import World

# -- the model ---------------------------------------------------------------------


def cookbook_policy(
    completer: TokenCompleter, renderer: Renderer, *, model: str = "policy"
) -> SampledPolicy:
    """The model behind a cookbook ``completer``, as an agent's ``model``."""
    stop = renderer.stop()

    async def sample(prompt: Sequence[int], max_tokens: int | None) -> Sample:
        reply = await completer(
            tinker.ModelInput.from_ints(list(prompt)), stop, max_tokens=max_tokens
        )
        return Sample(
            reply.tokens,
            reply.maybe_logprobs or [],
            id=reply.sequence_id,
            truncated=reply.stop_reason == "length",
            cached=reply.prompt_cache_hit_tokens,
        )

    return SampledPolicy(Conversations(renderer).render, sample, model=model)


def hosted_policy(
    model_name: str,
    renderer: Renderer,
    *,
    weights: str | None = None,
    max_tokens: int = 1024,
    temperature: float = 1.0,
) -> SampledPolicy:
    """A model on Tinker, as an agent's ``model``: to compare one that was
    trained with one that was not. Sampling it costs money, and needs
    ``TINKER_API_KEY``.

    Args:
        model_name: The model, by the name Tinker knows it.
        renderer: The renderer it was, or will be, trained with.
        weights: The ``tinker://`` path of the trained weights the cookbook saved
            for sampling; the model as it comes when omitted.
        max_tokens: The most tokens in one reply.
        temperature: As the cookbook samples in training, by default.
    """
    service = tinker.ServiceClient()
    client = (
        service.create_sampling_client(base_model=model_name)
        if weights is None
        else service.create_sampling_client(model_path=weights)
    )
    completer = TinkerTokenCompleter(client, max_tokens=max_tokens, temperature=temperature)
    return cookbook_policy(completer, renderer, model=model_name)


# -- messages, as the model's tokens ----------------------------------------------------


class Conversations:
    """Writes the prompts of one policy's conversations, and reads the replies.

    What the model wrote goes back into the next prompt token for token. Written
    out again from its message it can come out different, in its spaces or in a tool
    call that could not be read, and the run would be trained on in pieces.

    The tokens are kept here, and not in the message: the gate can take a secret
    out of a message, which is also what sessions and logs hold. A message that was
    changed is written out as it now is.
    """

    #: How many replies to keep: only the latest of each conversation is needed.
    KEPT = 1_000

    def __init__(self, renderer: Renderer):
        self.renderer = renderer
        self._sampled: OrderedDict[bytes, chat.TokenSpan] = OrderedDict()

    def render(
        self, system: str | None, messages: Sequence[Message], tools: Sequence[ToolSpec]
    ) -> Prompt:
        spans, parser = self._written(system, messages, tools)
        ids: list[int] = token_spans_to_tinker_model_input(spans).to_ints()

        def parse(sampled: Sequence[int], offered: Sequence[ToolSpec]) -> list[Block]:
            blocks = read(self.renderer, parser, sampled, offered)
            # A turn that was cut off is still open, and nothing would close it.
            if ends_turn(self.renderer, sampled):
                reply = Message("assistant", tuple(blocks))
                self._keep(fingerprint(system, [*messages, reply], tools), [*ids, *sampled])
            return blocks

        return Prompt(ids, parse)

    def _keep(self, conversation: bytes, tokens: list[int]) -> None:
        self._sampled[conversation] = chat.TokenSpan(chat.EncodedTextTokenSpan(tokens))
        if len(self._sampled) > self.KEPT:
            self._sampled.popitem(last=False)

    def _written(
        self, system: str | None, messages: Sequence[Message], tools: Sequence[ToolSpec]
    ) -> tuple[chat.TokenSpans, Parser]:
        """The prompt's tokens, and the parser of the reply to it."""
        start = opening(system, tools)
        turns = to_cookbook(messages)
        said = max((n for n, m in enumerate(messages, 1) if m.role == "assistant"), default=0)
        before = [*start, *(part for turn in turns[:said] for part in turn)]
        after = [part for turn in turns[said:] for part in turn]
        sampled = self._sampled.get(fingerprint(system, messages[:said], tools))
        if sampled is not None and after and self._carries_on(start, after):
            spans, _, parser = self.renderer.bridge_to_next_turn(
                [sampled],
                tinker_messages_to_message_list(before),
                tinker_messages_to_message_list(after),
            )
            return spans, parser
        spans, parser = self.renderer.render_for_completion(
            tinker_messages_to_message_list([*before, *after])
        )
        return spans, parser

    def _carries_on(self, start: list[Any], after: list[Any]) -> bool:
        """Whether the renderer still writes all of the history once ``after`` is
        added to it. All of them do after a tool's result. After the user's words,
        some drop the model's earlier reasoning. A trial with the same tools says
        whether this one does."""
        if all(part["role"] == "tool" for part in after):
            return True
        thought = "Reasoning that is kept."
        asked = {"role": "user", "content": "x"}
        parts = [{"type": "thinking", "thinking": thought}, {"type": "text", "text": "x"}]
        trial: list[Any] = [*start, asked, {"role": "assistant", "content": parts}, asked]
        spans, _ = self.renderer.render_for_completion(tinker_messages_to_message_list(trial))
        ids = token_spans_to_tinker_model_input(spans).to_ints()
        return thought in self.renderer.tokenizer.decode(ids)


def fingerprint(
    system: str | None, messages: Sequence[Message], tools: Sequence[ToolSpec]
) -> bytes:
    """What tells a conversation from any other."""
    said = [(message.role, message.content) for message in messages]
    return hashlib.sha256(repr((system, said, tuple(tools))).encode()).digest()


def opening(system: str | None, tools: Sequence[ToolSpec]) -> list[Any]:
    """The tools and the system prompt, as the cookbook's messages."""
    if tools:
        specs: list[Any] = [
            {"name": t.name, "description": t.description, "parameters": dict(t.input_schema)}
            for t in tools
        ]
        prefix: list[Any] = conversation_prefix_with_tools(specs, system or "")
        return prefix
    return [{"role": "system", "content": system}] if system else []


def to_cookbook(messages: Sequence[Message]) -> list[list[Any]]:
    """Each of ``messages`` as the cookbook's messages: a tool result is one of its
    own, and says which tool it is from."""
    turns: list[list[Any]] = []
    called: dict[str, str] = {}
    for message in messages:
        called |= {call.id: call.name for call in message.tool_calls}
        heard = [
            (
                {
                    "role": "tool",
                    "content": block.content,
                    "tool_call_id": block.tool_use_id,
                    "name": called.get(block.tool_use_id),
                }
                if isinstance(block, ToolResultBlock)
                else {"role": "user", "content": block.text}
            )
            for block in message.content
            if isinstance(block, (TextBlock, ToolResultBlock))
        ]
        turns.append(heard if message.role == "user" else [spoken(message)])
    return turns


def spoken(message: Message) -> dict[str, Any]:
    """An assistant's message: its text and tool calls, and the reasoning if it is
    this model's own."""
    content = [
        {"type": "text", "text": block.text} if isinstance(block, TextBlock) else block.payload
        for block in message.content
        if isinstance(block, TextBlock)
        or (isinstance(block, RawBlock) and block.provider == SampledPolicy.name)
    ]
    calls = [
        ToolCall(
            id=call.id,
            function=ToolCall.FunctionBody(
                name=call.name, arguments=json.dumps(dict(call.arguments))
            ),
        )
        for call in message.tool_calls
    ]
    written: dict[str, Any] = {"role": "assistant", "content": content}
    return {**written, "tool_calls": calls} if calls else written


# -- the model's tokens, as a reply -------------------------------------------------------


def read(
    renderer: Renderer, parser: Parser, sampled: Sequence[int], tools: Sequence[ToolSpec]
) -> list[Block]:
    """The reply's content blocks. Whatever cannot be read stays as text: a broken
    tool call, reasoning in the middle of an answer, the end of a reply cut short."""
    try:
        parts, length = list(parser.parse_tokens(sampled)), len(sampled)
    except ParseError as error:
        parts = [part for part, _ in error.completed]
        length = sum(count for _, count in error.completed)
    turns = message_list_to_tinker_messages(chat.MessageList(parts))
    blocks = [block for turn in turns for block in from_cookbook(turn, tools)]
    end = len(sampled) - 1 if ends_turn(renderer, sampled) else len(sampled)
    unread = renderer.tokenizer.decode(sampled[length:end]).strip()
    return [
        *(block for block in blocks if not isinstance(block, ToolUseBlock)),
        *([TextBlock(unread)] if unread else []),
        *(block for block in blocks if isinstance(block, ToolUseBlock)),
    ]


def ends_turn(renderer: Renderer, sampled: Sequence[int]) -> bool:
    """Whether the last token is one that ends the model's turn."""
    stop = renderer.stop()
    return bool(sampled) and isinstance(stop, list) and sampled[-1] in stop


def from_cookbook(message: Any, tools: Sequence[ToolSpec]) -> list[Block]:
    """The cookbook's ``message`` as content blocks. An argument that its tool takes
    as text is text, as it will be in the history."""
    content = message["content"]
    parts = [{"type": "text", "text": content}] if isinstance(content, str) else content
    blocks: list[Block] = [
        TextBlock(part["text"]) if part["type"] == "text" else RawBlock(SampledPolicy.name, part)
        for part in parts
        if part.get("text") != ""
    ]
    schemas = {tool.name: tool.input_schema for tool in tools}
    calls = [
        ToolUseBlock(
            call.id or "",
            call.function.name,
            text_arguments(
                json.loads(call.function.arguments), schemas.get(call.function.name, {})
            ),
        )
        for call in message.get("tool_calls", ())
    ]
    return [*blocks, *calls]


# -- the runs -------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Training:
    """An agent's tasks, ready to train on: what :class:`AgentTasks` plays.

    Args:
        build_agent: Returns the agent on the model it is given. A function that
            can be imported, if the cookbook is to play runs in other processes.
        tasks: Golden rows to train on.
        reward: What scores a run. Try it with
            :func:`~adapt_agent.harness.collecting.check_reward` first.
        world: What gives each run its ``deps``.
        runs: Runs of each task, which are compared with one another.
        test: Golden rows kept back, which the cookbook scores every
            ``eval_every`` steps.

    A row's ``tags`` (a list of names) are what the cookbook groups its metrics
    by, to see which kinds of task are getting better.
    """

    build_agent: BuildAgent
    tasks: GoldenDataset | Iterable[Any] | str | Path
    _: dataclasses.KW_ONLY
    reward: Reward
    world: World | None = None
    runs: int = 8
    test: GoldenDataset | Iterable[Any] | str | Path | None = None

    def __post_init__(self) -> None:
        """Read the tasks once, as an estimate and the training both go through them."""
        object.__setattr__(self, "tasks", checked_tasks(self.tasks))
        if self.test is not None:
            object.__setattr__(self, "test", checked_tasks(self.test))

    def to_dict(self) -> dict[str, Any]:
        """What the cookbook writes to its log of the settings: no task is in it."""
        return {
            "runs": self.runs,
            "reward": list(self.reward.parts),
            "require": list(self.reward.require),
        }


class UngradedTaskError(AdaptError):
    """No run of a task could be graded, so there is nothing to learn from it."""


@dataclasses.dataclass(frozen=True)
class TaskRuns(RolloutLoop):
    """Every run of one task, as the cookbook asks for them."""

    setup: Training
    task: Example
    model_name: str
    renderer: Renderer

    async def run(self, policy: TokenCompleter) -> TrajectoryGroup:
        setup = self.setup
        played = await acollect(
            setup.build_agent(cookbook_policy(policy, self.renderer, model=self.model_name)),
            [self.task],
            reward=setup.reward,
            world=setup.world,
            runs=setup.runs,
            concurrency=setup.runs,
        )
        return trajectory_group(played.groups[0], checks=setup.reward.require)

    def logging_tags(self) -> list[str]:
        return [str(tag) for tag in self.task.metadata.get("tags", ())]


def trajectory_group(group: Group, *, checks: Iterable[str] = ()) -> TrajectoryGroup:
    """``group`` as the cookbook trains on it: the runs that were graded, and
    the errors of the rest. ``checks`` names what the reward requires.

    Raises:
        UngradedTaskError: No run was graded.
    """
    kept = [run for run in group.runs if run.reward is not None and calls_of(run)]
    errors = [
        RolloutError("NoReward", run.error or "the model was never asked")
        for run in group.runs
        if run.reward is None or not calls_of(run)
    ]
    if not kept:
        reasons = sorted({error.error_message for error in errors})
        raise UngradedTaskError(f"no run could be trained on: {'; '.join(reasons)}")
    return TrajectoryGroup(
        [trajectory(run) for run in kept],
        [float(run.reward or 0.0) for run in kept],
        [measures(run, checks) for run in kept],
        rollout_errors=errors,
    )


def calls_of(run: ScoredRun) -> tuple[SampledCall, ...]:
    """The run's calls, a segment at a time: the cookbook joins a call only to
    the one just before it."""
    return run.rollout.calls if run.rollout is not None and run.rollout.complete else ()


def trajectory(run: ScoredRun) -> Trajectory:
    calls = calls_of(run)
    steps = [
        Transition(
            ob=tinker.ModelInput.from_ints(list(call.tokens.prompt)),
            ac=TokensWithLogprobs(
                list(call.tokens.sampled),
                list(call.tokens.logprobs),
                sequence_id=call.tokens.sample_id,
                prompt_cache_hit_tokens=call.tokens.cached,
            ),
            reward=0.0,
            episode_done=place == len(calls),
        )
        for place, call in enumerate(calls, start=1)
    ]
    return Trajectory(steps, tinker.ModelInput.empty())


def measures(run: ScoredRun, checks: Iterable[str] = ()) -> dict[str, float | int]:
    """What the cookbook logs beside a run's reward, averaged over the batch.

    It averages each one over the runs that report it. So every run reports
    every check, while a part of the reward is left out of a run that a check
    failed, as it was not scored.
    """
    rollout = run.rollout
    assert rollout is not None
    return {
        "solved": float(run.solved),
        "blocked_calls": len(run.blocked),
        "segments": len(rollout.segments),
        "calls_left_out": rollout.left_out,
        **{f"part/{name}": score for name, score in run.parts.items()},
        **{f"failed/{name}": float(name in run.failed) for name in checks},
    }


# -- the dataset -------------------------------------------------------------------------


class TaskBatches(RLDataset):
    """Tasks, a batch at a time, in the order given."""

    def __init__(self, loops: Sequence[TaskRuns], batch_size: int):
        self.loops = loops
        self.batch_size = batch_size

    def get_batch(self, index: int) -> Sequence[TaskRuns]:
        return self.loops[index * self.batch_size : (index + 1) * self.batch_size]

    def __len__(self) -> int:
        return math.ceil(len(self.loops) / self.batch_size)


@chz.chz
class AgentTasks(RLDatasetBuilder):
    """The cookbook's ``dataset_builder``: an agent's tasks to train on.

    Args:
        setup: The agent, its tasks and the reward.
        model_name: The model, by the name Tinker knows it.
        renderer: What turns messages into the model's tokens and back: one of
            ``tml_renderers.renderers``, made for the model.
        batch_size: Tasks in each training step; ``setup.runs`` runs of each.
    """

    setup: Training
    model_name: str
    renderer: Renderer
    batch_size: int = 16

    def get_renderer(self) -> Renderer:
        """The renderer, for the cookbook to record with the weights it saves."""
        return self.renderer

    async def __call__(self) -> tuple[TaskBatches, TaskBatches | None]:
        require_trainable(self.setup.build_agent(ScriptedProvider()))
        test = self.setup.test
        return self._batches(self.setup.tasks), None if test is None else self._batches(test)

    def _batches(self, tasks: GoldenDataset | Iterable[Any] | str | Path) -> TaskBatches:
        # Each loop may be sent to another process, so it does not carry every task along.
        setup = dataclasses.replace(self.setup, tasks=(), test=None)
        loops = [
            TaskRuns(setup, task, self.model_name, self.renderer) for task in checked_tasks(tasks)
        ]
        return TaskBatches(loops, self.batch_size)

    def estimate(
        self,
        *,
        steps: int | None = None,
        max_tokens: int = 1024,
        sample: int = 8,
        policy: TokenCompleter | None = None,
    ) -> Estimate:
        """Play a few tasks once each, count the tokens, and say what training
        would cost. The runs are real, so this costs a little itself.

        Args:
            steps: Training steps; one pass over the tasks when omitted.
            max_tokens: The most tokens in one reply, as you will train with.
            sample: Tasks to play.
            policy: What to sample from, in place of the model on Tinker.
        """
        tasks = checked_tasks(self.setup.tasks)
        model = (
            hosted_policy(self.model_name, self.renderer, max_tokens=max_tokens)
            if policy is None
            else cookbook_policy(policy, self.renderer, model=self.model_name)
        )
        played = run_to_completion(
            lambda: acollect(
                self.setup.build_agent(model),
                tasks[:sample],
                reward=self.setup.reward,
                world=self.setup.world,
                runs=1,
            )
        )
        trained_on = len(tasks) if steps is None else tasks_in(steps, len(tasks), self.batch_size)
        return priced(self.model_name, played, trained_on * self.setup.runs)


# -- the price ------------------------------------------------------------------------------


def tasks_in(steps: int, tasks: int, batch_size: int) -> int:
    """How many tasks ``steps`` training steps play, over and over: the last
    batch of a pass can be a small one."""
    passes, rest = divmod(steps, math.ceil(tasks / batch_size))
    return passes * tasks + min(rest * batch_size, tasks)


@dataclasses.dataclass(frozen=True)
class Estimate:
    """What training would take, from a few runs.

    Attributes:
        played: The runs it is worked out from. If none solved its task, the
            model has nothing to learn from yet.
        runs: Runs in the whole of training.
        tokens: Tokens in the whole of training, by how they are charged:
            ``prefill``, ``cached``, ``sampled`` and ``trained``.
        usd: What they cost at today's prices, or ``None`` when the price is not
            known. Scoring the ``test`` tasks comes on top.
    """

    played: Collected
    runs: int
    tokens: Mapping[str, int]
    usd: float | None

    def __str__(self) -> str:
        price = "price not known" if self.usd is None else f"about ${self.usd:,.2f}"
        counted = ", ".join(f"{count:,} {kind}" for kind, count in self.tokens.items())
        return f"{self.runs:,} runs: {price}\ntokens: {counted}\n{self.played.summary()}"


def priced(model_name: str, played: Collected, runs: int) -> Estimate:
    """What ``runs`` runs like the ones ``played`` would cost."""
    recorded = [run.rollout for run in played.runs if run.rollout is not None]
    calls = [call.tokens for rollout in recorded for call in rollout.calls]
    if not calls:
        raise UngradedTaskError(
            f"no run reached the model, so nothing was counted\n{played.summary()}"
        )
    scale = runs / len(recorded)
    cached = sum(call.cached for call in calls)
    tokens = {
        "prefill": round(scale * (sum(len(call.prompt) for call in calls) - cached)),
        "cached": round(scale * cached),
        "sampled": round(scale * sum(len(call.sampled) for call in calls)),
        "trained": round(scale * sum(trained_tokens(recorded))),
    }
    rates = fetch_model_pricing(model_name)
    usage = TokenUsage(
        sampled=tokens["sampled"],
        prefill_cached=tokens["cached"],
        prefill_uncached=tokens["prefill"],
        trained=tokens["trained"],
    )
    return Estimate(played, runs, tokens, None if rates is None else rates.estimate_usd(usage))


def trained_tokens(rollouts: Iterable[Any]) -> Iterator[int]:
    """The length of each sequence that would be trained on."""
    return (len(segment.tokens) for rollout in rollouts for segment in rollout.segments)


__all__ = [
    "AgentTasks",
    "Estimate",
    "TaskRuns",
    "Training",
    "UngradedTaskError",
    "cookbook_policy",
    "hosted_policy",
]
