"""Training on Tinker, with an agent's own runs.

`Tinker <https://thinkingmachines.ai/tinker/>`_ is a hosted service that samples
and updates a model for you, so the training loop runs on your own computer with
no GPU. It is paid for by the token. The loop is the Tinker cookbook's; this
module gives it the runs::

    from tinker_cookbook.rl import train
    from adapt_agent.harness.tinker import AgentTasks, Training

    setup = Training(build_agent, tasks, reward=reward, world=shop, runs=8, test=held_out)
    dataset = AgentTasks(
        setup=setup, model_name=MODEL, renderer_name="qwen3_5_preserve_thinking", batch_size=16
    )
    print(dataset.estimate(steps=50, max_tokens=1024))
    asyncio.run(train.main(train.Config(model_name=MODEL, dataset_builder=dataset, ...)))

It needs the ``tinker`` extra, and importing it without raises ``ImportError``.
It is not imported by ``adapt_agent.harness``, as it brings in PyTorch.

- **Choose a renderer that keeps the model's reasoning** in the history (for
  Qwen3.5, ``qwen3_5_preserve_thinking``). One that drops it writes the history
  differently on every call, so every call is trained on by itself, at about
  twice the price.
- **A control token in a text gets a space.** Where a message spells out
  ``<|im_end|>``, the model reads ``< |im_end|>``, so that a web page cannot end
  its own turn and write the next.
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
import json
import math
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

try:
    import chz
    import tinker
    from tinker_cookbook import renderers, tokenizer_utils
    from tinker_cookbook.completers import (
        TinkerTokenCompleter,
        TokenCompleter,
        TokensWithLogprobs,
    )
    from tinker_cookbook.rl.types import (
        RLDataset,
        RLDatasetBuilder,
        RolloutError,
        RolloutLoop,
        Trajectory,
        TrajectoryGroup,
        Transition,
    )
    from tinker_cookbook.utils.cost_estimation import TokenUsage, fetch_model_pricing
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
from adapt_agent.harness.policy import (
    ControlTokens,
    Sample,
    SampledPolicy,
    as_text,
    plain,
    plain_message,
    starts_of,
    wants_text,
)
from adapt_agent.harness.rewards import Reward
from adapt_agent.harness.rollout import SampledCall
from adapt_agent.harness.testing import ScriptedProvider
from adapt_agent.optimization.dataset import Example, GoldenDataset
from adapt_agent.optimization.worlds import World

# -- the model ---------------------------------------------------------------------


def cookbook_policy(
    completer: TokenCompleter, renderer: renderers.Renderer, *, model: str = "policy"
) -> SampledPolicy:
    """The model behind a cookbook ``completer``, as an agent's ``model``."""
    stop = renderer.get_stop_sequences()
    marks = control_tokens(renderer)

    def render(
        system: str | None, messages: Sequence[Message], tools: Sequence[ToolSpec]
    ) -> list[int]:
        offered = [plain(tool, marks.every) for tool in tools]
        start = opening(renderer, as_text(system, marks.outside), offered)
        history = [part for each in messages for part in to_cookbook(plain_message(each, marks))]
        ids: list[int] = renderer.build_generation_prompt([*start, *history]).to_ints()
        return ids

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

    def parse(sampled: Sequence[int], tools: Sequence[ToolSpec]) -> list[Block]:
        message, _ = renderer.parse_response(list(sampled))
        return from_cookbook(message, renderer.tokenizer.decode(list(sampled)), tools)

    return SampledPolicy(render, sample, parse, model=model)


def hosted_policy(
    model_name: str,
    renderer_name: str,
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
        renderer_name: The renderer it was, or will be, trained with.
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
    return cookbook_policy(completer, renderer_for(model_name, renderer_name), model=model_name)


def renderer_for(model_name: str, renderer_name: str) -> renderers.Renderer:
    tokenizer = tokenizer_utils.get_tokenizer(model_name)
    return renderers.get_renderer(renderer_name, tokenizer, model_name=model_name)


# -- text that spells out a control token ------------------------------------------------

#: The tags a model puts its reasoning in.
_REASONING = ("<think>", "</think>")


def control_tokens(renderer: renderers.Renderer) -> ControlTokens:
    """The control tokens of ``renderer``'s model.

    Most renderers join a message's text to the tokens that start and end its
    turn, and encode the two as one string. A web page that spells out
    ``<|im_end|>`` and ``<|im_start|>`` would then end the turn it is in and
    write the next, as the user or as the model.
    """
    # The cookbook's own tokenizers have no such list, and read all text as plain text.
    added = getattr(renderer.tokenizer, "added_tokens_decoder", {})
    every = {id: token.content for id, token in added.items()}
    call = renderers.ToolCall.FunctionBody(name="x", arguments='{"x": "x"}')
    try:
        in_a_call = used(renderer, tool_calls=[renderers.ToolCall(id="x", function=call)])
    except Exception:  # noqa: BLE001 - a renderer that cannot write a tool call
        in_a_call = set()
    in_a_call -= {*used(renderer), *renderer.get_stop_sequences()}
    own = {*_REASONING, *(every[id] for id in in_a_call if id in every)}
    return ControlTokens(starts_of(every.values()), starts_of(set(every.values()) - own))


def used(renderer: renderers.Renderer, **said: Any) -> set[Any]:
    """The tokens of a short chat in which the model said ``said``."""
    asked = {"role": "user", "content": "x"}
    chat: list[Any] = [asked, {"role": "assistant", "content": "x", **said}, asked]
    return set(renderer.build_generation_prompt(chat).to_ints())


# -- messages, as the cookbook has them --------------------------------------------------


def opening(
    renderer: renderers.Renderer, system: str | None, tools: Sequence[ToolSpec]
) -> list[Any]:
    """The system prompt and tools, as the messages the model was taught to
    read them in."""
    if tools:
        specs = [
            {"name": t.name, "description": t.description, "parameters": dict(t.input_schema)}
            for t in tools
        ]
        prefix: list[Any] = renderer.create_conversation_prefix_with_tools(specs, system or "")
        return prefix
    return [{"role": "system", "content": system}] if system else []


def to_cookbook(message: Message) -> list[dict[str, Any]]:
    """``message`` as the cookbook's messages: each tool result is one of its own."""
    if message.role == "user":
        return [
            (
                {"role": "tool", "content": block.content, "tool_call_id": block.tool_use_id}
                if isinstance(block, ToolResultBlock)
                else {"role": "user", "content": block.text}
            )
            for block in message.content
            if isinstance(block, (TextBlock, ToolResultBlock))
        ]
    written: dict[str, Any] = {"role": "assistant", "content": spoken(message)}
    calls = [
        renderers.ToolCall(
            id=call.id,
            function=renderers.ToolCall.FunctionBody(
                name=call.name, arguments=json.dumps(dict(call.arguments))
            ),
        )
        for call in message.tool_calls
    ]
    return [{**written, "tool_calls": calls} if calls else written]


def spoken(message: Message) -> list[Any]:
    """The text of an assistant's message, and the reasoning if it is this
    model's own."""
    return [
        {"type": "text", "text": block.text} if isinstance(block, TextBlock) else block.payload
        for block in message.content
        if isinstance(block, TextBlock)
        or (isinstance(block, RawBlock) and block.provider == SampledPolicy.name)
    ]


def from_cookbook(message: Any, text: str, tools: Sequence[ToolSpec]) -> list[Block]:
    """The cookbook's parsed ``message`` as content blocks. ``text`` is what the
    model wrote. A tool call that could not be read stays as text."""
    content = message["content"]
    parts = [{"type": "text", "text": content}] if isinstance(content, str) else content
    blocks: list[Block] = [
        TextBlock(part["text"]) if part["type"] == "text" else RawBlock(SampledPolicy.name, part)
        for part in parts
        if part.get("text") != ""
    ]
    blocks += [TextBlock(call.raw_text) for call in message.get("unparsed_tool_calls", ())]
    calls = [
        ToolUseBlock(call.id or "", call.function.name, json.loads(call.function.arguments or "{}"))
        for call in message.get("tool_calls", ())
    ]
    return [*blocks, *as_written(calls, text, tools)]


#: An argument as Qwen's models write one, with no type.
_PARAMETER = re.compile(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", re.DOTALL)


def as_written(
    calls: Sequence[ToolUseBlock], text: str, tools: Sequence[ToolSpec]
) -> list[ToolUseBlock]:
    """``calls`` with each text argument as the model wrote it in ``text``.

    Some models write arguments with no type, and the cookbook reads any that
    look like JSON as JSON: the text ``1.10`` becomes a number, and a file's
    contents an object, so the tool would be given something else.
    """
    written = _PARAMETER.findall(text)
    if [name for name, _ in written] != [name for call in calls for name in call.arguments]:
        return list(calls)
    schemas = {tool.name: tool.input_schema.get("properties", {}) for tool in tools}
    values = iter(value for _, value in written)
    return [
        dataclasses.replace(
            call,
            arguments={
                name: raw if wants_text(schemas.get(call.name, {}).get(name, {}), value) else value
                for (name, value), raw in zip(call.arguments.items(), values, strict=False)
            },
        )
        for call in calls
    ]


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
    renderer_name: str

    async def run(self, policy: TokenCompleter) -> TrajectoryGroup:
        renderer = renderer_for(self.model_name, self.renderer_name)
        setup = self.setup
        played = await acollect(
            setup.build_agent(cookbook_policy(policy, renderer, model=self.model_name)),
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
        renderer_name: What turns messages into the model's tokens and back.
        batch_size: Tasks in each training step; ``setup.runs`` runs of each.
    """

    setup: Training
    model_name: str
    renderer_name: str
    batch_size: int = 16

    async def __call__(self) -> tuple[TaskBatches, TaskBatches | None]:
        require_trainable(self.setup.build_agent(ScriptedProvider()))
        test = self.setup.test
        return self._batches(self.setup.tasks), None if test is None else self._batches(test)

    def _batches(self, tasks: GoldenDataset | Iterable[Any] | str | Path) -> TaskBatches:
        # Each loop may be sent to another process, so it does not carry every task along.
        setup = dataclasses.replace(self.setup, tasks=(), test=None)
        loops = [
            TaskRuns(setup, task, self.model_name, self.renderer_name)
            for task in checked_tasks(tasks)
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
        renderer = renderer_for(self.model_name, self.renderer_name)
        model = (
            hosted_policy(self.model_name, self.renderer_name, max_tokens=max_tokens)
            if policy is None
            else cookbook_policy(policy, renderer, model=self.model_name)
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
