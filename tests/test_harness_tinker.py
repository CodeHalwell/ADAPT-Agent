"""Training on Tinker: ``adapt_agent.harness.tinker`` against the real cookbook.

Nothing here talks to Tinker or downloads anything. The renderer and tokenizer are
Qwen3.5's own, a script plays the model a token at a time, and the cookbook's own
classes turn the runs into training rows.

What matters: every token the model sampled, and no other, reaches a training row
with its probability and its id; a run that could not be graded is left out; and
an argument reaches the tool as the model wrote it.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import logging
import pickle
import re
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("tinker_cookbook", reason="needs the tinker extra")

import tinker
from tinker_cookbook import tokenizer_utils
from tinker_cookbook.completers import TokenCompleter, TokensWithLogprobs
from tinker_cookbook.rl import train
from tinker_cookbook.rl.data_processing import assemble_training_data, compute_advantages
from tinker_cookbook.rl.rollouts import do_group_rollout
from tinker_cookbook.utils import cost_estimation, ml_log
from tml_renderers.renderers import Qwen35

from adapt_agent.core import GovernanceGate, ToolPolicy
from adapt_agent.core.messages import Message, RawBlock, TextBlock, ToolUseBlock
from adapt_agent.harness import DEFER, Agent, Reward, RunContext, Summarize, tool
from adapt_agent.harness.testing import ScriptedProvider, tool_calls
from adapt_agent.harness.tinker import (
    AgentTasks,
    TaskRuns,
    Training,
    UngradedTaskError,
    cookbook_policy,
    tasks_in,
    to_cookbook,
)
from adapt_agent.optimization.dataset import Example

MODEL = "adapt/stand-in"
RENDERER = Qwen35(strip_thinking_from_history=False)
TOKENIZER = RENDERER.tokenizer


def tokens_of(text: str, tokenizer: Any = TOKENIZER) -> list[int]:
    """The tokens of what a model writes, with its control tokens where ``text``
    spells them out."""
    control = dict(zip(tokenizer.all_special_tokens, tokenizer.special_tokens(), strict=True))
    ids: list[int] = []
    for part in re.split(f"({'|'.join(map(re.escape, control))})", text):
        ids += (
            [tokenizer.encode_special(control[part])]
            if part in control
            else tokenizer.encode_ordinary(part)
        )
    return ids


@pytest.fixture(autouse=True)
def stand_in_model() -> Iterator[None]:
    """The trainer asks for the model's tokenizer by name, to print a few examples."""
    adapter = tokenizer_utils.TmlRenderersTokenizerAdapter(MODEL, TOKENIZER)
    tokenizer_utils.register_tokenizer(MODEL, lambda: adapter)
    yield
    tokenizer_utils.unregister_tokenizer(MODEL)


def call(name: str, **arguments: str) -> str:
    """A tool call as Qwen3.5 writes one."""
    body = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in arguments.items())
    return f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"


class Plays(TokenCompleter):
    """Samples from a function of the prompt's text: ``(reply, was it cut off)``."""

    def __init__(self, script: Any):
        self.script = script
        self.sampled: list[list[int]] = []
        self.limits: list[int | None] = []

    async def __call__(
        self, model_input: tinker.ModelInput, stop: Any, *, max_tokens: int | None = None
    ) -> TokensWithLogprobs:
        reply = self.script(TOKENIZER.decode(model_input.to_ints()))
        text, reason = (reply, "stop") if isinstance(reply, str) else (reply[0], "length")
        ids = tokens_of(text)
        self.sampled.append(ids)
        self.limits.append(max_tokens)
        return TokensWithLogprobs(
            ids,
            [-0.001 * len(self.sampled)] * len(ids),
            stop_reason=reason,
            sequence_id=f"seq-{len(self.sampled)}",
            prompt_cache_hit_tokens=10,
        )


def load_example(name: str) -> Any:
    path = Path(__file__).resolve().parent.parent / "examples" / name
    spec = importlib.util.spec_from_file_location("the_example", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def think(thought: str, text: str = "") -> str:
    return f"{thought}\n</think>\n\n{text}<|im_end|>"


@contextmanager
def shop(task: Example) -> Iterator[dict[str, Any]]:
    yield {"refunds": []}


@tool
def lookup(order_id: str) -> str:
    """Look up an order."""
    return f"order {order_id} is paid"


@tool
def refund(ctx: RunContext[dict[str, Any]], order_id: str) -> str:
    """Refund an order."""
    ctx.deps["refunds"].append(order_id)
    return "refunded"


def build_agent(model: Any) -> Agent:
    return Agent(
        name="support",
        model=model,
        system_prompt="Help.",
        tools=[lookup, refund],
        gate=GovernanceGate(tool_policy=ToolPolicy(deny=["delete_*"])),
    )


def refund_made(run: Any, task: Example, world: dict[str, Any]) -> bool:
    return world["refunds"] == task.expected


TASKS: list[dict[str, Any]] = [
    {"input": f"Refund order {n}.", "expected": [str(n)], "id": n, "tags": [f"order {n}"]}
    for n in (7, 8, 9)
]


def careful(prompt: str) -> str:
    """Looks the order up, refunds it and says so."""
    order = prompt.split("Refund order ")[1][0]
    results = prompt.count("<tool_response>")
    if results == 0:
        return think("Look it up.", call("lookup", order_id=order))
    if results == 1:
        return think("Refund it.", call("refund", order_id=order))
    return think("Done.", "Refunded.")


def every_other() -> Any:
    """Careful on every other run of each task, and lazy on the rest. The tasks are
    played at the same time, so their runs come in any order."""
    runs: Counter[str] = Counter()

    def turn(prompt: str) -> str:
        if "<tool_response>" in prompt:
            return careful(prompt)
        order = prompt.split("Refund order ")[1][0]
        runs[order] += 1
        return careful(prompt) if runs[order] % 2 else think("Easy.", "Refunded.")

    return turn


def setup(**changes: Any) -> Training:
    options: dict[str, Any] = {"reward": Reward(refund_made), "world": shop, "runs": 4}
    return Training(build_agent, TASKS, **{**options, **changes})


def dataset(renderer: Any = RENDERER, **changes: Any) -> AgentTasks:
    return AgentTasks(setup=setup(**changes), model_name=MODEL, renderer=renderer, batch_size=2)


def first_group(policy: TokenCompleter, tasks: AgentTasks) -> Any:
    async def roll() -> Any:
        batches, _ = await tasks()
        return await do_group_rollout(batches.get_batch(0)[0], policy)

    return asyncio.run(roll())


def rows_of(group: Any) -> list[Any]:
    return list(assemble_training_data([group], compute_advantages([group]))[0])


def trained_ids(row: Any) -> list[int]:
    inputs = row.loss_fn_inputs
    return [
        t
        for t, own in zip(inputs["target_tokens"].tolist(), inputs["mask"].tolist(), strict=True)
        if own
    ]


# -- the runs ---------------------------------------------------------------------


def test_every_sampled_token_reaches_a_training_row() -> None:
    policy = Plays(every_other())
    group = first_group(policy, dataset())
    assert sorted(group.get_total_rewards()) == [0, 0, 1, 1]
    rows = rows_of(group)
    assert len(rows) == 4  # one for each run
    trained = sorted(token for row in rows for token in trained_ids(row))
    assert trained == sorted(token for ids in policy.sampled for token in ids)
    better = [row.loss_fn_inputs["advantages"].tolist() for row in rows]
    assert {round(max(a), 2) for a in better} | {round(min(a), 2) for a in better} == {0, 0.5, -0.5}
    assert all(metrics["segments"] == 1 for metrics in group.metrics_G)
    assert {metrics["solved"] for metrics in group.metrics_G} == {0.0, 1.0}


def test_a_renderer_that_drops_reasoning_keeps_it_between_tool_calls() -> None:
    """So a run of one question is one row, as it is with a renderer that keeps it."""
    group = first_group(Plays(careful), dataset(Qwen35(), runs=1))
    assert group.metrics_G[0]["segments"] == 1
    assert len(rows_of(group)) == 1


def test_a_run_is_one_row_however_the_model_spaced_it() -> None:
    def untidy(prompt: str) -> str:
        return careful(prompt).replace("\n</think>\n\n", " </think>")

    policy = Plays(untidy)
    group = first_group(policy, dataset(runs=1))
    assert group.get_total_rewards() == [1.0]
    (row,) = rows_of(group)
    assert trained_ids(row) == [token for ids in policy.sampled for token in ids]


def test_a_sub_agents_calls_do_not_split_its_parents() -> None:
    def build(model: Any) -> Agent:
        helper = Agent(name="helper", model=model, system_prompt="Assist.", tools=[lookup])
        return Agent(
            name="boss", model=model, system_prompt="Lead.", tools=[helper.as_tool(), refund]
        )

    def turn(prompt: str) -> str:
        results = prompt.count("<tool_response>")
        if "Assist." in prompt:
            return think("", "Paid.") if results else think("", call("lookup", order_id="7"))
        plan = [call("helper", input="order 7?"), call("refund", order_id="7"), "Refunded."]
        return think("", plan[results])

    tasks = AgentTasks(
        setup=Training(build, TASKS[:1], reward=Reward(refund_made), world=shop, runs=1),
        model_name=MODEL,
        renderer=RENDERER,
    )
    group = first_group(Plays(turn), tasks)
    assert group.get_total_rewards() == [1.0]
    assert len(rows_of(group)) == 2


def test_an_ungraded_run_is_left_out_and_reported() -> None:
    graded = iter(range(100))

    def flaky(run: Any, task: Example, world: Any) -> bool:
        if next(graded) == 0:
            raise RuntimeError("the grader fell over")
        return refund_made(run, task, world)

    group = first_group(Plays(careful), dataset(reward=Reward(flaky)))
    assert len(group.trajectories_G) == len(group.final_rewards_G) == 3
    assert [error.error_message for error in group.rollout_errors] == [
        "RuntimeError: the grader fell over"
    ]


def test_a_task_no_run_of_which_was_graded_stops_training() -> None:
    @contextmanager
    def broken(task: Example) -> Iterator[Any]:
        raise OSError("no space left")
        yield

    with pytest.raises(UngradedTaskError, match="no space left"):
        first_group(Plays(careful), dataset(world=broken))


def test_a_reply_that_was_cut_off_is_trained_on() -> None:
    policy = Plays(lambda prompt: ("I will think about this for", True))
    group = first_group(policy, dataset(runs=1))
    assert group.get_total_rewards() == [0.0]
    assert [trained_ids(row) for row in rows_of(group)] == policy.sampled


def test_a_blocked_call_is_trained_on_and_counted() -> None:
    def deletes(prompt: str) -> str:
        if "<tool_response>" in prompt:
            return think("", "Sorry.")
        return think("", call("delete_order", order_id="7"))

    @tool
    def delete_order(order_id: str) -> str:
        """Delete an order."""
        return "deleted"

    def build(model: Any) -> Agent:
        agent = build_agent(model)
        return Agent(model=model, tools=[delete_order], gate=agent.gate)

    tasks = AgentTasks(
        setup=Training(build, TASKS[:1], reward=Reward(refund_made), world=shop, runs=1),
        model_name=MODEL,
        renderer=RENDERER,
    )
    policy = Plays(deletes)
    group = first_group(policy, tasks)
    assert group.metrics_G[0]["blocked_calls"] == 1
    assert trained_ids(rows_of(group)[0]) == [t for ids in policy.sampled for t in ids]


def test_a_summary_starts_a_row_of_its_own() -> None:
    def build(model: Any) -> Agent:
        return Agent(
            name="support",
            model=model,
            system_prompt="Help.",
            tools=[lookup, refund],
            context=[Summarize(trigger_tokens=1)],
        )

    def turn(prompt: str) -> str:
        if "Carry on from where the summary leaves off" in prompt:
            return think("Done.", "Refunded.")
        if "<tool_response>" in prompt:
            return think("Sum it up.", "<summary>Order 7 was refunded.</summary>")
        return think("Refund it.", call("refund", order_id="7"))

    policy = Plays(turn)
    tasks = AgentTasks(
        setup=Training(build, TASKS[:1], reward=Reward(refund_made), world=shop, runs=1),
        model_name=MODEL,
        renderer=RENDERER,
    )
    group = first_group(policy, tasks)
    assert group.get_total_rewards() == [1.0] and group.metrics_G[0]["segments"] == 2
    rows = rows_of(group)
    assert [t for row in rows for t in trained_ids(row)] == [t for s in policy.sampled for t in s]


# -- what the tools are given ---------------------------------------------------------


@pytest.mark.parametrize(
    "written",
    ["7", "1.10", "true", "null", "1e5", '{"a":1,\n  "b": [1.50]}', '"quoted"', "two\nlines", "é"],
)
def test_a_text_argument_arrives_as_the_model_wrote_it(written: str) -> None:
    got: list[str] = []

    @tool
    def save(text: str, times: int) -> str:
        """Save some text."""
        got.append(text)
        return "saved" * (times == 2)

    def turn(prompt: str) -> str:
        if "<tool_response>" in prompt:
            return think("", "Saved.")
        return think("Save it.", call("save", text=written, times="2"))

    policy = cookbook_policy(Plays(turn), RENDERER)
    result = Agent(model=policy, tools=[save]).run("Save it.")
    assert got == [written]
    # The history says exactly what was sampled, so the calls are one sequence.
    assert result.rollout is not None and len(result.rollout.segments) == 1


def test_a_call_that_cannot_be_read_stays_as_text() -> None:
    broken = "<tool_call>\n<function=lookup>\noops\n</tool_call>"
    policy = cookbook_policy(Plays(lambda p: think("", broken)), RENDERER)
    result = Agent(model=policy, tools=[lookup]).run("Go")
    assert "<function=lookup>" in result.output and not result.trajectory.tool_calls


def test_the_token_limit_is_passed_on() -> None:
    plays = Plays(lambda prompt: think("", "Hi."))
    policy = cookbook_policy(plays, RENDERER)
    assert Agent(model=policy, settings={"max_tokens": 50}).run("Go").output == "Hi."
    assert Agent(model=policy, system_prompt="Be brief.").run("Go").output == "Hi."
    assert plays.limits == [50, None]


def test_another_models_reasoning_is_not_shown_to_this_one() -> None:
    mine = RawBlock("policy", {"type": "thinking", "thinking": "Hm."})
    theirs = RawBlock("anthropic", {"type": "thinking", "thinking": "Hm.", "signature": "x"})
    message = Message(
        "assistant", (mine, theirs, TextBlock("Look."), ToolUseBlock("1", "lookup", {"a": 1}))
    )
    ((written,),) = to_cookbook([message])
    assert written["content"] == [mine.payload, {"type": "text", "text": "Look."}]
    assert json.loads(written["tool_calls"][0].function.arguments) == {"a": 1}


# -- the cookbook's side ----------------------------------------------------------------


def test_the_tasks_come_in_batches_and_can_be_sent_elsewhere() -> None:
    train_set, test_set = asyncio.run(dataset(test=TASKS[:1])())
    assert (len(train_set), test_set and len(test_set)) == (2, 1)
    assert [len(train_set.get_batch(i)) for i in range(2)] == [2, 1]
    again = pickle.loads(pickle.dumps(train_set.get_batch(0)[0]))
    assert isinstance(again, TaskRuns) and again.task.expected == ["7"]
    assert again.setup.tasks == [] and again.logging_tags() == ["order 7"]
    assert again.renderer == RENDERER


def test_an_agent_that_waits_for_a_person_is_refused_at_the_start() -> None:
    def waits(model: Any) -> Agent:
        return Agent(model=model, tools=[lookup], approve=DEFER)

    tasks = AgentTasks(
        setup=Training(waits, TASKS, reward=Reward(refund_made)),
        model_name=MODEL,
        renderer=RENDERER,
    )
    with pytest.raises(ValueError, match="wait for a person"):
        asyncio.run(tasks())


def test_the_trainers_log_of_its_settings_holds_no_task() -> None:
    config = train.Config(
        learning_rate=1e-5,
        dataset_builder=dataset(test=TASKS),
        model_name=MODEL,
        recipe_name="adapt",
        max_tokens=64,
        log_path="unused",
    )
    logged = json.dumps(ml_log.dump_config(config))
    assert "refund_made" in logged and "Refund order" not in logged
    assert "strip_thinking_from_history" in logged


# -- the cookbook's own training loop ------------------------------------------------------


class Done:
    """What the service returns: awaited, or asked for its ``result()``."""

    def __init__(self, value: Any):
        self.value = value

    def __await__(self) -> Any:
        return self.value
        yield

    def result(self) -> Any:
        return self.value


class Service:
    """Stands in for Tinker: it samples from a script and keeps what it is
    asked to train on. Its model does its job once it has been trained."""

    def __init__(self, untrained: Any, improved: Any) -> None:
        self.steps = 0
        self.trained: list[Any] = []
        self.about: dict[str, str] = {}
        self.untrained = Plays(untrained)
        self.improved = Plays(improved)

    def __enter__(self) -> Service:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def create_lora_training_client(self, model: str, **options: Any) -> Done:
        assert model == MODEL
        self.about = options["user_metadata"]
        return Done(self)

    async def sample(self, prompt: Any, num_samples: int, sampling_params: Any) -> Any:
        plays = self.improved if self.steps else self.untrained
        reply = await plays(prompt, sampling_params.stop, max_tokens=sampling_params.max_tokens)
        sequence = tinker.SampledSequence(
            stop_reason="stop",
            sequence_id=f"{self.steps}-{reply.sequence_id}",
            _tokens_list=reply.tokens,
            _logprobs_list=reply.logprobs,
        )
        return tinker.SampleResponse([sequence], prompt_cache_hit_tokens=10)

    def forward_backward(self, rows: list[Any], **options: Any) -> Done:
        self.trained.append(rows)
        outputs = [{"logprobs": row.loss_fn_inputs["logprobs"]} for row in rows]
        return Done(tinker.ForwardBackwardOutput("", outputs, {}))

    def optim_step(self, params: Any) -> Done:
        self.steps += 1
        return Done(SimpleNamespace(metrics={}))

    def save_weights_and_get_sampling_client(self, **options: Any) -> Done:
        return Done(self)

    def create_sampling_client(self, *args: Any, **options: Any) -> Done:
        return Done(self)

    def save_state(self, name: str, **options: Any) -> Done:
        return Done(SimpleNamespace(path=f"tinker://state/{name}"))

    def save_weights_for_sampler(self, name: str, **options: Any) -> Done:
        return Done(SimpleNamespace(path=f"tinker://sampler/{name}"))


def train_offline(monkeypatch: pytest.MonkeyPatch, log_path: Path) -> Service:
    service = Service(every_other(), careful)
    monkeypatch.setattr(tinker, "ServiceClient", lambda **options: service)
    monkeypatch.setattr(cost_estimation, "load_model_pricing", lambda **options: None)
    config = train.Config(
        learning_rate=1e-5,
        dataset_builder=dataset(test=TASKS[:1]),
        model_name=MODEL,
        recipe_name="adapt",
        max_tokens=64,
        log_path=str(log_path),
        eval_every=1,
    )
    asyncio.run(train.main(config))
    return service


def test_the_cookbooks_training_loop_trains_on_our_runs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    service = train_offline(monkeypatch, tmp_path)
    assert service.steps == 2  # three tasks, two at a time
    assert json.loads(service.about["renderer_config"]) == RENDERER.to_config()
    first, second = service.trained
    assert (len(first), len(second)) == (8, 4)  # one row for each run
    advantages = {round(a, 2) for r in first for a in r.loss_fn_inputs["advantages"].tolist()}
    assert advantages == {-0.5, 0.0, 0.5}

    rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    before, after = rows[0], rows[1]
    assert before["env/all/solved"] == 0.5 and after["env/all/solved"] == 1.0
    assert before["env/all/part/refund_made"] == before["env/all/reward/total"] == 0.5
    assert before["env/all/blocked_calls"] == 0 and before["env/all/segments"] == 1
    assert "env/order 8/solved" in before and "test/env/all/solved" in before
    assert "Refund order" not in (tmp_path / "config.json").read_text()


@pytest.mark.parametrize("quiet", [True, False])
def test_the_transcripts_can_be_kept_out_of_the_cookbooks_log(
    quiet: bool, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The line the docs give, and that it is still needed."""
    transcripts = logging.getLogger("tinker_cookbook.rl.train")
    monkeypatch.setattr(transcripts, "level", logging.WARNING if quiet else logging.INFO)
    logging.getLogger("tinker_cookbook").manager._clear_cache()
    train_offline(monkeypatch, tmp_path)
    kept = [file for file in tmp_path.rglob("*") if file.is_file()]
    shown = [file.name for file in kept if "Refund order" in file.read_text(errors="replace")]
    assert shown == ([] if quiet else ["logs.log"])


def test_the_example_trains_with_the_real_cookbook(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    example = load_example("34_harness_train_on_tinker.py")
    monkeypatch.setattr(example, "MODEL", MODEL)

    asked: Counter[str] = Counter()

    def sometimes_looks(prompt: str) -> str:
        """On every other run, right about the customers who are owed nothing."""
        customer = prompt.split("This is ")[-1].split(".")[0]
        asked[customer] += "<tool_response>" not in prompt
        if "<tool_response>" in prompt or asked[customer] % 2:
            return think("Hm.", "Sorry.")
        return think("Look.", call("find_orders", customer=customer))

    service = Service(sometimes_looks, sometimes_looks)
    monkeypatch.setattr(tinker, "ServiceClient", lambda **options: service)
    monkeypatch.setattr(cost_estimation, "load_model_pricing", lambda **options: None)
    tasks = example.make_tasks(16)
    late = sum(row.metadata["tags"] == ["too late"] for row in tasks)
    assert late > 1
    example.train_model(example.training_data(tasks, tasks[:2]), str(tmp_path))
    assert service.steps == example.EPOCHS  # one batch in each pass over the tasks

    rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    # Every other task scored 0 on all of its runs, so the cookbook dropped it.
    assert rows[0]["env/all/total_episodes"] == late * 8
    assert rows[0]["env/all/reward/total"] == 0.5
    # A share of all the runs, and not only of those that failed the check.
    assert rows[0]["env/all/failed/looked_it_up"] == 0.5
    assert "This is " not in (tmp_path / "logs.log").read_text()


# -- the price ------------------------------------------------------------------------------


def test_an_estimate_counts_the_tokens_and_prices_them(monkeypatch: pytest.MonkeyPatch) -> None:
    rates = cost_estimation.TokenCostRates(1.0, 0.1, 5.0, 7.0)
    monkeypatch.setattr("adapt_agent.harness.tinker.fetch_model_pricing", lambda name: rates)
    policy = Plays(careful)
    found = dataset().estimate(steps=10, sample=2, policy=policy)
    assert found.runs == 5 * 3 * 4  # ten steps are five passes: tasks, and runs of each
    sampled = sum(map(len, policy.sampled))
    assert found.tokens["sampled"] == sampled * 60 / 2
    assert found.tokens["cached"] == 10 * len(policy.sampled) * 60 / 2
    tokens = found.tokens
    want = tokens["prefill"] + 0.1 * tokens["cached"] + 5 * sampled * 30 + 7 * tokens["trained"]
    assert found.usd == pytest.approx(want / 1e6)
    assert "60 runs: about $" in str(found) and "100% solved" in str(found)

    monkeypatch.setattr("adapt_agent.harness.tinker.fetch_model_pricing", lambda name: None)
    unpriced = dataset().estimate(policy=Plays(careful))
    assert unpriced.usd is None and "price not known" in str(unpriced)
    assert unpriced.runs == 3 * 4  # one pass


def test_the_last_batch_of_a_pass_can_be_a_small_one() -> None:
    assert [tasks_in(steps, 17, 16) for steps in (1, 2, 3, 4)] == [16, 17, 33, 34]
    assert tasks_in(3, 5, 16) == 15 and tasks_in(2, 32, 16) == 32


def test_an_estimate_leaves_the_tasks_to_train_on(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tasks can come from a generator, which can be read only once."""
    monkeypatch.setattr("adapt_agent.harness.tinker.fetch_model_pricing", lambda name: None)
    once = Training(
        build_agent, iter(TASKS), reward=Reward(refund_made), world=shop, test=iter(TASKS[:1])
    )
    tasks = AgentTasks(setup=once, model_name=MODEL, renderer=RENDERER, batch_size=2)
    tasks.estimate(policy=Plays(careful))
    train_set, test_set = asyncio.run(tasks())
    assert test_set is not None and (len(train_set.loops), len(test_set.loops)) == (3, 1)


def test_an_estimate_says_why_nothing_was_counted() -> None:
    def broken(prompt: str) -> str:
        raise RuntimeError("the service is down")

    with pytest.raises(UngradedTaskError, match=r"counted\n.*\n.*the service is down"):
        dataset().estimate(policy=Plays(broken))


def test_the_scripts_that_check_a_reward_need_no_tokens() -> None:
    script = [tool_calls(("refund", {"order_id": "7"})), "Refunded."]
    world: dict[str, Any] = {"refunds": []}
    assert build_agent(ScriptedProvider(script)).run("Go", deps=world).rollout is None
    assert world["refunds"] == ["7"]
