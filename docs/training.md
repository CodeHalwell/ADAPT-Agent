# Training a Model in the Harness (experimental)

Tuning changes an agent's prompts and settings. Reinforcement learning changes
the model itself: the agent does the same tasks many times over, each run gets a
score, and a trainer makes the better runs more likely.

The [harness](harness.md) plays the runs and scores them. It does not change any
weights: that is the trainer's job. What it adds is that the model learns in the
agent you will ship, with its tools, its limits and its gate.

---

## The record of a run

A trainer needs the exact tokens the model was given and wrote, and the
probability it gave each token it wrote. An agent whose model is a
`SampledPolicy` returns them with every run, in `RunResult.rollout`:

```python
from adapt_agent.harness import Agent, ScriptedPolicy, tool
from adapt_agent.harness.testing import reply, tool_calls


@tool
def order_status(order_id: str) -> str:
    """Look up an order."""
    return f"order {order_id} is paid"


# A policy that plays a script, so this runs offline.
policy = ScriptedPolicy([tool_calls(("order_status", {"order_id": "7"})), reply("It is paid.")])
result = Agent(model=policy, tools=[order_status]).run("Is order 7 paid?")

for segment in result.rollout.segments:
    print(segment.why, len(segment.tokens), "tokens,", sum(segment.sampled), "of them the model's")
```

`SampledPolicy(render, sample, parse)` is a provider made of three functions,
which a trainer's library already has: messages to token ids, token ids to a
sampled reply, and sampled ids back to text and tool calls. For Tinker they are
[filled in for you](#train-on-tinker).

- **Only the model's own words are trained on.** A reply from a fallback, a
  routed model or a sub-agent on another model is context. So is one that a hook
  changed, and a draft or a summary the harness turned down.
  `rollout.left_out` counts them. A tool call the gate blocked is kept: the model
  wrote it and has to learn from it.
- **Calls join into segments.** While each prompt starts with exactly the tokens
  so far, the calls make one sequence, which is trained on once. A summary, a
  sub-agent or a chat template that rewrites earlier turns starts another, and
  `rollout.breaks` counts how often and why. More segments cost more to train on.
- **A message must not write a control token.** Many tokenizers read `<|im_end|>`
  in a text as the token that ends a turn, so a web page could end its own turn and
  write the next one as the user. If you write `render` yourself, encode what a
  message says as plain text. The one for Tinker sees to it.
- **The trainer decides the sampling.** A `SampledPolicy` takes `max_tokens` and
  refuses any other setting, such as a temperature.
- **A reply that is cut off ends the run** with `stop_reason="max_tokens"`, so it
  can be scored. With any other provider it raises.
- **Reasoning is not the answer.** If your `parse` returns the model's reasoning as text,
  it becomes part of `result.output`. Return it as `RawBlock(SampledPolicy.name, reasoning)`
  (from `adapt_agent.core.messages`): `render` is still given it in the history, and
  `output` leaves it out.
- **A paused or resumed run is half a record.** Its `rollout.complete` is
  `False`, and it should not be trained on.

The record holds everything the model read and wrote, including what the gate
withheld. The harness never saves it: run logs, sessions, checkpoints and streams
leave it out. `rollout.to_dict()` gives it to you as JSON-safe data, and where
that goes is up to you.

---

## Tasks, worlds and rewards

A task is a golden row, so a dataset you already evaluate with will do. This
part needs no trainer, and is as useful for evaluation.

```python
import sqlite3
from contextlib import contextmanager

from adapt_agent.harness import Agent, Reward, RunContext, check_reward, collect, tool
from adapt_agent.harness.testing import tool_calls

tasks = [{"input": "Refund order 7.", "expected": [7]}, {"input": "Refund order 8.", "expected": [8]}]


@contextmanager
def shop(task):  # a new world for every run
    db = sqlite3.connect(":memory:", check_same_thread=False)
    db.execute("CREATE TABLE refunds (order_id INTEGER)")
    yield db
    db.close()


@tool
def refund(ctx: RunContext[sqlite3.Connection], order_id: int) -> str:
    """Refund an order."""
    ctx.deps.execute("INSERT INTO refunds VALUES (?)", (order_id,))
    return "refunded"


def build_agent(model):
    return Agent(model=model, tools=[refund])


def refund_made(run, task, db):  # what happened, not what the agent says happened
    return [order for (order,) in db.execute("SELECT * FROM refunds")] == task.expected


reward = Reward(refund_made)
```

**A world** is a function of the task that returns a context manager. What it
yields is the run's [`deps`](harness.md#dependencies-and-the-run-context). Every
run has one to itself, which stays open until the run has been graded and is then
cleared away. Tools run on worker threads, so it must allow that. A call or a tool
that overran its timeout may still be running, and keeps the world open until it ends.

**A reward** scores a run from 0 to 1, or from [less than 0](#penalties). Its parts are functions like the one
above, any [metric](evals.md), or both, averaged by `weights=` if you give
them. If a check in `require=` does not get a full score, the reward is the lowest
there is, whatever the rest says:

```python
from adapt_agent.optimization.trajectory import no_forbidden_tools

reward = Reward(refund_made, require=[no_forbidden_tools(["delete_*"])])
```

### Penalties

Some runs are worse than doing nothing: they refund the wrong order, or make up a field.
`bounds=(-1, 1)` lets a part return less than 0 for those:

```python
def refund_made(run, task, db):
    refunds = [order for (order,) in db.execute("SELECT * FROM refunds")]
    if refunds and refunds != task.expected:
        return -1.0  # the wrong order: worse than none
    return refunds == task.expected


reward = Reward(refund_made, bounds=(-1, 1))
```

- **The highest reward is always 1**, which is what "solved" means. The lowest is yours to
  set. A part that returns anything outside the bounds leaves its run ungraded.
- **A failed check in `require=`, or a run the gate stopped, gets the lowest reward.** If it
  got 0, a model could learn to break a rule to get out of a penalty.
- **A task that is never solved can still teach something**, if some of its runs were
  penalised and others were not. The summary lists such tasks on a line of their own.
- Evaluation and the optimiser see the penalties too, so a mean score can be less than 0.
  A search with `objective="cost"` refuses such a reward, as its test needs scores from 0 to 1.

### Test the reward first

A model trained on a score learns whatever gets the score. If a run can win
without doing the job, the model will find out. `check_reward` plays scripts in
place of the model, behind the same tools and gate, and raises unless every honest
script scores 1 and every cheat 0 or less:

```python
def solve(task):
    return [tool_calls(("refund", {"order_id": task.expected[0]})), "It is refunded."]


def only_says_so(task):
    return ["It is refunded."]


check_reward(build_agent, tasks, reward=reward, world=shop, honest=solve, cheats=[only_says_so])
```

Write a cheat for every way you can think of to look as if the job was done: doing
it twice, doing it to the wrong order, doing something else as well.

### Collect the runs

```python
groups = collect(build_agent(policy), tasks, reward=reward, world=shop, runs=8)
print(groups.summary())
```

`runs` is how often each task is tried. The model learns from the difference
between good and bad runs of the same task, so a task that is always or never
solved teaches it nothing, and the summary lists those.

- **A run that could not be graded has no reward.** Its world could not be set
  up, a provider was down, the grader raised, or a tool that overran its timeout was
  still changing the world. It is left out and listed with its error. A 0 would teach the model that its answer was wrong.
- **A run that reached its turn or token limit** is graded on what it did.
- **The gate stays on.** A run it stops gets the lowest reward, 0 by default. A call it blocks is in
  `run.blocked`, beside the reward, and changes it only if a check in `require=`
  looks for that.
- **Nobody is there to approve a call**, so an agent with `approve=DEFER` is
  refused.
- **A tool that fails** is answered with its error, as in any run. If that should
  not count against the model, have the reward raise when it finds one.

### Sample many runs at once

A model on your own GPU answers a batch of prompts in little more time than one. Give the
policy a `sample_batch`, and `collect` calls it with the prompts of all the runs that are
waiting for the model:

```python
from adapt_agent.harness import Sample, SampledPolicy


def sample_batch(prompts, max_tokens):  # a list of prompts, each a sequence of token ids
    replies = generate(prompts, max_tokens)  # one call to your model
    return [Sample(ids, logprobs) for ids, logprobs in replies]  # in the same order


policy = SampledPolicy(render, parse=parse, sample_batch=sample_batch)
groups = collect(build_agent(policy), tasks, reward=reward, world=shop, runs=8, concurrency=32)
```

- **`concurrency` is the largest batch,** as it is how many runs go at once. It is 8 unless
  you set it.
- **A batch goes when every run is waiting for the model,** or a second after the first of them
  began to. One slow tool does not hold the rest up for longer than that.
- **Batches go one at a time.** Prompts with different `max_tokens` never share one.
- A run's `max_seconds` counts the time it waits for a batch.
- `compare` samples in batches too. Anywhere else a prompt is sampled by itself: with
  `sample`, if you gave the policy one as well, or as a batch of one.

### Tune before you train

The same tasks, world and reward work in evaluation and in the optimiser. A tuned
prompt is a cheap baseline for training to beat, and the search is another look
for holes in the reward:

```python
from adapt_agent.optimization import evaluate_agent

report = evaluate_agent(build_agent(policy), tasks, metrics=reward, world=shop)
```

`agent.optimize(tasks, metrics=reward, world=shop)` takes them too. A row whose
world could not be set up is left out of the score.

---

## Train on Tinker

[Tinker](https://thinkingmachines.ai/tinker/) is a hosted service that samples and
updates an open model for you. The training loop runs on your own computer and
needs no GPU. It is paid for by the token, and needs an account and
`TINKER_API_KEY`. The loop is the Tinker cookbook's own, and
`adapt_agent.harness.tinker` gives it your agent's runs.

```bash
pip install "adapt-agent[tinker]"
```

The cookbook needs PyTorch, and on Linux that brings several GB of GPU libraries
with it. Nothing here uses them. To do without, install the CPU build first:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

With `build_agent`, `reward` and `shop` from above, and some tasks kept back:

```python
import asyncio
import logging

from tinker_cookbook.rl import train
from tml_renderers.renderers import Qwen35

from adapt_agent.harness.tinker import AgentTasks, Training

MODEL, RENDERER = "Qwen/Qwen3.5-4B", Qwen35(strip_thinking_from_history=False)

setup = Training(build_agent, tasks, reward=reward, world=shop, runs=8, test=held_out)
dataset = AgentTasks(setup=setup, model_name=MODEL, renderer=RENDERER, batch_size=16)
print(dataset.estimate(steps=36, max_tokens=1024))  # plays a few real runs, then gives a price

logging.getLogger("tinker_cookbook.rl.train").setLevel(logging.WARNING)
config = train.Config(
    model_name=MODEL,
    recipe_name="refunds",
    dataset_builder=dataset,
    learning_rate=4e-5,
    max_tokens=1024,
    remove_constant_reward_groups=True,
    log_path="runs/refunds",
)
asyncio.run(train.main(config))  # this is what costs money
```

- **Estimate first.** `estimate` plays a few tasks once each, counts the tokens
  and prices the whole of training, without the `test` tasks. It also shows how
  the untrained model does. If it never solves a task, there is nothing for it to
  learn from yet.
- **Choose the renderer made for the model.** It turns messages into the model's
  tokens and back, and comes from
  [`tml-renderers`](https://pypi.org/project/tml-renderers/), which the extra installs.
  `tml_renderers.get_default_renderer(MODEL)` gives a model's usual one.
- **Keep the model's reasoning if a run holds more than one question.** By default,
  Qwen3.5's renderer drops earlier reasoning once the user says something more, as
  the model's own chat template does. The history is then written differently, so what
  follows is trained on as a sequence of its own, which costs more. With
  `strip_thinking_from_history=False`, as above, the whole run stays one sequence.
  Tool calls do not split a run with either.
- **What the model wrote goes back as it was sampled,** token for token, even if its
  spacing was odd or a tool call could not be read. If the gate or a hook changed the
  message, the changed one goes back instead.
- **A text cannot write a turn.** Where a web page spells out `<|im_end|>`, the model
  reads those characters, and not the token that ends a turn. `Inkling2RoleColon` is the
  exception: it marks a turn with a plain word (`User:`), which any text can hold.
- **`remove_constant_reward_groups=True`** drops a task whose runs all scored the
  same. It costs money and teaches nothing, but the cookbook keeps it by default.
- **Everything the model reads and writes goes to Tinker,** what the gate withheld
  included. The cookbook also writes the full text of a few runs to its log for
  every batch, and has no setting for that. The `logging` line above keeps them out.
- **A run that could not be graded** is left out and reported as a rollout error. If
  that is every run of a task, training stops, so that you do not pay for a broken
  world. The cookbook's `catch_group_errors=True` carries on instead.
- **Watch more than the reward.** The cookbook logs `solved`, `blocked_calls`,
  `segments`, each part of the reward and how often each check in `require=`
  failed. It does so for each of the names in a row's `tags` as well.

### Was it worth it?

A model that does better on the tasks it was trained on has shown little.
`compare` runs the trained agent on the tasks you kept back, beside the ones it has
to beat:

```python
from adapt_agent.harness import compare
from adapt_agent.harness.tinker import hosted_policy

before = hosted_policy(MODEL, RENDERER)
after = hosted_policy(MODEL, RENDERER, weights="tinker://...")  # from checkpoints.jsonl

result = compare(
    build_agent(after),
    {"original": build_agent(before), "tuned prompt": tuned_agent},
    held_out,
    reward=reward,
    world=shop,
    runs=4,
)
print(result.better)
print(result.summary())
```

Each task's runs are averaged, and the averages are compared pair by pair with the
[test the optimisers use](evals.md). `better` is true only if the trained agent beat
every other one by more than chance. More runs make each average steadier, but only
more tasks can show a gain: with fewer than five it is never true. The summary also
gives what the reward leaves out: turns, tokens and blocked calls.

`compare` works with any provider, so it can judge a model trained elsewhere.

Example [`34`](https://github.com/CodeHalwell/ADAPT-Agent/blob/main/examples/34_harness_train_on_tinker.py)
has all of this in one script. It tests its reward offline, and spends nothing
until it is told to. The adapter is tested against the real cookbook with a
stand-in for the service. No model has been trained with it on Tinker yet.
