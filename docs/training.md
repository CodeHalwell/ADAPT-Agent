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
sampled reply, and sampled ids back to text and tool calls.

- **Only the model's own words are trained on.** A reply from a fallback, a
  routed model or a sub-agent on another model is context. So is one that a hook
  changed, and a draft or a summary the harness turned down.
  `rollout.left_out` counts them. A tool call the gate blocked is kept: the model
  wrote it and has to learn from it.
- **Calls join into segments.** While each prompt starts with exactly the tokens
  so far, the calls make one sequence, which is trained on once. A summary, a
  sub-agent or a chat template that rewrites earlier turns starts another, and
  `rollout.breaks` counts how often and why. More segments cost more to train on.
- **The trainer decides the sampling.** A `SampledPolicy` takes `max_tokens` and
  refuses any other setting, such as a temperature.
- **A reply that is cut off ends the run** with `stop_reason="max_tokens"`, so it
  can be scored. With any other provider it raises.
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
cleared away. Tools run on worker threads, so it must allow that.

**A reward** scores a run from 0 to 1. Its parts are functions like the one
above, any [metric](evals.md), or both, averaged by `weights=` if you give
them. If a check in `require=` does not get a full score, the reward is 0,
whatever the rest says:

```python
from adapt_agent.optimization.trajectory import no_forbidden_tools

reward = Reward(refund_made, require=[no_forbidden_tools(["delete_*"])])
```

### Test the reward first

A model trained on a score learns whatever gets the score. If a run can win
without doing the job, the model will find out. `check_reward` plays scripts in
place of the model, behind the same tools and gate, and raises unless every honest
script scores 1 and every cheat 0:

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
  up, a provider was down, or the grader raised. It is left out and listed with its
  error. A 0 would teach the model that its answer was wrong.
- **A run that reached its turn or token limit** is graded on what it did.
- **The gate stays on.** A run it stops scores 0. A call it blocks is in
  `run.blocked`, beside the reward, and changes it only if a check in `require=`
  looks for that.
- **Nobody is there to approve a call**, so an agent with `approve=DEFER` is
  refused.
- **A tool that fails** is answered with its error, as in any run. If that should
  not count against the model, have the reward raise when it finds one.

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
