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
