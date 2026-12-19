# Agent Harness (experimental)

The rest of ADAPT-Agent governs an agent that some framework runs: it hooks into
LangGraph, the OpenAI Agents SDK, CrewAI and the others wherever they let it.
The harness is the other way round. ADAPT-Agent runs the agent loop itself,
so:

- the gate sits at every point where data crosses into or out of the agent, and
  user code cannot route around it;
- every run comes back with its trajectory, token usage, cost and the gate's
  verdicts already recorded, so it can be scored and tuned with the
  [evaluation and optimisation](optimization.md) tools with no adapter.

It is a small loop, not another framework: one agent, your tools, one model
provider. It is **experimental** in 0.9.0, and its API may change before it is
declared stable. The design, including what is planned next, is in
[`design/harness.md`](https://github.com/CodeHalwell/ADAPT-Agent/blob/main/design/harness.md).

```python
from adapt_agent.harness import Agent, ScriptedProvider, tool
```

---

## Quick start

```python
from adapt_agent.adversarial import AdversarialDefense
from adapt_agent.core import GovernanceGate, ToolPolicy
from adapt_agent.harness import Agent, tool


@tool
def lookup_order(order_id: str) -> dict:
    """The status and total of an order. Call this before discussing any order.

    Args:
        order_id: The order number, digits only.
    """
    return {"order_id": order_id, "status": "shipped", "total": 30.0}


@tool
def refund(order_id: str, amount: float) -> str:
    """Refund an order. Call this only after the customer has confirmed the amount."""
    return f"Refunded {amount:.2f} on order {order_id}."


agent = Agent(
    name="support",
    model="anthropic:claude-opus-5-5",
    system_prompt="You are a concise support agent.",
    tools=[lookup_order, refund],
    gate=GovernanceGate(
        defense=AdversarialDefense(),
        tool_policy=ToolPolicy(require_approval=["refund"]),
    ),
    approve=lambda decision, call: call.arguments.get("amount", 0) <= 50,
    settings={"effort": "medium"},
    max_turns=8,
)

result = agent.run("Order 1042 arrived broken. Can I have my £30 back?")
print(result.output)
print(result.stop_reason, result.trajectory.tool_names, result.cost_usd)
```

`model` takes a provider object or a string: `"anthropic"`, `"openai"`, or
either with a model id after a colon. It must be a provider that supports
tool calling; in 0.9.0 that is `AnthropicProvider` and `OpenAIProvider` (and
providers built on it). Any other raises `ToolCallingUnsupported`.

`agent.run()` is synchronous and works inside a running event loop.
`await agent.arun()` is the async version.

[`examples/20_harness_offline.py`](https://github.com/CodeHalwell/ADAPT-Agent/blob/main/examples/20_harness_offline.py)
runs all of this offline on a scripted model.

---

## Tools

`@tool` turns a function into a `Tool`. The JSON Schema the model sees comes
from the type hints, and the descriptions from the docstring: the summary for
the tool, and the `Args:` section for each parameter. A tool without a
description is refused at definition time, because the model chooses tools by
their descriptions.

```python
from typing import Literal

from adapt_agent.harness import tool


@tool(strict=True, timeout=10)
def forecast(city: str, unit: Literal["c", "f"] = "c", days: int = 3) -> list[dict]:
    """A short weather forecast.

    Args:
        city: The city name, in English.
        unit: Celsius or Fahrenheit.
        days: How many days ahead, 1 to 7.
    """
    return [{"day": d, "high": 18} for d in range(days)]
```

Supported types: `str`, `int`, `float`, `bool`, `None`, `list`/`tuple`/`set`,
`dict[str, ...]`, `Literal`, `Enum`, unions and `Optional`, dataclasses,
`TypedDict`, `Annotated[T, "description"]`, and Pydantic models (anything with
`model_json_schema`). `*args`, positional-only parameters and recursive types
are refused. Type hints must be importable from the tool's module.

Options:

| Option | Effect |
|---|---|
| `name=`, `description=` | Override the function name and docstring. Names are 1–64 letters, digits, `_` or `-`. |
| `strict=True` | Sends a strict schema (every property required, optional ones nullable) for providers with strict decoding. Arguments are still validated leniently, so a model that leaves out an optional argument is not refused. |
| `timeout=` | Seconds the call may take. A tool that runs over is reported to the model as timed out. |

**Arguments are validated before anything else.** The model's arguments are
checked against the schema, then converted to the annotated types (a dict
becomes the dataclass, a string the enum member). Invalid arguments never reach
the gate or the tool: the model gets an error naming each bad field, but never
its value, and can try again.

**Results** that are not strings are sent as JSON. An exception from a tool is
reported to the model as `Tool 'name' failed: ExceptionType`, without its
message, which could carry a secret. `max_tool_result_chars=` cuts long results
before they join the history.

---

## The loop, and where the gate runs

Each turn, the harness sends the history to the model, appends the reply
exactly as it came back, runs the tools it asked for, and appends all their
results in one message. The history is only ever added to, never edited, so a
provider's prompt cache and any thinking blocks it sent back stay valid.

The gate runs at five fixed points:

| Checkpoint | Gate call | When it blocks |
|---|---|---|
| The input (with any history) | `review_input` | `SecurityBlockedError`; no model call is made |
| Each tool call | `check_tool_call` | The call is refused; the model is told why |
| An approval | `ToolDecision.resolve` and `approve` | The call is refused |
| Each tool result | `check_tool_result` | The result is withheld; the model sees a placeholder |
| The final answer | `review_output` | `SecurityBlockedError` |

A withheld result is replaced by `[withheld by ADAPT-Agent: the result of
'read_notes' was flagged: prompt_injection]`: the tool's name and the gate's
threat labels, never any of the result. With `on_block="raise"`, a refused call
or a withheld result raises `SecurityBlockedError` instead.

**The gate checks only what it is configured to check.** Without a `gate=`, the
agent gets a `GovernanceGate` with no controls: every checkpoint still runs and
allows everything. Pass a gate with a `defense`, a `firewall`, a
`policy_enforcer` or a `tool_policy` for it to block anything, as in the quick
start. See the [security model](security.md) and
[policy enforcement](policy.md).

**Policy rules see the run.** `check_tool_call` receives the run state as
`state`: `agent_id`, `turn`, `messages`, `tool_calls` and `tool_call_count`. A
rule can use it:

```python
from adapt_agent.core import GovernanceGate, PolicyEnforcer

policy = PolicyEnforcer()
policy.add_rule(
    "tool_budget",
    "No more than ten tool calls in one run",
    "state['tool_call_count'] >= 10",
    action="block",
)
gate = GovernanceGate(policy_enforcer=policy)
```

### Approvals

A call the gate says needs approval (`ToolPolicy(require_approval=[...])`, or a
policy rule with `action="ask"`) goes to `approve`:

- a function `(decision, call) -> bool`, sync or async, which can look at
  `call.name` and `call.arguments`;
- `True`, to approve every such call;
- `None` or `False` (the default), to refuse them.

Only a returned `True` approves. Anything else, including an approver that
raises, refuses the call. An ask with no approver is refused.

---

## Stop reasons and limits

`RunResult.stop_reason` says why the run ended:

| `stop_reason` | Meaning |
|---|---|
| `end_turn`, `stop_sequence` | The model finished. |
| `refusal` | The model declined. Any tool calls in that turn are not run. |
| `max_turns` | `max_turns` model calls were made (default 10). |
| `max_tool_calls` | `max_tool_calls` tool calls were handled (refused and invalid ones count); the rest of that turn's calls were answered without running. |
| `timeout` | `max_seconds` passed. A tool still running is answered as timed out. |
| `pause_turn` | The provider paused more than `max_pause_turns` times in a row (default 5). Shorter pauses are resumed automatically. |

A turn cut off by the token limit or the context window raises
`TruncatedResponseError`, and its tool calls are not run: they may be
incomplete.

---

## The result

`RunResult` holds:

| Field | Contents |
|---|---|
| `output` | The final text. |
| `messages` | The whole transcript. Pass it as `history=` to continue the conversation. |
| `trajectory` | Every tool call the model asked for, in order, refused and failed ones included, with what the model was told. `steps` is the number of model calls. |
| `decisions` | Every gate verdict on a call or a result (`GateVerdict`: `phase`, `tool_name`, `action`, `outcome`, `threats`, `approved`). |
| `usage`, `cost_usd` | Tokens summed over the run, and their cost. `cost_usd` is `None` when no price is known for the model, never `0.0`. |
| `model`, `run_id`, `duration_s`, `agent` | As named. `run_id` is also the trace id. |

`result.to_record()` gives the same as JSON-safe data, for logging.

```python
from adapt_agent.harness import Agent, ScriptedProvider
from adapt_agent.harness.testing import reply

agent = Agent(model=ScriptedProvider([reply("Hello."), reply("Still here.")]))
first = agent.run("Hi")
second = agent.run("Are you there?", history=first.messages)
print(second.output, len(second.messages))
```

---

## Testing with a scripted model

`ScriptedProvider` plays back the turns a model would write, so tests and
examples run offline and the same way every time. Give it a list of turns, or
a function from the request to a turn. It records every request in
`.requests`, so a test can check exactly what the model was sent.

```python
from adapt_agent.harness import Agent, ScriptedProvider, tool
from adapt_agent.harness.testing import reply, tool_calls


@tool
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b


model = ScriptedProvider([tool_calls(("add", {"a": 2, "b": 3})), reply("5")])
result = Agent(model=model, tools=[add]).run("What is 2 + 3?")

assert result.trajectory.tool_names == ["add"]
assert model.requests[1].messages[-1].tool_results[0].content == "5"
```

When the script runs out, `ScriptExhausted` is raised.

---

## Evaluation and optimisation

A harness agent is evaluated like any other agent. The extractors read a
`RunResult` directly, so trajectory metrics such as `tool_called` and
`tool_sequence` and the budget metrics work with no adapter:

```python
from adapt_agent.harness import Agent, ScriptedProvider, tool
from adapt_agent.harness.testing import reply, tool_calls
from adapt_agent.optimization import evaluate_agent, tool_called


@tool
def capital(country: str) -> str:
    """The capital city of a country."""
    return {"France": "Paris"}[country]


def model(request):
    if request.messages[-1].tool_results:
        return reply(request.messages[-1].tool_results[0].content)
    return tool_calls(("capital", {"country": "France"}))


agent = Agent(model=ScriptedProvider(model), tools=[capital])
rows = [{"input": "Capital of France?", "expected": "Paris"}]
report = evaluate_agent(agent, rows, metrics=["exact_match", tool_called("capital")])
print(report.aggregate)  # {'exact_match': 1.0, 'tool_called': 1.0}
```

The agent declares its own tunable parameters, bound to its own fields, so
`OptimizableAgent.from_agent(agent)` finds exactly these:

| Parameter | Kind | Candidates |
|---|---|---|
| `<name>.system_prompt` | prompt | The current prompt and `system_prompt_candidates`. |
| `<name>.model` | model | The current model and `model_candidates`. |
| `<name>.<setting>` | hyperparameter | What the provider offers: `effort` for current Claude models, `temperature` for OpenAI models that accept it. |
| `<name>.max_turns` | hyperparameter | 1 to twice the current value. |
| `<name>.tools` | tool | The tool set with one tool dropped at a time. An optimiser can only choose among the tools the agent was given, never add one. |
| `<name>.tool.<tool>.description` | prompt | Proposed by the optimiser. |
| `<name>.few_shot` | few-shot | Example turns, or a block of text appended to the system prompt. |

Any optimiser works on it. Example 20 tunes the system prompt with
`GridSearchOptimizer`.

---

## Tracing

Pass `observer=AgentObserver(...)` and each run records one trace (its
`trace_id` is `result.run_id`) and one tool span per tool call, with the gate's
verdicts on it, exactly as the framework bindings do. The
[OpenTelemetry bridge](observability.md#opentelemetry-bridge) exports them
unchanged.

---

## Not in 0.9.0

Planned for later releases, and listed in the design: streaming, running
`parallel_safe` tools concurrently, context management that keeps the history
append-only, user hooks, skills, more providers (Gemini, the OpenAI Responses
API), run logs that can be harvested into golden datasets, sub-agents, MCP
tools and taint tracking of untrusted results.
