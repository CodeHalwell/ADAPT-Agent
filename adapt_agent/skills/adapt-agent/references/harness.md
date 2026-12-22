# Harness reference

`adapt_agent.harness` is an agent loop ADAPT-Agent runs itself. The governance
gate checks the input, each tool call, each approval, each tool result and the
final answer, and user code cannot route around it. It is **experimental**: any
release may change it. Prefer a framework binding
([guardrails.md](guardrails.md)) when the user already has a framework.

The full guide is `docs/harness.md` in the repository
(https://github.com/CodeHalwell/ADAPT-Agent/blob/main/docs/harness.md), and
examples 20 to 32 there run offline.

## Contents

- A minimal agent
- What a run returns
- Tools
- Approvals, pausing and resuming
- Conversations and streaming
- Typed output
- Limits, retries and context
- Fast and slow thinking
- Several agents
- Skills, MCP and memory
- Evaluating and tuning
- Testing
- Gotchas

## A minimal agent

```python
from adapt_agent.adversarial import AdversarialDefense
from adapt_agent.core import GovernanceGate, ToolPolicy
from adapt_agent.harness import Agent, tool


@tool
def lookup_order(order_id: str) -> dict:
    """The status of an order. Call this before discussing any order.

    Args:
        order_id: The order number, digits only.
    """
    return {"order_id": order_id, "status": "shipped"}


@tool
def refund(order_id: str, amount: float) -> str:
    """Refund an order. Call this only after the customer has confirmed the amount."""
    return f"Refunded {amount:.2f} on order {order_id}."


def build_agent() -> Agent:
    return Agent(
        name="support",
        model="anthropic",  # or "provider:model", or a ModelProvider
        system_prompt="You are a concise support agent.",
        tools=[lookup_order, refund],
        gate=GovernanceGate(
            defense=AdversarialDefense(),
            tool_policy=ToolPolicy(require_approval=["refund"]),
        ),
        approve=lambda decision, call: call.arguments["amount"] <= 50,
        max_turns=8,
    )
```

`result = agent.run("...")`, or `await agent.arun("...")` in async code. **Without
a `gate=`, every check runs but nothing is blocked**, so always pass one with
controls.

## What a run returns

`RunResult`: `output`, `data` (typed output), `stop_reason`, `messages`,
`trajectory.tool_names`, `decisions` (every gate verdict), `usage`, `cost_usd`
(`None` when no price is registered, never `0.0`), `tainted`, `taint_sources`,
`pending` and `checkpoint` (a paused run), `planned` (a dry run), `tools_offered`,
`retrieval` (what a dotfetch source chose), `run_id`.

`stop_reason` is `end_turn` or `stop_sequence` when the model finished. Otherwise
it is `refusal`, `max_turns`, `max_tool_calls`, `timeout`, `budget`, `pause_turn`,
`awaiting_approval`, `invalid_output` or, in a composition, `handoff`. Check it
before using `output`. A blocked input or answer raises `SecurityBlockedError`
(from `adapt_agent.exceptions`). A refused tool call does not: the model is told,
and carries on.

## Tools

- The schema comes from the type hints, the description from the docstring. A tool
  with no description is refused.
- `@tool(timeout=, strict=True, parallel_safe=True, read_only=True, untrusted=True, needs_approval=True, deferred=True)`.
  Mark a tool `parallel_safe` or `read_only` only if it just reads, and
  `untrusted` if it returns what somebody else wrote (web pages, email). Policy
  rules can then read `state['tainted']`.
- `agent.run(..., dry_run=True)` runs the model and the gate but only the
  `read_only` tools. `result.planned` lists the calls that would have run, asked
  for approval or waited (`call.kind`). It shows what the agent would try first,
  not what it would do with real results.
- A parameter annotated `RunContext` is filled in by the harness and hidden from
  the model. `ctx.deps` is what was passed as `run(..., deps=...)`, and `ctx.state`
  is the session's state.

## Approvals, pausing and resuming

- `approve=` takes a function `(decision, call) -> bool`, plain or async. Only
  `True` approves; without an approver, a call that needs one is refused.
- `approve=DEFER` pauses instead: the run returns with
  `stop_reason="awaiting_approval"`. Carry it on with
  `agent.resume(result.checkpoint, decisions={call.key: True})`, taking each key
  from `result.pending`. To resume in another process, build the agent the same way
  there with `checkpoints=SQLiteStore(path)`, and pass
  `agent.load_checkpoint(run_id)`.

## Conversations and streaming

```python
from adapt_agent.harness import RunFinished, SQLiteStore, TextEvent


async def chat(agent, message):
    with SQLiteStore("chats.db") as store:
        session = agent.session(store=store, key="customer-42")
        async for event in session.astream(message):
            match event:
                case TextEvent(text=text):
                    print(text)
                case RunFinished(result=run):
                    print(run.stop_reason)
```

Text arrives a turn at a time, once the gate has passed it. Let the `async for`
finish rather than returning from inside it: a stream left open keeps the session
busy, and leaving one early cancels the run.

## Typed output

`Agent(output_type=MyDataclass, output_validators=[check])` puts an object in
`result.data`. A validator raises `RetryOutput("why")` to have the model try again,
up to `output_retries` times. Then the run stops with `invalid_output`.

## Limits, retries and context

- `max_turns`, `max_tool_calls`, `max_seconds`, `budget=Budget(tokens=..., cost=...)`.
  A cost budget needs a price for each model, set with
  `adapt_agent.optimization.pricing.set_model_prices`.
- `retry=RetryPolicy(attempts=3)` and `fallbacks=["provider:model"]` cover transient
  errors only.
- `context=Summarize(trigger_tokens=...)` works with any provider.
  `ServerCompaction` and `ClearToolResults` need Anthropic.

## Fast and slow thinking

```python
from adapt_agent.harness import Agent, Ask, Route, Router, SystemOne


def build(tools):
    decisions = SystemOne()  # adapt-agent[system-one], TYPESAFE_API_KEY
    return Agent(
        model="anthropic:claude-opus-5-5",
        tools=tools,
        router=Router(
            decisions,
            routes=[Route("quick", "A greeting, or one lookup.", model="claude-haiku-5-5")],
        ),
        ask=[Ask(decisions, "Would this call be hard to undo?", tools=["refund_*"])],
    )
```

- The router picks a route from the screened input when a run starts. Low
  confidence, an error or a timeout means the agent's own model. A light run that
  struggles moves up to it once.
- An `Ask` can only turn an allowed call into one that needs approval, so give the
  agent an approver.
- `result.routing` lists the decisions. Tune the router with
  `agent.optimize(rows, metrics=[...], objective="cost")`.
- For a cost budget or a known `cost_usd`, register a price for the decision model
  too. Test with `ScriptedDecisions`.

## Several agents

- `other.as_tool(description="...")` in `tools=[...]` makes a sub-agent. Pass the
  tool, not the agent.
- `sequence(a, b)`, `parallel(a, b, join=...)` and `handoff(a, to=[b])` are in
  `adapt_agent.harness`; `loop(a, max_iterations=...)` is in
  `adapt_agent.harness.composition`. Each returns a `Composition` with the same
  `run` and `arun`.

## Skills, MCP and memory

- `skills=[".claude/skills"]` offers skills through a `load_skill` tool.
- `MCPServer.stdio(command, args, name="files", tools=[...])` or
  `MCPServer.http(url, name=...)` in `tools=`. Needs `adapt-agent[mcp]`. Its tools are
  named `mcp__<server>__<tool>`, so `ToolPolicy` globs apply.
- `DotFetchTools(fetcher, limit=5)` in `tools=` offers each run the few tools of a
  `dotfetch.DotFetch` registry that fit its input, as `dotfetch__<namespace>__<tool>`.
  `DotFetchSkills(fetcher, limit=3)` in `skills=` does the same for skills. Needs
  `adapt-agent[dotfetch]`. dotfetch's `requires_confirmation` needs approval here, and
  tools that are not the user's own functions are untrusted. Score the choice with
  the `tools_offered` metric and tune `<name>.dotfetch.limit`.
- `context_providers=[Memory(store=store, scope=lambda ctx: ctx.deps.user_id)]`
  keeps notes between runs, one scope for each user.

## Evaluating and tuning

`evaluate_agent(agent, rows, metrics=[...], deps=...)` needs no adapter.
`agent.optimize(rows, metrics=[...], out="tuned.yaml")` keeps only significant
gains, and `Agent(..., tuned="tuned.yaml")` loads the reviewed file.
`run_log=RunLog("runs.jsonl")` with `adapt harvest runs.jsonl` turns real runs into
candidate rows. See [optimization.md](optimization.md).

## Testing

```python
from adapt_agent.harness import Agent, ScriptedProvider, tool
from adapt_agent.harness.testing import reply, tool_calls


@tool
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b


model = ScriptedProvider([tool_calls(("add", {"a": 2, "b": 3})), reply("5")])
run = Agent(model=model, tools=[add]).run("What is 2 + 3?")

assert run.trajectory.tool_names == ["add"]
assert model.requests[1].messages[-1].tool_results[0].content == "5"
```

## Gotchas

- An allow list in `ToolPolicy` must name `load_skill`, `remember` and `recall` when
  the agent has skills or memory.
- A hook changes what happens, but cannot get anything past the gate, which checks
  what the hook returned.
- Saved sessions, checkpoints and memory stores are trusted input. Keep them where
  only the application can write.
- A run that pauses scores 0 in an evaluation. Give the agent an approver there.
