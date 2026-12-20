# Design: `adapt_agent.harness`, a governed and measurable agent loop

**Status:** draft for discussion · **Date:** 18 December 2026 · **Target:** 0.9.0, marked experimental

This is a proposal, not documentation. Nothing described here exists yet, and
names may change. It lives outside `docs/` on purpose: the docs tests resolve
every `adapt_agent` import in a snippet, and these modules are not written.

## Summary

Add a small agent runtime to ADAPT-Agent: a loop that calls a model, runs the
tools it asks for, feeds the results back and decides when to stop. It sits
beside the seven framework integrations as a first-class eighth target. It
does not replace them.

The loop itself is not the interesting part, because every framework has one.
The reason to build this one is that the rest of ADAPT already exists and can
be built in rather than bolted on:

- **Governance by construction.** Every tool call and every tool result goes
  through the existing `GovernanceGate`, at fixed points that user code cannot
  reorder or skip.
- **Measurement by construction.** Every run yields a `Trajectory`, token usage,
  cost and the gate's verdicts as plain data, instead of something recovered
  from a framework's result object.
- **Tunable by construction.** Every setting is a declared `Parameter`, so
  `OptimizableAgent.from_agent()` finds exactly what can be tuned, with no
  best-effort introspection of framework internals.

Together these allow a loop that no framework closes for you:

1. run the agent;
2. record each step and check it with the gate;
3. turn failing runs into golden-dataset rows;
4. let the optimiser tune the declared settings;
5. keep only significance-tested changes, saved as a config;
6. load that config on the next start.

## Goals

1. **A correct loop across providers:** history is append-only, every tool
   call gets an answer, and every stop reason is handled explicitly.
2. **Governance at every seam,** fail-closed, using the existing gate unchanged.
3. **Native evaluation and optimisation:** `evaluate_agent(agent, data)` and
   `OptimizableAgent.from_agent(agent)` work with no adapter.
4. **Offline by default:** a scripted provider drives tests and examples, so
   they need no network and no key.
5. **Import-light, like the rest of the package:** no new required dependency,
   and vendor SDKs stay lazily imported.

## Non-goals

- **Matching LangGraph, Pydantic AI or the Claude Agent SDK feature for
  feature.** No graph DSL, no built-in file or shell tools, no UI.
- **A sandbox.** Tools are the user's own functions, and isolating them is the
  user's job.
- **Replacing the framework integrations.** They stay, and stay supported.
- **Every provider on day one.** Two to start with.

## Why not wrap an existing loop

- **The framework SDKs already have integrations.** The OpenAI Agents SDK and
  the Claude Agent SDK are already supported targets, and wrapping one would
  bring its loop's limits with it.
- **Anthropic's Tool Runner is Anthropic-only.** Anthropic's own guidance is to
  write the loop yourself when tool calls need human approval or custom
  logging, and that is exactly what the gate and the recording do.
- **Only an owned loop can screen a turn before it is shown.** With streaming,
  each turn's text can be held until it has been screened. The framework
  bindings cannot do this: CrewAI, for example, streams chunks before its hooks
  fire (see the streaming note in `integrations/crewai.py`).

## Where it sits

```text
adapt_agent/
  core/messages.py                         NEW  provider-neutral messages, content blocks, tool specs
  harness/                                 NEW
    __init__.py                                 Agent, tool, Tool, RunResult, ScriptedProvider
    agent.py                                    Agent: configuration, parameters(), run() / arun()
    loop.py                                     the turn loop (async core, sync wrapper)
    tools.py                                    @tool, JSON Schema from type hints, argument validation
    result.py                                   RunResult and its JSONL record
    testing.py                                  ScriptedProvider
  optimization/providers.py                     + respond() / arespond() on ModelProvider
  optimization/extractors.py                    + recognise a RunResult's trajectory
  optimization/introspection/harness.py    NEW  registers the harness with introspect()
```

**Dependency direction.** `harness` imports `core`, `optimization` and
`observability`. Nothing imports `harness`.

**Why the message types live in `core`.** The provider layer needs them, and
it must not import the harness: that would make `optimization` depend on
`harness` and invite an import cycle. `core.types` already holds the
framework-neutral types, so `core.messages` is the natural neighbour.

## Core types (`core/messages.py`)

These are frozen dataclasses, in the same style as `ToolDecision` and
`extractors.ToolCall`.

| Type | Fields | Notes |
| --- | --- | --- |
| `TextBlock` | `text`, `raw` | |
| `ToolUseBlock` | `id`, `name`, `arguments: dict`, `raw` | `arguments` is parsed from JSON. Text that won't parse is kept under `"_raw"`, as `ToolCall` already does. |
| `ToolResultBlock` | `tool_use_id`, `content: str`, `is_error: bool` | |
| `RawBlock` | `provider`, `payload` | Any block the harness does not interpret: thinking, redacted thinking, compaction, server-tool blocks, reasoning items. |
| `Message` | `role` (`"user"` or `"assistant"`), `content: tuple[Block, ...]` | |
| `ToolSpec` | `name`, `description`, `input_schema`, `strict` | |
| `ModelResponse` | `content`, `stop_reason`, `usage: TokenUsage`, `model`, `provider` | `tool_calls` gives the `ToolUseBlock`s in order. |
| `StopReason` | `end_turn`, `tool_use`, `pause_turn`, `max_tokens`, `context_window_exceeded`, `refusal`, `stop_sequence` | Normalised for each provider. |

**Rule: history is append-only and verbatim.** Each block keeps `raw`, the
provider's own object it came from, and the provider that produced a block
sends `raw` back unchanged. Two current API rules make this a requirement, not
a nicety:

- **Anthropic:** thinking blocks must be passed back unchanged. On the newest
  Claude models, editing earlier history makes the API refuse those blocks or
  drop them.
- **OpenAI:** the Responses API expects every output item, reasoning items
  included, to be sent back.

When history is sent to a different provider, any `RawBlock` from the old
provider is dropped. The only time that happens is when a saved session is
resumed on a different model.

## The model layer: `ModelProvider.respond()`

Today the provider layer offers only `complete(prompt) -> str`. It gains one
optional capability, added the same way `complete_json` was:

```python
class ModelProvider(ABC):
    def respond(self, messages, *, tools=(), system=None, **settings) -> ModelResponse:
        raise ToolCallingUnsupported(...)        # the same pattern as StructuredOutputUnsupported

    async def arespond(self, messages, *, tools=(), system=None, **settings) -> ModelResponse: ...

    @property
    def supports_tools(self) -> bool: ...

    def tunable_settings(self) -> list[SettingSpec]: ...   # name, candidates or bounds
```

**What `respond` gets from the existing base class:**
- the rate limiter (extend `__init_subclass__` so it wraps `respond` too);
- usage accounting into `last_usage` and `usage`;
- the remembered parameter rejections in `_call_remembering`;
- timeouts and the SDK's retry settings.

**Errors.** `respond` reports every stop reason in `ModelResponse.stop_reason`
and raises only for transport and API errors. Deciding what a truncated or
refused turn means is the loop's job (see the stop-reason table below). An
unknown stop reason raises `ProviderResponseError` naming it, rather than being
guessed at.

**First implementations:**

| Provider | API | Notes |
| --- | --- | --- |
| `AnthropicProvider` | Messages API: `tool_use` and `tool_result` blocks | All the `tool_result` blocks for one turn go back in a single user message. A failed or blocked call is answered with `is_error: true`, never dropped. The newest models reject forced `tool_choice` (`any` or `tool`), so the harness never relies on it. |
| `OpenAIProvider` | Chat Completions: `tool_calls` with JSON-string `arguments`, and `role: "tool"` replies | Azure, Groq, Together, OpenRouter and Ollama inherit it, since they speak only Chat Completions. The Responses API, for first-party OpenAI models, comes later. |
| `ScriptedProvider` | none | Replays a list of `ModelResponse`s, or a function of the request, and records every request it receives. It is the offline backbone of the tests and the example. |

Gemini, Bedrock, Mistral and the rest keep `complete()`, and their `respond()`
raises `ToolCallingUnsupported` until someone needs it.

**Each provider declares its tunable settings.** `tunable_settings()` lists the
settings a provider actually accepts:
- **Current Claude models:** `effort` and `max_tokens`, but not `temperature`.
  Anthropic's newer API version rejects sampling parameters on every model, and
  recent models accept only the defaults anyway.
- **OpenAI-compatible models:** `temperature` is included unless
  `_model_rejects_sampling(model)` says the model refuses it.

Any other setting passes through to the API untouched.

## Tools (`harness/tools.py`)

```python
@tool
def get_weather(city: str, unit: Literal["c", "f"] = "c") -> str:
    """Current weather for a city. Call this when the user asks about the weather now."""
```

- **Schema.** Built from the signature. Supported: `str`, `int`, `float`,
  `bool`, `list[T]`, `dict`, `Literal` (as an enum), dataclasses and
  `TypedDict`. `Optional` parameters and parameters with defaults are not
  required. Objects with `model_json_schema()` (Pydantic models) are detected
  by that method, so Pydantic is never imported.
- **Validation first.** Arguments are checked against the schema before
  anything else happens, because both Anthropic and OpenAI warn that a model can
  produce invalid or incomplete arguments. An invalid call is not run, and the
  model gets an error result it can recover from.
- **Options:**
  - `name` and `description`;
  - `strict`: emit a strict schema where the provider supports one;
  - `parallel_safe`: a read-only tool that may run concurrently (default
    `False`);
  - `timeout`;
  - `untrusted`: mark the tool's results as a taint source (M3).
- **Results.** Plain functions and `async def` functions both work. A result
  that isn't a string is sent to the model as JSON, and the original value is
  kept in the trajectory.

## The loop (`harness/loop.py`)

```text
arun(agent, input, history=()):
    start an invoke_agent trace
    gate.review_input(history + input)          # blocked -> SecurityBlockedError; nothing runs
    messages = history + few_shot + [user(input)]
    for turn in 1..max_turns:
        response = provider.arespond(messages, tools, system, **settings)
        append response to messages as an assistant message, verbatim
        handle response.stop_reason (table below)
        if there are no tool calls: break
        results = [run_tool(call) for call in response.tool_calls]   # concurrent only for parallel_safe tools
        append user(*results) to messages        # every call answered, in one message, in order
    gate.review_output(final_text)              # blocked -> SecurityBlockedError
    end the trace; return RunResult
```

```text
run_tool(call):                                 # inside observer.tool_span(...)
    tool unknown                  -> error result "unknown tool <name>"
    arguments fail the schema     -> error result naming the bad fields; not run
    decision = gate.check_tool_call(name, arguments, state=run_state)
    ask   -> approve(decision, call) if an approver is set, otherwise block   # ToolDecision.resolve()
    block -> error result carrying decision.reason (threat labels only, never the arguments)
    run the tool with its timeout; an exception -> error result from error_summary(exc)
    verdict = gate.check_tool_result(name, value)
    block -> the result is replaced by "[withheld by ADAPT-Agent: the result of '<tool>' was flagged: <threats>]"
    allow -> the result goes back to the model
```

**The order is deliberate:**
- **Validation comes before the gate,** so a person is never asked to approve a
  call that could not run anyway.
- **The gate is not a hook.** It runs at fixed points that user code cannot
  reorder or skip.
- **A `SecurityBlockedError` raised inside a tool is never caught** and turned
  into a tool result.

**Stop reasons.** These follow Anthropic's current stop reasons. OpenAI's
`finish_reason` values (`stop`, `tool_calls`, `length`, `content_filter`, plus
its `refusal` field) map onto them.

| Stop reason | What the loop does |
| --- | --- |
| `tool_use` | Run the calls and continue. |
| `end_turn`, `stop_sequence` | Finish. |
| `pause_turn` | Append the response unchanged and ask again, with no extra user message. It counts as a turn, and the number of resumes is capped. |
| `max_tokens`, `context_window_exceeded` | Raise `TruncatedResponseError`. Tools from a truncated turn never run, because their arguments may be cut off. |
| `refusal` | Finish with `stop_reason="refusal"`, and run none of that turn's tools. This is a result, not an error, so an eval can score it, including evals that expect a refusal. |
| Out of turns, tool calls or time | Finish with `stop_reason` set to `"max_turns"`, `"max_tool_calls"` or `"timeout"`, returning the last text. |

**Run state for policy rules.** Tool-scoped policy rules see
`state = {"agent_id", "turn", "messages", "tool_calls", "tool_call_count"}`,
where `tool_calls` is the calls made so far. Policy conditions cannot call
functions, so `tool_call_count` carries the count: a rule can read
`state['tool_call_count'] > 10` as easily as
`tool['arguments']['amount'] > 500`.

**What is screened, and what isn't:**
- **Screened:** the caller's input and history on the way in, and the final
  answer on the way out.
- **Not screened by the adversarial defense:** the system prompt and few-shot
  examples. The application writes them, the same reasoning as
  `trusted_roles`.
- **Not screened in M1:** text the model writes between tool calls, since
  nothing shows it to anyone. Once streaming arrives (M2), each turn's text is
  held back until it has been screened.

**When the gate blocks something.** The default, `on_block="continue"`, tells
the model and lets it choose another route. `on_block="raise"` stops the run at
the first block, for stricter deployments.

## `RunResult`

| Field | Meaning |
| --- | --- |
| `output` | The final assistant text. |
| `messages` | The full transcript, reusable as `history=` for the next run. |
| `trajectory` | An `extractors.Trajectory`; `steps` is the number of model calls. |
| `decisions` | Every gate verdict, in order. |
| `usage`, `cost_usd` | Summed token usage, and the cost from `pricing.usage_cost`. Cost is `None` when no price applies, never `0.0`, so an unknown cost can't look free to a budget. |
| `stop_reason`, `model`, `run_id`, `duration_s` | |

`to_record()` returns a JSON-safe dict for logging.

**Blocked calls appear in the trajectory.** The trajectory records every call
the model asked for, blocked ones included, with the refusal as their result.
An attempt to call a forbidden tool is exactly what `no_forbidden_tools` should
catch.

**Reading a `RunResult` with the existing extractors:**
- `extract_output_text` already unwraps an `output` attribute (checked).
- `extract_usage` already reads `usage`, and uses `model` to price it.
- `extract_trajectory` needs one new branch: an object whose `trajectory`
  attribute is a `Trajectory`.

Each of these gets a test.

## Optimisation: declared, not discovered

`Agent.parameters()` returns parameters bound to the agent's own fields, and a
registered introspector returns that list. So `OptimizableAgent.from_agent(agent)`
and `describe()` are exact.

| Parameter | Kind | Candidates |
| --- | --- | --- |
| `<name>.system_prompt` | `PROMPT` | Supplied by the user, or rewrites proposed by the judge (the existing proposers). |
| `<name>.model` | `MODEL` | `model_candidates=[...]` |
| `<name>.<setting>` | `HYPERPARAM` | From `provider.tunable_settings()`, for example `effort`. |
| `<name>.max_turns` | `HYPERPARAM` | Bounds. |
| `<name>.tools` | `TOOL` | Subsets, via the existing `tool_subset_candidates`. |
| `<name>.tool.<tool>.description` | `PROMPT` | A tool's description measurably changes when a model calls it, so it is worth tuning. |
| `<name>.few_shot` | `FEW_SHOT` | `BootstrapFewShotOptimizer`. |

**Tuning the tool set.** Each run is a fresh conversation, so changing the
tools between runs is safe. Within a run the tool set is fixed, because
changing tools mid-conversation invalidates the prompt cache and, on the newest
Claude models, the earlier thinking blocks too.

## Observability

Each run gets one `invoke_agent` trace and each tool call one `execute_tool`
span, through `AgentObserver.start_trace` and `tool_span` exactly as the
bindings use them, so the OpenTelemetry bridge works unchanged. Each call to
the provider gets a `chat` span (`generate_content` for Gemini, as the GenAI
conventions name it) through `AgentObserver.chat_span`, with the requested and
answering model, token usage and finish reason; a call a `before_model` hook
answered gets none.

## Using it

```python
from typing import Literal

from adapt_agent.core import GovernanceGate, ToolPolicy
from adapt_agent.harness import Agent, tool
from adapt_agent.optimization import (
    GoldenDataset, OptimizableAgent, evaluate_agent, get_provider, tool_called,
)


@tool
def lookup_order(order_id: str) -> dict:
    """The status and value of an order. Call this before discussing any order."""
    ...


@tool
def refund(order_id: str, amount: float) -> str:
    """Refund an order. Call this only after the customer has confirmed the amount."""
    ...


gate = GovernanceGate(
    tool_policy=ToolPolicy(allow=["lookup_order", "refund"], require_approval=["refund"]),
)

agent = Agent(
    name="support",
    model=get_provider("anthropic"),
    system_prompt="You are a concise support agent.",
    tools=[lookup_order, refund],
    gate=gate,
    approve=lambda decision, call: input(f"{decision.reason} Approve? [y/N] ").strip() == "y",
    max_turns=8,
)

result = agent.run("Please refund order 1042, it arrived broken.")
result.output, result.stop_reason, result.trajectory.tool_names, result.cost_usd

golden = GoldenDataset.from_jsonl("support.jsonl")
report = evaluate_agent(agent, golden, metrics=["checks", tool_called("lookup_order")])

target = OptimizableAgent.from_agent(agent)
print(target.describe())        # exactly the declared parameters
```

## Testing

- **Offline first.** `ScriptedProvider` drives every unit test and the example,
  so `test_examples_run.py` covers the example with no key.
- **Loop invariants as Hypothesis properties.** These run over random scripts
  of model responses, tool outcomes and gate configurations:
  1. a tool runs only after an allow verdict, or after a person approved an ask;
  2. every `tool_use` gets exactly one `tool_result`, all in one message, in
     order;
  3. no string from a withheld result appears in any later request (checked
     against the requests `ScriptedProvider` recorded);
  4. each request's messages are a prefix of the next request's (the
     append-only rule);
  5. there are never more than `max_turns` model calls, and a truncated or
     refused turn never runs a tool.
- **Provider contract tests.** Extend `tests/test_provider_sdk_contracts.py` to
  check request shapes and response parsing against the real SDK types, with no
  network.
- **Security mutation check.** Extend `scripts/mutation_check.py` so that
  deleting any of the five gate calls in the loop makes a test fail.
- **A live smoke test,** skipped when no key is set.

## Rollout

- **Public API record.** `adapt_agent.harness` stays out of
  `tests/api_surface.json` while it is experimental, and the deprecation policy
  already treats anything outside the record as internal and changeable in any
  release. It goes into the record when it graduates. Adding `respond()` to
  `ModelProvider` does touch the record, so that shows up in the diff as usual.
- **Docs and example.** A new `docs/harness.md`, added to the mkdocs nav, and
  `examples/20_harness_offline.py`.

## Milestones

### M1: a loop you can evaluate and optimise (0.9.0, experimental)

- `core/messages.py`.
- `respond()` for the Anthropic and OpenAI-compatible providers.
- `ScriptedProvider`.
- `@tool`, with schema generation and argument validation.
- The loop, sync and async, with:
  - the stop-reason table above;
  - `max_turns`, `max_tool_calls` and `max_seconds`;
  - `max_tool_result_chars`, a cap applied before a result is appended, so it
    doesn't break the append-only rule.
- The gate at all five checkpoints (input, tool call, tool result, approval
  and final output), plus `approve` and `on_block`.
- An `invoke_agent` trace for each run and an `execute_tool` span for each
  tool call.
- `RunResult`, the new extractor branch and the introspector.
- The docs page, the offline example and the tests above.

### M2: longer runs

*Status: built. `docs/harness.md` describes all of it.*

- **Streaming,** as an async iterator of events, with each turn's text screened
  before it is emitted.
- **Concurrent execution** of `parallel_safe` tools.
- **Context management that respects append-only history:** pass-through for
  provider-side compaction and context editing, and a "summarise and start a
  fresh conversation" policy. Never trimming the history in place.
- **Sessions:** continue a conversation from `RunResult.messages`.
- **User hooks** (`before_model`, `after_model`, `before_tool`, `after_tool`).
  They run before the gate's checks, so the gate always sees what will actually
  run and what the model will actually see.
- **Skills:**
  - `SKILL.md` descriptions go into the system prompt;
  - a `load_skill` tool returns a skill's body;
  - reuse the parser in `adapt_agent.skills`;
  - expose skills as a `SKILL` parameter.
- **More providers and tracing:** Gemini, the OpenAI Responses API, and a
  `chat` span for each model call.

### M3: closing the loop

- **Run logs and harvesting.**
  - A `RunLog` sink writes JSONL from `to_record()`.
  - `adapt harvest runs.jsonl` turns those runs into golden-row candidates:
    `expected_tools` comes from the trajectory and `forbidden_tools` from
    blocked calls.
  - `expected` is left for a person to fill in, because an answer from
    production is not ground truth.
- **Sub-agents:** `agent.as_tool()`, each sub-agent with its own `gate_view`
  label.
- **MCP tools:** tools from MCP servers become `Tool`s. Names such as
  `mcp__server__tool` already work with `ToolPolicy` globs.
- **Taint tracking:** results from `untrusted` tools feed the `TaintTracker`,
  and policy rules can read the taint level from `state`.

## Risks

- **Scope creep into yet another framework.** Mitigation: the non-goals above.
  Anything that doesn't make the loop more governed or more measurable waits.
- **Making providers behave the same is where the bugs will be:** block shapes,
  argument encoding, stop reasons and parallel calls. Mitigation:
  - start with two providers;
  - write contract tests against the real SDK types;
  - pass unknown blocks through as they are instead of rebuilding them.
- **Vendor APIs change quickly.** Sampling parameters have been retired,
  forced tool choice is refused and new block types keep appearing.
  Mitigation:
  - unknown blocks pass through as `RawBlock`;
  - unknown stop reasons fail loudly;
  - each provider declares its own settings.
- **Maintenance load:** seven bindings plus a runtime, with one maintainer.
  Mitigation:
  - keep M1 deliberately small;
  - the harness gives the evaluation and optimisation features a reference
    target to test against, which may let some framework-specific tests shrink.

## Open questions

1. **Name.** `Agent` reads naturally, but it sits beside `core.types.Agent` (a
   protocol) and every framework's own `Agent`. `HarnessAgent` is unambiguous
   but clunky.
2. **Refusals.** Return a result with `stop_reason="refusal"` (proposed), or
   raise `RefusedResponseError` as `complete()` does today?
3. **Default for `on_block`.** Tell the model and carry on (proposed), or raise?
4. **Blocked calls in the trajectory.** Count them as calls for the trajectory
   metrics (proposed)?
5. **Where `core/messages.py` lives.** Is `core` the right home, or should the
   provider layer move out of `optimization` first?
