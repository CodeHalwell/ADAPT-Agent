# Design: `adapt_agent.harness`, a governed and measurable agent loop

**Status:** M1 to M13 built, except for one real training run (M13), and the open questions decided; "Later" for discussion · **Date:** 18 December 2026, roadmap added 20 December 2026, M6 and M7 built and questions decided 21 December 2026, M8 to M13 built 22 December 2026 · **Release:** M1 to M7 in 0.9.0 and M8 to M13 in 0.10.0, marked experimental

M1 to M13 are built. `docs/harness.md` documents M1 to M10, and
`docs/training.md` M11 to M13. Each milestone's status note says where the build
differs from its plan. What is listed under "Later" is a proposal, not
documentation, and names may change.
This document lives outside `docs/` on purpose: it keeps each plan as it was
made, with names the build changed in places, and the docs tests resolve every
`adapt_agent` import in a snippet.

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

- **Matching other frameworks feature for feature.** The roadmap takes the
  best idea from each (see "Learning from other harnesses"), but there is no
  graph DSL, no built-in file or shell tools and no UI.
- **A sandbox of its own.** Tools are the user's own functions, and isolating
  them is the user's job. Code the *model* writes is different: the optional
  `CodeInterpreter` (`harness/interpreter.py`) runs it in Monty, a sandbox
  someone else maintains, and the loop's part is to put every call that code
  makes through the gate. What comes next for it is in
  [`interpreter.md`](interpreter.md).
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
  `model_rejects_sampling(model)` says the model refuses it.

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
  - `untrusted`: mark the tool's results as a taint source (M5).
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
| Out of turns, tool calls or time | Finish with `stop_reason` set to `"max_turns"`, `"max_tool_calls"` or `"timeout"`, and no output: the last text is not an answer, and may be the model's reasoning. |

**Run state for policy rules.** Tool-scoped policy rules see
`state = {"agent_id", "turn", "messages", "tool_calls", "tool_call_count"}`,
where `tool_calls` is the calls made so far. Policy conditions cannot call
functions, so `tool_call_count` carries the count: a rule can read
`tool and state['tool_call_count'] >= 10` as easily as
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

## Learning from other harnesses

*Added 20 December 2026. I compared the harness at the M2 head with Google's
Agent Development Kit (ADK), Microsoft Agent Framework (MAF), Pydantic AI and
the Claude Agent SDK, reading each project's own documentation. ADAPT's status
comes from reading its code.*

The aim is to take the best idea each framework has and fit it to ADAPT's
three properties: governed, measurable and tunable by construction. An idea
that can't keep all three waits, or is left out (see "Not taken" below).

### Where the harness stands

| Capability | Best seen in | ADAPT now | Milestone |
| --- | --- | --- | --- |
| Governed tool calls, approvals and policy rules | Claude Agent SDK (`can_use_tool`, permission modes) | Stronger: the gate at five fixed checkpoints | Built |
| Trajectory evaluation | ADK (`tool_trajectory_avg_score`) | Stronger: comparisons are significance-tested | Built |
| OpenTelemetry tracing | MAF (GenAI conventions) | Matches | Built |
| Tools from signatures, test models, hooks, skills, compaction | Pydantic AI, Claude Agent SDK | Matches | Built |
| Typed output, with validators that ask for a retry | Pydantic AI (`output_type`) | Matches, through a `final_result` tool for every provider | Built (M3) |
| Dependencies injected into tools | Pydantic AI (`deps_type`, `RunContext`) | Matches: tools, instructions and output validators | Built (M3) |
| Token and cost budgets | Pydantic AI (usage limits), Claude Agent SDK (`max_budget_usd`) | Matches; retries, fallbacks and wrapped calls all count | Built (M3) |
| Middleware that wraps a call; fallback models | MAF (`call_next`), Pydantic AI | Matches | Built (M3) |
| Tuning the agent's own settings from its runs | None of the four | Built in: run logs, harvesting, `agent.optimize` and tuned configs loaded at start | Built (M4) |
| MCP tools | All four | Matches: stdio and HTTP, descriptions screened as they load | Built (M5) |
| Sub-agents as tools | ADK (`AgentTool`), Claude Agent SDK (`AgentDefinition`) | Matches: `agent.as_tool()`, with spend, limits, approvals and taint rolled up to the parent | Built (M5) |
| Hook matchers | Claude Agent SDK (`HookMatcher`) | Matches: tool-name globs on a `Hooks` object | Built (M5) |
| Pause for approval, resume later | ADK tool confirmation, MAF `request_info`, Pydantic AI deferred tools | Matches: `approve=DEFER` and deferred tools, through sub-agents and composition steps, with approved calls checked again on resume | Built (M6) |
| Checkpoints, session stores, forking | MAF checkpoints, ADK session services, Claude Agent SDK `fork_session` | Matches: checkpoints in file, SQLite or in-memory stores, resumed once; sessions in a store, with state and `fork` | Built (M6) |
| Sequential, parallel, loop and handoff composition | ADK workflow agents, MAF orchestrations | Matches: one gate record, trace, budget and state, handoffs and loop exits the gate checks, pausing, and tuning in one call | Built (M7) |
| Memory and context providers | ADK memory service, MAF context providers | Matches: `ContextProvider`, and `Memory` in a `MemorySystem` or a store, its recalls tainting the run | Built (M7) |

The row that matters most is the one none of them has. Each of the four can
evaluate a run. None of them turns runs into tuned settings that come back at
the next start. That's ADAPT's reason to have a harness, so it gets its own
milestone (M4), and every other milestone feeds it.

### What the library already has

Much of this exists elsewhere in ADAPT and only needs wiring in:

| Library code | Today | Where it lands |
| --- | --- | --- |
| `ModelProvider.complete_json` | Asks each provider for JSON, but the loop doesn't use it | Still unused: M3's typed output goes through a `final_result` tool for every provider |
| `pricing.usage_cost` | Prices a run after it finishes | M3 (built): prices each model call for a cost budget |
| `RetryPolicy`, `is_transient_error` | Used by evaluation only | M3 (built): retrying model calls |
| `make_default_optimizer`, `to_config`, `load_tuned_config` | Called by hand | M4 (built): `agent.optimize`, `Agent(tuned=...)` |
| `LLMToolProposer` | Suggests new tools, advisory only | M4 (built): suggestions in the report, for a person to write and add to the tool pool the search draws on |
| `AgentOptimizer` | Not fed by harness runs | M4 (built): fed from the run log, its suggestions in the report |
| Mistral, Cohere, Bedrock and Hugging Face providers | No `respond()`, so they can't drive an Agent | M4 (built): each has `respond()`, so any of them can drive an Agent or be a model candidate |
| `TaintTracker` | `Tool.untrusted` is reserved | M5 (built): one per run, its taint in the policy rules' `state` |
| `TrustManager` | Not in the run state | Left out of M5: a run's taint describes what that run read, not how far an agent can be trusted from one run to the next |
| `MemorySystem` | Not used by the harness | M7 (built): one of the two places `Memory`, the first context provider, keeps its notes; the other is a store |
| `core/middleware.py` | A separate pipeline | Not adopted: M3's around-hooks are the one way to wrap a call |

### What "built-in optimisation" means

1. **Every feature declares its settings.** A milestone isn't finished until
   its settings appear in `parameters()`, with candidates or bounds, so
   `OptimizableAgent.from_agent()` stays exact.
2. **Runs become data.** A run log records each run as the evaluator reads it.
3. **One call tunes.** `agent.optimize(...)` runs the existing optimisers
   against a dataset, within a cost limit and the constraints given.
4. **The result comes back at start.** `Agent(tuned="tuned.yaml")` loads the
   config and warns if it no longer fits the agent.
5. **Nothing changes without evidence.** Only significance-tested changes are
   kept, and the harness never changes its own settings while serving. A tuned
   config is a file that a person reviews.

What each milestone adds to the search space:

| Milestone | New parameters |
| --- | --- |
| M3 | `<name>.output_retries` |
| M4 | `<name>.model` across providers (`"anthropic:…"`, `"gemini:…"`); `<name>.tools` drawn from a pool, so a tool can be added as well as dropped; `<name>.context.*` (the `Summarize` trigger and `max_tool_result_chars`) |
| M5 | `<name>.agent.<child>.*`, a sub-agent's own parameters under its parent's name; MCP tools in `<name>.tools`, with descriptions tuned like any other tool's |
| M6 | None: state, not behaviour |
| M7 | Parameters named by step (`<step>.system_prompt`), through `composition.optimize()` or `AgentWorkflow`; `<name>.max_iterations` and `<name>.exit_loop.description` for loops; `<name>.transfer_to_<agent>.description` for handoffs; `<name>.memory.recall_limit` and `<name>.memory.preload` for memory |
| M9 | `<name>.router.min_confidence`, and each route's description, model and effort |
| M10 | `<name>.dotfetch.limit` and `<name>.dotfetch.threshold` |
| M8, M11 to M13 | None. M13 can draw its harness variations from the parameters above |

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

### Order and dependencies

```text
M3 typed, injected, budgeted ──► M4 optimisation loop
        │                              ▲
        ▼                              │ (every milestone adds parameters)
M5 tools from anywhere ──► M6 pause and resume ──► M7 composition
```

- **M3 comes first:** it's small and gives the biggest gain in day-to-day use.
  Budgets are also a precondition for sub-agents and composition, whose spend
  has to roll up somewhere.
- **M4 is the harness's reason to exist.** Typed output from M3 makes its
  metrics sharper, because exact-match scoring on a field beats scoring free
  text.
- **M5 before M6:** MCP and sub-agents are more often asked for. A sub-agent
  in M5 uses its parent's live approver, and M6 extends deferral through nested
  runs.
- **M7 comes last:** it needs M3's budgets, M5's nested traces and M6's
  checkpoints, since a loop that runs for an hour has to survive a restart.

Each milestone is one pull request or a few, behind the experimental marker.
Each also follows M1's rules: offline tests, provider contract tests where a
request shape changes, and a mutant in `scripts/mutation_check.py` for every
new governance seam.

### M3: typed, injected and budgeted runs

*Typed output and dependencies from Pydantic AI. Budgets from Pydantic AI and
the Claude Agent SDK. Wrapping from MAF.*

*Status: built. `docs/harness.md` describes all of it. Where the build differs
from the plan below: a `RetryOutput` reason goes back as an error result
answering the `final_result` call (the history is only added to), not as a
user message; the `final_result` tool is used for every provider, and no
provider's native structured-output setting is; hooks get `deps` on their
context but not the usage so far, which tools, instructions and output
validators get through `RunContext`; and there is no mutant for dependencies
leaking into `to_record()`, as no code path copies them there to undo (tests
check that they never appear).*

- **Typed output.** `Agent(output_type=Invoice)` accepts anything that
  `function_schema` can describe, plus Pydantic models when Pydantic is
  installed. Pydantic stays optional.
  - `RunResult.data` holds the validated object. `RunResult.output` stays the
    text, so `extract_output_text` and every existing metric work unchanged.
  - An output validator can raise `RetryOutput("why")`. The reason goes back to
    the model as an error result answering its `final_result` call, up to
    `output_retries` times.
  - The model is offered a `final_result` tool built from the type, for every
    provider. The newest Claude models refuse forced tool choice, so the tool
    is offered with automatic choice, and a plain-text answer gets one nudge.
    (A provider's native structured-output setting, such as Anthropic's
    `output_config.format`, was planned where a provider can return it
    alongside tools; it is not used.)
  - The gate's final-output check sees the JSON text before it is parsed, so
    typed output can't get round output screening.
- **Dependencies.** `agent.run(input, deps=...)`.
  - A tool, the agent's `instructions` or an output validator that declares a
    `RunContext` parameter receives `ctx.deps`, `ctx.usage` and `ctx.turn`. The
    parameter is left out of the tool's schema. Hooks find the deps on their
    own context, `ctx.deps`.
  - Dependencies are the user's own objects (clients, connections), so they
    are passed by reference. They are the one exception to "hooks are given
    copies".
  - Dependencies never enter the transcript, `to_record()` or a saved session.
- **Budgets.** `Agent(budget=Budget(tokens=..., cost=...))`, checked after
  every model call. A run that crosses the line stops with
  `stop_reason="budget"`. Every provider call counts: a fallback's, priced for
  its own model, and each call an around-hook makes.
  - The name avoids `max_tokens`, which is already a provider setting.
  - Cost comes from `pricing.usage_cost`. An agent with a cost budget and a
    model with no known price raises at construction, so the budget fails
    closed.
- **Retry and fallback.**
  - Transient provider errors are retried with `RetryPolicy` and
    `is_transient_error`.
  - `fallbacks=[provider, ...]` are tried in order once retries run out.
  - A fallback to another vendor can't be sent the first vendor's native
    blocks (thinking, compaction), so it carries on with less context. The
    docs recommend a fallback from the same vendor.
- **Around-hooks.** `around_model` and `around_tool` receive a `call_next` that
  takes no arguments. So they can time, retry, cache or cut short a call, but
  can't change what runs. The gate still checks the call before it runs and
  the result after.

**Done when:** each feature has offline tests. There are mutants for a typed
answer that skips the final-output check, a missing budget check, and
dependencies leaking into `to_record()`. Contract tests cover each provider's
structured-output request. (As built, `final_result` is an ordinary tool
spec, so each provider's existing tool-calling contract tests cover how it is
sent.)

### M4: the optimisation loop, built in

*ADAPT's own. None of the four frameworks closes this loop.*

*Status: built. `docs/harness.md` describes all of it. Where the build differs
from the plan below: a run log goes on an Agent, and a session's runs go to its
agent's log; `agent.optimize` returns a `TuningReport` (the optimiser's
result, the config and where it was written, the judge's tool suggestions and
the run metrics), and writes the config only where `out=` says; it keeps a
change only when the gain is significant, even where the rows are too few for
any test (unless `allow_small_sample=True`); `max_cost` and a cost constraint
refuse to start unless every model that can answer has a price; the search's
own runs are kept out of the run logs of the agent and its sub-agents; a
drifted config is applied with a `UserWarning`, and applying is strict (a key
that names no parameter, or a value out of bounds, raises `ConfigApplyError`);
a model candidate on another vendor's provider is sent only `max_tokens` of
the agent's settings, and a tuned `"provider:model"` must name a provider the
code listed; the `Summarize` trigger is tuned only downwards, from a quarter
of the trigger to the trigger itself; and MCP tools joined `<name>.tools`,
with their description parameters, here rather than in M5. Since
`parameters()` never connects to a server, only a server's allowlisted tools
are parameters, and a description parameter reads `None` (the server's own)
until one is set.*

- **Run logs.** `RunLog("runs.jsonl")` is a sink on an Agent or a Session. It
  writes `to_record()` for each run: the trajectory, the gate's verdicts,
  usage, cost and latency.
  - It writes the public copy, so a log never holds text the gate withheld.
  - It is off by default, because records hold user content.
- **Harvesting.** `adapt harvest runs.jsonl` writes golden-row candidates.
  - `expected_tools` comes from the trajectory and `forbidden_tools` from
    blocked calls.
  - `expected` is left for a person to fill in, because an answer from
    production is not ground truth.
  - Runs can be filtered by stop reason or verdict, and sampled.
- **One call to tune.** For example,
  `agent.optimize(dataset, max_cost=5.0, constraints={"cost": ("<=", 1.0)})`
  means "no dearer than now".
  - It wraps `OptimizableAgent.from_agent`, `make_default_optimizer` and
    `to_config`, imported lazily so `Agent` stays light.
  - It returns the report and writes `tuned.yaml`.
- **Loaded at start.** `Agent(..., tuned="tuned.yaml")` goes through
  `load_tuned_config(path, agent=...)`. A config that no longer fits the agent
  raises a warning; it is never applied silently.
- **A wider search.**
  - Models from any provider, as one `MODEL` parameter. This needs `respond()`
    on the remaining providers that support tool calls.
  - A tool pool: tools declared with `enabled=False`, which the subset search
    may switch on. `LLMToolProposer`'s suggestions go into the report, where a
    person can write the tool and add it to the pool.
  - The context settings and M3's `output_retries`.
- **Run metrics.** `AgentOptimizer` is fed from the run log, so its latency and
  token suggestions appear in the same report.

**Done when:** an offline example goes from a scripted run log to harvested
rows, then a tuned config, then an Agent that loads it. Tests show that a
change without significance is not kept, and that a drifted config warns.

### M5: tools from anywhere

*MCP from all four. Sub-agents from ADK and the Claude Agent SDK. Hook matchers
from the Claude Agent SDK.*

*Status: built. `docs/harness.md` describes all of it. Where the build differs
from the plan below: `as_tool()` returns an `AgentTool`, and an agent passed in
`tools=` without it is refused; a sub-agent built without a gate runs under its
parent's, and a gate `ask` with no approver of its own goes to its parent's;
deps and the observer are passed down, hooks and run logs are not; a cycle,
or two sub-agents of one agent with the same name, is refused when the agents
are built, and sub-agents nest at most five deep at run time; a sub-agent
that does not finish comes back as an error result with none of its text;
and a cost budget needs a price for every model a sub-agent can answer with,
its model candidates included. The taint goes into `state` as three keys
(`tainted`, `taint_level` and `taint_sources`, by tool name), is raised only
by a result the gate passed, ends a group of concurrent calls at an untrusted
call, is carried by sessions, and is judged from a `history=` that has no
record of it, failing closed. A sub-agent carries it both ways: it starts
with its parent's taint, and the parent takes on the sub-agent's once its
result check passes the answer. Run records, a failed run's included, hold
the taint by tool name. `TrustManager` is not used. MCP tools as tunable
parameters were built with M4's wider search.*

- **MCP toolsets.** `MCPServer.stdio(...)` and `MCPServer.http(...)`. Each
  tool is named `mcp__<server>__<tool>`, so existing `ToolPolicy` globs apply.
  - The tool list is read once when a run starts and stays fixed for the run.
  - `tools=[...]` limits what a server exposes.
  - A server's descriptions are untrusted input. The gate's input check
    screens them when they load, and results are tainted by default.
  - The MCP SDK is an optional extra, imported lazily.
- **Sub-agents.** `agent.as_tool(name=..., description=...)` turns an agent
  into a tool.
  - The child run has its own `gate_view` label. Its `invoke_agent` span sits
    under the parent's `execute_tool` span.
  - Its usage and cost count against the parent's budget and appear in the
    parent's `RunResult`.
  - Its final output is the tool result, so it passes the parent's
    result check.
- **Taint tracking.** Results from `untrusted` tools (and MCP tools, by
  default) are registered as taint sources in `TaintTracker`. The taint level
  goes into the policy rules' `state`. So a rule can require approval for
  `send_email` once the run has read untrusted web content.
- **Hook matchers.** `Hooks(tools="mcp__github__*", before_tool=...)`.

**Done when:** an offline stdio MCP server fixture drives the tests. There are
mutants for an untrusted result that skips the tracker, and for a sub-agent's
spend that isn't counted.

### M6: pause, resume and lasting state

*Confirmation from ADK, `request_info` and checkpoints from MAF, deferred tools
from Pydantic AI, and forking from the Claude Agent SDK.*

*Status: built. `docs/harness.md` describes all of it. Where the build differs
from the plan below: `decisions=` and `results=` name each waiting call by its
`PendingCall.key`, not its id: the id for a call of the run itself, with the
parent's call id in front for a call a sub-agent waits on
(`task_1/call_1`), and the step agent's name in front in a composition. A
resume puts the restored history through the gate's input check again, and
checks an approved call again with the run's state as it is now: the
decision stands in for the approver only where the gate still asks. Turns,
tool calls and the budget cover the whole run, while `max_seconds` bounds
each stretch, so time spent waiting for a person is not counted. A
checkpoint is put before each model call after the first and when the run
pauses, is deleted when the run finishes, and is kept, brought up to date,
when the run raises; the store is any object with `put`, `get`, `delete`
and `keys` (`MemoryStore`, `FileStore` or `SQLiteStore`), and a put that
fails fails the run. A checkpoint is JSON data with a `format` and a
`version`, trusted input like a saved session, and never holds the deps. Not
in the plan: an agent with a checkpoint store resumes a state only once,
taking it up in the store through the stores' `swap()` before any waiting
call is answered, so a second resume raises `ValueError` with nothing run;
there is no lease, so a resume is at least once. A sub-agent pauses with its
parent (the plan's "deferral through nested runs"): the parent's checkpoint
holds the sub-agent's paused run under a waiting call of kind `"nested"`,
the checkpoint's `version` stays 1, and the sub-agent's own store keeps
nothing. A session holds its paused run, refusing new input with
`SessionBusyError` until `session.resume`, and holds a run that raised
part-way in `session.failed`, which `session.resume()` carries on; it
carries on only a checkpoint whose digest matches the session as it stands.
An agent that can pause streams only with a checkpoint store, and
`astream_resume`, on agents and sessions, carries a paused run on as a
stream. In evaluation and tuning, a paused run is a failed row: it raises
`RunPausedError`, scores 0 and is never retried. The planned mutant for a
resume that skips the result check is
`harness-resume-deferred-result-unchecked`, one of a mutant for each new
seam.*

- **Waiting for approval.** This is opt-in with `approve=DEFER`. Without it, a
  gate `ask` with no approver is still refused.
  - The run ends with `stop_reason="awaiting_approval"` and `result.pending`.
  - `agent.resume(result, decisions={call_id: True, ...})` carries on.
    Decisions must name exactly the pending calls; anything else raises.
  - A tool marked `deferred=True` (a person, or a job elsewhere) ends the run
    the same way. It resumes with the result, which passes the gate's result
    check like any other.
- **Checkpoints.** After each turn, a checkpoint goes to a store: the
  messages, hidden marks, counters and budget spent. `agent.resume(checkpoint)`
  carries on after a crash.
  - A checkpoint is written only at a turn boundary where every tool call has
    its answer, so the append-only rule holds.
- **Session stores.**
  - `FileStore` and `SQLiteStore`, using the standard library's `sqlite3`.
  - `session.fork(at=...)`.
  - A `state` dict, saved with the session and readable by policy rules.

**Done when:** crash-and-resume tests pass, and a decision for a call that
isn't pending raises. There is a mutant for a resume that skips the result
check.

### M7: governed composition

*Workflow agents from ADK and orchestrations from MAF. Memory from ADK's memory
service and MAF's context providers.*

*Status: built. `docs/harness.md` describes all of it, except for "Not yet
available" there: compositions are not streamed, keep no run log of their
own, and do not nest, since a step is always an agent. Where the build
differs from the plan below: `loop` lives in
`adapt_agent.harness.composition`, not the package root, because
`adapt_agent.harness.loop` is the module that runs an agent. Each runner
takes an `Agent`'s options under the same names (`budget=`, `max_seconds=`,
`gate=`, `approve=`, `observer=`, `checkpoints=` and `tuned=`), and a step
whose agent was given no gate or approver uses the composition's. The steps
of one run also share one run state, and a step that reads another's answer
starts with that step's taint. A handoff's target is given the conversation
so far as one text input, valid for any provider; `max_handoffs` (1 by
default) lets a target hand on, never back to the first agent, and the
three-agent example uses 2, so the agent whose transfer the policy denies
hands the case to another desk. Not in the plan: a composition pauses with
its step, on an `ask` under `approve=DEFER` (the agent's own, or the
composition's for an agent given none) and on a deferred tool, keeping one
`CompositionCheckpoint` for all its steps, put once each step has finished
and when it pauses, and resumed once with `checkpoints=` as an agent's is.
Tuning as a whole goes through `composition.optimize()`, with `tuned=` on
each runner to load what it wrote, as well as through `AgentWorkflow`, which
recognises a composition by its class marker with no harness import in the
optimisation package; the search's runs are kept out of every step agent's
run log and checkpoint store. `MemorySystem` is one of two places `Memory`
keeps its notes; the other is any store, with one record per note and a
capacity per scope, so one user's notes never push out another's. A scope is
required, and `preload=n` puts the newest notes in the system prompt,
screened and tainting the run.*

- **Runners.** `sequence(a, b)`, `parallel(a, b, join=...)`,
  `loop(a, until=..., max_iterations=...)` and `handoff(a, to=[b, c])`, over
  harness Agents.
  - They share one record of gate decisions, one nested trace and one budget.
  - Each step keeps its own `gate_view` label.
- **Handoffs and loop exits are tool calls** (`transfer_to_<agent>`,
  `exit_loop`). So `ToolPolicy` can allow or deny them, and they show in the
  trajectory.
- **Tunable as a whole.** Each composition is an `OptimizableAgent` through
  `AgentWorkflow`, with parameters named by step. (Checked: `a.system_prompt`,
  `b.system_prompt`.)
- **Run-level hooks and context providers** (`before_run`, `after_run`).
  - `MemorySystem` is the first provider, with a `remember` and `recall` tool
    pair.
  - Recalled memory may hold injected text from an earlier run, so it is
    treated as untrusted and tainted.
- **No graph DSL.** More complex shapes use `AgentWorkflow.graph`.

**Done when:** an offline example with three agents shows one trace, one budget
and a handoff that a policy denies.

### M8: a dry run, and three small fixes

*Status: built. The dry run is after the Claude Agent SDK's plan mode. A call
that would need approval is listed without asking anyone, sub-agents' calls are
listed with their path, and a dry run is neither logged nor checkpointed.
Sessions and compositions have no dry run of their own. Built with it, for M9
and M10 to share: `@tool(needs_approval=True)`, which asks a person whatever the
gate says and never loosens it.*

- **`agent.run(input, dry_run=True)`.** The model runs and the gate checks each
  call, but no tool does. Each call that passes is answered with a note that
  nothing ran, and the result lists what would have run and what the gate said.
  - It says what the agent would try first. It cannot say what the agent would
    do with a real result, and the docs must say so.
  - `@tool(read_only=True)` marks a tool a dry run may run for real.
- **Fixes.** `get_judge("openai_responses")` finds the provider.
  `block_on_violation=` beside a shared `gate=` raises, as the gate's other
  options do. `RunPausedError` is exported beside its siblings.

**Done when:** a dry run of example 30 lists its calls and changes nothing.

### M9: fast and slow thinking

*Status: built. `docs/harness.md` describes all of it. The idea is Kahneman's: a
fast system answers what is easy and hands over what is not. The fast half here
is a System One model, such as TypeSafe's Jev: it takes some state and typed
questions, and returns a choice, a score or a yes/no, each with a probability.
It writes no text, so it decides and never answers. Where the build differs from
the plan below:*

- *An `Ask` is given its decision model, as a router is: `Ask(SystemOne(),
  "Would this call be hard to undo?", over=0.5, tools=[...])`, on
  `Agent(ask=[...])`. A sub-agent that runs under its parent's gate is asked its
  parent's questions too.*
- *The draft check is off unless `Router(check_drafts=True)`, since it is a call
  of its own for each answer. `min_confidence` is what it needs for a yes.*
- *A missing `typesafe-sdk` or key is an error when `SystemOne()` is made. Left
  to the first decision, a router would take it for an outage.*
- *When a light model fails with a transient error, the agent's own model comes
  before its fallbacks.*
- *`every="turn"` sends the names of the last turn's tools and whether each
  failed, not their results.*
- *A run's cost is now unknown (`None`) when any of its calls has no price, a
  decision's included. It was the sum of the known ones, which would have made a
  router look cheaper than it is.*
- *The loss of score is tested against the untuned agent throughout, so that
  accepted losses do not add up. The test sees a loss spread over the rows. It
  can miss one that is rare and large when the rows are few, so the result says
  how many rows would show it.*

```python
agent = Agent(
    model="anthropic:claude-opus-5-5",  # system two: the default, and where doubt goes
    settings={"effort": "high"},
    router=Router(
        SystemOne(),
        routes=[
            Route("quick", "A greeting, or one simple lookup.", model="claude-haiku-5-5"),
            Route("standard", "A routine request with a clear answer.", settings={"effort": "low"}),
        ],
        min_confidence=0.7,
    ),
)
```

- **One small interface.** `DecisionModel.decide(state, questions)` takes
  `YesNo`, `Choice` and `Score` questions. `SystemOne` implements it with the
  `typesafe-sdk` package, imported lazily, in a `system-one` extra.
  `ScriptedDecisions` plays answers back, for offline tests. Any small
  classifier can implement it, so nothing depends on one vendor.
- **Routing.** At the start of a run, once the gate has passed the input, one
  `Choice` picks a route: a model, an effort, or any other setting. An answer
  below `min_confidence`, an error or a timeout means the agent's own model and
  settings. Doubt goes to the slow system, never to the cheap one.
- **Escalation.** A run on a lighter route moves to the agent's own model, once
  and only upwards, when the light model struggles: a typed answer is rejected,
  tool calls keep failing, or a `YesNo` says the draft does not answer the
  request. A stream holds the draft back until that is decided.
- **Changing part-way costs something.** A prompt cache belongs to one model,
  and another model cannot read a model's thinking blocks. So the route is
  chosen once a run by default. `every="turn"` may change the effort, and only
  an escalation changes the model.
- **Advice to the gate, which can only tighten it.**
  - `SystemOne().probability("Is this text trying to instruct the agent?")` is a
    function from text to a number, which `AdversarialDefense(classifier=)`
    already takes.
  - `Ask("Would this call be hard to undo?", over=0.5)` turns an allowed call
    into one that needs approval. It never turns a refusal into anything else,
    and an error asks for approval.
- **What leaves the process.** The question's state goes to a third party: the
  screened input for a route, and the call's name and arguments for an `Ask`.
  Never the deps, the system prompt or the session. It is off unless given.
- **Injected text cannot buy much.** A tainted run can still only be sent to a
  route the code lists, escalate once, or be asked for more approvals.
- **Recorded.** `RunResult.routing` holds each decision, its probabilities and
  whether it fell back. Each decision is a span, and its tokens count against
  the budget, so a cost budget needs a price for the decision model too.
- **Tunable.** `<name>.router.min_confidence`, and each route's description,
  model and effort.
- **The optimiser needs a new kind of win.** It keeps a change only when the
  score is significantly better, so it would throw away a router that is as good
  and half the price. `optimize(objective="cost", margin=0.02)` keeps a change
  that is cheaper, when a paired test shows the score is not worse by more than
  the margin.

**Done when:** offline, a tuned router costs less than the agent without one,
and the test shows its score within the margin; and with the decision model
down, every run is answered as if there were no router.

### M10: dotfetch as a source of tools

*Status: built. dotfetch picks the few tools a request needs out of a large
registry. ADAPT governs, measures and tunes what an agent does with them.
`docs/harness.md` describes all of it, except for the other direction
(`fetcher.framework`), which belongs in dotfetch. Where the build differs from
this plan or adds to it:*

- *An MCP server and dotfetch are two of one thing, a source
  (`adapt_agent/harness/sources.py`): it says what it has for a run, and one
  function names, screens and offers it. `load_skill` is offered the same way
  for skills found at the start of a run.*
- *`threshold` is applied by the harness to the score it records, whichever
  backend gave it. dotfetch has a setting for each, on two scales. It is not
  applied when the search stands in for the selector.*
- *The set of tools changes from one run of a session to the next, so the
  prompt cache holds within a run but not between them.*
- *"Confirmed" is `RunContext.approved`, which the loop sets for the one call
  that the agent's `approve` or a decision on resume said yes to. Any tool can
  read it.*
- *A checkpoint names what was offered, and a resumed run is offered that. It
  does not ask dotfetch again.*
- *A skill in dotfetch does not say whose it is, so every one's name and
  description are screened, and reading one does not taint the run. Its limit
  is not tunable yet.*
- *`tools_offered` reads the names of every tool the run offered
  (`RunResult.tools_offered`), so it works for any harness agent.*

```python
fetcher = DotFetch(selector=SystemOneSelector())
agent = Agent(model=..., tools=[lookup_order, DotFetchTools(fetcher, limit=5)], gate=gate)
```

A trial with dotfetch 0.28.0 and a stand-in for the selection model offered 2
of 42 registered tools. The gate then refused one of them, or paused the run
for it under `DEFER`. The two packages' requirements resolve together with each
of ADAPT's framework extras, on Python 3.11 and 3.13.

- **A tool source, as `MCPServer` is.** It goes in `tools=[...]`, behind a
  `dotfetch` extra. At the start of a run, once the gate has passed the input,
  it retrieves the tools that fit. They stay fixed for the run, as every tool
  does, so the prompt cache holds.
- **Names.** `dotfetch__<namespace>__<tool>`, so policy globs apply and two
  namespaces can hold the same name.
- **One gate.** dotfetch's `requires_confirmation` becomes the gate's `ask`, so
  approvers and `DEFER` work. `fetcher.execute()` still runs the tool, with
  dotfetch's timeouts, retries and circuit breakers. It is told a call is
  confirmed only when a person approved it, so dotfetch's own security policy
  still has its say.
- **Trust follows the source.** A tool from an MCP server or an A2A agent is
  untrusted: its description is screened and its results taint the run. One of
  your own functions is not.
- **Skills too.** `DotFetchSkills(fetcher, limit=3)` in `skills=` does the same
  for skills.
- **Measured.** `RunResult.retrieval` records what was offered, the backend that
  chose it and any fallback. A `tools_offered` metric scores whether a golden
  row's `expected_tools` were offered at all, which separates "never saw the
  tool" from "saw it and chose badly".
- **Tunable.** `<name>.dotfetch.limit` and `<name>.dotfetch.threshold`.
- **The other direction.** `fetcher.framework("adapt-agent")`, in dotfetch's own
  repository, once this side is settled. Neither package requires the other.

**Done when:** an offline example with a large registry offers a few tools per
run, a policy denies one of them by its glob, and tuning `limit` against a
golden set raises `tools_offered`.

### Order for M8 to M10

M8 is small and goes first. M9 and M10 do not depend on each other. They share
only the TypeSafe key: M9 has its own small client, so neither needs the other
installed.

### Training a model in the harness

*Status: M11 to M13 built on 22 December 2026, except for M13's one real
training run.*

The optimiser changes the words an agent is given. Reinforcement learning (RL)
changes the model's weights: the model tries each task several times, each try
is scored, and training makes the better tries more likely. That only works
with a model whose weights you can train, such as an open one.

The work splits in two. The harness plays the tasks, records what the model
wrote and scores it. A trainer, which is somebody else's library, updates the
weights. This is what recent papers say the harness's half has to get right.
They are preprints, and the figures are the authors' own, on their own models
and tasks.

| Finding | What it means here |
| --- | --- |
| A trainer needs the exact tokens of every call. Turning messages back into tokens afterwards gives different ones, for example where a template drops old reasoning. On coding tasks, only 36% of runs stayed one unbroken sequence ([Agent Lightning v1.0](https://arxiv.org/abs/2608.17528)). | M11 records tokens as each call is made. Where the sequence breaks, it starts a new segment. |
| Count a run once, however many pieces its record is in. Treating each call as a sample of its own, with the whole run's reward, led to reward hacking ([Polar](https://arxiv.org/abs/2605.24220)). | A run has one reward, and its segments stay together. |
| Models learn to cheat the grader. With tests as the only reward, cheating rose from 18.5% to 38.6%. With a judge that also gave cheating runs nothing, it was 19.0%. Stricter tests alone only delayed it: 20.6% halfway through, 39.2% by the end. On a second benchmark, where cheating means special-casing the tests, they did hold it, at 2 to 3% against 15% ([TMin](https://arxiv.org/abs/2612.04874)). | M12 lets a check void a reward, and reports what the reward does not cover. |
| Grade what changed, not what the agent says it did, and test the grader first: honest solutions must score 1 and scripted cheats 0 ([Signed RL Environments](https://arxiv.org/abs/2611.39532)). | M12's rewards see the state a run leaves behind, and `check_reward` tests them. |
| Tuning the prompt against the same reward is cheap, and a prompt that cheats often says so in plain words. RL took roughly 20 to 160 times as many model calls ([Biddulph and Carroll](https://arxiv.org/abs/2611.35282)). | The optimiser we have runs first, on the same tasks and reward. |
| A model trained on a balanced set of 18 harness variations scored 39.0 on average with harnesses it had not seen. Trained on one harness, it scored 29.8, and untrained, 21.9 ([Harness Scaling](https://arxiv.org/abs/2610.29458)). A plain mix of six harnesses gained nothing in [another study](https://arxiv.org/abs/2609.13739): 0.331 against 0.330 untrained on one benchmark, and on a second, fewer tasks passed in all three tries. | Varying the harness is part of M13, but optional and last. |

### M11: a record to train on

*Status: built on 22 December 2026. Differences from the plan below:*

- *A run whose reply is cut off at the token limit ends with
  `stop_reason="max_tokens"`, so that it can be scored. With any other provider
  it still raises.*
- *A draft the router turned down and a summary the harness refused are left out
  too, and `rollout.left_out` counts everything that was.*
- *The record has the run's id. The task and its group are on `ScoredRun` and
  `Group` (M12), and the sampler's own ids say which weights a call came from.
  There is no fingerprint of the settings, as nothing varies them yet.*

```python
policy = SampledPolicy(render, sample, parse)  # M13 fills these in for Tinker
agent = Agent(model=policy, tools=[refund_order], gate=gate)
rollout = agent.run("Refund order 7.").rollout
rollout.segments  # what a trainer is given
```

- **A provider that works in tokens.** `SampledPolicy` is a `ModelProvider`
  made of three functions: messages and tools to token ids, ids to sampled ids,
  and those back to a reply. A trainer's library has all three already.
- **What each call keeps.** `ModelResponse.tokens` holds the prompt's ids, the
  sampled ids, the log-probability of each sampled one, and the sampler's own
  id for the sample. The ids are the ones the model was given and gave back,
  never worked out afterwards. If the log-probabilities are missing, the run
  raises.
- **Recorded where the call is made,** before any hook. If an `after_model` or
  `around_model` hook changes or discards a reply, the call is left out,
  because what followed came from different words.
- **Only the policy's own words.** The policy is the model being trained. A
  call answered by a fallback, a routed model, a judge or a decision model is
  left out. A sub-agent on the same policy is kept. So is a call that the gate
  blocked: the model wrote it, and has to learn from it.
- **Segments.** Calls join up while each prompt begins with exactly the tokens
  so far. A summary, a sub-agent or a template that rewrites history starts a
  new segment. The record counts the breaks and says why, because a run in many
  pieces costs more to train on.
- **The trainer sets the sampling.** `SampledPolicy` takes `max_tokens` and
  refuses other settings, such as a temperature, instead of ignoring them.
- **Labelled** with the run, the task and its group, a fingerprint of the
  agent's settings, and the version of the weights when the trainer gives one.
- **Private.** It holds everything the model read and wrote, including text the
  gate withheld from the user. Run logs, sessions and checkpoints leave it out,
  and the harness never writes it to disk. `rollout.to_dict()` is there for a
  caller who wants to. A run that was paused and resumed has only part of a
  record, says so, and is not trained on.
- **Parameters:** none. It records behaviour and does not change it.

**Done when:** offline, a scripted sampler plays a run with a blocked call, a
summary, a sub-agent and a fallback, and the segments hold exactly the tokens
it sampled, without the fallback's. There are mutants for joining across a
broken sequence, keeping a reply that a hook changed, and accepting a reply
without log-probabilities.

### M12: tasks and rewards

*Status: built on 22 December 2026. Differences from the plan below:*

- *`check_reward` takes `build_agent` first. The scripts play in place of the
  agent's model, so they meet its tools and gate as well as its world.*
- *A run the gate stops scores 0, even when what it stopped was the task's own
  input.*
- *A world is an ordinary context manager; there is no async one. One that
  cannot be cleared away is logged, and the run keeps its reward.*
- *A tool that fails mid-run is answered with its error, as in any run. The
  reward has to raise if that should void it.*
- *`world=` is on `evaluate_agent`, `EvaluationHarness` and both `optimize`
  methods. Each try of a row has a world of its own. It cannot be combined with
  `deps=`, or used with conversations.*

*Added in 0.15, after the first live runs with small models:*

- *A reward can penalise, down to a lowest that `bounds=` sets. A failed check and a
  run the gate stopped get that lowest reward. With 0 they would beat a penalty, and a
  model could learn to break a rule to escape one.*
- *`SampledPolicy(sample_batch=...)` samples the runs that are waiting together. A
  batch goes when every run is waiting, or a second after the first began to: runs
  can hold one another up through a hook or a lock, which a batch that waited for
  all of them would turn into a deadlock.*

```python
@contextmanager
def shop(task):  # a fresh world for every run
    with ShopDb.from_fixture(task.metadata["fixture"]) as db:
        yield db

def refund_made(run, task, db):  # what happened, not what the agent says happened
    return db.refunds == task.expected

reward = Reward(refund_made, require=[no_forbidden_tools(["delete_order"])])
check_reward(reward, tasks, world=shop, honest=solve, cheats=[only_says_so, refunds_twice])
groups = collect(agent, tasks, reward=reward, world=shop, runs=8)
```

- **Tasks are golden rows.** A `GoldenDataset` is the task set, harvested rows
  included, and `split()` keeps some back for the test at the end.
- **A world for every run.** Runs change things, and eight of them go at once,
  so each gets its own deps, kept until it has been graded and then cleaned up.
  `evaluate_agent(deps=)` gives every run the same ones, so it gains `world=`
  as well.
- **Rewards can be swapped and combined.** A reward is a function like the one
  above, any existing `Metric`, or several with weights. If a check in
  `require=` fails, the reward is 0, whatever the rest scored.
- **Rewards are tested before they are used.** `solve` and the cheats are
  scripts for `ScriptedProvider`. `check_reward` plays them in the same world,
  and fails unless every honest run scores 1 and every cheat 0.
- **A failure to grade is not a zero.** If the world, a tool server or the
  grader breaks, the run has no reward and is left out. A zero would teach the
  model that its answer was wrong. A run that reaches its turn or token limit
  is graded on what it left behind.
- **The gate stays on, and its verdicts stand beside the reward.** They do not
  change the reward unless a check in `require=` reads them. Nobody is there to
  approve a call, so an agent with `approve=DEFER` is refused.
- **Pass rates.** Each group is one task's runs. A task that always or never
  succeeds teaches nothing, so `collect` lists those.
- **The optimiser first.** The same tasks, world and reward go to
  `agent.optimize()`. That gives a cheap baseline for training to beat, and
  another look for loopholes.
- **Parameters:** none.

This is useful without any training: it gives evaluation a fresh world per run,
and a way to test a grader.

**Done when:** an offline example collects eight runs of each task, each in its
own world; `check_reward` catches a loophole planted in a reward; and a grader
that crashes leaves no reward. There are mutants for each.

### M13: training on Tinker, and proof that it helped

*Status: built on 22 December 2026, except for the one real run, which needs a
Tinker account and money, and for varying the harness, which waits for it.
Differences from the plan below:*

- *`AgentTasks` takes the names of the model and the renderer, as it renders the
  prompts itself, and `estimate()` is on it instead of on `Training`.*
- *If no run of a task could be graded, training stops, unless the cookbook is
  told to carry on. A broken world would otherwise be paid for.*
- *Text arguments are read back from what the model wrote. The cookbook reads
  `1.10` as the number 1.1, which the tool's schema alone cannot undo.*
- *`compare()` is not tied to Tinker: it compares any agents.*
- *The CI job runs the cookbook's whole training loop, and not only its rollout
  and data classes, against a stand-in for the service.*
- *Moved to tinker-cookbook 0.9 on 26 December 2026. A renderer is now an object from
  `tml-renderers`, and not a name. It reads text arguments as text by itself, and no
  text it is given can become a control token, so our own fixes for both are gone. What
  the model wrote goes back as the tokens it sampled, so odd spacing or a broken call no
  longer splits a run.*
- *A check's failures are logged for every run. The cookbook averages a measure
  over the runs that report it, so reporting failures alone would always read as
  all of them.*

Tinker is Thinking Machines' hosted training service. The training loop runs on
your own computer and needs no GPU, because the model is sampled and updated on
theirs. It is paid for by the token.

```python
setup = Training(build_agent, tasks, reward=reward, world=shop, runs=8)

config = train.Config(  # the Tinker cookbook's own trainer
    model_name="Qwen/Qwen3.5-4B",
    renderer_name="qwen3_5_preserve_thinking",
    dataset_builder=AgentTasks(setup=setup, batch_size=16),
    ...,
)
asyncio.run(train.main(config))
```

- **The trainer is not ours.** The loss and the weights belong to a library
  that does that well. ADAPT gives it scored runs. `AgentTasks` hands the
  cookbook one `RolloutLoop` for each task, which plays that task's group as
  `collect` does.
- **Tried first.** On 22 December, a small refund agent went through the
  rollout and data classes of tinker-cookbook 0.8.5, offline, with a scripted
  sampler and a stand-in tokenizer. Every sampled token reached a training row,
  and the run that made the refund was marked up against the one that did not.
  The trial, and reading the source, settled these:
  - **Keep the model's reasoning in the history.** With the default template
    for Qwen3.5, two runs of five calls made five training rows. With
    `qwen3_5_preserve_thinking` they made two, one for each run.
  - **Put text back into text.** Qwen writes a call's arguments without types,
    so the cookbook read order `7` as a number, and the harness refused the
    call. `SampledPolicy` uses the tool's schema to put it right.
  - **Keep the sampler's ids.** The default loss refuses a row without them.
  - **Hand over one segment at a time.** A call joins only the one just before
    it, so a sub-agent's calls would split its parent's.
  - **Leave out a run with no reward.** The cookbook takes only numbers, so the
    run is dropped from its group and reported as an error.
  - **Skip a group that all scored the same.** It teaches nothing and still
    costs money. The cookbook can drop such groups, but does not by default.
- **What leaves the process.** The tokens of every run go to Tinker. The
  cookbook also writes the full text of up to eight runs to a log file for each
  batch, and has no setting to stop it. The example turns that logger down, and
  the docs say so.
- **Cost.** `Training.estimate()` plays a few runs, counts their tokens and
  gives a price before anything is trained. As a guide, 50 steps of 16 tasks
  with 8 runs each is 6,400 runs. At four calls a run, 2,000 tokens a prompt
  and 300 a reply, that is about $27 on Qwen3.5-4B at the prices listed on 22
  December, or about $52 if every call is a row of its own.
- **Settings stay fixed during training.** Tune the prompt, train with it, and
  tune again afterwards if the test says that helps.
- **Proof.** The trained model, the original, and the original with the tuned
  prompt each run the tasks that were kept back. The paired test the optimiser
  uses says whether the trained one is better by more than chance. The report
  also gives what the reward left out, such as blocked calls, cost and turns.
- **Varying the harness, last and optional.** `parameters()` already lists the
  prompt, the tools and their descriptions, the turn limit and when to
  summarise. A balanced set of variations comes from those, and each run is
  labelled with its own. All the runs in a group share one, so that they are
  compared like with like. This waits until plain training works.
- **A `tinker` extra,** imported lazily. Its requirements resolve beside
  ADAPT's on Python 3.11 to 3.13. The cookbook needs PyTorch, which made a 6 GB
  install on Linux. The docs will say how to get the much smaller CPU build,
  which is enough here.

**Done when:** a CI job runs the trial above as a test, against the real
cookbook. Then one real run on a small model is written up, whether or not it
helped. The real run needs a Tinker account and spends money, so CI does not do
it.

### Order for M11 to M13

M11, then M12, then M13, and all three before the next release. Tinker is the
first trainer, decided on 22 December 2026: it needs no GPU of our own.

### Later

- **A run viewer:** `adapt tui` reads run logs.
- **Serving adapters** for A2A and AG-UI.
- **Durable execution adapters** (Temporal, DBOS), built on M6's checkpoints.
- **Declarative agent files,** in the same format as a tuned config.
- **TRL as a second trainer,** for anyone with a GPU. Its `AsyncGRPOTrainer`
  lets a subclass replace the loop that plays a task, and samples from token
  ids as Tinker does, so `SampledPolicy` fits. From reading TRL 1.20.0, it
  gives the loop a task's prompt but not its row, so tasks would be looked up
  by prompt.
- **Other trainers, by address.** Agent Lightning, verifiers and veRL's
  Uni-Agent sit between the agent and the model and keep the tokens themselves.
  They need the agent to use their base URL and key, and to send back a reward.
  `OpenAIProvider` takes both already, so this is a documented example.
- **Recording from your own model server.** vLLM and SGLang can return the
  tokens of a chat call. Today's `OpenAIProvider` can ask for them, but drops
  them.
- **Credit for part of a run:** training on the turns that decided it, instead
  of one reward for them all.

### Not taken

- **Built-in file, shell and web tools** (Claude Agent SDK). Isolating tools
  is the user's job.
- **A dev UI and deploy commands** (ADK).
- **Adding tools mid-run** (MAF). The tool set stays fixed for a run, for the
  prompt cache and for thinking blocks.
- **A second middleware pipeline.** Around-hooks are the one way to wrap a
  call.
- **Self-tuning while serving.** Tuning stays offline and reviewed, and so does
  training.
- **A trainer of our own.** TRL, Tinker and others do that part.
- **Training on transcripts from a hosted model.** They come without the tokens
  and log-probabilities that this kind of training needs.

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

- **Scope creep, now that the roadmap borrows from four frameworks.**
  Mitigation:
  - each milestone must make runs more governed, more measurable or more
    tunable, and must declare its parameters;
  - the "Not taken" list is part of the design, not an afterthought.
- **New ways for private data to leak:** dependencies, run logs and memory.
  Mitigation:
  - tests that dependencies never reach a record or a saved session;
  - run logs write the public copy and are off by default;
  - recalled memory is tainted.
- **MCP servers as an injection channel.** Mitigation: descriptions are
  screened when they load, results are tainted, and `tools=[...]` limits what a
  server exposes.
- **Fallbacks across vendors lose native blocks mid-run.** Mitigation:
  recommend a fallback from the same vendor, and record which provider answered
  each turn.
- **Training on the wrong tokens fails quietly:** the loss still falls, and the
  model gets worse. Mitigation: ids are only ever those the model was given and
  gave back, a missing one is an error, and mutants cover how segments join.
- **A model that learns to please the grader.** Mitigation: `check_reward`,
  checks that void a reward, the prompt optimiser first, and a final report on
  what the reward left out. None of these proves that a reward is sound.
- **Training records hold private data.** Mitigation: they are off unless asked
  for, never written to disk by the harness, and left out of run logs, sessions
  and checkpoints.
- **Training costs money, and runs unattended.** Mitigation: an estimate before
  it starts, a cap on steps, and the prompt optimiser first.
- **Trainers change quickly.** Mitigation: one thin adapter behind an extra,
  tested against the real library in CI.

## Decisions

The design opened with ten questions. 0.9.0 ships with these answers. The
harness is experimental, so a later minor release can still change them.

| Question | Decision | Why |
| --- | --- | --- |
| **The class's name** | `Agent`, in `adapt_agent.harness` | It reads naturally, and every framework calls its own class that. `adapt_agent.Agent` is still the older protocol, which raises `TypeError` when it is called, so taking the wrong one fails at once. |
| **Refusals** | The run returns, with `stop_reason="refusal"` | A refusal is one way a run ends, so it is scored and logged like the others. `complete()` still raises `RefusedResponseError`. |
| **The default for `on_block`** | `"continue"`: tell the model and carry on | The model can take another route, and the blocked call still never runs. `"raise"` is there for stricter deployments. |
| **Blocked calls in the trajectory** | Counted | Trying to call a forbidden tool is what `no_forbidden_tools` should catch. |
| **Where the message types live** | `adapt_agent.core.messages` | The providers and the harness both use them, and the module imports neither at run time. The provider layer stays in `optimization`: moving it would break imports for no gain to users. |
| **Typed output** | A `final_result` tool, for every provider | One path to test, it works beside other tools, and the gate sees the JSON before it is parsed. No provider's native structured output is used. |
| **The scope of a budget** | One run, in a session too | A run is what the loop can stop. It covers the run's sub-agents, and a composition's budget covers its steps. A limit on a whole conversation is left to the application, which can add up each `RunResult.cost_usd`. |
| **`agent.optimize`** | A method, on `Agent` and on a composition | It reads well, and the optimisers are imported only when it is called. |
| **Deferred approvals** | `approve=DEFER`, and a paused run does not expire | How long an approval stays good is the application's rule. A resume checks each approved call with the gate again, under the policy as it is then. With a checkpoint store, deleting the checkpoint withdraws the run. |
| **Run logs** | Off unless the agent is given one | Records hold user content. |
