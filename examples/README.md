# ADAPT-Agent Examples

All numbered examples run offline by default with the core package, except that
example 29 needs the `mcp` extra, example 32 the `dotfetch` extra and example 35
the `monty` extra. Example 16
also has an optional mode that calls a local model through Ollama, example 30 one
that calls a provider you name, and example 31 one that asks TypeSafe's System
One.

```bash
python examples/01_firewall_and_policy.py
python examples/14_end_to_end_support_desk.py     # everything together
```

## Where to start

| If you want to... | Read |
|---|---|
| See everything working together in one application | [`14_end_to_end_support_desk.py`](14_end_to_end_support_desk.py) |
| Screen input and output, and write policy rules | [`01`](01_firewall_and_policy.py), [`09`](09_verifying_your_guardrails.py) |
| Understand what injection detection does and does not catch | [`02`](02_adversarial_defense.py) |
| Wrap an existing agent | [`03`](03_langgraph_guarded_agent.py), [`05`](05_multi_framework_adapters.py) |
| Govern each agent inside a multi-agent system | [`12`](12_native_framework_hooks.py) |
| Govern the tool calls an agent makes (deny, approve, screen results) | [`12`](12_native_framework_hooks.py), then `<framework>/05_*.py` (below) |
| Run async, add middleware, or roll out without blocking | [`11`](11_middleware_async_and_rollout.py) |
| Track trust, untrusted data and memory | [`10`](10_trust_taint_and_memory.py) |
| Trace and measure | [`04`](04_observability.py) |
| Score an agent against a golden dataset, its tool calls, or a conversation | [`08`](08_agent_evals.py) |
| Tune prompts, models and parameters | [`06`](06_optimize_with_golden_dataset.py), [`13`](13_optimizer_strategies.py), [`07`](07_train_from_yaml.py) |
| Tune a sequence, fan-out with fan-in, group chat or routed graph | [`17`](17_workflow_optimisation.py) and the [SDK checks](performance/README.md#workflow-coverage) |
| Identify the failing component and tune it first | [`18`](18_component_optimisation.py) and the [local model experiment](live_benchmark/README.md#tune-individual-components) |
| Measure whether the code interpreter saves tokens, and at what cost in accuracy (experimental) | [the interpreter benchmark](interpreter_benchmark/README.md) |
| Test a change that needs two agents to agree | [`19`](19_joint_optimisation.py) and the [joint search guide](live_benchmark/README.md#try-two-changes-together) |
| Build an agent from scratch on the harness, and chat with it on a real model (experimental) | [`30`](30_harness_lab_assistant.py) and [the harness examples in order](#building-an-agent-on-the-harness) |
| Build the agent on ADAPT-Agent's own loop, governed at every step (experimental) | [`20`](20_harness_offline.py) and the [harness guide](../docs/harness.md) |
| Turn a harness agent's logged runs into a tuned config it loads at the next start (experimental) | [`21`](21_harness_tuning_loop.py) and [tuning in one call](../docs/harness.md#tuning-in-one-call) |
| Run several harness agents as one, with one trace, one budget and governed handoffs (experimental) | [`22`](22_harness_composition.py) and [composition](../docs/harness.md#composition) |
| Pause a harness run for a person and carry it on in another process (experimental) | [`23`](23_harness_pause_resume.py) and [pausing and resuming](../docs/harness.md#pausing-and-resuming) |
| Get a typed, validated answer, and give tools things the model never sees (experimental) | [`24`](24_harness_typed_answers.py) and [typed output](../docs/harness.md#typed-output) |
| Stream a chat, keep it in a database and remember notes between chats (experimental) | [`25`](25_harness_chat_session.py) and [sessions](../docs/harness.md#sessions) |
| Tighten what an agent may do once it has read the web (experimental) | [`26`](26_harness_hooks_and_taint.py) and [taint tracking](../docs/harness.md#taint-tracking) |
| Keep long runs inside the context window and a budget, and survive a busy provider (experimental) | [`27`](27_harness_long_runs.py) and [context management](../docs/harness.md#context-management) |
| Delegate to specialist agents, and load house rules when they are needed (experimental) | [`28`](28_harness_sub_agents_and_skills.py) and [sub-agents](../docs/harness.md#sub-agents) |
| Use tools from an MCP server without trusting it (experimental) | [`29`](29_harness_mcp_tools.py) and [MCP tools](../docs/harness.md#mcp-tools) |
| Send the easy requests to a small model, and tune how many (experimental) | [`31`](31_harness_fast_and_slow.py) and [fast and slow thinking](../docs/harness.md#fast-and-slow-thinking) |
| Offer a model a few tools per run out of a large registry, and tune how many (experimental) | [`32`](32_harness_dotfetch.py) and [tools from dotfetch](../docs/harness.md#tools-from-dotfetch) |
| Let a model write code that calls your tools, in a sandbox, without losing the gate (experimental) | [`35`](35_harness_code_interpreter.py) and [code interpreter](../docs/harness.md#code-interpreter) |
| Score an agent's runs by what they did, test that score, and collect runs to train a model on (experimental) | [`33`](33_harness_rewards.py) and [training a model](../docs/training.md) |
| Train a small model inside the agent it will be used in, and find out whether it helped (experimental) | [`34`](34_harness_train_on_tinker.py) and [Train on Tinker](../docs/training.md#train-on-tinker) |
| Compare six workflows on seven SDKs with a local model | [Run the benchmark](live_benchmark/README.md) or [read the Qwen results](live_benchmark/RESULTS.md) |
| Check whether a saved configuration improves unseen cases | [`16`](16_measure_performance.py) and the [experiment guide](performance/README.md) |
| Do any of this from a shell, or gate CI on eval scores | [`15`](15_cli_tour.py) |

## What each part of the library looks like in use

| Capability | Class / function | Example |
|---|---|---|
| Input/output screening | `Firewall` | 01, 09, 14 |
| Declarative rules | `PolicyEnforcer` | 01, 09, 10, 14 |
| Injection / jailbreak detection | `AdversarialDefense` | 02, 11 |
| Checking a guardrail is not vacuous | `dry_run`, `evaluate_rules`, `vacuous_rules` | 09, 14 |
| Wrapping an agent | `LangGraphAdapter` and the other six adapters | 03, 05 |
| Per-agent hooks | `adapt_agent.integrations.*`, `GovernanceGate` | 12, 14 |
| Tool-call governance | `check_tool_call`, `ToolPolicy`, `ToolDecision`, each framework's binding | 05, 12, `<framework>/05` |
| Async | `aexecute` | 11 |
| Rewriting payloads | `Middleware` | 11, 14 |
| Report-only rollout | `block_on_violation=False` | 11 |
| Trust | `TrustManager` | 10, 14 |
| Provenance of untrusted data | `TaintTracker` | 10, 14 |
| Memory | `MemorySystem` | 10, 14 |
| Tracing and metrics | `AgentObserver`, `AgentEvaluator` | 04, 14 |
| OpenTelemetry export | `AgentObserver(otel=...)` | 04 |
| Evals | `evaluate_agent`, `GoldenDataset`, `LLMJudge` | 08, 14 |
| Trajectory and multi-turn evals | `tool_sequence`, `tool_call_args_match`, `no_forbidden_tools`, `turns` rows | 08 |
| Gating CI on evals | `adapt-agent evaluate --fail-under` | 15 |
| Optimization | the six optimizers, `make_default_optimizer` | 06, 13 |
| Validation gate, independent judge | `val_dataset=`, `proposer_judge=` | 06, 13 |
| Significance of an improvement | `OptimizationResult.significant`, `p_value` | 06 |
| Exporting and reloading a tuned config | `to_config`, `load_tuned_config`, `--save-config` | 06, 13 |
| Training from a config file | `TrainingConfig`, `adapt-agent train` | 07, `train.example.yaml` |
| Runtime performance hints | `AgentOptimizer` | 13 |
| An agent loop with the gate built in (experimental) | `adapt_agent.harness.Agent`, `tool`, `ScriptedProvider` | 20 |
| Several harness agents run as one (experimental) | `sequence`, `parallel`, `loop`, `handoff` | 22 |
| Pausing a harness run, checkpoints and resuming (experimental) | `DEFER`, `deferred=True`, `SQLiteStore`, `agent.resume`, `Session.resume` | 23 |
| Dependencies, typed answers and validators (experimental) | `RunContext`, `output_type`, `RetryOutput` | 24 |
| Streaming, sessions, state, forks and memory (experimental) | `astream`, `Session`, `SQLiteStore`, `Memory` | 25 |
| Hooks and taint tracking in the harness (experimental) | `Hooks`, `@tool(untrusted=True)` | 26 |
| Summaries, budgets, retries and fallbacks (experimental) | `Summarize`, `Budget`, `RetryPolicy`, `fallbacks=` | 27 |
| Sub-agents, skills and concurrent tools (experimental) | `as_tool`, `skills=`, `parallel_safe=True` | 28 |
| MCP tools (experimental) | `MCPServer` | 29 |
| Tools chosen for each run by dotfetch (experimental) | `DotFetchTools`, `tools_offered` | 32 |
| Code the model writes, run in a sandbox (experimental) | `CodeInterpreter` | 35 |
| A complete harness agent, offline or live (experimental) | all of the above | 30 |
| Command line | `adapt-agent ...` | 15 |

## The examples

### `01_firewall_and_policy.py`
Builds a `Firewall` (blocked regex patterns + a `max_content_length` limit) and
a `PolicyEnforcer` (a rule that blocks messages containing a secret). It
demonstrates `check_input`, `check_message`, and `check_state`, and prints the
results plus recorded violations.

### `02_adversarial_defense.py`
`AdversarialDefense`, honestly. Shows what it catches -- including attacks a
person would never see (zero-width characters, HTML comments, invisible CSS,
markdown link titles, forged role tags, an instruction split across lines) and
obfuscated ones (base64, look-alike letters, leetspeak, a translated phrase) --
and then what it does **not** catch: a novel phrasing, a language it does not
cover, role-play framing, a "simulated system" request, and a payload the model
is asked to assemble. Also a false positive on text that merely discusses an
attack, custom signatures via `add_attack_pattern`, the attack log, and the
`content_too_long` length cap.

### `03_langgraph_guarded_agent.py`
Wraps an agent with `LangGraphAdapter`, configured with a `Firewall`,
`AdversarialDefense`, and `AgentObserver`. It calls `execute()` on safe input
(which succeeds) and on a prompt-injection input (which raises
`SecurityBlockedError`, caught and printed), then prints the observer's traces.

> **Note on LangGraph.** This example defines a tiny `FakeGraph` with an
> `invoke(state)` method so it runs **without installing langgraph**. The
> adapter never imports langgraph; it only needs an object with a callable
> `invoke(state)`. To use a real compiled LangGraph graph, build and compile
> your graph and pass it to `adapter.wrap_agent(...)`:
>
> ```python
> from langgraph.graph import StateGraph, START, END
>
> builder = StateGraph(dict)
> builder.add_node("respond", my_node_function)
> builder.add_edge(START, "respond")
> builder.add_edge("respond", END)
> compiled_graph = builder.compile()
>
> guarded = adapter.wrap_agent(compiled_graph)
> guarded.execute({"messages": [{"role": "user", "content": "hi"}]})
> ```
>
> No other code changes are required.

### `04_observability.py`
Uses `AgentObserver` to trace a run, log events and record metrics, then prints
`get_metric_stats` and each trace with its duration, threat labels and error
type. It records a refusal made before any run started (`record_refusal`) and a
tool verdict (`record_tool_decision`), shows a log line escaped and redacted,
and mirrors the traces into OpenTelemetry spans nested under a framework's own
span (it uses the in-memory exporter from `opentelemetry-sdk`, and says so and
skips that part when it is not installed). It ends with `AgentEvaluator` and
`compute_aggregate_metrics`.

### `05_multi_framework_adapters.py`
Runs the **same** governed payload through all seven adapters -- LangGraph,
Pydantic AI, Microsoft Agent Framework, CrewAI, the OpenAI Agents SDK, Google ADK
and the Claude Agent SDK -- using tiny framework-shaped fakes (so it needs **no**
optional dependencies). Demonstrates that every adapter shares one constructor
and one pipeline, that async agents are driven synchronously, and that a
prompt-injection input is blocked identically everywhere. Then: run-scoped
keyword arguments (`config=`, `deps=`) reaching the framework through
`execute(payload, **run_kwargs)`, a non-dict input, an input refusal recorded
by the observer although no run started, and the adapter's `gate` carrying a
`ToolPolicy` for the native tool-call bindings (with `CrewAIAdapter` refusing
`tool_policy=` unless `hooks=True`).

### `06_optimize_with_golden_dataset.py`
Runs the full **optimization** loop end to end with **no API key and no
network**: a `GoldenDataset`, an `OptimizableAgent` wrapping a tiny
orchestrator + specialist system whose behaviour depends on a tunable prompt,
**two** `LLMJudge`s (deterministic offline stubs) -- one scores answers, a
different one rewrites the prompt from failures (`proposer_judge=`), so the
model that writes a candidate is not the one that marks it -- and a
`CoordinateAscentOptimizer` that searches against the training rows and applies
the winner to the live agent only if it holds up on **held-out** rows
(`val_dataset=`, the validation gate). The dataset has 40 rows, split 30 for
the search and 10 held out, which is enough for the gain to be judged
significant; the result prints that verdict with its p-value and row count. It
then saves the winner with `to_config("tuned.yaml")`, loads it back with
`load_tuned_config` and applies it to a fresh agent, which is the step that
makes a tuned agent usable after the process exits. Swap the stubs for two
different real providers for real optimization.

### `07_train_from_yaml.py`
Runs the same kind of optimization from a **declarative training config**
instead of hand-written optimizer code. The script builds the config in-process
(the structure you would normally put in a `train.yaml`) and runs it offline.
This is what `adapt-agent train train.yaml` does from the command line.

### `train.example.yaml`
A training config that runs as it stands, offline, against
[`train_example_app.py`](train_example_app.py) (a small keyword router) and
[`train_example_golden.jsonl`](train_example_golden.jsonl) (40 labelled
tickets). The dataset and the target module are found beside the config, so
it runs from any directory:

```bash
adapt train examples/train.example.yaml --check                   # validate; runs nothing
adapt train examples/train.example.yaml --save-config tuned.yaml  # search, then keep the winner
```

The commented `judge:` section shows what to add for an LLM judge.

### `08_agent_evals.py`
Runs **one-call evals** (`evaluate_agent`) against agents shaped like each of
the four major frameworks — Pydantic AI, Microsoft Agent Framework, LangGraph,
and Google ADK (via `adk_runner`) — entirely offline. The golden dataset mixes
**per-row checks**: exact text match, a number-within-tolerance check that
passes on "The answer is 42.", a parameterised tolerance, and an LLM-judge row
graded against per-row criteria by a deterministic offline judge stub.
Framework-native results (an `AgentRunResult`, a LangGraph state dict, an ADK
event stream) are unwrapped to final response text automatically. It ends with
a **trajectory** eval (which tools were called, with which arguments, and that
no forbidden tool was) and a **multi-turn** row scored turn by turn. See
[docs/evals.md](../docs/evals.md).

### `09_verifying_your_guardrails.py`
Shows how to check that a guardrail actually does something. `Firewall.dry_run`
reports a decision and its reason without recording anything, and
`get_pattern_hits` exposes a blocked pattern that has never matched.
`PolicyEnforcer.add_rule` rejects a rule it could never evaluate;
`evaluate_rules` dry-runs rules against example states; the enforcer's
**fail-closed** default is contrasted with `fail_closed=False`; and
`vacuous_rules` finds rules that have never seen the data they read. It ends by
showing that a refused request does not become the wrapped agent's state.

### `10_trust_taint_and_memory.py`
The three bookkeeping components, each with the wiring that turns it into an
enforced control. `TrustManager` scores move with behaviour (a self-reported
score is ignored) and feed a policy rule that blocks. `TaintTracker` follows
untrusted data through a pipeline, shows where a value came from, and gates a
tool call until its arguments have been sanitised. `MemorySystem` shows bounded
storage, search, and consolidation into long-term memory.

### `11_middleware_async_and_rollout.py`
How governance fits around a real application. An ordered `Middleware` pipeline
(redaction in, a disclaimer out), fail-open versus fail-closed when a middleware
crashes, the order of stages inside an adapter, `aexecute` running three
requests concurrently with identical governance, and a **report-only rollout**
(`block_on_violation=False`) that serves everything while recording what would
have been refused.

### `12_native_framework_hooks.py`
Why wrapping a multi-agent system from the outside is not enough: an instruction
planted in a tool result passes an outer wrapper untouched and is caught by a
hook placed before the agent that reads it. Then one shared `GovernanceGate`
bound per agent; the tool-call API every binding shares (`check_tool_call` /
`check_tool_result` with a `ToolPolicy`: allow, block, ask, an ask that fails
closed, report-only); and each framework's seam, tool-call binding first --
LangGraph (`governance_middleware` for `create_agent` and the `ToolNode`
wrapper, with the deprecated `create_react_agent` hooks after), CrewAI
(interception hooks, kickoff callbacks, a task guardrail), Google ADK,
Microsoft Agent Framework, Pydantic AI, the OpenAI Agents SDK and the Claude
Agent SDK -- driven through framework-shaped stand-ins. A binding that has to
build the framework's own objects runs when that SDK is installed and prints a
skip line otherwise.

### `13_optimizer_strategies.py`
One ticket-triage agent with four kinds of knob (prompt, model, temperature,
few-shot), and every strategy run against it: grid, random, coordinate ascent,
bootstrap few-shot, evolutionary, and the staged default pipeline. Shows which
strategy can move which knob, the **validation gate** refusing a prompt that
memorised the training tickets, exporting the result with `to_config` and
reloading it into a fresh agent, and `AgentOptimizer`'s runtime hints.

### `14_end_to_end_support_desk.py`
Everything together in one small application: a support desk with a firewall,
adversarial defense and policy at the boundary, a per-agent hook on the
knowledge-base lookup, redacting middleware, trust that falls with refusals,
a refund tool gated on taint, memory, tracing and metrics. It runs startup
checks that prove each guardrail works, a mix of honest and hostile traffic,
prints the audit trail, and finishes with a quality eval of the governed agent.

### `15_cli_tour.py`
Builds a throwaway project and runs each `adapt-agent` command against it:
`validate` on a good and a broken config (the broken one exits non-zero, for
CI), `monitor`, `skills` and `install skill`, then `evaluate` -- including
`--fail-under 0.9`, which exits `3` because the untuned agent scores 0.00 --
and `optimize` with a held-out set and a saved config.

### `16_measure_performance.py`
Tune a supplier matching threshold offline or try a local Qwen agent on
service desk tickets. Both experiments compare the original agent with a
fresh one using the saved configuration on a third, untouched set of cases.
The [guide](performance/README.md) includes commands, measured results and a
separate replay that exposes missed escalations.

### `17_workflow_optimisation.py`
Run the same supplier task with a single agent, a sequence, parallel branches
and a join, a two-speaker chat and a conditional graph. The script verifies
the candidate on a validation split, then loads it into a fresh workflow for
the final test. Pass `graph` to run just the graph, or `--output dist/teams` to
keep all five sets of reports. Use this checkout for the new workflow API.

### `18_component_optimisation.py`

Run `PYTHONPATH=. .venv/bin/python examples/18_component_optimisation.py` from the
checkout. The example traces a synthetic invoice workflow, fixes the review
threshold first, then changes the amount lookup. It validates the combination
and replays the saved settings on 16 new invoices. This example is deterministic
and makes no model calls.

### `19_joint_optimisation.py`

A booking agent writes day-first dates and a reminder agent reads month-first
dates. Each isolated switch to ISO dates makes performance worse. The third
trial changes both agents, validates the pair, then reloads it into a new team
for a different year. Run `PYTHONPATH=. .venv/bin/python examples/19_joint_optimisation.py`
from the checkout. This deterministic example makes no model calls.

## Building an agent on the harness

`adapt_agent.harness` runs the agent loop itself, with the governance gate built
in. It is experimental, so its API may change. Each example below runs offline on
a scripted model, and covers one part of the [harness guide](../docs/harness.md).

New to it? Read `20` for a governed run, then `24` to `29` for one feature at a
time, and `30` for a complete agent. `22` and `23` cover several agents and
pausing for a person, and `21` tunes an agent from its own logs.

### `20_harness_offline.py`

A support agent built on ADAPT-Agent's own harness, which runs the agent loop
itself so the gate sits at every step. One run shows a planted note withheld
before the model reads it, a large refund refused by the approver, a denied
tool, and a small refund approved. The same agent is then scored with
`EvaluationHarness` and tuned with `GridSearchOptimizer`, which finds the system
prompt that makes it look orders up. A scripted model stands in for a real one,
so it runs offline and prints the same thing every time. The harness is
experimental.

### `21_harness_tuning_loop.py`

The tuning loop for a harness agent, from logged runs to a restart. A support
agent serves eight questions with a run log; `harvest` turns the log into
golden-row candidates, the expected answers are filled in, and
`agent.optimize()` keeps the system prompt that makes it look orders up,
because the gain is significant. The report also carries a token suggestion
read from the run log. The tuned config is written to a file, and a new agent
built with `tuned=` loads it and answers correctly. A scripted model stands in
for a real one, so it runs offline in a temporary folder. The harness is
experimental.

### `22_harness_composition.py`

Three harness agents run as one with `handoff`: `triage` passes a refund case
on, `orders` checks the order, and `refunds` pays it back. Triage's gate denies
`transfer_to_refunds`, so its first handoff is refused, shows in the verdicts
and the trajectory, and triage carries on and hands the case to orders. The
example prints the run's one trace, from an in-memory `AgentObserver`, with
each agent's run under the composition's, and its one budget: what the three
agents spent against the limit, and the same desk stopped part-way by a
smaller one. Scripted models stand in for real ones, so it runs offline. The
harness is experimental.

### `23_harness_pause_resume.py`

A support agent with `approve=DEFER` and a deferred tool: a refund waits for a
person's approval, and a question to the warehouse waits for its answer, so
the run pauses with its state in an SQLite database. A new `Agent` object, as
a new process would build it, loads the checkpoint, has a wrongly keyed answer
refused, then carries the run on with a decision and a result keyed by
`PendingCall.key`; the same checkpoint, resumed a second time, is refused
before anything runs. Then a session kept in the same database holds its paused
run, refuses new input, and `Session.resume` finishes it. A scripted model
stands in for a real one, so it runs offline in a temporary folder. The
harness is experimental.

### `24_harness_typed_answers.py`

A stock-room assistant that answers with an `OrderForm` object rather than
text. The stock and the chemist's name reach its tools as `deps`, which the
model never sees. A validator refuses an order the store has no room for and
tells the model why, and the second form is accepted. When no form is
acceptable the run stops with `invalid_output` and no data. The same agent is
then scored field by field with `json_subset`.

### `25_harness_chat_session.py`

A lab assistant that holds a conversation. The reply is streamed as events, and
the session is kept in an SQLite database, so a second `Agent` object opens it
and carries on. A policy rule reads `session.state` and keeps the solvent store
shut until the chemist has signed in. A fork asks a different question without
changing the original, and a note saved in one conversation is recalled in
another, but only for the person it belongs to.

### `26_harness_hooks_and_taint.py`

An assistant that reads web pages and can send email. One hook removes a phone
number from a page before the model reads it, and another counts web requests.
Sending email is allowed until the run has read a page. After that a policy rule
asks a person, who refuses the address the page suggested. The page's wording
passes the injection screen, so it is the taint, not the wording, that stops it.

### `27_harness_long_runs.py`

Three ways to keep a long run within bounds: `Summarize` replaces a
conversation that has grown too long with the model's own summary, and keeps
what it replaced; a `Budget` stops a run on cost; and `retry=` with
`fallbacks=` gets past a busy provider.

### `28_harness_sub_agents_and_skills.py`

A lab lead asks two specialist agents at once whether one solvent can replace
another, having first loaded the lab's rules for solvent changes from a skill.
The specialists' tokens count against the lead's budget.

### `29_harness_mcp_tools.py`

Starts [`mcp_example_server.py`](mcp_example_server.py), a real MCP server, and
uses its tools under the agent's own gate. A tool whose description tries to
instruct the model is left out, deleting is denied by policy, and reading a
result taints the run. Needs `pip install "adapt-agent[mcp]"`; without it the
example says so and stops.

### `30_harness_lab_assistant.py`

A complete agent: tools with `deps`, a gate, approvals, a streamed session in
SQLite, memory, limits, a trace, a run log, a dry run and an evaluation. A scripted model
plays the conversation by default. To chat with it on a real model, approving
each order at the terminal:

```bash
pip install "adapt-agent[anthropic]"      # and set ANTHROPIC_API_KEY
python examples/30_harness_lab_assistant.py --model anthropic
```

This makes real calls, which cost money.

### `31_harness_fast_and_slow.py`

A help desk whose decision model sends the easy requests to a small model. A
light run that struggles moves up to the agent's own model, a question about
each tool call can hold it for a person, and an outage of the decision model
changes nothing but the price. The optimiser then finds the confidence that
costs least while the answers are shown to stay as good. Scripts play every model by default;
`--system-one` has the real System One make the decisions, which needs
`pip install "adapt-agent[system-one]"` and `TYPESAFE_API_KEY`.

### `32_harness_dotfetch.py`

A dotfetch registry holds sixty back-office tools, and each run is offered the
few that fit its input. The agent's policy denies every `delete_*` tool with
one glob, and `agent.optimize` raises `tools_offered`, the share of the
expected tools a run was offered, by tuning how many that is. Needs
`pip install "adapt-agent[dotfetch]"`; without it the example says so and stops.

### `33_harness_rewards.py`

Everything reinforcement learning needs before the training starts. Each run gets
a small SQLite shop of its own, and the reward looks at what the run did to it.
Scripts that only look as if they did the job find the hole in a first reward
that believes the agent. The second one holds, so every task is run eight times,
and the summary says which tasks have something to teach.

### `34_harness_train_on_tinker.py`

Trains a small open model to handle refunds, on Tinker's hosted service. With no
flag it runs offline and spends nothing: it makes the tasks, keeps some back and
tests the reward. `--estimate` plays a few real runs and gives a price, `--train`
trains the model, and `--compare` says whether it now does better on the tasks
that were kept back. Those three cost money, and need
`pip install "adapt-agent[tinker]"` and `TINKER_API_KEY`.

### `35_harness_code_interpreter.py`

A model asked about fifty bottles writes a loop, so one call to it makes fifty to
the lookup tool and brings back one line. The gate checks each call the code
makes: the policy refuses to dispose of a bottle, and a person is asked before
each order. The last part shows what the sandbox stops: reading a file, and code
that never ends. Needs `pip install "adapt-agent[monty]"`; without it the example
says so and stops.

## Per-framework example ladders

Each supported framework has its own folder with a ladder that climbs from a
tiny guarded agent to a governed, optimized multi-agent system, plus a
`train.yaml` and a README. Install the matching extra (e.g.
`pip install 'adapt-agent[langgraph]'`) and run any script directly; each guards
its framework import with a friendly hint and runs offline (no API key) where it
exercises ADAPT-Agent itself.

| Framework | Folder | Extra |
|-----------|--------|-------|
| LangGraph | [`langgraph/`](langgraph/) | `adapt-agent[langgraph]` |
| Microsoft Agent Framework | [`microsoft_agent_framework/`](microsoft_agent_framework/) | `adapt-agent[microsoft-agent-framework]` |
| Google ADK | [`google_adk/`](google_adk/) | `adapt-agent[google-adk]` |
| Pydantic AI | [`pydantic_ai/`](pydantic_ai/) | `adapt-agent[pydantic-ai]` |
| CrewAI | [`crewai/`](crewai/) | `adapt-agent[crewai]` |
| OpenAI Agents SDK | [`openai_agents/`](openai_agents/) | `adapt-agent[openai-agents]` |
| Claude Agent SDK | [`claude_agent/`](claude_agent/) | `adapt-agent[claude-agent]` |

Each ladder follows the same shape: `01` basic guarded agent → `02` policy /
observability / trust → `03` evaluate & optimize a single agent → `04` multi-agent
system + declarative YAML training → `05` the framework's native tool-call
binding, run against the real SDK with a scripted model:

| Example | Shows |
|---|---|
| [`langgraph/05_tool_governance_middleware.py`](langgraph/05_tool_governance_middleware.py) | `governance_middleware` on `create_agent`: a denied tool, a poisoned result, an approval via `interrupt()` and `Command(resume=...)`, `screen_stream=True`, the run-level callback handler |
| [`pydantic_ai/05_tool_governance.py`](pydantic_ai/05_tool_governance.py) | `governance_capability`: refuse vs raise, a poisoned result, approval via `DeferredToolRequests`, a policy rule on `deps`, a blocked streamed answer, MCP tools |
| [`crewai/05_tool_governance.py`](crewai/05_tool_governance.py) | `governance_hooks` (CrewAI 1.15+): a denied tool, a replaced poisoned result, approvals that fail closed |
| [`openai_agents/05_tool_calls_handoffs_streaming.py`](openai_agents/05_tool_calls_handoffs_streaming.py) | `govern_tools`, approvals resumed through `RunState`, `governance_run_hooks` across a handoff, `govern_stream` |
| [`claude_agent/05_tool_governance.py`](claude_agent/05_tool_governance.py) | `governance_hooks`, `governance_can_use_tool` and `native_tool_options`, called with SDK-shaped hook inputs (the CLI is never started) |
| [`google_adk/05_tools_approvals_streaming.py`](google_adk/05_tools_approvals_streaming.py) | `governance_plugin`: a sub-agent's denied tool, a poisoned result, an approval via `adk_request_confirmation`, `buffer_stream=True` |

Microsoft Agent Framework has no `05`: its `01` already runs `governance_bundle` (a denied
tool, a withheld result, an approval resumed on the session, a held stream), and `02` and `04`
build on it. The verbose per-framework guides live in
[`docs/frameworks/`](../docs/frameworks/).

## Configuration file

### `config.example.json`
A valid configuration file matching the CLI schema (`policy_rules`,
`firewall.blocked_patterns` / `allowed_patterns` / `max_content_length`,
`adversarial.attack_patterns`). Validate it with:

```bash
adapt-agent validate examples/config.example.json
# or, if the console script is not on your PATH:
python -c "import sys; from adapt_agent.cli import main; sys.exit(main())" validate examples/config.example.json
```
