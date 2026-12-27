# ADAPT-Agent

![ADAPT-Agent](https://raw.githubusercontent.com/CodeHalwell/ADAPT-Agent/main/docs/assets/adapt-agent-readme-banner.png)

**Evaluate and optimise LLM agents against golden datasets, with built-in guardrails.**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/CodeHalwell/ADAPT-Agent/blob/main/LICENSE)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13%20%7C%203.14-blue.svg)](https://www.python.org/)

ADAPT-Agent is a Python library for making an LLM agent measurably better and keeping it that way:

1. **Evaluate** it against a golden dataset — text, number and JSON checks, tool-call trajectories, multi-turn conversations, and LLM-as-judge.
2. **Optimise** its prompts, few-shot examples, models, hyperparameters, routing and tools against that dataset. A candidate replaces what you have only if a paired significance test says the gain is more than chance (on fewer than five rows none can, and the result says so).
3. **Keep** the result as a reviewable config file, and **gate** CI on the score so it does not quietly regress.
4. **Guard** the agent in production with a firewall, policy rules and tool-call governance.

It works with agents built on LangGraph / LangChain, Pydantic AI, CrewAI, the OpenAI Agents SDK, the Claude Agent SDK, Google ADK and Microsoft Agent Framework — or any Python callable. If you don't have an agent yet, you can build one here: the library includes [an agent harness of its own](#build-the-agent-here-the-harness-experimental) (experimental), with the guardrails and measurements built into the loop. Frameworks and model SDKs are imported lazily, so the core install is two small dependencies.

> The name stands for *Agent Development, Assessment, Protection & Tuning*. The library began as a guardrails toolkit, when ADAPT stood for *Adversarial Defense & Policy Training*; evaluation and optimisation are now the larger half, and the guardrails are still here.

## Install

```bash
pip install adapt-agent            # or: uv add adapt-agent
```

Add an extra for what you use:

```bash
pip install "adapt-agent[anthropic]"     # LLM-as-judge with Claude   (also: openai, gemini, judges = all three)
pip install "adapt-agent[pydantic-ai]"   # a framework                (also: langgraph, crewai, openai-agents,
                                         #   claude-agent, google-adk, microsoft-agent-framework)
pip install "adapt-agent[system-one]"    # a decision model for the agent harness (also: mcp = MCP tools, tinker = training a model)
```

Deterministic checks (`exact_match`, `contains`, `numeric_close`, …) need no model and no extra. Install one framework per environment: they constrain each other's dependencies, and `[all]` deliberately leaves CrewAI out ([details](https://github.com/CodeHalwell/ADAPT-Agent/blob/main/docs/frameworks/index.md)).

## The loop: evaluate → optimise → save → load

This runs as it stands — no API key, no network. The agent is a stand-in; yours would call a model.

```python
from adapt_agent.optimization import (
    EvaluationHarness, GoldenDataset, GridSearchOptimizer, OptimizableAgent,
    Parameter, ParameterKind, evaluate_agent, exact_match, load_tuned_config,
)

SETTINGS = {"prompt": "Answer the question."}

def my_agent(question: str) -> str:
    a, b = (int(n) for n in question.split(" + "))
    terse = "only the number" in SETTINGS["prompt"].lower()
    return str(a + b) if terse else f"The answer is {a + b}."

# A golden dataset: inputs and the outputs you expect. Usually a file:
# GoldenDataset.from_jsonl("golden.jsonl") / from_json / from_csv.
data = GoldenDataset.from_list(
    [{"input": f"{a} + {b}", "expected": str(a + b)} for a in range(1, 9) for b in range(1, 6)]
)

# 1. Evaluate.
report = evaluate_agent(my_agent, data, metrics="exact_match")
print(report.score)                                   # 0.0

# 2. Optimise. Declare what may change; the optimizer searches and tests the winner.
agent = OptimizableAgent.from_callable(my_agent, parameters=[
    Parameter(
        name="agent.prompt", kind=ParameterKind.PROMPT,
        getter=lambda: SETTINGS["prompt"],
        setter=lambda value: SETTINGS.__setitem__("prompt", value),
        candidates=["Answer the question.", "Reply with only the number."],
    )
])
result = GridSearchOptimizer(EvaluationHarness([exact_match()])).optimize(agent, data)
print(result)            # train_baseline=0.000, train_best=1.000, ..., significant=True

# 3. Save the winner as a file you can read, diff and commit.
if result.improved:
    result.to_config("tuned.yaml")

# 4. Wherever the agent starts up: load the reviewed config and apply it.
agent.apply(load_tuned_config("tuned.yaml"))
```

Three things to know before you trust a number from this:

- **`improved` is a statistical verdict, not "best > baseline".** The winner has to pass a paired significance test, corrected for the number of candidates tried. Give the optimizer held-out rows (`val_dataset=`) and it must also show its gain there, which is the stronger check: `result.verified` says whether that happened. With a handful of rows no result can be significant, and the output says so rather than claiming a win. Small golden sets tell you little; see [what "improved" means](https://github.com/CodeHalwell/ADAPT-Agent/blob/main/docs/optimization.md#what-improved-means).
- **The tuned configuration lives in the process until you save it.** `to_config` (or `--save-config` on the command line) is what makes it outlive the run.
- **Real runs cost money.** With an LLM judge or a live agent every evaluation is a model call. Start with a small dataset and a low `max_evals`, and cap the spend: `max_agent_calls`, `max_seconds`, `max_tokens` and `max_cost` stop a search, `EvaluationHarness(timeout=...)` bounds one call, and `checkpoint_path` lets an interrupted run resume. The token and cost limits count what the agent, the scoring judge and the prompt-rewriting proposers report, each under its own keys in `result.usage`. An interrupted run puts the agent back as it was; so does a cancelled `await optimizer.aoptimize(...)`, the entry point for code that lives in an event loop.

### With a real agent

For a framework agent the optimizer finds the knobs for you: `OptimizableAgent.from_agent(agent)` introspects a Pydantic AI `Agent`, a CrewAI `Crew`, an OpenAI Agents SDK `Agent` and so on for its instructions, model, sampling settings and tools.

<!-- docs-test: needs-live-model -->
```python
from adapt_agent.optimization import (
    EvaluationHarness, LLMJudge, OptimizableAgent, make_default_optimizer,
)

judge = LLMJudge("anthropic")                       # pip install "adapt-agent[anthropic]"
harness = EvaluationHarness([judge.as_metric("quality")], primary_metric="quality")

target = OptimizableAgent.from_agent(my_pydantic_ai_agent)
print(target.describe())                            # check what was discovered before spending money
result = make_default_optimizer(harness, judge=judge, max_evals=30).optimize(target, data)
```

Introspection is best-effort and reads framework internals, so **check `describe()` first**. A prompt that lives inside a closure (the common case for a hand-written LangGraph node) is not discovered; declare it as a `Parameter`, as in the first example. If nothing tunable is found, `optimize` raises rather than reporting a result for a search that never happened.

### From the command line

```bash
# Score an agent (module:attribute; append "()" to call a factory)
adapt evaluate myapp.agents:agent --data golden.jsonl --metric exact_match

# Gate CI on it
adapt evaluate "myapp.agents:build()" --data golden.jsonl --metric checks \
    --fail-under 0.9 --fail-on-error \
    --baseline baseline.json --fail-on-regression --regression-alpha 0.05 \
    --output results.json --junit results.xml

# Optimise, and keep the result
adapt optimize "myapp.agents:build()" --data golden.jsonl --metric exact_match \
    --judge claude --max-evals 30 --save-config tuned.yaml

# The same, described by a file (check it first: --check runs nothing)
adapt train train.yaml --check
adapt train train.yaml --save-config tuned.yaml
```

A complete training config that runs offline is in [`examples/train.example.yaml`](https://github.com/CodeHalwell/ADAPT-Agent/blob/main/examples/train.example.yaml). Targets and configs are imported and run, so treat them as code. Full reference: [docs/cli.md](https://github.com/CodeHalwell/ADAPT-Agent/blob/main/docs/cli.md).

## Build the agent here: the harness (experimental)

The integrations govern a loop that a framework runs. With `adapt_agent.harness`, ADAPT-Agent runs the loop itself, so the governance gate checks the input, every tool call, every approval, every tool result and the final answer, and your code cannot route around it. This runs as it stands, on a scripted model:

```python
from adapt_agent.core import GovernanceGate, ToolPolicy
from adapt_agent.harness import Agent, ScriptedProvider, tool
from adapt_agent.harness.testing import reply, tool_calls

@tool
def lookup_order(order_id: str) -> dict:
    """The status of an order. Call this before discussing any order."""
    return {"order_id": order_id, "status": "delayed"}

@tool
def refund(order_id: str, amount: float) -> str:
    """Refund an order. Call this only once the customer has confirmed the amount."""
    return f"Refunded £{amount:.2f} on order {order_id}."

support = Agent(
    name="support",
    model=ScriptedProvider([             # for a real model: model="anthropic"
        tool_calls(("lookup_order", {"order_id": "1042"})),
        tool_calls(("refund", {"order_id": "1042", "amount": 30})),
        reply("Order 1042 is delayed, so I've refunded your £30."),
    ]),
    system_prompt="You are a concise support agent.",
    tools=[lookup_order, refund],
    gate=GovernanceGate(tool_policy=ToolPolicy(require_approval=["refund"])),
    approve=lambda decision, call: call.arguments["amount"] <= 50,   # or ask a person
)

run = support.run("Order 1042 is late. Can I have my £30 back?")
print(run.output)                        # Order 1042 is delayed, so I've refunded your £30.
print(run.trajectory.tool_names)         # ['lookup_order', 'refund']
print([(v.phase, v.tool_name, v.outcome) for v in run.decisions])   # every verdict the gate gave
```

`support` needs no adapter for the rest of the library: `evaluate_agent(support, data)` scores it, and `support.optimize(data, out="tuned.yaml")` tunes it. The harness also has:

- **Models** — Anthropic, OpenAI (Chat Completions and Responses), Gemini, Mistral, Cohere, Bedrock, Hugging Face and OpenAI-compatible servers such as Ollama, with retries and fallbacks.
- **Tools** — typed Python functions, MCP servers, the few a [dotfetch](https://github.com/CodeHalwell/dotfetch) registry has for each run, skills, and other agents as sub-agents. A code interpreter runs the Python a model writes in [Monty](https://github.com/pydantic/monty)'s sandbox, with the gate on every call it makes.
- **Control** — approvals that can pause a run and resume it in another process, budgets on tokens and cost, taint tracking of untrusted content, dry runs that show what an agent would do, and hooks.
- **Fast and slow thinking** — a decision model sends the easy requests to a lighter model, and asks for approval when a tool call looks risky.
- **Conversations** — streaming, sessions kept in files or SQLite, memory, typed output and context management.
- **Several agents as one** — `sequence`, `parallel`, `loop` and `handoff`, under one trace and one budget.
- **Training** — score an agent's runs by what they did, train an open model on them with [Tinker](https://thinkingmachines.ai/tinker/), and test whether it helped. See the [training guide](https://github.com/CodeHalwell/ADAPT-Agent/blob/main/docs/training.md).

Its API may change before it is declared stable. Start with the [harness guide](https://github.com/CodeHalwell/ADAPT-Agent/blob/main/docs/harness.md) and [the fifteen harness examples](https://github.com/CodeHalwell/ADAPT-Agent/blob/main/examples/README.md#building-an-agent-on-the-harness), which all run offline.

## What is in the box

### Evaluation

- **`evaluate_agent`** — one call to score an agent from any supported framework; framework-native results (an `AgentRunResult`, LangGraph state, ADK events, …) are unwrapped to the final response text.
- **Checks** — `exact_match`, `contains`, `regex_match`, `numeric_close`, `token_f1`, `jaccard`, `levenshtein_ratio`, `json_subset`, `field_match`, and **per-row checks** (each dataset row declares how it is scored).
- **Trajectory and multi-turn evals** — score what the agent *did*: `tool_called`, `tool_sequence`, `tool_call_args_match`, `no_forbidden_tools`, `tool_call_budget`, `tools_offered`; conversations scored turn by turn.
- **`LLMJudge`** — model-graded scoring through pluggable providers (Anthropic, OpenAI, Azure OpenAI, Gemini, Mistral, Cohere, Groq, Together, OpenRouter, Ollama, Bedrock, Hugging Face).
- **CI gating and reports** — score thresholds, error and completeness gates, baseline comparison, JSON and JUnit output.

See [docs/evals.md](https://github.com/CodeHalwell/ADAPT-Agent/blob/main/docs/evals.md).

### Optimisation

- **`OptimizableAgent`** — wraps a single agent, a team of specialists, an orchestrator with sub-agents or a workflow as one tunable unit.
- **`AgentWorkflow`** — composes SDK agents from any of the supported frameworks, plain functions and existing targets into a sequence, a parallel fan-out with a join, a group chat or a bounded graph, and returns one `OptimizableAgent` whose parameters keep their step names.
- **Optimizers** — `make_default_optimizer` (a pipeline), `CoordinateAscentOptimizer`, `ComponentOptimizer` (tries first the components that failed rows point to), `GridSearchOptimizer`, `RandomSearchOptimizer`, `EvolutionaryOptimizer`, `BootstrapFewShotOptimizer`.
- **What can be tuned** — prompts, few-shot examples, models, hyperparameters, routing knobs and tool allow-lists; an LLM judge can propose prompt rewrites from the rows that failed.
- **Significance-tested acceptance** — a paired sign-flip test on per-row deltas, a held-out check when you supply `val_dataset` (or the dataset is large enough to split), re-measurement of non-deterministic agents; the result reports `significant`, `p_value` and a confidence interval.
- **Tuning for cost** — `objective="cost"` looks for a cheaper agent whose score is shown to hold.
- **Tuned configs as artefacts** — `result.to_config("tuned.yaml")` / `load_tuned_config`, so the loop is *optimise → diff → review → commit*. `apply()` is strict, so a tuned file that no longer matches the agent fails loudly, and `load_tuned_config(path, agent=agent)` warns when the agent has drifted from what the file was tuned against.
- **Budgets and resumable runs** — limits on agent calls, time, tokens and cost; a per-call timeout; a checkpoint file that makes a crashed run cheap to repeat.

See [docs/optimization.md](https://github.com/CodeHalwell/ADAPT-Agent/blob/main/docs/optimization.md).

### Guardrails

- **`Firewall`** — blocked/allowed patterns, custom filters and length limits on inputs and outputs.
- **`PolicyEnforcer`** — rules over messages, agent state and tool calls, written as safe expressions (no `eval`); fail-closed by default.
- **Tool-call governance** — `GovernanceGate` and `ToolPolicy` decide whether each tool call may run (`allow` / `block` / `ask` a human) and whether each tool result may reach the model.
- **`AdversarialDefense`** — heuristic, pattern-based detection of common prompt-injection and jailbreak phrasings. It catches known phrasings and misses rewordings; use it as one signal (start in report-only mode), not as the control that stands between untrusted content and a tool-using agent.
- **Framework bindings** — the same checks inside the run, at every model and tool call, for each supported framework; plus adapters that wrap a run at its boundary.
- **`AgentObserver`** — traces, structured logs and per-tool verdicts, with an optional OpenTelemetry bridge (`adapt-agent[otel]`).

```python
from adapt_agent.core import GovernanceGate, PolicyEnforcer, ToolPolicy

policy = PolicyEnforcer()
policy.add_rule(
    name="approve_large_refunds",
    description="A human signs off refunds over 500",
    condition="tool['name'] == 'refund' and tool['arguments']['amount'] > 500",
    action="require_approval",
)
gate = GovernanceGate(
    policy_enforcer=policy,
    tool_policy=ToolPolicy(allow=["search", "refund"], deny=["delete_*"]),
)

gate.check_tool_call("delete_user", {"id": 7}).blocked              # True (denied)
gate.check_tool_call("refund", {"amount": 900}).needs_approval      # True
gate.check_tool_call("search", {"q": "opening hours"}).allowed      # True
```

Start with the [governance quick start](https://github.com/CodeHalwell/ADAPT-Agent/blob/main/docs/governance-quickstart.md); the threat model and its limits are in [docs/security.md](https://github.com/CodeHalwell/ADAPT-Agent/blob/main/docs/security.md), and each framework binding's coverage in [docs/integrations.md](https://github.com/CodeHalwell/ADAPT-Agent/blob/main/docs/integrations.md).

## Framework support

| Framework | Extra | Evaluate / optimise | Guardrail binding (`adapt_agent.integrations.…`) |
| --- | --- | --- | --- |
| LangGraph / LangChain v1 | `langgraph` | yes (closure prompts need declaring) | `langgraph.governance_middleware()` |
| Pydantic AI | `pydantic-ai` | yes | `pydantic_ai.governance_capability()` |
| CrewAI | `crewai` | yes | `crewai.governance_hooks()` |
| OpenAI Agents SDK | `openai-agents` | yes | `openai_agents.govern_tools()` |
| Claude Agent SDK | `claude-agent` | yes | `claude_agent.governance_hooks()` |
| Google ADK | `google-adk` | yes | `google_adk.governance_plugin()` |
| Microsoft Agent Framework | `microsoft-agent-framework` | yes | `agent_framework.governance_bundle()` |
| ADAPT-Agent's own [harness](#build-the-agent-here-the-harness-experimental) | none (`mcp` for MCP tools, `dotfetch` for a dotfetch registry's, `monty` for the code interpreter) | yes | built into the loop: `Agent(gate=...)` |

Each framework has a guide with runnable examples under [docs/frameworks/](https://github.com/CodeHalwell/ADAPT-Agent/blob/main/docs/frameworks/index.md). These frameworks move quickly and the bindings track recent releases; the minimum versions are in [`pyproject.toml`](https://github.com/CodeHalwell/ADAPT-Agent/blob/main/pyproject.toml).

## For coding agents

The wheel ships an agent skill (a `SKILL.md` plus reference files) that teaches a coding agent to use this library:

```bash
adapt install skill          # -> ./.claude/skills/adapt-agent   (uv: uv run adapt install skill)
```

See [docs/skill.md](https://github.com/CodeHalwell/ADAPT-Agent/blob/main/docs/skill.md).

## Documentation and examples

- [Quick start](https://github.com/CodeHalwell/ADAPT-Agent/blob/main/docs/quickstart.md) — evaluate and optimise an agent, step by step.
- [Running evals](https://github.com/CodeHalwell/ADAPT-Agent/blob/main/docs/evals.md) · [Optimisation](https://github.com/CodeHalwell/ADAPT-Agent/blob/main/docs/optimization.md) · [CLI](https://github.com/CodeHalwell/ADAPT-Agent/blob/main/docs/cli.md) · [API reference](https://github.com/CodeHalwell/ADAPT-Agent/blob/main/docs/api.md)
- [Agent harness](https://github.com/CodeHalwell/ADAPT-Agent/blob/main/docs/harness.md) — build an agent on ADAPT-Agent's own loop.
- [Governance quick start](https://github.com/CodeHalwell/ADAPT-Agent/blob/main/docs/governance-quickstart.md) · [Security model](https://github.com/CodeHalwell/ADAPT-Agent/blob/main/docs/security.md) · [Policy](https://github.com/CodeHalwell/ADAPT-Agent/blob/main/docs/policy.md) · [Observability](https://github.com/CodeHalwell/ADAPT-Agent/blob/main/docs/observability.md)
- [Principles and evidence](https://github.com/CodeHalwell/ADAPT-Agent/blob/main/docs/principles.md) — the research behind the library's rules, and where it falls short.
- [examples/](https://github.com/CodeHalwell/ADAPT-Agent/blob/main/examples/README.md) — runnable, offline examples indexed by capability. Start with [`06_optimize_with_golden_dataset.py`](https://github.com/CodeHalwell/ADAPT-Agent/blob/main/examples/06_optimize_with_golden_dataset.py) and [`08_agent_evals.py`](https://github.com/CodeHalwell/ADAPT-Agent/blob/main/examples/08_agent_evals.py), or [`20_harness_offline.py`](https://github.com/CodeHalwell/ADAPT-Agent/blob/main/examples/20_harness_offline.py) for the harness.
- [CHANGELOG](https://github.com/CodeHalwell/ADAPT-Agent/blob/main/CHANGELOG.md) · [CONTRIBUTING](https://github.com/CodeHalwell/ADAPT-Agent/blob/main/CONTRIBUTING.md) · [SECURITY](https://github.com/CodeHalwell/ADAPT-Agent/blob/main/SECURITY.md) · [Code of conduct](https://github.com/CodeHalwell/ADAPT-Agent/blob/main/CODE_OF_CONDUCT.md) · [Releasing](https://github.com/CodeHalwell/ADAPT-Agent/blob/main/docs/releasing.md)

## Development

```bash
git clone https://github.com/CodeHalwell/ADAPT-Agent.git
cd ADAPT-Agent
pip install -e ".[dev]"

pytest                  # the whole suite runs offline
ruff check . && black --check . && mypy adapt_agent
pre-commit install      # optional
```

## License

Released under the [MIT License](https://github.com/CodeHalwell/ADAPT-Agent/blob/main/LICENSE).
