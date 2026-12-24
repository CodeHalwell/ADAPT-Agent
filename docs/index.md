# ADAPT-Agent

**Evaluate and optimise LLM agents against golden datasets, with built-in
guardrails.**

ADAPT-Agent is a Python library for making an LLM agent measurably better and
keeping it that way. It [evaluates](evals.md) an agent against a golden dataset
— deterministic checks, tool-call trajectories, multi-turn conversations and
LLM-as-judge — and [optimises](optimization.md) its prompts, few-shot examples,
models, hyperparameters, routing and tools against that dataset, accepting a
change only when a paired significance test says the gain is real. The result
is a config file you review and commit, and a CI gate on the score.

The other half is [governance](governance-quickstart.md): a firewall, a safe
policy-rule engine, tool-call governance, heuristic prompt-injection detection
and observability, applied at the boundary through [adapters](adapters.md) and
inside the run, at every tool call and model call, through
[native bindings](integrations.md).

Both halves work with agents built on LangGraph / LangChain, Pydantic AI,
CrewAI, the OpenAI Agents SDK, the Claude Agent SDK, Google ADK and Microsoft
Agent Framework, or with any Python callable.

If you don't have an agent yet, you can build one here. The
[agent harness](harness.md) (experimental) runs the agent loop itself, with the
guardrails and the measurements built in.

!!! note "About the name"
    ADAPT stands for **A**gent **D**evelopment, **A**ssessment, **P**rotection & **T**uning.
    The library began as a guardrails toolkit, when the name stood for
    Adversarial Defense & Policy Training; evaluation and optimisation grew to
    be the larger part.

---

## Start here

| I want to… | Read |
| --- | --- |
| Score an agent and tune it | [Quick Start](quickstart.md) |
| Understand every check and the LLM judge | [Running Evals](evals.md) |
| Understand the optimizers and what "improved" means | [Optimization & Evaluation](optimization.md) |
| Gate CI on an eval score | [CLI: Gating CI](cli.md#gating-ci) |
| See it with my framework | [Framework Guides](frameworks/index.md) |
| Build an agent on ADAPT-Agent's own loop | [Agent Harness](harness.md) (experimental) |
| Train an open model inside that agent | [Training a Model](training.md) (experimental) |
| Add guardrails to an agent | [Governance Quick Start](governance-quickstart.md) |
| Know what the guardrails do *not* catch | [Security Model](security.md) |
| See the research behind the rules, and where they fall short | [Principles and Evidence](principles.md) |

---

## Installation

```bash
pip install adapt-agent
```

The core install has two small dependencies and imports no framework and no
model SDK. Add extras for what you use:

```bash
# LLM-as-judge providers
pip install "adapt-agent[anthropic]"                   # Claude
pip install "adapt-agent[openai]"                      # OpenAI (also Azure OpenAI, Groq, Together,
                                                       #   OpenRouter and Ollama, which use its SDK)
pip install "adapt-agent[gemini]"                      # Gemini
pip install "adapt-agent[judges]"                      # all three

# A regex engine with a timeout, for dataset rows that carry their own pattern
pip install "adapt-agent[regex]"

# MCP tools for the agent harness
pip install "adapt-agent[mcp]"

# A few tools per run from a large dotfetch registry, for the agent harness
pip install "adapt-agent[dotfetch]"

# A sandbox for the Python a model writes, for the agent harness
pip install "adapt-agent[monty]"

# The System One decision model, for routing in the agent harness
pip install "adapt-agent[system-one]"

# The Tinker cookbook, for training a model in the agent harness. It brings in PyTorch
pip install "adapt-agent[tinker]"

# Agent frameworks -- one per environment
pip install "adapt-agent[langgraph]"                   # LangGraph
pip install "adapt-agent[microsoft-agent-framework]"   # Microsoft Agent Framework
pip install "adapt-agent[google-adk]"                  # Google ADK
pip install "adapt-agent[pydantic-ai]"                 # Pydantic AI
pip install "adapt-agent[crewai]"                      # CrewAI
pip install "adapt-agent[openai-agents]"               # OpenAI Agents SDK
pip install "adapt-agent[claude-agent]"                # Claude Agent SDK
pip install "adapt-agent[all]"                         # every framework except CrewAI

pip install "adapt-agent[otel]"                        # OpenTelemetry bridge
```

To build these docs locally:

```bash
pip install "adapt-agent[docs]"
mkdocs serve
```

---

## One screen: evaluate, optimise, save

```python
from adapt_agent.optimization import (
    EvaluationHarness, GoldenDataset, GridSearchOptimizer, OptimizableAgent,
    Parameter, ParameterKind, evaluate_agent, exact_match,
)

SETTINGS = {"prompt": "Answer the question."}

def my_agent(question: str) -> str:          # a stand-in; yours calls a model
    a, b = (int(n) for n in question.split(" + "))
    terse = "only the number" in SETTINGS["prompt"].lower()
    return str(a + b) if terse else f"The answer is {a + b}."

data = GoldenDataset.from_list(
    [{"input": f"{a} + {b}", "expected": str(a + b)} for a in range(1, 9) for b in range(1, 6)]
)

print(evaluate_agent(my_agent, data, metrics="exact_match").score)   # 0.0

agent = OptimizableAgent.from_callable(my_agent, parameters=[
    Parameter(
        name="agent.prompt", kind=ParameterKind.PROMPT,
        getter=lambda: SETTINGS["prompt"],
        setter=lambda value: SETTINGS.__setitem__("prompt", value),
        candidates=["Answer the question.", "Reply with only the number."],
    )
])
result = GridSearchOptimizer(EvaluationHarness([exact_match()])).optimize(agent, data)
print(result.improved, result.best_config)   # True {'agent.prompt': 'Reply with only the number.'}

# result.to_config("tuned.yaml")  -> a file to review and commit;
# agent.apply(load_tuned_config("tuned.yaml")) applies it at start-up.
```

`improved` is a statistical verdict, not "the score went up": on a dataset too
small to tell a real gain from chance, the result says so. The
[Quick Start](quickstart.md) walks through each step.

---

## Governance principles

The guardrails are built around three principles that show up throughout
their API.

### Defense in depth

No single control is trusted to catch everything. A request flowing through an
adapter is screened by the [`Firewall`](security.md), analysed by
[`AdversarialDefense`](security.md), evaluated against the
[`PolicyEnforcer`](policy.md), traced by the [`AgentObserver`](observability.md),
and passed through a [`Middleware`](api.md#middleware) pipeline. Each layer is
independent and optional, so you compose exactly the controls you need.

The boundary is not the last line either. By the time an agent's answer is
screened its tools have already run, so the same controls are applied to each
tool call and each tool result through the
[`GovernanceGate`](api.md#governancegate) tool API: a
[`ToolPolicy`](api.md#toolpolicy) of allowed, denied and approval-required
tools, firewall and injection screening of arguments and results, and policy
rules scoped to tool calls. A framework binding turns the gate's verdict —
allow, block, or ask a human — into that framework's own refusal or approval
mechanism; see [Native framework bindings](integrations.md).

### Fail closed

When a control cannot make a confident decision, it blocks. For example, if a
custom firewall filter raises an exception, the `Firewall` does **not** silently
allow the content through; it records a high-severity event and returns "blocked":

```python
from adapt_agent import Firewall

firewall = Firewall()
firewall.add_custom_filter(lambda text: 1 / 0)  # a filter that crashes

firewall.check_input("hello")                        # False: blocked, not waved through
firewall.get_security_events()[-1]["description"]    # "Content blocked due to custom filter error"
```

The same instinct drives the adapter's `block_on_violation=True` default, the
allowed-pattern whitelist using `fullmatch` (not `search`), a payload too deep
or too large to scan being blocked as `unscannable` / `payload_too_large`, and a
tool call that needs a human approval being refused wherever the framework has
no way to ask.

### DoS-bounded in-memory stores

Every in-memory store is bounded so a hostile or chatty agent cannot exhaust
memory or CPU. Examples enforced in the code:

- `Firewall(max_events=1000)` and an optional `max_content_length`.
- `PolicyEnforcer(max_violations=1000)`, plus a **1024-character** cap on policy
  conditions and a recursion-depth limit (50) on AST evaluation.
- `TaintTracker(max_propagations=1000, max_tracked_items=1000)`.
- `AdversarialDefense(max_attacks=1000, max_content_length=...)`.
- `GovernanceGate(max_payload_chars=4_000_000)` and a bounded walk over each
  payload.
- `AgentObserver(max_logs=..., max_traces=..., max_metrics=...)`,
  `TrustManager(max_history=1000, max_agents=1000)`,
  `MemorySystem(short_term_capacity=100, long_term_capacity=10000)`.

Continue with the [Governance Quick Start](governance-quickstart.md), the
[Security Model](security.md) for the threat model and its limits, or
[Native framework bindings](integrations.md) to govern tool calls in your
framework.
