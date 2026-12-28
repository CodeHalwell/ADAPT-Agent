# Quick Start

This walkthrough takes an agent from "it seems to work" to a measured score, a
tuned configuration you can review, and a CI check that keeps it there. Every
snippet runs as written in a plain `pip install adapt-agent` environment — no
framework, no API key, no network. Run them in order in one interpreter; later
steps reuse names from earlier ones.

For the guardrails (firewall, policy rules, tool-call governance) see the
[Governance Quick Start](governance-quickstart.md).

## 1. Install

```bash
pip install adapt-agent
```

That is enough for everything on this page. For real work you will add:

```bash
pip install "adapt-agent[anthropic]"     # an LLM-as-judge: anthropic, openai, gemini, or judges (all three)
pip install "adapt-agent[pydantic-ai]"   # your framework: langgraph, pydantic-ai, crewai, openai-agents,
                                         #   claude-agent, google-adk, microsoft-agent-framework
```

Each is imported only when used, so a missing one is an `ImportError` naming
the package at the moment you build that judge or wrap that agent. Install one
framework per environment; they constrain each other's dependencies (see the
[framework guides](frameworks/index.md)).

## 2. An agent and a golden dataset

The agent here is a stand-in: a function whose behaviour depends on a prompt,
the way a real agent's does. Yours would call a model.

```python
SETTINGS = {"prompt": "Answer the question."}


def my_agent(question: str) -> str:
    a, b = (int(n) for n in question.split(" + "))
    terse = "only the number" in SETTINGS["prompt"].lower()
    return str(a + b) if terse else f"The answer is {a + b}."
```

A **golden dataset** is a list of inputs with the output you expect for each.
It usually lives in a file (`.jsonl`, `.json` or `.csv`); here it is built
inline so the page is self-contained.

```python
from adapt_agent.optimization import GoldenDataset

data = GoldenDataset.from_list(
    [{"input": f"{a} + {b}", "expected": str(a + b)} for a in range(1, 9) for b in range(1, 6)]
)
len(data)   # 40

# From a file instead:
# data = GoldenDataset.from_jsonl("golden.jsonl")
```

Forty rows is not a magic number, but it is roughly where results start to
mean something: with a handful of rows, no difference between two versions of
an agent can be told apart from chance. See step 4.

## 3. Evaluate

```python
from adapt_agent.optimization import evaluate_agent

report = evaluate_agent(my_agent, data, metrics="exact_match")

report.score              # 0.0 -- the agent answers in a sentence, the dataset expects a number
report.aggregate          # {'exact_match': 0.0}
report.failures()[0].output      # 'The answer is 2.'
report.failures()[0].expected    # '2'
```

`evaluate_agent` accepts a plain callable or a framework object (a LangGraph
graph, a Pydantic AI `Agent`, a CrewAI `Crew`, …) and unwraps framework-native
results to the final response text before scoring.

`exact_match` is one of several deterministic checks — `contains`,
`regex_match`, `numeric_close`, `token_f1`, `json_subset` and others — and each
dataset row may declare its own with a `"check"` field. For answers with no
single right form, add an LLM judge:

```python
# Needs an SDK and an API key, and makes real calls -- not run on this page.
# report = evaluate_agent(my_agent, data, metrics="checks", judge="claude")
```

If the judge cannot run at all — no SDK installed, no key — the evaluation
stops with that error rather than scoring every row zero.
[Running Evals](evals.md) covers checks, judges, tool-call trajectories and
multi-turn conversations.

## 4. Optimise

Tell the optimizer what it may change. A `Parameter` is a named knob with a
getter and a setter onto the live agent, and (here) the candidate values to
try.

```python
from adapt_agent.optimization import (
    EvaluationHarness,
    GridSearchOptimizer,
    OptimizableAgent,
    Parameter,
    ParameterKind,
    exact_match,
)

agent = OptimizableAgent.from_callable(
    my_agent,
    parameters=[
        Parameter(
            name="agent.prompt",
            kind=ParameterKind.PROMPT,
            getter=lambda: SETTINGS["prompt"],
            setter=lambda value: SETTINGS.__setitem__("prompt", value),
            candidates=["Answer the question.", "Reply with only the number."],
        )
    ],
)

harness = EvaluationHarness([exact_match()])
result = GridSearchOptimizer(harness).optimize(agent, data)

print(result)
result.baseline_score     # 0.0
result.best_score         # 1.0
result.best_config        # {'agent.prompt': 'Reply with only the number.'}
result.improved           # True
```

With a framework agent you rarely write parameters by hand:
`OptimizableAgent.from_agent(my_framework_agent)` introspects it for
instructions, model, sampling settings and tools. That introspection is
best-effort — it reads framework internals, and a prompt held in a closure
(common in hand-written LangGraph nodes) is not found — so print
`agent.describe()` and check the knobs you expect are there before a paid run.
If nothing tunable is found, `optimize` raises rather than reporting a result.

### Reading the verdict

`best_score > baseline_score` is not the test. A candidate that scores higher
on a few rows may simply have been lucky, so the optimizer runs a paired
significance test on the per-row differences, corrected for the number of
candidates it compared. Given held-out rows (`val_dataset=`, or an automatic
split once the golden set has about 200 rows) it also confirms the winner on
rows the search never saw.

```python
result.significant        # True: the gain passed the test
result.p_value            # how likely a gain this large is by chance
result.n_rows             # how many rows the verdict rests on
result.significance_basis # where it was measured ("training" here: no held-out rows)
result.verified           # True only when confirmed on held-out rows
```

`result.improved` is `True` only when the gain passed that test, and
`result.verified` only when it passed on held-out rows.
`result.headline_improvement` is the gain to quote: the held-out one when there
was a held-out check, since the training-row figure flatters the winner. When
a held-out check sees a gain it cannot confirm, `result.inconclusive` is `True`
and `result.min_detectable_effect` says how large a gain that check could have
confirmed; `result.recommendations` explains what would settle it (usually:
more rows). On the training rows the figure to read is
`result.min_detectable_effect_adjusted`, the floor for the best of the
candidates the search compared.
Do not read a non-significant "best" as a win.
[What "improved" means](optimization.md#what-improved-means) has the detail.

`GridSearchOptimizer` tries every combination, which suits a few declared
candidates. `make_default_optimizer(harness, judge=judge)` is the
general-purpose pipeline, and with a judge it proposes prompt rewrites from the
rows that failed. Every optimizer takes `max_evals` — keep it low until you
know what a run costs, because with a live model each evaluation is a pass
over the dataset.

A search can also be stopped by what it spends, and bounded per call:

```python
from adapt_agent.optimization import EvaluationHarness, GridSearchOptimizer, exact_match

harness = EvaluationHarness([exact_match()], timeout=30)   # seconds per call to the agent
optimizer = GridSearchOptimizer(
    harness,
    max_evals=30,
    max_agent_calls=2000,          # or max_seconds=, max_tokens=, max_cost=
    checkpoint_path="run.jsonl",   # re-running after a crash reuses what was measured
)
```

`max_tokens` and `max_cost` count what the agent, the scoring judge and the
proposers' judge calls report; `result.usage` keeps the three apart
(`judge_*`, `proposer_*`). From async code, `await optimizer.aoptimize(...)`
is the same call: it runs the search on a worker thread, and a cancellation
puts the agent back as it was
([from async code](optimization.md#from-async-code-aoptimize)).

When a limit is reached the search stops, the verdict still runs on the best
configuration found, and `result.budget_exhausted` names the limit. If the run
is interrupted (`Ctrl-C`, a provider outage) the agent is put back as it was,
and the exception carries `partial_result` with the trials so far.
[Budgets](optimization.md#budgets) and
[resuming a run](optimization.md#resuming-a-run) have the detail.

## 5. Save the result

The winning configuration has been applied to the live agent in this process,
and will be gone when the process exits. Write it down:

```python
import tempfile
from pathlib import Path

tuned = Path(tempfile.mkdtemp()) / "tuned.yaml"
result.to_config(tuned)
print(tuned.read_text())
# # Tuned by adapt-agent.
# # baseline=0.0000 best=1.0000 improvement=+1.0000 ...
# # significant=True p=... n_rows=10 ...
# # Review this diff before committing: prompts here were machine-written.
# agent:
#   prompt: Reply with only the number.
```

The file is meant to be read, diffed and committed: a prompt a model rewrote
should not reach production without a person seeing the change.

## 6. Load it where the agent runs

```python
from adapt_agent.optimization import load_tuned_config

SETTINGS["prompt"] = "Answer the question."      # a fresh process starts untuned
agent.apply(load_tuned_config(tuned, agent=agent))
my_agent("2 + 3")                                # '5'
```

`apply` is strict: a key that names no parameter, a read-only parameter or a
value outside a parameter's bounds raises `ConfigApplyError` before anything is
written. A tuned file whose knob was renamed by a framework upgrade therefore
fails at start-up instead of quietly running the untuned agent
(`apply(config, strict=False)` skips such keys). Passing `agent=` to
`load_tuned_config` also warns when the agent's other settings have moved on
from the ones the file was tuned against.

## 7. The same from the command line

Point the CLI at your agent as `module:attribute` (append `()` to call a
factory) and at a dataset file:

```bash
adapt evaluate myapp.agents:agent --data golden.jsonl --metric exact_match

adapt optimize "myapp.agents:build()" --data golden.jsonl --metric exact_match \
    --max-evals 30 --save-config tuned.yaml
```

`optimize` prints the verdict next to the numbers, and warns if you did not
pass `--save-config`. `--max-agent-calls`, `--max-seconds`, `--max-tokens` and
`--timeout` bound what a run can spend, and `--checkpoint run.jsonl` makes it
resumable. `--verify cv` confirms the result by cross-validation when the
dataset is too small to hold rows back, and `--constraint "latency_p95<=1.2"`
refuses a candidate that buys its score with a slower agent. For anything beyond a few flags, describe the run in a
file and check it before spending anything:

```bash
adapt train train.yaml --check          # parses and validates; imports and runs nothing
adapt train train.yaml --save-config tuned.yaml
```

A complete config that runs offline ships as `examples/train.example.yaml`.
Targets and configs are imported and executed: treat them as code.

## 8. Keep it that way in CI

```bash
adapt evaluate "myapp.agents:build()" --data golden.jsonl --metric checks \
    --fail-under 0.9 --fail-on-error --fail-on-incomplete \
    --baseline evals/baseline.json --fail-on-regression --regression-alpha 0.05 \
    --output eval-results.json --junit eval-junit.xml
```

Each gate has its own exit code, so a failing build says why. See
[Gating CI](cli.md#gating-ci).

## Where next

- [Running Evals](evals.md) — every check, LLM-as-judge, trajectories, multi-turn.
- [Optimization & Evaluation](optimization.md) — optimizers, the significance
  test, multi-agent systems, per-framework introspection.
- [Framework guides](frameworks/index.md) — a worked example per framework.
- [Agent Harness](harness.md) — build an agent on ADAPT-Agent's own loop, which
  the steps above then score and tune with no adapter (experimental).
- [Governance Quick Start](governance-quickstart.md) — firewall, policy rules
  and tool-call governance for the agent you have just tuned.
- [CLI](cli.md) — every command, flag and exit code.
