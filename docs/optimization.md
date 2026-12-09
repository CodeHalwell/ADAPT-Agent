# Optimization & Evaluation

ADAPT-Agent can **evaluate** any agent against a golden dataset and **optimize**
it -- automatically tuning prompts, few-shot examples, models, hyperparameters,
routing/topology knobs, and tool allow-lists -- regardless of how the agent is
built or which framework it uses.

The same machinery works for a single "mega" agent, six specialist agents, an
orchestrator delegating to sub-agents, or a multi-step workflow, even when the
code is spread across many files (a `src/` package, an `agents/` directory, a
FastAPI backend, ...). Each LLM SDK and agent framework is imported **lazily** --
only when you actually use one -- so you install just the providers and frameworks
your system needs.

> **Just want to score an agent?** [Running Evals](evals.md) covers the
> one-call `evaluate_agent(...)` API: deterministic text/number checks,
> per-row check selection, LLM-as-judge, and automatic unwrapping of
> framework-native outputs. The optimizers below reuse exactly those pieces.

## The pieces

| Concept | Class | Role |
| --- | --- | --- |
| Golden data | `GoldenDataset`, `Example` | inputs + expected outputs (`from_list`/`from_json`/`from_jsonl`/`from_csv`) |
| Tunable knob | `Parameter`, `SearchSpace` | a prompt / model / temperature / few-shot block / routing / tool knob bound to a live object |
| The target | `OptimizableAgent` | your agent code as `run(input)` + a discovered search space |
| Judge | `LLMJudge` (+ `ClaudeJudge`, `OpenAIJudge`, `GeminiJudge`, ...) | model-graded scoring **and** prompt improvement |
| Provider | `ModelProvider` (+ `AnthropicProvider`, `OpenAIProvider`, ...) | provider-agnostic model access |
| Metrics | `exact_match`, `token_f1`, `numeric_close`, `LLMJudge.as_metric()`, ... | scoring in `[0, 1]` |
| Measurement | `EvaluationHarness`, `EvaluationReport` | run the agent over the data, aggregate scores |
| Search | `CoordinateAscentOptimizer`, `GridSearchOptimizer`, `BootstrapFewShotOptimizer`, `EvolutionaryOptimizer`, `PipelineOptimizer` | strategies that find a better configuration |

## Quick start

```python
from adapt_agent.optimization import (
    GoldenDataset, EvaluationHarness, LLMJudge, OptimizableAgent,
    CoordinateAscentOptimizer, exact_match,
)
from adapt_agent.optimization.judges import ClaudeJudge

# 1. Golden dataset (any loader; keys like input/expected/answer are auto-detected)
data = GoldenDataset.from_jsonl("golden.jsonl")

# 2. Wrap your agent. For a single framework object:
agent = OptimizableAgent.from_agent(my_pydantic_ai_agent)
print([p.name for p in agent.parameters])   # discovered knobs

# 3. An LLM judge (provider-agnostic). Used for scoring AND prompt rewrites.
judge = ClaudeJudge(model="claude-opus-5-5")        # ANTHROPIC_API_KEY from env
harness = EvaluationHarness(
    metrics=[exact_match(), judge.as_metric("quality")],
    primary_metric="quality",
)

# 4. Optimize. The best configuration is applied to the live agent in place.
result = CoordinateAscentOptimizer(harness, judge=judge).optimize(agent, data)
print(result)               # baseline vs best, improvement, #evals, significance
print(result.best_config)   # the winning prompt/model/... values
```

## Wrapping any architecture

`OptimizableAgent` separates **how to run** the system from **what to tune**.

* **Single agent / single framework object**

  ```python
  agent = OptimizableAgent.from_agent(my_crew)         # or graph, Agent, options...
  ```

  A framework-native run method (`run_sync`/`invoke`/`kickoff`/`run`) is
  resolved automatically. Frameworks whose agents are **not directly
  runnable** work too: an OpenAI Agents `Agent` is driven through the SDK's
  `Runner.run_sync`, a Claude Agent SDK options object through `query`, and a
  bare Google ADK agent inside a fresh-session `Runner` -- with results
  unwrapped to final response text (see
  `framework_runner` / `openai_agents_runner` / `claude_agent_runner` /
  `adk_runner` in `adapt_agent.optimization.runners`). Pass `runner=` to take
  over the driving yourself.

* **Many components (specialists, orchestrator + sub-agents), code in many files**

  ```python
  from my_app.agents import researcher, writer, editor   # wherever they live
  agent = OptimizableAgent.from_components(
      components={"researcher": researcher, "writer": writer, "editor": editor},
      runner=lambda q: my_orchestrator.handle(q),        # drives the whole system
      name="research-pipeline",
  )
  ```

  Each component is introspected for tunable knobs; because the `runner` closes
  over the *same* live objects, applying a candidate configuration changes what
  the next run does.

* **Custom / opaque knobs** the framework doesn't expose (routing thresholds,
  few-shot blocks, feature flags) are declared explicitly:

  ```python
  from adapt_agent.optimization import Parameter, ParameterKind
  agent.add_parameter(Parameter(
      name="router.threshold", kind=ParameterKind.ROUTING,
      bounds=(0.0, 1.0), getter=lambda: cfg.threshold,
      setter=lambda v: setattr(cfg, "threshold", v),
  ))
  ```

### Resolving collisions with introspection

A declared parameter whose `name` collides with an introspected one raises
`ValueError` by default -- an accidental same-name clash is far more often a
real mistake than an intentional override. Two constructor kwargs
(`OptimizableAgent`, every `from_*`, and `wrap()`) cover the two cases where a
collision is *not* a mistake:

* **`exclude`** -- introspected parameter names to drop before your declared
  `parameters` are merged in. Use this when a framework upgrade starts
  introspecting a knob you already hand-bound *under a different name* onto
  the same underlying storage -- e.g. your own parameter reads/writes
  `options.default_options["instructions"]` as `"agent.system_prompt"`, and a
  newer introspector also discovers it as `"agent.instructions"`. Same
  storage, different names, so the duplicate-name check never catches it: both
  knobs coexist, doubling that part of the search and letting whichever one an
  optimizer applies last silently overwrite the other's candidate.

  ```python
  agent = OptimizableAgent.from_agent(
      my_agent,
      parameters=[my_hand_bound_system_prompt],   # "agent.system_prompt"
      exclude={"agent.instructions"},              # the newly-discovered duplicate
  )
  ```

* **`replace=True`** -- lets a declared parameter *under the same name* as an
  introspected one win instead of raising, for when you want your own
  getter/setter behind a knob whose name you want unchanged (so existing
  exported configs still `apply()` cleanly):

  ```python
  agent = OptimizableAgent.from_agent(
      my_agent,
      parameters=[Parameter(
          name="agent.instructions", kind=ParameterKind.PROMPT,
          getter=my_getter, setter=my_setter,
      )],
      replace=True,
  )
  ```

`agent.add_parameter(parameter, replace=True)` does the same after
construction; `agent.search_space.remove(name)` drops a knob with no
replacement at all.

## Going deep into each framework

Introspection turns a live framework object into bound `Parameter`s. It is
**structural** (duck-typed) -- importing the introspectors never imports the
framework.

| Framework | What gets discovered |
| --- | --- |
| **CrewAI** | per-agent `role`/`goal`/`backstory` (prompt), `llm` model + temperature/top_p/max_tokens, `tools`, `max_iter`, `allow_delegation` (a searchable routing switch); per-task `description`/`expected_output` (a task's `name` becomes its component, so exported configs survive task reordering) |
| **OpenAI Agents SDK** | `instructions` and `handoff_description` (both prompts), `model`, `model_settings` (temperature/top_p/max_tokens), `tools`, `handoffs` (routing) -- recurses into handed-off sub-agents, and binds a `Handoff` wrapper's `tool_description` (the text the routing LLM reads) |
| **Google ADK** | `instruction` (and `global_instruction` on releases that do not deprecate it; ADK 2.x does), `model`, `generate_content_config` (temperature/top_p/top_k/max_output_tokens), `tools`, `sub_agents` (routing) -- recurses |
| **Pydantic AI** | system prompt(s), `model`, `model_settings` (temperature/top_p/max_tokens, frequency/presence penalties), tools |
| **Microsoft Agent Framework** | `instructions`, model (a chat-client attribute, or `model_id` in `default_options`), temperature/top_p/max_tokens + frequency/presence penalties, tools, skills |
| **Claude Agent SDK** | `system_prompt` (str or preset `append`), `model`, `allowed_tools` (narrowed only, never widened), `max_turns`, `effort`; `permission_mode` and `disallowed_tools` are reported read-only (security settings are never searched); each subagent definition in `agents` contributes its `prompt`/`description` (prompts), `model`, `tools` and `skills` |
| **LangGraph** | best-effort structural walk of compiled-graph nodes for prompts, bound model + temperature/top_p/max_tokens, tools (declare extra params for prompts buried in closures) |

```python
from adapt_agent.optimization.introspection import detect, introspect
detect(my_crew)        # -> "crewai"
introspect(my_crew)    # -> [Parameter(...), ...]
```

## LLM-as-judge at every stage

The judge is central. It scores outputs (as a metric), compares candidates, and
**rewrites prompts from failures** (driving the `LLMProposer`).

```python
from adapt_agent.optimization import LLMJudge
judge = LLMJudge(my_provider)                 # provider, callable, or name

verdict = judge.score("What is 2+2?", "4", "4")   # -> JudgeVerdict(score=..., passed=...)
judge.compare("Q", "answer A", "answer B")        # -> "A" | "B" | "tie"
judge.critique("Q", produced, expected)           # actionable feedback
judge.improve_prompt(current_prompt, failures)    # a rewritten instruction
metric = judge.as_metric("quality", criteria="be concise and correct")
```

### Provider-agnostic models

Every judge is backed by a `ModelProvider`. Use a provider-specific judge, or
build one from any provider / callable / registered name.

```python
from adapt_agent.optimization.judges import (
    ClaudeJudge, OpenAIJudge, GeminiJudge, MistralJudge, CohereJudge,
    GroqJudge, TogetherJudge, OllamaJudge, BedrockJudge, HuggingFaceJudge, get_judge,
)

judge = OpenAIJudge(model="gpt-5.6-luna")         # OPENAI_API_KEY from env
judge = get_judge("gemini", model="gemini-3.5-flash")

# Or wrap your own client / a deterministic stub (great for tests):
from adapt_agent.optimization import LLMJudge, CallableProvider
judge = LLMJudge(CallableProvider(lambda prompt: "...your model call..."))
```

Built-in providers: `anthropic`, `openai`, `azure_openai`, `gemini`, `mistral`,
`cohere`, `groq`, `together`, `openrouter`, `ollama`, `bedrock`, `huggingface`
(each imports its SDK lazily), plus `callable` and `echo` for offline use.
Register your own with `register_provider(name, MyProvider)`.

**Give your callable a `system` parameter.** Every judge call sends the
grading rubric/instructions via `system=` — `judge.score`/`critique`/`compare`/
`improve_prompt` all call `complete(prompt, system=...)`. A callable that only
accepts `prompt` (`lambda prompt: ...`) is still accepted — the call falls
back to `complete(prompt)` on `TypeError` — but every such call then grades
*without* the rubric and still returns a normal-looking score, so the drop is
logged (`logger.warning`, not raised) rather than silent:

```python
# Grades without the rubric on every call -- a logged warning, not an error.
judge = LLMJudge(lambda prompt: my_model_call(prompt))

# Receives the rubric as intended.
judge = LLMJudge(lambda prompt, system=None: my_model_call(prompt, system=system))
```

## Optimizers

All optimizers share `optimize(agent, dataset, val_dataset=None)` and apply the
best configuration to the live agent before returning — subject to the final
verdict described next.

### What "improved" means

A candidate replaces the current best only when it wins a **paired statistical
test**, never because its mean came out higher. Two means of a noisy agent
differ all the time: an agent that is right 70% of the time, scored twice on
ten rows, differs by 0.2 about a third of the time with nothing changed. So
every comparison works on **per-row deltas** (candidate minus incumbent, on
the same row) and asks whether they are bigger than chance would produce:

* **The test** is an exact sign-flip (paired permutation) test, implemented in
  `adapt_agent.optimization.significance` with no SciPy dependency. A candidate
  is accepted when its one-sided p-value is at most `alpha` (default `0.05`)
  *and* its mean per-row gain exceeds `min_improvement` (default `1e-3`, the
  minimum effect size).
* **Non-deterministic targets are measured, not sampled.** At the start of a
  run the baseline is evaluated twice. If any row scores differently between
  the two runs, a warning is logged, `result.nondeterministic` is `True`, and
  every comparison is measured `repeats` times per configuration (default 3
  once noise is detected), incumbent and challenger **alternately** on the same
  rows, each a real re-run (the evaluation cache is bypassed). A trial then
  costs `2 * repeats` passes over the dataset; `max_evals` still counts trials.
  Pass `repeats=` to choose the count yourself (detection is then skipped), or
  `detect_nondeterminism=False` to skip the extra baseline pass.
* **A winner is measured twice before it is believed.** The baseline probe
  cannot see a candidate that is noisy where the baseline is not (a higher
  temperature, a different model). So a candidate about to be accepted on a
  single measurement is run once more first. If its rows come back the same,
  that costs one pass; if they differ, the run switches to `repeats` from that
  trial on, exactly as if the baseline probe had caught it.
* **The final verdict needs a held-out gain, when a hold-out can show one.**
  With a held-out set the winner is applied only if it does *better* than the
  untuned agent on it — not merely "no worse": a no-op that won the training
  search by luck does not regress either. Without a `val_dataset`, the golden
  set is split automatically (`holdout_fraction=0.25`) **only when the
  hold-out is big enough to confirm a gain of `holdout_mde`** (default `0.1`,
  ten points on a pass/fail metric). That takes 50 held-out rows at
  `alpha=0.05`, so a golden set of 200. A smaller hold-out mostly rejects real
  gains: ten held-out rows can only confirm a 50-point one. Below the
  threshold the whole set is searched and the winner is judged on the training
  rows with the selection adjustment described next; the result says so, and
  `result.verified` is `False`. `holdout_mde=None` drops the rule and splits
  whenever both sides keep `min_holdout_rows` (default 10).
* **On the training rows, the winner is tested as the best of everything
  tried.** Those are the rows that picked it. Testing the best of fifty
  candidates at 5% on the rows that chose it is not a 5% test, so the p-value
  comes from the distribution of the *largest* gain across every candidate
  the search compared: each row's sign is flipped for all candidates together
  (a max-statistic sign-flip test, which keeps the correlation between
  near-identical candidates instead of paying for each one as Bonferroni
  would). Candidates that are clearly worse than the baseline are left out of
  that family, so one terrible candidate cannot hide a real gain.
  `result.p_value` is the adjusted value and `result.n_comparisons` the number
  of candidates. `correct_multiple_comparisons=False` restores the unadjusted
  test. A non-deterministic target needs no adjustment: its final comparison
  is measured afresh, after the selection.
* **Small samples are reported as what they are.** With `n` rows the strongest
  possible evidence — every row improves — has `p = 0.5 ** n`, so at
  `alpha=0.05` fewer than five rows can never be significant. Such comparisons
  cannot reach a verdict; by default (`allow_small_sample=True`) the optimizer
  still decides them on the point estimate so a toy set can be tuned, but the
  result reports `significant=False`, `improved=False`, and a `Small sample:`
  note in `recommendations`. `allow_small_sample=False` accepts nothing that
  has not been shown significant.

`result.improved` is `True` only when the final gain was significant. The
evidence travels with the result (and with `to_dict()` and the `to_config()`
header):

| Field | Meaning |
| --- | --- |
| `significant` | The gain over the untuned agent passed the paired test. `None` only on a hand-built result. |
| `delta` | Mean per-row gain behind the verdict. |
| `p_value` | One-sided p-value of the paired test (selection-adjusted on the training basis). |
| `ci_low`, `ci_high` | A two-sided `1 - 2 * alpha` bootstrap interval for `delta` — 90% at the default `alpha`. That is the width that agrees with the one-sided test: its lower end is the one-sided `1 - alpha` bound. For reading; the decision uses the test. |
| `n_rows`, `repeats`, `alpha` | What the verdict was measured on. |
| `significance_basis` | `"held_out"`, `"held_out_auto"` (automatic split) or `"training"`. |
| `verified` | `True` only for a significant gain on **held-out** rows. A training-basis gain is adjusted for a lucky pick, but not for a candidate fitted to those very rows. |
| `headline_improvement` | The gain to quote: the held-out `delta` when there was a held-out check, else `improvement`. `improvement`, `baseline_score` and `best_score` are always measured on the training rows and are biased upwards by the selection (`train_improvement` etc. are aliases that say so). |
| `min_detectable_effect` | The smallest mean gain the final check could have confirmed on its rows. A check with `0.5` here was never going to confirm a ten-point gain. |
| `inconclusive` | The final check saw a positive gain it could not confirm. Different from *no* gain: see the validation gate. |
| `n_comparisons`, `alpha_corrected` | Candidates the winner was chosen from, and the level the verdict used. |
| `nondeterministic` | Rows changed between two runs of the same configuration. |
| `untuned_parameters` | Knobs no trial ever varied (see below). |
| `rejected_reason` | Why `rejected_config` was discarded. |
| `agent_calls`, `usage` | What the run spent: calls to the agent (retries included) and summed token/cost usage where the agent or judge reported it. |
| `budget_exhausted` | Which run budget stopped the search, if one did (see *Budgets*). |

Each `Trial` in `result.history` also records its own `delta`, `p_value`,
`significant`, `n_rows` and `repeats`, and `error` for a candidate that could
not be written to the agent (see *When a candidate cannot be applied*).

#### How often the verdict is wrong

Measured on synthetic agents with exact-match scoring, 300 runs per row
(`CoordinateAscentOptimizer`, one prompt knob, default settings).

*No candidate has any effect* (every prompt is right on a random 60% of rows);
the figure is how often the run reported `improved=True`:

| Golden rows | Candidates | Basis | Reported an improvement |
| --- | --- | --- | --- |
| 30 | 10 | training, unadjusted (`correct_multiple_comparisons=False`) | 46 / 300 (15%) |
| 30 | 50 | training, unadjusted | 104 / 300 (35%) |
| 30 | 10 | training | 5 / 300 (1.7%) |
| 30 | 50 | training | 0 / 300 |
| 200 | 50 | held-out (automatic, 50 rows) | 6 / 300 (2.0%) |

*One candidate is really better* (0.60 → 0.80, fixes half the failures and
breaks nothing); the figure is how often it was applied:

| Golden rows | Basis | Applied |
| --- | --- | --- |
| 20 | training | 110 / 300 (37%) |
| 37 | training | 264 / 300 (88%) |
| 38 | training | 270 / 300 (90%) |
| 40 | training | 276 / 300 (92%) |
| 60, 80, 120 | training | 300 / 300 |
| 200 | held-out (automatic, 50 rows) | 297 / 300 (99%) |

Twenty rows are not enough to confirm a twenty-point gain reliably, with any
method; the result's `min_detectable_effect` tells you what your set could
confirm before you spend the run.

### The validation gate

A search is rewarded for whatever raises the score on the data it can see. That
includes a prompt that has memorised the training rows, and one that scores
better by dropping an instruction the dataset happens not to exercise. The
held-out set is the one thing the search cannot have fitted, so it gets the
final say:

```python
train, holdout = data.split(0.8, seed=0)
result = optimizer.optimize(agent, train, val_dataset=holdout)

if result.validation_rejected:
    # The training winner showed no gain over the untuned agent on `holdout`.
    # Nothing was applied: the agent is exactly as you passed it in.
    print(result.rejected_config)          # what was discarded, for inspection
    print(result.recommendations[-1])      # the two scores and the test, in words
```

| Field | Meaning |
| --- | --- |
| `validation_score` | Held-out score of the configuration that is **applied**. |
| `validation_baseline_score` | Held-out score of the untuned agent. |
| `validation_rejected` | The training winner was not confirmed on the held-out rows and was discarded; `best_config` is empty. |
| `inconclusive` | It did score higher on the held-out rows, but not significantly (`rejected_reason` starts with "inconclusive"). The hold-out was too small to tell; `min_detectable_effect` says what it could have confirmed. When `False`, the held-out rows showed no gain at all: the winner did not generalise. |
| `rejected_config` | The discarded configuration. Never applied, never exported by `to_config()`. |

Things to know:

* The gate costs one extra pass over the held-out set (the baseline's), or
  `repeats` of each for a non-deterministic target.
* A row lost to throttling in either held-out pass drops out of **both** sides,
  so a partial pass is still a like-for-like comparison; it is reported with
  `validation_complete=False`. A pass with no surviving row is no evidence of a
  gain, and nothing is applied.
* An explicitly empty `val_dataset` raises `ValueError` rather than silently
  switching the gate off.
* `Optimizer(..., validation_gate=False)` reports the held-out score without
  acting on it; the training verdict then decides.
* `validation_tolerance` no longer has any effect and warns (`FutureWarning`)
  when passed: the gate requires a gain now, not a bounded loss.

### Few-shot demonstrations are scored on other rows

`FewShotProposer` builds demonstration blocks by copying dataset rows. A block
scored on the very rows it copied measures the copy: an agent that can only
look answers up in its prompt "improved" from 0.0 to 0.3 that way while
gaining nothing on held-out data. Each block's source rows are now recorded
(`ProposalContext.demo_rows`) and left out of *both* sides of the comparison
that decides on it, in every strategy and in the final verdict.

### Who marks the homework

When an `LLMJudge` drives prompt rewriting *and* backs the metric that scores
the result, the mark is not independent: a model tends to prefer text in its own
style, and a rewrite can learn what the marker rewards rather than what the task
needs. The held-out gate does not help here, because the same judge scores the
held-out set too.

```python
scorer = LLMJudge("anthropic")          # marks the answers
writer = LLMJudge("openai")             # critiques failures, rewrites prompts
harness = EvaluationHarness(scorer.as_metric())

optimizer = make_default_optimizer(harness, judge=scorer, proposer_judge=writer)
```

`proposer_judge` takes over critique and rewriting; `judge` and the harness keep
scoring. If you do not pass one and the rewriting judge turns out to be the
scoring judge — the same object, or two judges over the same completion
function — the run says so in `result.recommendations` (an entry starting
`Independence:`) and logs a warning. Scoring with a deterministic metric avoids
the question entirely.

The gate checks the score, not the content. It will not notice a rewritten
prompt that lost a safety instruction if your held-out rows never probe for it —
put such rows in the dataset, and read `best_config` before shipping it.

### Strategies

* **`CoordinateAscentOptimizer`** -- greedy per-parameter improvement via
  proposers; the flagship for prompt / few-shot tuning and where the LLM judge
  rewrites instructions. Restrict with `kinds=(ParameterKind.PROMPT,)`. Each
  `LLMProposer` rewrite request carries a different sample of failures; a
  failure pool too small to vary gets one request, not several identical ones.
* **`BootstrapFewShotOptimizer`** -- coordinate ascent over few-shot blocks only.
* **`GridSearchOptimizer`** -- the full Cartesian product when it fits
  `min(max_configs, max_evals)`; otherwise a knob-by-knob sweep (each knob
  tried in turn on top of the best so far, the budget shared fairly between
  knobs) rather than a truncated product that only ever moves the first knob.
* **`RandomSearchOptimizer`** -- sampled search over candidate sets and bounds.
* **`EvolutionaryOptimizer`** -- population-based mutation + selection.
  Survivors carry their scores forward, and no configuration is evaluated
  twice in one run, so every budgeted evaluation is a new candidate.
* **`PipelineOptimizer`** -- run several stages in sequence, threading the best
  configuration forward. The pipeline owns the automatic split, the
  non-determinism check and the one final verdict; budget a stage leaves unused
  (a few-shot stage on an agent with no few-shot knob) is carried forward to
  the next stage. `make_default_optimizer(harness, judge=...)` builds a "do all
  the optimizations" pipeline (few-shot → prompts → models/hyperparams/routing →
  tools), and accepts `alpha`, `repeats`, `holdout_fraction` and
  `allow_small_sample`.

```python
from adapt_agent.optimization import make_default_optimizer
result = make_default_optimizer(harness, judge=judge, max_evals=60).optimize(agent, data)
```

**No knob is skipped silently.** After a run, any parameter in the strategy's
search space that no trial ever varied is logged in a warning (`Not tuned: ...
received zero evaluations`), added to `recommendations`, and listed in
`result.untuned_parameters`.

**Budgets are validated up front.** `max_evals` (and `repeats`,
`numeric_points`, `max_configs`, `min_holdout_rows`) must be positive integers;
`0`, negatives and booleans raise `ValueError` before any evaluation runs.

**An empty search space is an error.** If the strategy finds no parameter it
can vary — nothing declared, every knob read-only, no candidates or bounds, no
proposer for the kind — `optimize()` raises `NoTunableParametersError` (a
`ValueError`) before evaluating anything, instead of returning "no improvement
found". `allow_empty_search=True` returns the baseline as before.

### When a candidate cannot be applied

A candidate whose value the agent refuses — the setter raises, or runs and
changes nothing — is a **failed candidate**. It is recorded in the history
with `Trial.error`, is never evaluated (the agent does not hold that
configuration, so any score would belong to another one), and the search
moves on. The parameter stays in the search: a setter that rejects
`temperature=3.0` says nothing about `0.5`.

`Parameter.write` raises `ParameterWriteError` in both cases, and so does
`SearchSpace.restore` / `OptimizableAgent.restore` when a value could not be
put back — an agent silently left holding a candidate is the worse outcome.

`apply()` is strict. A key that names no parameter, a read-only parameter, or
a value outside the parameter's `bounds` raises `ConfigApplyError` (a
`ValueError`) before anything is written, and a write that fails part-way is
rolled back. So a tuned file whose knob was renamed by a framework upgrade
fails when it is loaded, not by quietly running the untuned agent.
`apply(config, strict=False)` skips such keys as earlier releases did.
`candidates` are a search space, not a whitelist: a hand-picked value outside
them is accepted.

### Interruptions and failures

Every trial writes its candidate onto your live agent. If anything escapes
`optimize()` — `Ctrl-C`, a provider that goes away, a bug in a metric — the
agent is put back to the configuration it arrived with before the exception
propagates, and the exception carries `partial_result`: an
`OptimizationResult` with the history so far, `interrupted` set, and the best
configuration found in `rejected_config` (found, not verified, not applied).

```python
try:
    result = optimizer.optimize(agent, data)
except KeyboardInterrupt as exc:
    result = exc.partial_result      # agent is untouched; trials are kept
```

In a `PipelineOptimizer` a stage that raises is skipped with a note in
`recommendations`, and the stages after it still run. Two failures stop the
whole pipeline, because nothing later could run either: a metric that cannot
grade at all (`FatalEvaluationError`, below) and an agent that could not be
restored (`ParameterWriteError`).

### Budgets

`max_evals` counts trials. A trial on a non-deterministic target costs
`2 * repeats` passes, and the baseline, the probes and the final check add
more, so these limits count what is actually spent, across every stage of a
pipeline:

| Argument | Stops the search when |
| --- | --- |
| `max_agent_calls` | the run has made this many calls to the agent, retries included |
| `max_seconds` | this much wall-clock time has passed |
| `max_tokens` | this many tokens were reported (agent and judge) |
| `max_cost` | this much `cost_usd` was reported |

They are checked between dataset passes, so a run can overshoot by one pass.
When one is reached the search stops, the final verdict still runs on the
best configuration found, and `result.budget_exhausted` names the limit.
`max_tokens` and `max_cost` can only count what the agent's result or the
judge's provider reports; an agent that reports no usage is not limited by
them. A `max_agent_calls` smaller than one pass over the training rows raises
`BudgetExhaustedError` before anything runs.

A hung call is bounded separately, per row: `EvaluationHarness(timeout=30)`.

### Reproducibility

The search RNG is re-seeded from `seed` at the start of **every** `optimize()`
call, so one optimizer instance run twice proposes the same trials both times,
and a fresh instance with the same seed matches it. The significance test's
resampling and the automatic split use their own fixed seed (derived from
`seed`), so testing a candidate never perturbs which candidates come next. A
non-deterministic target still produces different scores run to run — that is
what `repeats` and the paired test are for.

Candidates are evaluated one at a time (row-level concurrency comes from
`EvaluationHarness(concurrency=...)`); the live agent is mutated in place per
candidate, so evaluating several candidates at once would need isolated agent
copies, which the optimizers do not make.

### Evaluation caching

Optimizers reuse the report of a configuration already measured in the same
run instead of re-running the agent over the dataset (`cache_evaluations=True`
by default). A `PipelineOptimizer` shares the cache across its stages that
carry the *same harness*, so each such stage's baseline — the previous
stage's winner, already measured — stops costing a full-dataset pass; the
default pipeline saves four such passes per run. The cache is keyed on the
harness identity and the live parameter state — the harness because a report
is only reusable by the evaluator that would have produced it, so stages
built with different metrics or a different judge never share a hit. Only
*complete* reports are ever cached (the transient-failure machinery is
unaffected), and the cache never outlives the `optimize` call. Repeated
measurements of a non-deterministic target, the non-determinism check itself
and the final verdict's held-out passes never use the cache. Pass
`cache_evaluations=False` to re-measure every configuration; setting it on a
`PipelineOptimizer` also disables caching in every stage for that run, while a
stage's own `False` inside a caching pipeline is still respected.

### Watching a long run

Pass `verbose=True` to any optimizer for progress logging at `INFO` level:
each trial logs its position out of the run's evaluation budget and the
wall-clock time elapsed since the run started, so a run measured in hours
distinguishes "still working" from "hung" without an external progress
indicator:

```
[coordinate_ascent] baseline score=0.4100 (search budget: up to 60 evals)
[coordinate_ascent] trial 5/60 score=0.7100 ACCEPT (142.3s elapsed)
[coordinate_ascent] trial 6/60 score=0.6800  (187.9s elapsed)
```

A `PipelineOptimizer` also logs its own stage transitions (`stage 2/4
(coordinate_ascent) starting: 15/60 evals used so far (203.1s elapsed)`) in
addition to each stage's own per-trial lines against that stage's own
(budget-clamped) `max_evals`. The finished `OptimizationResult` carries the
total wall-clock time as `duration_seconds`, included in `to_dict()`, `repr()`,
and the provenance header `to_config()` writes.

For a progress bar or your own log, pass `on_trial=callback`: it is called
with each `Trial` as it is recorded (`Trial.to_dict()` is JSON-friendly). An
exception in the callback is logged and does not stop the run.

### Resuming a run

`checkpoint_path="run.jsonl"` appends every measured configuration and every
trial to a JSON Lines file as the run goes. Run the same command again after a
crash and the configurations already measured are read back instead of being
paid for again:

```python
optimizer = CoordinateAscentOptimizer(harness, judge=judge, checkpoint_path="run.jsonl")
```

A stored measurement is reused only when the metrics, the dataset's rows
(`GoldenDataset.fingerprint()`) and the agent's full configuration all match,
and only for a deterministic target whose parameter values are plain data;
anything else is measured again. Delete the file to start clean. The file is
also a plain log of the run: one JSON object per line, readable while the run
is in progress.

## Evaluation reports

`EvaluationHarness.evaluate(agent, dataset)` returns an `EvaluationReport`:

```python
report = harness.evaluate(agent, data)
report.score            # primary-metric aggregate
report.aggregate        # {metric_name: mean}
report.failures()       # examples below threshold (feed these to a proposer)
report.to_dict()        # JSON-friendly summary
report.n_agent_calls    # calls made to the agent, retries included
report.usage            # summed token / cost usage, where reported
```

**A hung row.** `EvaluationHarness(metrics, timeout=30)` gives up on a call to
the agent after that many seconds. The row is recorded as a failure
(`RowTimeoutError`) and is not retried — a hung call that is retried usually
hangs again. For a synchronous agent the call is abandoned on a helper thread
rather than killed, so it may still finish in the background; give the agent's
own client a timeout as well. The timeout covers the agent call, not the
metrics: give a judge its request timeout on its provider.

**A metric that cannot run is not a score of zero.** A metric that raises on
one row scores that row as a failure and the run continues. But a metric that
can never work — a missing dependency (`ImportError`), a judge whose key is
rejected (authentication and permission errors), or any exception carrying
`adapt_fatal = True` — would score *every* row 0 and hand an optimizer a
ranking of noise. Those raise `FatalEvaluationError` and stop the run.

**Retry deadline.** A `RetryPolicy(deadline=...)` on the harness bounds the
total time one row's retries may take, agent and metric alike.

**The same limits from a training config.** The `optimizer:` section of a
training YAML takes `max_agent_calls`, `max_seconds`, `max_tokens`, `timeout`
(seconds for one agent call) and `checkpoint_path`, and
`run_training(config, max_seconds=600, ...)` overrides them for one run — which
is what `adapt train --max-seconds 600` does.

**Dataset checks.** `GoldenDataset.duplicates()` lists rows that appear more
than once, `train.overlap(holdout)` the hold-out rows whose input is also in
`train` (a hold-out that is not unseen), and `split(..., stratify_by="category")`
keeps each group on both sides of a split.

See `examples/06_optimize_with_golden_dataset.py` for a complete, offline,
runnable walkthrough.

## Exporting the winning configuration

`result.best_config` is applied to the live components in place and dies with
the process. For a project whose prompts are version-controlled that is the
wrong end state — and a machine-rewritten prompt reaching production without a
human reading the diff is worse than losing a tuning run.

```python
result = CoordinateAscentOptimizer(harness, judge=judge).optimize(target, dataset)
result.to_config("specialists/.config/tuned.yaml")
```

Parameter names follow `"<component>.<knob>"`, so the file nests by component:

```yaml
# Tuned by adapt-agent.
# held-out rows: untuned=0.6200 tuned=0.8800 delta=+0.2600 (90% CI [+0.1400, +0.3800]) over 50 rows.
# training rows (selection-biased): baseline=0.6300 best=0.9100 improvement=+0.2800 validation=0.88 over 60 evals in 412.0s.
# significant=True verified=True p=0.0004 n_rows=50 repeats=1 basis=held_out comparisons=1.
# Review this diff before committing: prompts here were machine-written.
_provenance:
  adapt_agent_version: x.y.z        # the release that wrote the file
  baseline_fingerprint:
    researcher.system_prompt: 9776982963a6
    researcher.temperature: d0ff5974b6aa
    writer.model: 300694740fd6
  schema_version: 1
researcher:
  system_prompt: |
    You are a careful researcher...
  temperature: 0.2
writer:
  model: gpt-5.6-luna
```

The loop becomes **optimize → diff → review → commit**, and the application
keeps loading prompts from the YAML it always did. Round-trip it with
`load_tuned_config`:

```python
from adapt_agent.optimization import load_tuned_config

target.apply(load_tuned_config("specialists/.config/tuned.yaml"))
```

The header leads with the held-out figures when there was a held-out check:
the training-row numbers on the line below are the ones the search selected
on, and flatter the winner.

`_provenance` records what the file was tuned against. `best_config` is a set
of *changes* to a particular agent; applied to an agent whose other prompts or
models have since moved on, it produces a combination nobody measured.
`load_tuned_config` returns a `TunedConfig` — a plain `dict` of the values,
with the block on `.provenance` — and can check for that drift:

```python
config = load_tuned_config("specialists/.config/tuned.yaml", agent=target)  # warns on drift
config.check_baseline(target)   # -> names of parameters that are no longer the tuned-against baseline
target.apply(config)            # strict: a renamed knob raises ConfigApplyError
```

The fingerprints are short hashes of each baseline value, not the values
themselves. A file with a `schema_version` newer than the installed release
understands is refused. `to_config("tuned.json")` writes JSON, which
`load_tuned_config` reads with the JSON parser (so `5e-05` comes back a
number, not the string YAML 1.1 makes of it). `to_config(path, header=False)`
leaves out the comment header and the provenance block.
