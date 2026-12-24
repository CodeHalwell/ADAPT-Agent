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
| Search | `ComponentOptimizer`, `CoordinateAscentOptimizer`, `GridSearchOptimizer`, `RandomSearchOptimizer`, `BootstrapFewShotOptimizer`, `EvolutionaryOptimizer`, `PipelineOptimizer` | strategies that find a better configuration |

## Quick start

```python
from adapt_agent.optimization import (
    GoldenDataset, EvaluationHarness, LLMJudge, OptimizableAgent,
    CoordinateAscentOptimizer, exact_match, extract_output_text,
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
    output_extractor=extract_output_text,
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

### Composing a workflow

`AgentWorkflow` turns named SDK agents, ordinary functions and existing
`OptimizableAgent` objects into one optimisation target. Every method below
returns an `OptimizableAgent`. Score the final answer and tune a specific
participant through its entry in `target.parameters`.

```python
from adapt_agent.optimization import AgentWorkflow

team = AgentWorkflow({"reader": reader, "writer": writer, "editor": editor})
single = team.sequence("reader")
chain = team.sequence("reader", "writer", "editor")
parallel = team.fan_out("reader", "writer", join=lambda answers: list(answers.values()))
chat = team.group_chat("writer", "editor", max_turns=4,
                       until=lambda speaker, reply: speaker == "editor" and reply == "approved")


def route(node, reply):
    if node == "reader":
        return "writer" if reply else "editor"
    return None


target = team.graph("reader", route, max_steps=3)
```

* A sequence passes each output directly into the next step. SDK steps return
  text by default. Python functions can exchange dictionaries or other state.
  Override any step with `runners={"reader": my_reader}` for custom inputs,
  output extraction or session management. For example, a CrewAI task using
  `{topic}` can use `framework_runner(crew, input_adapter=lambda q: {"topic": q})`.
* Fan-out deep-copies the input for each parallel branch. Use independent
  agents with thread-safe clients. Fan-in passes an ordered dictionary keyed
  by branch name to the join function or named join step. A failed branch
  fails the row before the join runs.
* Chat starts a fresh text transcript per input. Speakers rotate until
  `until` returns true or the turn limit is reached. The last reply is scored.
* Graph routes may cycle. Returning `None` stops the graph. Unknown destinations
  and exhausted step budgets raise errors. To put a parallel stage inside a
  graph, register the result of `fan_out` as a node of a second workflow.
  Child parameters then carry the parent node name as a prefix.
* A harness composition (`sequence`, `parallel`, `loop` or `handoff` from
  `adapt_agent.harness`) is one component, tuned as a unit. Its parameters,
  named by step, gain the component's key as a prefix unless they already
  start with it: under the key `polish`, a loop's are
  `polish.writer.system_prompt` and `polish.max_iterations`. A step whose run
  paused for a person fails its row. See
  [Tuning a composition](harness.md#tuning-a-composition).

One optimiser call runs the whole team. Latency covers all of it, and the tokens,
cost and tool calls are those of every step and of the join, whatever the step
passes on. Each counts once: a step that returns a result it was given, or adds to
its messages, counts only for what it added.

A plain function is passed over unless its result lists tool calls, reports usage
or holds a model's reply. A prompt that it writes is no reply, but a tool call in
one counts as made, so keep such examples in the agent's own prompt. An agent whose
result [does not say what it called](evals.md#trajectory-tool-call-evals) makes the
calls of the whole workflow unknown, and one that does not say what it cost makes
[the cost](evals.md#latency-tokens-and-cost) unknown.

If your SDK already owns the workflow, keep that orchestration. Pass a
compiled LangGraph graph or a fresh Microsoft workflow to
`OptimizableAgent.from_agent` and use `output_extractor=extract_output_text`
on the evaluation harness for text scoring. Native results are available
for usage and trajectory metrics. Each invocation of a checkpointed LangGraph
gets a new thread ID. Microsoft workflows are copied per example with shared
model clients. A workflow that has already run, holds a used session or cannot
be copied is refused with a `ValueError` when the target is built, before any
row runs. For non-copyable state or deliberate session continuity,
provide your own runner. With a Pydantic Graph, pass the graph and its live
agents to `wrap(graph, components={"reader": reader, "writer": writer})`.
Use `from_components` for a custom orchestrator, including graphs whose nodes
are hidden in closures.

### Choosing which component to tune

Use `AgentWorkflow(..., trace=True)` to capture each component's output without
changing what the next step receives. `ComponentOptimizer` ranks parameters by
the number of failed training cases attributed to their component. It
reconsiders the order of the remaining parameters when it accepts a change.
Each trial is scored on the final answer across the training set. Validation
stays separate.

```python
from adapt_agent.optimization import (
    AgentWorkflow, CandidateProposer, ComponentOptimizer, EvaluationHarness, field_match,
)

team = AgentWorkflow({"read": reader, "policy": policy}, trace=True)
target = team.sequence("read", "policy")
search = ComponentOptimizer(
    EvaluationHarness(field_match("answer")),
    proposers=[CandidateProposer()], rounds=1, max_evals=2,
)
result = search.optimize(target, train, val_dataset=validation)
```

Run `PYTHONPATH=. python examples/18_component_optimisation.py` from the checkout
for live parameter bindings, independent splits and a saved configuration.
For example, one labelled row can be represented as
`Example({"total": 710, "due": 210}, {"answer": "pay"}, {"stages": {"read": 210}})`.
Only the input reaches the workflow.

* Use execution order for the expected `stages` mapping. The first mismatch
  is a diagnostic hint. If all labels match, the final component receives the
  failure. Tied or unassigned parameters retain declaration order.
* Use workflow step names for attribution, even if two SDK agents share a
  native name. A parameter such as `write.editor.instructions` belongs to
  the `write` step. Saved configurations keep the full parameter path.
* A named join can receive credit or blame. An inline join has no component
  name. For repeated speakers or graph cycles, `stages` keeps the final value
  per role and `steps` contains every visit in order.
* For independent parallel failures or a custom SDK trace, pass an
  `attribute(row, example)` callback returning a component name, an iterable
  of names or `None`. A component counts at most once per row. Use
  `search.diagnose(report, dataset)` to inspect the counts. Preserve the
  structured output and keep all evaluation rows.
* The optimiser accepts the same proposers and budget options as coordinate
  ascent. The example uses explicit alternatives and needs no judge.
  `result.history` records changes and scores. `result.recommendations`
  includes training failure counts. Intermediate labels never contribute to
  the primary score unless your metric explicitly uses them.

### Trying two settings together

Use `max_pair_trials` when two agents share a protocol or a router's wording
and tool selection may depend on each other. The default is zero. A positive
value lets the optimiser combine two distinct parameters, including two on
the same agent, even when the individual trials failed to improve the score.

```python
search = ComponentOptimizer(
    EvaluationHarness(field_match("answer")),
    proposers=[CandidateProposer()],
    rounds=1,
    max_evals=3,
    max_pair_trials=1,
)
```

The three trials above allow two individual proposals and one combination.
Pair trials count against both `max_pair_trials` and `max_evals`. They share
the ordinary agent call, cost and time limits. A pair is tried only when
its settings were proposed and individually measured. The search gives
distinct components a turn first and tries one value per parameter before
additional values. Candidate order matters when the budget is small.

The optimiser adds proposals to the current best configuration and skips
duplicates. The same train and validation rules apply. If validation rejects
the combination, the agent returns to its original settings. Look for
`Joint trial` in `result.recommendations` to identify the two parameters.
`trial.config` also includes earlier accepted changes.

Try `PYTHONPATH=. python examples/19_joint_optimisation.py` to compare
independent and joint changes to a booking and reminder workflow.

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
| **ADAPT-Agent harness** | what the agent declares itself: system prompt, model, the provider's settings (such as `effort`), turn limit, tools and their descriptions, few-shot examples and the rest of [the harness's own list](harness.md#evaluation-and-optimisation); a composition adds its steps' parameters |
| **LangGraph** | best-effort structural walk of compiled-graph nodes for prompts, bound model + temperature/top_p/max_tokens, tools (declare extra params for prompts buried in closures) |

```python
from adapt_agent.optimization.introspection import detect, introspect
detect(my_crew)        # -> "crewai"
introspect(my_crew)    # -> [Parameter(...), ...]
```

A harness agent can also be tuned in one call, with
[`agent.optimize(rows, out="tuned.yaml")`](harness.md#tuning-in-one-call), and
[`adapt harvest`](harness.md#harvesting-golden-rows) turns its run log into rows
to complete and tune on.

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
judge = get_judge("gemini", model="gemini-3.8-flash")

# Or wrap your own client / a deterministic stub (great for tests):
from adapt_agent.optimization import LLMJudge, CallableProvider
judge = LLMJudge(CallableProvider(lambda prompt: "...your model call..."))
```

Built-in providers: `anthropic`, `openai`, `openai_responses` (the OpenAI
Responses API), `azure_openai`, `gemini`, `mistral`, `cohere`, `groq`,
`together`, `openrouter`, `ollama`, `bedrock`, `huggingface` (each imports its
SDK lazily), plus `callable` and `echo` for offline use.
Register your own with `register_provider(name, MyProvider)`.

**Give your callable a `system` parameter.** Every judge call sends the
grading rubric/instructions via `system=` — `judge.score`/`critique`/`compare`/
`improve_prompt` all call `complete(prompt, system=...)`. A callable that only
accepts `prompt` (`lambda prompt: ...`) is still accepted — its signature is
read, and it is called as `complete(prompt)` — but every such call then grades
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
verdict described next. `await optimizer.aoptimize(...)` is the same call for
code that lives in an event loop (see *From async code*).

### What "improved" means

A candidate replaces the current best only when it wins a **paired statistical
test**, never because its mean came out higher. Two means of a noisy agent
differ all the time: an agent that is right 70% of the time, scored twice on
ten rows, differs by 0.2 or more nearly half the time with nothing changed. So
every comparison works on **per-row deltas** (candidate minus incumbent, on
the same row) and asks whether they are bigger than chance would produce:

* **The test** is an exact sign-flip (paired permutation) test, implemented in
  `adapt_agent.optimization.significance` with no SciPy dependency. A candidate
  is accepted when its one-sided p-value is at most `alpha` (default `0.05`)
  *and* its mean per-row gain exceeds `min_improvement` (default `1e-3`, the
  minimum effect size).
* **With graded scores, watch for rare large losses.** The test takes gains and
  losses to be alike in size when nothing has changed. On pass/fail rows they
  are. A candidate that gains 0.1 on nine rows in ten and loses 0.9 on the tenth
  is no better on average, yet it passes in 12% of runs on 20 rows, 18% on 30
  and 5% on 60, as those rows may not show the loss. A rarer one takes more: with
  0.05 gained on nineteen rows in twenty and 0.95 lost on the other, 36% on 20
  rows and still 12% on 100. Read the rows that got worse, and score what must
  not go wrong as a pass or a fail.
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
  would). Each candidate's gain is measured in units of its own noise —
  `sum(d) / sqrt(sum(d²))` over its per-row deltas — so a rival that merely
  flips many rows in both directions does not drown out a winner that fixes a
  dozen and breaks none. Candidates that are clearly worse than the baseline
  are left out of that family, so one terrible candidate cannot hide a real
  gain. `result.p_value` is the adjusted value and `result.n_comparisons` the
  number of candidates. When the adjustment changes the p-value the interval
  (`ci_low`, `ci_high`) is not reported: it describes one candidate chosen in
  advance, and would contradict the verdict. `correct_multiple_comparisons=False` restores the unadjusted
  test. A non-deterministic target is corrected in the same way, although its
  final comparison is measured afresh, after the selection. New measurements
  take away the luck of the draw, not the luck of the rows: a prompt picked
  because it suits these thirty questions suits them again.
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
| `p_value` | One-sided p-value of the paired test (selection-adjusted on the training basis). In a run for cost, of the test that the score holds within `margin`; `cost_p_value` is that of the saving (see *Optimising for cost*). |
| `ci_low`, `ci_high` | A two-sided `1 - 2 * alpha` bootstrap interval for `delta` — 90% at the default `alpha`. That is the width that agrees with the one-sided test: its lower end is the one-sided `1 - alpha` bound. For reading; the decision uses the test. |
| `n_rows`, `repeats`, `alpha` | What the verdict was measured on. |
| `significance_basis` | `"held_out"`, `"held_out_auto"` (automatic split), `"held_out_cv"` (cross-validation) or `"training"`. |
| `verified` | `True` only for a significant gain on **held-out** rows. A training-basis gain is adjusted for a lucky pick, but not for a candidate fitted to those very rows. |
| `headline_improvement` | The gain to quote: the held-out `delta` when there was a held-out check, else `improvement`; `0.0` when the run applied nothing. `improvement`, `baseline_score` and `best_score` are always measured on the training rows and are biased upwards by the selection (`train_improvement` etc. are aliases that say so). |
| `min_detectable_effect` | The smallest mean gain the final check could have confirmed on its rows. A check with `0.5` here was never going to confirm a ten-point gain. It is a floor for a single candidate, chosen in advance. |
| `min_detectable_effect_adjusted` | The same floor for what the check actually tested: the best of `n_comparisons` candidates, on the rows that picked it. Equal to `min_detectable_effect` on a held-out basis or with one candidate; larger on the training basis, the more candidates were compared. `None` when no gain could have been confirmed beside that many. See *What the check could have confirmed*. |
| `inconclusive` | The final check saw a positive gain it could not confirm. Different from *no* gain: see the validation gate. |
| `n_comparisons`, `alpha_corrected` | Candidates the winner was chosen from, and the level the verdict used. Where the level had to be divided (trials with no per-row results) the division is folded into `p_value`, so `p_value <= alpha` is always the test. |
| `nondeterministic` | Rows changed between two runs of the same configuration. |
| `untuned_parameters` | Knobs no trial ever varied (see below). |
| `rejected_reason` | Why `rejected_config` was discarded. |
| `agent_calls`, `usage` | What the run spent: calls to the agent (retries included) and summed token/cost usage where it was reported — the agent's, the scoring judge's (`judge_*`) and the proposers' (`proposer_*`, with `proposer_calls`). |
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
| 30 | 5 | training | 23 / 600 (3.8%) |
| 30 | 20 | training | 13 / 600 (2.2%) |
| 30 | 50 | training | 7 / 600 (1.2%) |
| 60 | 5 | training | 21 / 600 (3.5%) |
| 60 | 20 | training | 11 / 600 (1.8%) |
| 60 | 50 | training | 7 / 600 (1.2%) |
| 200 | 50 | held-out (automatic, 50 rows) | 6 / 300 (2.0%) |

The same grid (20, 30 and 60 rows by 5, 20 and 50 candidates, 600 runs each)
was repeated with candidates that are near-copies of the baseline (three
quarters of their answers shared) and with half the candidates genuinely
worse. The highest rate in any of the 27 cells was 24 / 600 (4.0%).

The other strategies hold the same level. On a second, independent set of
synthetic agents (30 rows, 20 no-effect candidates, 600 runs each, training
basis) the run reported an improvement 22 times with coordinate ascent
(3.7%), 18 with `RandomSearchOptimizer` (3.0%) and 22 with
`EvolutionaryOptimizer` (3.7%). Those three counts are identical before and
after random search began drawing its candidates up front and both strategies
gained parallel evaluation: neither change moves a trial or a verdict.

*The same, with an agent that does not answer the same way twice* (one answer in
twenty comes out the other way round; grid search, 300 runs per row):

| Golden rows | Candidates | Basis | Reported an improvement |
| --- | --- | --- | --- |
| 30 | 5 | training | 10 / 300 (3.3%) |
| 30 | 20 | training | 5 / 300 (1.7%) |
| 60 | 20 | training | 2 / 300 (0.7%) |

Up to 0.10.0 the winner on such an agent was not corrected for having been
chosen, and these were about 10%, 20% and 21%. The correction has a price: one
candidate of five that is twenty points better was applied in 236 of 300 runs on
60 rows (79%).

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

That is the easy case. A prompt that gains the same twenty points but also
breaks one row in twenty is confirmed 69% of the time on 40 rows, and 88% on 60.
With 200 rows, 50 of them held out, a ten-point gain is confirmed 57% of the time
if nothing breaks, and about 30% if one row in twenty does: the training rows
have to show it as well. For 80% it takes 66 held-out rows, or 134.

*One candidate is really better, among many that are not* (60 golden rows,
grid search; the good candidate keeps every baseline success and fixes half
the failures, the rest are no-effect prompts that flip rows at random; 400
runs per row). "Search ended on it" is how often the greedy search finished
holding the good candidate at all, which caps what any verdict can confirm:

| Candidates | Search ended on it | Applied (adjusted verdict) |
| --- | --- | --- |
| 5 | 90% | 372 / 400 (93%) |
| 20 | 76% | 296 / 400 (74%) |
| 50 | 64% | 214 / 400 (54%) |

Measuring each gain in units of its own noise matters here. Of the searches that
end on the good candidate, a statistic on the raw sums confirms about 74%, 37%
and 19%, and this one 96% or more.

The remaining gap at fifty candidates is mostly the search, not the test: with
that many no-effect rivals one of them is often accepted first on a lucky
pass, and the real improvement then has to beat *it*. Fewer, better
candidates or more rows help more than a looser test would.

Twenty rows are not enough to confirm a twenty-point gain reliably, with any
method; the result's `min_detectable_effect` tells you what your set could
confirm before you spend the run.

`python scripts/verdict_error_rates.py`, in a checkout, measures the rates for a
non-deterministic agent, for fifty candidates and for a search for cost again.

#### What the check could have confirmed

`min_detectable_effect` is the floor for one candidate chosen in advance: five
rows improve and none regress (`0.5 ** 5 <= 0.05`), so `5 / n_rows`. A winner
picked as the best of many is tested against the largest gain *any* of them
could show by chance, and that needs more. `min_detectable_effect_adjusted`
is the floor for that test: the smallest clean gain — `k` rows fixed, none
broken — whose adjusted p-value could have reached `alpha` beside the
candidates this run actually compared
(`significance.selection_adjusted_min_detectable_effect`). It is computed
from the candidates' own per-row results, so near-copies of one another cost
less than independent ones, exactly as in the test.

Measured on 200 synthetic families per row (candidates with no effect, each
right on a random 60% of rows, as in the tables above). The last three
columns are how often a clean gain of that size, placed on random failing
rows, passed the adjusted test:

| Golden rows | Candidates | `min_detectable_effect` | `…_adjusted` (median; range) | One row below it | Equal to it | Three rows above it |
| --- | --- | --- | --- | --- | --- | --- |
| 30 | 5 | 0.167 (5 rows) | 0.167 (5; 5–7 rows) | 0 / 200 | 70 / 200 (35%) | 188 / 188 |
| 30 | 20 | 0.167 | 0.233 (7; 5–8) | 0 / 199 | 127 / 197 (64%) | 161 / 161 |
| 30 | 50 | 0.167 | 0.300 (9; 7–9) | 0 / 199 | 172 / 189 (91%) | 120 / 120 |
| 60 | 5 | 0.083 (5 rows) | 0.083 (5; 5–6) | 0 / 200 | 68 / 200 (34%) | 200 / 200 |
| 60 | 20 | 0.083 | 0.117 (7; 5–8) | 0 / 200 | 110 / 200 (55%) | 200 / 200 |
| 60 | 50 | 0.083 | 0.150 (9; 8–9) | 0 / 200 | 177 / 200 (89%) | 200 / 200 |
| 120 | 5 | 0.042 (5 rows) | 0.042 (5; 5–6) | 0 / 200 | 72 / 200 (36%) | 200 / 200 |
| 120 | 20 | 0.042 | 0.058 (7; 7–8) | 0 / 200 | 116 / 200 (58%) | 200 / 200 |
| 120 | 50 | 0.042 | 0.075 (9; 7–10) | 0 / 200 | 187 / 200 (94%) | 200 / 200 |

(Denominators below 200 are families whose baseline had too few failing rows
left to place a gain of that size.) The adjustment is a matter of *rows*, not
of percentage points: five no-effect candidates cost nothing, twenty cost
about two more improved rows, fifty about four — whatever the size of the
set. That is why the same fifty candidates that push the floor to 30 points
on 30 rows leave it at 7.5 on 120.

Both figures are floors, not power: a gain below the adjusted floor could not
have been confirmed whichever rows it fell on; a gain equal to it is confirmed
some of the time, and one a few rows above it nearly always. When a run ends
with `significant=False` and a `delta` below `min_detectable_effect_adjusted`,
the run was never going to confirm that gain — try fewer candidates, more
rows, or a `val_dataset`.

#### Cross-validation for small sets

Below about 200 rows there is no hold-out worth having, and the training
verdict has to discount for every candidate tried. `verify="cv"` gets a
held-out verdict from the same rows instead:

```python
optimizer = CoordinateAscentOptimizer(harness, judge=judge, verify="cv", cv_folds=5)
result = optimizer.optimize(agent, data)
result.significance_basis   # "held_out_cv"
result.cv_agreement         # share of folds whose search found the applied configuration
```

The dataset is cut into `cv_folds` parts. The whole search is run on all but
one part and its winner is scored, against the untuned agent, on the part it
never saw; that is done for every part. Each row is therefore held out exactly
once, and the paired test on the pooled held-out deltas is the verdict. The
configuration applied is the one the same search finds on all the rows.

What this verifies is the *procedure* — "tuning this agent this way produces a
configuration that does better on unseen rows" — not the applied configuration
row by row. `cv_agreement` tells you how far the folds agreed with it; a low
figure with a significant verdict means several different configurations all
help. A gain that is not confirmed is discarded exactly as the validation gate
discards one (`validation_rejected`, `rejected_config`, `inconclusive`).

It costs `cv_folds + 1` searches, so six times the agent calls at the default.
It needs at least two rows per fold. If you pass a `val_dataset` that is used
for the verdict instead, as usual. For a non-deterministic target each fold's
held-out comparison is re-measured `repeats` times like any other.

Measured the same way as the tables above (300 runs per row, five folds):

| Golden rows | Candidates | Reported an improvement when none exists |
| --- | --- | --- |
| 40 | 10 | 3 / 300 (1.0%) |
| 40 | 50 | 10 / 300 (3.3%) |
| 100 | 50 | 13 / 300 (4.3%) |

| Golden rows | Real gain (0.60 → 0.80) applied and verified |
| --- | --- |
| 40 | 176 / 300 (59%) |
| 60 | 285 / 300 (95%) |
| 100 | 300 / 300 |

So it holds its error rate however many candidates are tried, at the price of
some power: at 40 rows the adjusted training verdict confirms the same gain more
often (92%). That stays so when there are many candidates to discount, because
each fold searches on fewer rows. With one better prompt among fifty on 60 rows,
cross-validation confirmed it in 133 of 300 runs (44%), and the training verdict
in 172 (57%). It also applied another prompt in 22 runs, against 1, as what it
verifies is the tuning and not the configuration. Use it when you need a verdict
on rows the search had not seen. For more power, add rows or try fewer
candidates.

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

### Guardrails: constraints relative to the baseline

A better score bought with three times the tokens is not always an
improvement. `constraints` names what a candidate may not give up:

```python
optimizer = CoordinateAscentOptimizer(
    harness,
    judge=judge,
    constraints={
        "latency_p95": ("<=", 1.2),              # at most 20% slower than the untuned agent
        "cost": ("<=", 1.0),                     # no more expensive
        "safety": (">=", 0.95, "absolute"),      # a metric, as a plain bound
    },
)
```

A measure is `latency` (mean seconds per row), `latency_p95`, `cost`,
`tokens`, `total_cost`, `total_tokens`, `judge_cost`, `judge_tokens`, the name
of any metric on the harness, or a key of `report.usage`.

| Measure | Counts |
| --- | --- |
| `cost`, `tokens` | The **agent's own** spend per pass: what the configuration costs where it is deployed. |
| `judge_cost`, `judge_tokens` | What the scoring judge spent grading that pass. |
| `total_cost`, `total_tokens` | Both together: what the candidate costs to *evaluate*. |

`cost` and `tokens` stay the agent's alone by default, deliberately. A
guardrail is about the agent you ship, and no judge runs beside it in
production; folding the judge in would let a cheap judge hide an agent that
got dearer, and a dear judge drown the agent's share (a relative limit of
`1.2` on a bill that is 90% judge allows the agent to triple). The judge's
spend is not constant across candidates, though — a prompt that makes the
agent write longer answers gives the judge more to read — so when the
evaluation bill is what you are bounding, name it: `total_cost`. Each measure
counts only what was reported; `total_*` is the sum of the parts that were.
(`total_tokens` is also a usage key some agents report. That figure is used as
the agent's part, so without a judge the constraint reads what it always did.)
What proposers spend rewriting prompts is a cost of the run, not of a
candidate: it is in the run budgets (`max_tokens`, `max_cost`), not here.

The limit multiplies the baseline's value unless the third element is
`"absolute"`. A candidate that scores a significant gain but breaks a
constraint is recorded with `Trial.constraint_violations` and is not accepted;
the search carries on from the incumbent. In a `PipelineOptimizer` the
baseline is the agent as it arrived, not the previous stage's winner, so
stages cannot ratchet a limit upward between them.

A constraint on something the baseline run did not report (`tokens` on an
agent whose results carry no usage, say), or on a metric that failed on every
row, raises `ValueError` once the baseline is measured, rather than passing
everything. Latency is wall-clock and noisy: leave headroom, and
prefer `tokens` or `cost` where they say the same thing.

### Optimising for cost

A constraint on cost keeps a better agent from getting dearer. To look for a
**cheaper** one whose answers are as good, set `objective="cost"` (the default
is `"score"`):

```python
optimizer = make_default_optimizer(harness, objective="cost", margin=0.02)
result = optimizer.optimize(agent, data)
print(result.baseline_cost, result.best_cost, result.margin)
```

A candidate is accepted when both hold:

- **It is cheaper.** Its runs cost less on average than the best so far's, over
  the same rows. That is the agent's own spend, as the `cost` measure
  [above](#guardrails-constraints-relative-to-the-baseline) counts it. The
  final check also tests it, with a sign-flip test on what each row saved:
  where the cost of a run varies, one of several candidates that cost the same
  always looks cheapest.
- **Its score holds.** A paired one-sided test, at `alpha`, shows that its
  mean score is not worse than the untuned agent's by more than `margin`. That
  no significant difference was found would not be enough: with few rows,
  almost nothing differs significantly.

The comparison is with the untuned agent throughout, not with the last accepted
candidate, so several small losses cannot add up to a large one. The rest works
as it does for a score: the correction for the number of candidates, repeats,
the cross-validated check, constraints and budgets. The final check on held-out
rows asks both questions again, and `min_improvement` is not used.

- `result.significant`, `p_value` and `delta` are those of the test on the
  score, and `cost_p_value` is that of the saving. `result.improved` says that
  the score holds and that the agent is cheaper, and `result.verified` that
  held-out rows confirmed both.
- `baseline_cost` and `best_cost` are the mean cost of a run on the rows of the
  search, in USD, and `validation_baseline_cost` and `validation_cost` on the
  held-out ones. Each `Trial` has a `cost_usd`.
- **Every run must report its cost**, or `optimize` raises `ValueError` once
  the baseline has run. An agent that reports only tokens needs a price for its
  model (`set_model_prices`). A candidate whose cost is not known is never
  accepted.

**How many rows it takes.** A loss can be on the rows you do not have. A model
that turns one right answer in fifty wrong makes no mistake at all on twenty
rows two times in three. So the test asks how often a candidate that does lose
`margin`, but otherwise behaves like this one, would score as well as this. If
no answer changed on `n` rows, that is `(1 - margin) ** n`, which sets the least
number of rows that can show anything:

| `margin` | Rows needed (held out, or one candidate) | Best of 5 | Best of 20 | Best of 60 |
| --- | --- | --- | --- | --- |
| 0.02 | 149 | 228 | 297 | 351 |
| 0.05 | 59 | 90 | 117 | 139 |
| 0.1 | 29 | 44 | 57 | 68 |
| 0.2 | 14 | 21 | 27 | 32 |

That is for a candidate that changes nothing. One that breaks an answer now and
then, and mends another, needs more. Measured with a right-or-wrong metric and
one candidate at a tenth of the price, this is how often it was reported as an
improvement (300 runs per row):

| `margin` | Rows | It really loses the margin | It is as good: breaks 2%, fixes 2% |
| --- | --- | --- | --- |
| 0.02 | 160 | 10 / 300 (3%) | 79 / 300 (26%) |
| 0.02 | 300 | 5 / 300 (2%) | 133 / 300 (44%) |
| 0.05 | 100 | 3 / 300 (1%) | 179 / 300 (60%) |
| 0.05 | 200 | 6 / 300 (2%) | 268 / 300 (89%) |
| 0.1 | 40 | 2 / 300 (1%) | 202 / 300 (67%) |
| 0.1 | 100 | 4 / 300 (1%) | 299 / 300 |

The saving is held to the same standard. Where five candidates cost what the
untuned agent does, give or take 30% from run to run, the cheapest was reported
as a saving in 16 of 300 runs (5%).

A margin of 0.02 is therefore a question for several hundred rows. With fewer,
choose the loss you could live with, and set it before you look at the result.
A run on too few rows for even one candidate logs a warning before it spends
anything. By default it still applies a cheaper candidate that lost nothing on
them, as unproven (`improved=False`); `allow_small_sample=False` keeps the agent as
it was. With enough rows for one candidate but not for the best of several, as in
the table above, the agent is kept as it was and the log says why. An automatic
hold-out is taken only when it is large enough to show the margin.

Each run's margin is measured from the agent as it is given. Tuning for cost
again and again, each time from the last result, can lose `margin` each time:
compare with the first agent now and then.

This objective is what makes a harness agent's
[router](harness.md#fast-and-slow-thinking) worth tuning. The option is for
Python: the command line and `train.yaml` search for a score.

### Few-shot demonstrations are scored on other rows

`FewShotProposer` builds demonstration blocks by copying dataset rows. A block
scored on the very rows it copied measures the copy: an agent that can only
look answers up in its prompt "improved" from 0.0 to 0.3 that way while
gaining nothing on held-out data. Each block's source rows are now recorded
(`ProposalContext.demo_rows`) and left out of *both* sides of the comparison
that decides on it, in every strategy and in the final verdict.

`Trial.score` is still the mean over every row, so trials stay comparable with
each other and with the baseline; for a few-shot trial it includes the copied
rows and flatters the block. `Trial.compared_score` is the mean over the rows
the decision was made on (`Trial.n_excluded_rows` were left out); it is `None`
for a trial with nothing excluded.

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
  Every draw is made from the seed before anything is measured (no draw
  depends on a score), so the trials are the same however they are measured.
* **`EvolutionaryOptimizer`** -- population-based mutation + selection.
  Survivors carry their scores forward, and no configuration is evaluated
  twice in one run, so every budgeted evaluation is a new candidate. Each
  generation's population is fixed before it is measured.
* **`PipelineOptimizer`** -- run several stages in sequence, threading the best
  configuration forward. The pipeline owns the automatic split, the
  non-determinism check and the one final verdict; budget a stage leaves unused
  (a few-shot stage on an agent with no few-shot knob) is carried forward to
  the next stage. `make_default_optimizer(harness, judge=...)` builds a "do all
  the optimizations" pipeline (few-shot → prompts → models/hyperparams/routing →
  tools), and accepts the options the optimizers share, such as `alpha`,
  `repeats`, `holdout_fraction` and `allow_small_sample`.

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

Values that are lists, dicts or sets are copied on the way in and on the way
out: a snapshot never aliases the agent's own container (so a setter that
writes in place cannot change what "restore" restores), and the agent never
holds the object sitting in `candidates` or `best_config` (so an agent that
appends to its few-shot list cannot edit the search space).

`apply()` is strict. A key that names no parameter, a read-only parameter, or
a value outside the parameter's `bounds` raises `ConfigApplyError` (a
`ValueError`) before anything is written, and a write that fails part-way is
rolled back. So a tuned file whose knob was renamed by a framework upgrade
fails when it is loaded, not by quietly running the untuned agent.
`apply(config, strict=False)` skips such keys as earlier releases did.
For a **closed choice** — a `model`, `hyperparam` or `routing` parameter that
declares `candidates` and no `bounds` — the candidates are the whitelist: a
value outside them raises `ConfigApplyError`, so a typo in a model name fails
when the file is loaded instead of at the first request. The value the agent
currently holds is always accepted, and so is anything for a prompt, few-shot
or tool-description parameter, where `candidates` are only starting points for
a proposer. Add the value to `candidates`, or pass `strict=False`, to apply
something outside the list.

A `model` parameter without `candidates` takes any name, but not a web address,
even with `strict=False`. Some clients (`huggingface_hub`, LiteLLM) send the
messages, and in some cases the API key, to a model that is one, so a tuned file
could choose where they go. The address of your own server belongs in the
agent's code: what the agent already holds, or lists in `candidates`, is
accepted.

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

In a `PipelineOptimizer` the partial result covers every stage, including the
trials and best-so-far of the one that was interrupted. A `verify="cv"` run
likewise keeps every fold's trials, those of the fold (or the final search)
that was running included, with that search's best-so-far in
`rejected_config`. A cancelled `aoptimize()` behaves the same way; read its
partial result from `optimizer.partial_result` (see *From async code*). If the agent could not
be put back — a setter raised during the restore — the partial result says so
(`restore_failed=True`) instead of claiming it was; check the agent against
`baseline_config` before using it. `agent_calls` counts the calls that were in
flight when the run stopped.

Every result, partial or finished, also says what the baseline pass ran into:
`baseline_rows`, `baseline_errors` (rows where the agent raised),
`baseline_transient_errors` (rows dropped as provider failures) and
`baseline_first_error`. `result.baseline_failed` is true when every baseline
row errored — the agent is broken or its credentials are, nothing was
measured, and "no improvement found" would be the wrong thing to read into
the run.

An optimizer instance runs one optimisation at a time. Its budget, cache and
trial log live on the instance, so a second `optimize()` on the same instance
while one is running raises `RuntimeError`; use one optimizer per thread.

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
| `max_tokens` | this many tokens were reported (agent, judge and proposers) |
| `max_cost` | this much cost was reported (`cost_usd`, or the [known part](evals.md#latency-tokens-and-cost) of one) |

They are checked before every row, and before every call a proposer makes to
its judge. A pass that would cross a limit is abandoned and thrown away — a
configuration is never scored on the rows it happened to reach — so the
search stops within one row of the limit (within `concurrency` rows when the
harness runs rows in parallel, since rows already in flight finish). A
critique or rewrite that would be requested after a limit is reached is not
requested: the search ends there and goes to the final check.

When one is reached the search stops, the final verdict still runs on the
best configuration found, and `result.budget_exhausted` names the limit. The
verdict is what makes the result worth having, so the search is stopped early
enough to leave room for it: `max_agent_calls` holds back the calls the final
check needs (the reason reads `max_agent_calls=500 (430 made, 70 call(s) kept
for the final check)`), and the time, tokens and cost limits are compared
with what the search has spent plus what the check is projected to cost. The
check itself is not interrupted, so a run can finish slightly past
`max_seconds`, `max_tokens` or `max_cost` if its last pass costs more than
the average one. `max_agent_calls` is not exceeded by a serial run; with
row or candidate concurrency the calls already in flight still land.

`max_tokens` and `max_cost` count three spenders, each under its own keys in
`result.usage`:

| Spender | Keys in `usage` |
| --- | --- |
| The agent | `input_tokens`, `output_tokens` (or `total_tokens`), `cost_usd` (or `partial_cost_usd`) |
| The scoring judge | `judge_input_tokens`, `judge_output_tokens`, `judge_cost_usd` |
| Proposers' judge calls (critiques, prompt rewrites, tool suggestions) | `proposer_input_tokens`, `proposer_output_tokens`, `proposer_cost_usd`, and `proposer_calls` |

The proposer's calls are a handful per parameter per round rather than one
per row, but each carries the failing rows and the whole prompt, so on a
small golden set they can be most of the bill. A custom proposer gets the
same accounting by reaching its judge through the context:
`ctx.metered(ctx.judge).improve_prompt(...)`. The built-in ones do.

All of this can only count what is reported: by the agent's result, or by the
judge's provider (the built-in providers report tokens, and a cost once you
have given a price for the model with `set_model_prices`; a bare callable
reports nothing and is counted as `proposer_calls` only). An agent or judge
that reports no usage is not limited by `max_tokens` or `max_cost`. Retries count as calls, so a row that retries three times
spends three. The time, token and cost projections for the final check are
made from the evaluations' averages; proposer spend is not part of them.

A `constraints` entry on `cost` or `tokens` looks at the agent's spend alone;
`total_cost` / `total_tokens` include the scoring judge (see *Guardrails*).

A budget that runs out before the baseline is measured raises
`BudgetExhaustedError` — immediately when `max_agent_calls` is smaller than
one pass over the training rows, otherwise at the row where it ran out. That
includes a budget smaller than the final check alone: with `repeats=5` on 100
rows the check is 1,000 calls, and `max_agent_calls=250` is refused rather
than spent on a search whose result could never be verified.

A hung call is bounded separately, per row: `EvaluationHarness(timeout=30)`.

### Reproducibility

The search RNG is re-seeded from `seed` at the start of **every** `optimize()`
call, so one optimizer instance run twice proposes the same trials both times,
and a fresh instance with the same seed matches it. The significance test's
resampling and the automatic split use their own fixed seed (derived from
`seed`), so testing a candidate never perturbs which candidates come next. A
non-deterministic target still produces different scores run to run — that is
what `repeats` and the paired test are for.

Candidates are evaluated one at a time by default (row-level concurrency comes
from `EvaluationHarness(concurrency=...)`): the live agent is mutated in place
per candidate, so two candidates cannot be measured on it at once.

### Evaluating candidates in parallel

Give the optimizer a way to build independent copies of the agent and it will
measure the candidates of a sweep side by side:

```python
def build_agent():
    return make_my_agent()        # a fresh object each call, sharing nothing mutable

optimizer = GridSearchOptimizer(
    harness, agent_factory=build_agent, candidate_workers=4
)
result = optimizer.optimize(build_agent(), data)
```

Each worker copy has candidates written to it and is evaluated on its own
thread; the reports go into the evaluation cache, and the search then reads
them in its usual order. The trials, the accepted configuration and the
verdict are therefore identical to a serial run — only the wall-clock time
changes. Total concurrency is `candidate_workers × harness.concurrency`, so
mind the provider's rate limit.

Limits, all deliberate:

* Grid search, random search, coordinate ascent and the evolutionary strategy
  use it. Random search makes all its draws from the seed before measuring
  any (no draw depends on a score), and the evolutionary strategy measures
  one generation's population at a time; in both, the same seed gives the
  same trials with or without workers. Nothing is parallel on a
  non-deterministic target or with `cache_evaluations=False`, where every
  measurement must be a fresh one on the live agent.
* What is parallel is the *measuring*. Proposing is not: coordinate ascent
  asks for a parameter's candidates, measures them together, then moves to
  the next parameter; a generation's mutations are drawn one after another.
* The factory must return the same agent — a copy missing one of the
  parameters is refused — and a truly separate one: if writing a candidate to
  a copy changes the live agent, the run stops with a `ValueError` rather than
  measure configurations that are bleeding into each other.
* Budgets still hold: workers stop taking rows once a limit is reached.

### From async code: `aoptimize()`

Every optimizer has an awaitable entry point with the arguments of
`optimize()`:

```python
async def tune():
    optimizer = CoordinateAscentOptimizer(harness, judge=judge)
    return await optimizer.aoptimize(agent, data)
```

It is a thin wrapper, and it is worth being exact about what it is not. The
search loops and proposers are synchronous and there is one copy of them:
`aoptimize()` runs `optimize()` on a worker thread (`asyncio.to_thread`) so
your event loop stays free while it works. The trials, the verdict and the
result are those of `optimize()`. **Nothing about the search becomes
concurrent**: candidates are measured one after another unless you pass
`agent_factory` / `candidate_workers`, and rows one after another unless the
harness has `concurrency`. An async twin of every strategy would be a second
implementation to keep in step with the first, which is not worth the
divergence risk for a search whose time goes on waiting for the agent.

* **Async agents** work as they do under `optimize()`: each call is run to
  completion on the worker thread's own event loop, not on yours. An agent
  whose client is bound to your loop (a session opened there) should open its
  client inside the call, or be given one made for the worker.
* **Cancellation** stops the run at the next row boundary. A call already made
  to the agent cannot be interrupted, so rows in flight finish (give the
  agent's client a timeout); then the agent is put back to the configuration
  it arrived with, and only then does `asyncio.CancelledError` reach you.
  `Ctrl-C` under `asyncio.run()` arrives as a cancellation and is handled the
  same way. If the run had already finished when the cancellation landed,
  what it applied is taken back too: a cancelled call never leaves the agent
  tuned.
* **The partial result is on the optimizer**: `optimizer.partial_result`. The
  exception carries it as well, as any interruption does, but with asyncio the
  exception that reaches your code is often a different one —
  `asyncio.wait_for` raises `TimeoutError` instead. The attribute is set by
  every interrupted run (`optimize()` included) and is `None` again once a run
  finishes.
* One run per optimizer instance still holds: a second `aoptimize()` on an
  instance that is running raises `RuntimeError`.

```python
async def tune_for(seconds: float):
    try:
        return await asyncio.wait_for(optimizer.aoptimize(agent, data), seconds)
    except asyncio.TimeoutError:
        return optimizer.partial_result   # agent restored; trials so far are kept
```

(`max_seconds=` is the gentler way to bound a run: it stops the search and
still runs the final check on what was found. A cancellation discards it.)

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
anything else is measured again. The file is also a plain log of the run: one
JSON object per line, readable while the run is in progress.

Each run writes a header carrying a fingerprint of the dataset, the search
space, the agent's name and the harness (metric names and the code of the
metric functions, the primary metric, the output extractor), plus your own
`checkpoint_tag="..."` if you pass one — bump it when you change something the
fingerprint cannot see, such as the model behind an endpoint. Pointing a run
at a file written for a different one raises `CheckpointMismatchError` (a
`ValueError`) before anything is evaluated — two runs interleaved in one file
is a log nobody can read, and it usually means the wrong path.

No fingerprint can see inside the agent, so a resumed run also checks: the
first stored evaluation it would have read back is measured again instead, and
if the scores differ the run stops with `CheckpointMismatchError` rather than
replaying scores that belong to another version of the agent. That costs one
dataset pass per resumed run. A configuration holding live objects (a tool
list) is never stored under a persistent key and is always measured. Delete the file, or use another path, to start clean. A
final line cut short by a crash is skipped and the file carries on from the
line before.

That check compares scores, not costs, and prices change. So with
`objective="cost"` a stored evaluation is not enough to win on: a candidate
that would be the cheapest so far, and any baseline, is measured again first.
One that has become *cheaper* since is still ruled out by what it cost then, so
start a new file after a price cut.

A non-deterministic target is deliberately not resumed. Its verdict rests on
each measurement being a fresh draw — reading back yesterday's lucky pass
would be exactly the selection effect `repeats` exists to remove — and the
sequence of proposals depends on those draws, so a resumed run would not
follow the path of the one it claims to continue. Such a run still writes the
file, as a log.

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
hangs again. The timeout covers the agent call, not the metrics: give a judge
its request timeout on its provider.

**A paused row.** A harness run that paused for a person
(`stop_reason="awaiting_approval"`) has not finished, so the harness never
scores it: the row is recorded as a failure (`RunPausedError`), and it is
never resumed, retried or excused as transient, whatever the retry policy.
See [Evaluation and optimisation](harness.md#evaluation-and-optimisation) in
the harness docs.

An async agent's call is cancelled — provided it yields to the event loop.
`aevaluate()` cannot interrupt an agent that blocks the loop (a synchronous
agent, or a blocking client inside an `async def`); it warns once
(`RuntimeWarning`) when a call overruns the timeout that way. Use `evaluate()`
for such agents. A `TimeoutError` the agent raises itself — a provider's read
timeout, a 504 — is the agent's error and is classified and retried as such;
only the harness's own deadline becomes `RowTimeoutError`.

A **synchronous** call cannot be cancelled: Python
has no way to stop a running thread, so the call is *abandoned* on a helper
thread and may go on holding a connection, and spending tokens, until it
returns by itself. Two things follow. Give the agent's own client a timeout as
well — that is the only thing that actually ends the request. And the harness
caps the damage: once `max_hung_calls` abandoned calls (default 8) are still
running at the same moment, the evaluation stops with `HungAgentError` (a
`FatalEvaluationError`) instead of stacking up a thread per row against an
endpoint that has stopped answering. Calls that finish late stop counting.

An abandoned call is still running *inside your agent*. During an optimisation
the next candidate has been written to that same agent by the time it wakes
up, so it may finish under a different configuration and, if the agent keeps
state (a conversation memory, a cache), write to it late. Its result is
discarded, but its side effects are yours: an agent used with `timeout=` must
tolerate a call outliving the row that made it, and the reliable fix is the
client-side timeout above.

**A metric that does not apply to a row.** A metric may raise
`MetricNotApplicable` — the reference metrics do on a row with no `expected`.
That row is left out of that metric's mean and out of paired comparisons on
it; it is not an error and does not make the report incomplete.
`report.n_not_applicable` counts such rows per metric (also in `to_dict()`),
and `ExampleResult.not_applicable` names the metrics on each row. A primary
metric that applied to *no* row raises `FatalEvaluationError`, since there is
no score to report; a secondary one warns.

**Judge usage.** Tokens a judge spends are added to the row's `usage` as
`judge_input_tokens` / `judge_output_tokens`, including when the judge is
reached through a dispatching metric such as `checks(judge=...)`. A custom
dispatcher can list the judges it may call as a `judges` attribute.

**`cache=`.** `EvaluationHarness(cache=True)` has never cached anything and
says so with a `DeprecationWarning`; the argument will be removed rather than
implemented. A cache is only correct if its key covers everything the result
depends on, and the harness cannot build one: it is handed a callable and a
dataset, and has no way to see that the agent behind the callable was
reconfigured between two calls (a prompt edited, a model swapped, a tool
added). Keying on the objects' identity is worse than no cache — `id()` is
reused once an object is freed, which is how an earlier optimizer cache came
to answer for a dataset it had never run — and keying on nothing would hand
back the first report for ever. Calling `evaluate()` twice is also how you
*re-measure* a non-deterministic agent, which a cache would silently defeat.
The cache that saves agent calls is the optimizer's (`cache_evaluations`, see
*Evaluation caching*): it knows exactly which parameter values it wrote, keys
on those values and the dataset, lives for one run, and is bypassed whenever
a measurement must be a fresh draw. `checkpoint_path` is its persistent form,
keyed on the dataset's content fingerprint and re-verified on resume.

**A metric that cannot run is not a score of zero.** A metric that raises on
one row scores that row as a failure and the run continues. But a metric that
can never work — a missing dependency (`ImportError`), a judge whose key is
rejected (authentication and permission errors), or any exception carrying
`adapt_fatal = True` — would score *every* row 0 and hand an optimizer a
ranking of noise. Those raise `FatalEvaluationError` and stop the run.

**Retry deadline.** A `RetryPolicy(deadline=...)` on the harness bounds the
total time one row's retries may take, agent and metric alike.

**The same limits from a training config.** The `optimizer:` section of a
training YAML takes `max_agent_calls`, `max_seconds`, `max_tokens`, `max_cost`,
`timeout` (seconds for one agent call) and `checkpoint_path`, and
`run_training(config, max_seconds=600, ...)` overrides them for one run — which
is what `adapt train --max-seconds 600` does.

**Dataset checks.** `GoldenDataset.duplicates()` lists rows that appear more
than once, `train.overlap(holdout)` the hold-out rows whose input is also in
`train` (a hold-out that is not unseen), and `split(..., stratify_by="category")`
shares the hold-out between the groups in proportion (the hold-out is the
size a plain split would give it; a group too small to earn a whole row may
get none). `split(..., group_by=lambda e: e.inputs)` and
`folds(..., group_by=...)` never separate rows that share a key.

Held-out rows must be unseen. The automatic hold-out and the `verify="cv"`
folds keep rows with the same input on one side, so a few repeated inputs cost
nothing. A `val_dataset` that shares an input with the training rows is refused
with a `ValueError` before any agent call, since the validation gate could not
verify a result checked on it (pass `validation_gate=False` to judge on the
training rows instead). Cross-validation is refused the same way when there are
fewer distinct inputs than folds. If one input fills so much of the set that no
automatic split can keep it apart, the gate rejects the result rather than call
it verified.
Keep `max_results` at least as large as each split so the optimiser can compare
paired scores. It declines to apply a candidate when those records are missing.
You can resume with the same harness after `checks()` has resolved row checks
or `regex_match()` has cached patterns. Changing a scoring option such as
exact-match normalisation, a fixed regex pattern or its flags requires a new
checkpoint. The same applies if you add, change or remove `checkpoint_tag`.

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
