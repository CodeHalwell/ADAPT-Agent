# Optimization reference

Turning an agent into a tunable search space and improving it against a golden
dataset. Optimization reuses the eval stack — the harness that scores your
agent becomes the objective the optimizer maximises.

## The shape of a run

```python
from adapt_agent.optimization import (
    GoldenDataset, EvaluationHarness, OptimizableAgent,
    CoordinateAscentOptimizer, exact_match, extract_output_text,
)
from adapt_agent.optimization.judges import get_judge

data = GoldenDataset.from_jsonl("golden.jsonl")
train, holdout = data.split(0.8, seed=0)

judge = get_judge("claude")
harness = EvaluationHarness([exact_match(), judge.as_metric("quality")],
                            primary_metric="quality",
                            output_extractor=extract_output_text)

target = OptimizableAgent.from_agent(my_agent)
result = CoordinateAscentOptimizer(harness, judge=judge, max_evals=60, seed=0).optimize(
    target, train, val_dataset=holdout
)

result.baseline_score, result.best_score, result.improvement
result.improved             # True only when the gain was statistically significant
result.significant, result.p_value, result.delta   # the evidence behind `improved`
result.best_config          # {parameter_name: value}, already applied in place
result.history              # every Trial evaluated, in order
result.recommendations      # advisory notes (small sample, untuned knobs, judge independence, tools)
```

The winning configuration is applied to the **live** objects, so the agent your
application holds is improved in place. Snapshot/restore first if you need to
undo: `snap = target.snapshot()` … `target.restore(snap)`.

**Read `result.improved`, not `result.improvement`.** `improvement` is a
difference of means; `improved` says whether it was more than noise (next section).
A script that asserted a gain on a toy dataset now sees `improved=False`.

## Wrapping any architecture

```python
# One framework object — introspected for knobs, run method discovered
target = OptimizableAgent.from_agent(agent)

# A whole system: components supply knobs, the runner drives the pipeline
target = OptimizableAgent.from_components(
    components={"researcher": researcher, "writer": writer},
    runner=lambda q: orchestrator.handle(q),
    name="research-writer",
)

# Just a callable, with knobs you declare yourself
target = OptimizableAgent.from_callable(run, parameters=[my_param])

# Named agents from any SDK, plus plain functions, composed here
from adapt_agent import AgentWorkflow

team = AgentWorkflow({"reader": reader, "writer": writer, "check": check_fn})
target = team.sequence("reader", "writer", "check")
target = team.fan_out("reader", "writer", join=lambda answers: answers["writer"])
target = team.group_chat("writer", "reader", max_turns=4)
target = team.graph("reader", lambda node, out: "writer" if node == "reader" else None)
```

`AgentWorkflow` steps are called through `framework_runner` (SDK agents) or
directly (callables); pass `runners={"writer": fn}` to change how one step is
called. Fan-out branches run in parallel on deep copies of the input, so give
them independent agents. A graph raises `ValueError` on a route to an unknown
node and `RuntimeError` past `max_steps` (default 32). With `trace=True` the
target returns `{"answer", "stages", "final_component"}`; score it with
`field_match("answer")`.

Because the runner is opaque, this works identically for a single agent, six
specialists, an orchestrator with sub-agents, or a multi-step workflow spread
across files — as long as the runner closes over the live component objects.

Inspect what was found: `target.describe()`, `target.parameters`,
`target.parameters_of_kind(ParameterKind.PROMPT)`.

## What gets introspected

`ParameterKind`: `PROMPT`, `FEW_SHOT`, `MODEL`, `HYPERPARAM`, `ROUTING`,
`TOOL`, `SKILL`.

| Framework | Discovered knobs |
| --- | --- |
| Pydantic AI | instructions (read and written through `SourcedInstruction`), `model`, `model_settings` (temperature/top_p/max_tokens, frequency/presence penalties), function tools |
| Microsoft Agent Framework | `instructions`, client model + settings, `tools`, `skills`; for a built workflow, those of the agents it holds (its routing limits are not discovered: declare them). Reads both layouts: `.chat_client`/`.instructions`, and current releases' `.client` + `default_options["instructions"]` |
| Google ADK | `instruction`, `model`, `generate_content_config` (temperature/top_p/top_k/max_output_tokens), `tools`, `sub_agents` (recursive); workflow agents and `Workflow` recognised. The deprecated `global_instruction` is no longer offered |
| LangGraph | prompt, bound chat model and tools for `create_react_agent` and `create_agent` graphs; best-effort structural walk of `nodes` otherwise |
| CrewAI | agent `role`/`goal`/`backstory`, `llm`, `max_iter`, `allow_delegation`, task descriptions and expected outputs, `tools` (writes survive kickoff re-rendering) |
| OpenAI Agents SDK | `instructions`, `model`, `model_settings`, `tools`, `handoffs`; agents behind `handoff()` and `as_tool()` |
| Claude Agent SDK | options `system_prompt`, `model`, `effort`, tools. **`permission_mode` and `disallowed_tools` are read-only** and tool lists can only be *narrowed*, so an optimiser can never select a looser permission setting |
| ADAPT-Agent harness | what an `adapt_agent.harness.Agent` declares itself: system prompt, model, provider settings such as `effort`, `max_turns`, tools and their descriptions, skills, few-shot; a composition adds its steps' |

Introspection duck-types everything and never imports the framework. It is
necessarily incomplete — prompts buried in closures cannot be reached
structurally. Declare those explicitly:

```python
from adapt_agent.optimization import Parameter, ParameterKind

target.add_parameter(Parameter(
    "router.threshold", ParameterKind.ROUTING,
    value=0.5, bounds=(0.0, 1.0), step=0.1,
    getter=lambda: cfg["threshold"], setter=lambda v: cfg.__setitem__("threshold", v),
))
```

Tools/skills become a real search space with drop-one ablation:

```python
target.add_tool_parameter(
    "researcher.tools",
    getter=lambda: researcher.tools,
    setter=lambda ts: setattr(researcher, "tools", ts),
    candidate_tools=[search, calculator, browser],   # full set + each drop-one subset
)
```

## Optimizers

| Class | Strategy | Good for |
| --- | --- | --- |
| `CoordinateAscentOptimizer` | tune one knob at a time, keep improvements | the default workhorse |
| `ComponentOptimizer` | coordinate ascent that starts with the components failed rows point to (`trace=True` workflows, `metadata["stages"]` labels); `max_pair_trials` tries two settings together | multi-agent workflows |
| `GridSearchOptimizer` | exhaustive over candidate lists | few discrete knobs |
| `RandomSearchOptimizer` | sample the space | many knobs, small budget |
| `BootstrapFewShotOptimizer` | build few-shot blocks from successful examples | prompt-heavy tasks |
| `EvolutionaryOptimizer` | population: keep the fittest, mutate them | large, rugged spaces |
| `PipelineOptimizer` | run several strategies in sequence | "just make it better" |

`make_default_optimizer(harness, judge=..., max_evals=..., seed=..., verbose=...)`
returns a sensible pipeline. All share
`optimize(target, dataset, val_dataset=None)` and the constructor kwargs
`max_evals`, `seed`, `judge`, `verbose`, plus the acceptance options below.

### What "improved" means

A candidate replaces the current best only when it wins a **paired statistical
test**, never because its mean is higher: an agent that is right 70% of the time,
scored twice on ten rows, differs by 0.2 about a third of the time with nothing
changed. Every comparison works on per-row deltas (candidate minus incumbent, same
row) and uses an exact sign-flip test (`adapt_agent.optimization.significance`, no
SciPy).

| Option | Default | Meaning |
| --- | --- | --- |
| `alpha` | `0.05` | one-sided significance level a gain must meet |
| `min_improvement` | `1e-3` | minimum mean per-row gain (the effect size) |
| `repeats` | auto | re-measure each comparison this many times (incumbent and challenger alternately). Default: once, or **3 when the baseline is found non-deterministic** (it is measured twice at the start). Setting it skips detection |
| `detect_nondeterminism` | `True` | the extra baseline pass |
| `holdout_fraction` | `0.25` | share held out for the final check when no `val_dataset` is given. Taken only when the hold-out could confirm a gain of `holdout_mde` (default `0.1`): about 200 rows at the defaults. Below that the whole set is searched |
| `holdout_mde` | `0.1` | the gain an automatic hold-out must be able to confirm before one is taken; `None` leaves only `min_holdout_rows` (default 10) |
| `allow_small_sample` | `True` | decide under-powered comparisons on the point estimate |

* **The final verdict needs a held-out gain.** With a `val_dataset` (or the
  automatic split) the winner is applied only if it does *better* than the untuned
  agent there. Smaller sets are judged on the training rows, with the p-value
  corrected for the number of candidates compared (a non-deterministic agent's
  too); the result then has
  `significance_basis="training"` and `verified=False`, and says that this
  flatters the winner. `verified=True` means the gain was confirmed on rows the
  search never saw. Pass `val_dataset` whenever you can: an explicit one is
  always used, whatever its size.
* **Small samples report what they are.** With `n` rows the strongest evidence
  (every row improves) has `p = 0.5**n`, so below five rows nothing can be
  significant at `alpha=0.05`. By default the best guess is still applied so a toy
  set can be tuned, but `improved=False`, `significant=False` and a `Small sample:`
  note appears in `recommendations`. `allow_small_sample=False` applies nothing
  that is not significant.
* **Evidence travels with the result**: `significant`, `delta`, `p_value`,
  `ci_low` / `ci_high`, `n_rows`, `repeats`, `alpha`, `significance_basis`
  (`"held_out"`, `"held_out_auto"`, `"held_out_cv"`, `"training"`), `nondeterministic`,
  `untuned_parameters`, `rejected_reason`; each `Trial` has its own `delta`,
  `p_value`, `significant`. `min_detectable_effect` is the smallest gain the
  final check could have confirmed for one candidate chosen in advance;
  `min_detectable_effect_adjusted` is the same floor for the best of
  `n_comparisons` candidates on the rows that picked it (equal on a held-out
  basis, larger on the training basis, `None` when no gain could have been
  confirmed). A `delta` below it was never going to be confirmed: use fewer
  candidates, more rows or a `val_dataset`. A non-deterministic target costs `2 * repeats` passes
  per trial.
* **`validation_tolerance` is inert** (a `FutureWarning`): the gate requires a gain,
  not a bounded loss.
* **No knob is skipped silently.** The grid sweeps knob by knob when the full
  product exceeds the budget; any parameter no trial ever varied is warned about,
  listed in `result.untuned_parameters` and in `recommendations`. `max_evals`,
  `repeats` and similar budgets must be positive integers (a `ValueError`
  otherwise). The search RNG is re-seeded on every `optimize()`, so a run is
  reproducible from `seed`.

### The validation gate

Pass `val_dataset=` to score the winner on held-out data and catch overfitting. It
is a gate, not just a report: a winner that shows **no gain over the untuned agent**
on the held-out set is **not applied**: `result.validation_rejected` is `True`,
`result.best_config` is empty, the discarded values are in `result.rejected_config`
and the reason in `result.rejected_reason`. Check that flag before telling a user
their agent was improved. `validation_score` is the applied configuration's
held-out score and `validation_baseline_score` the untuned agent's. An empty
`val_dataset` raises `ValueError`; `validation_gate=False` turns the gate off. A
few-shot block is never scored on the rows it was copied from.

### Budgets, timeouts and resuming

`max_evals` counts trials, and a trial can cost several passes. To bound what is
actually spent, every optimizer (and `make_default_optimizer`) takes
`max_agent_calls`, `max_seconds`, `max_tokens` and `max_cost`. They are checked
before every row and every proposer call; when one is reached the search stops,
the final verdict still runs, and `result.budget_exhausted` names the limit.
`max_tokens` / `max_cost`
count three spenders, each under its own keys in `result.usage`: the agent
(`input_tokens`, `output_tokens`, `cost_usd`), the scoring judge (`judge_*`) and
the proposers' judge calls: critiques, prompt rewrites, tool suggestions
(`proposer_input_tokens`, `proposer_output_tokens`, `proposer_cost_usd`,
`proposer_calls`). Only what is reported is counted; a bare-callable judge is
counted as `proposer_calls` alone. A custom proposer is metered when it calls
`ctx.metered(ctx.judge)`. `EvaluationHarness(timeout=30)` bounds
one call to the agent. `checkpoint_path="run.jsonl"` appends every measurement, so
the same command re-run after a crash reuses them (deterministic targets only).

If anything escapes `optimize()` (`Ctrl-C`, a provider outage) the agent is put
back as it arrived and the exception carries `partial_result`: the history so
far, with the best configuration found in `rejected_config` (found, not verified,
not applied). The same object is on `optimizer.partial_result`.

**Guardrails.** `constraints={"latency_p95": ("<=", 1.2)}` refuses a candidate
more than 20% slower than the baseline (a third element `"absolute"` makes it a
plain bound). Measures: `latency`, `latency_p95`, `cost` / `tokens` (the agent's
own spend), `judge_cost` / `judge_tokens` (the scoring judge's), `total_cost` /
`total_tokens` (both), a metric's name or a usage key. Proposer spend is not a
constraint measure; it is in the run budgets.

**Cheaper rather than better.** `objective="cost", margin=0.02` on an optimizer,
`make_default_optimizer` or a harness agent's `optimize` keeps a candidate that
costs less per run and whose score a paired test shows is not worse than the
untuned agent's by more than the margin. Every run must report a cost
(`set_model_prices`), or it raises `ValueError`. The margin sets how many rows
are needed: 149 for 0.02, 59 for 0.05 and 29 for 0.1, and about twice that for
the best of 20 candidates on the rows that picked it. With too few for even one
candidate, a warning is logged at the start, and a cheaper candidate that lost
nothing is applied as unproven (`improved=False`), or not at all with
`allow_small_sample=False`, the default of a harness agent's `optimize`. With enough
for one but not for the best of several, the agent is kept as it was and the log
says why. `cost_p_value` tests the saving.

**Parallel candidates.** `agent_factory=build_agent, candidate_workers=4` (a
factory returning a fresh, independent copy each call) lets grid search, random
search, coordinate ascent and the evolutionary strategy measure candidates side
by side; trials and verdict are identical to a serial run. Nothing is parallel
on a non-deterministic target or with `cache_evaluations=False`. Total
concurrency is `candidate_workers × harness.concurrency`.

**From async code.** `await optimizer.aoptimize(agent, data)` takes the
arguments of `optimize()` and runs it on a worker thread; the search itself does
not become concurrent. A cancellation stops at the next row boundary (calls in
flight finish), restores the agent, then raises `CancelledError`; read the trials
so far from `optimizer.partial_result`, since `asyncio.wait_for` raises a
`TimeoutError` that does not carry them.

If one `LLMJudge` both rewrites prompts and scores them, pass a second judge on
a different model as `proposer_judge=` (on any optimizer or
`make_default_optimizer`). Otherwise `result.recommendations` gains an
`Independence:` entry: the reported gain may partly be the judge preferring its
own writing.

## Proposers

Optimizers generate candidates through proposers, which you can mix:
`CandidateProposer` (enumerate declared candidates), `NumericProposer` (bounded
numeric steps), `PromptMutationProposer` (textual mutations), `FewShotProposer`
(bootstrap examples from data), `LLMProposer` (judge rewrites the instruction
from observed failures), `ToolAblationProposer` (drop-one tool subsets),
`LLMToolProposer` (judge proposes *new* tools). `default_proposers(judge=...)`
assembles the standard set.

The `LLMProposer` loop is the interesting one: it takes
`report.failures()` from the harness, asks the judge to critique them, and asks
for a rewritten instruction that fixes those failures without hard-coding the
answers.

## The judge in optimization

Beyond scoring, the judge drives improvement: `improve_prompt(current,
failures)` for rewrites, `compare(input, a, b, swap=True)` for reference-free
selection between candidates, `critique(...)` for the feedback fed into
rewrites, and — with `LLMJudge(adversarial=True)` — harsher grading that
reserves high scores for genuinely complete answers. `red_team(input, output)`
and `suggest_tools(component, failures, current_tools)` produce advisory
findings surfaced as `result.recommendations`.

## Declarative training config

One file describes the whole run:

```yaml
target:
  entrypoint: "myapp.app:run"            # callable input -> output
  components:                            # introspected for tunable knobs
    researcher: "myapp.agents:researcher"
    writer: "myapp.agents:writer"
    workflow: "myapp.app:workflow"       # every `component:` below must be here
dataset:
  path: "golden.jsonl"
  format: jsonl
  val_path: "holdout.jsonl"              # optional held-out split
judge:
  provider: anthropic                    # a registered provider name
  model: claude-opus-5-5
  adversarial: true                      # the judge IS the adversary
metrics: [exact_match, token_f1]
primary_metric: exact_match
optimizer:
  type: default                          # NOT `name`
  max_evals: 60
  seed: 0
  suggest_tools: true                    # let the judge propose new tools
  alpha: 0.05                            # significance level (optional)
  repeats: 3                             # re-measure each comparison (optional)
  holdout_fraction: 0.25                 # automatic held-out split (optional)
parameters:                              # knobs no framework exposes
  - name: workflow.max_round_count
    kind: routing
    component: workflow
    attr: max_round_count
    bounds: [4, 12]
    step: 1
```

Schema notes worth getting right, because each one raises or is silently
ignored: `target` is a **mapping** with `entrypoint` (a bare string raises
`TrainingConfigError`); the optimizer key is `type`, not `name`; a holdout set
is a separate `dataset.val_path` file rather than a `split` fraction; and
`judge.provider` takes a registered provider (`anthropic`, `openai`, `gemini`,
…). `optimizer:` also takes `min_improvement`, `allow_small_sample` and
`detect_nondeterminism`, `kinds` and `verbose`; a setting the default pipeline cannot honour is refused
rather than ignored. The `judge:` section accepts only `provider`, `model`,
`adversarial`, `scale`, `pass_threshold`, `score_is_normalized`, `criteria`,
`metric_name`, `rubric`, `max_failures`, `on_error`, `temperature`, `max_tokens`,
`timeout` (seconds per judge call), `retry_deadline` (total seconds one judge call
may spend across retries), `samples`, `cache`, `requests_per_minute` and
`tokens_per_minute` (`system` is accepted but ignored with a warning); `base_url`, `api_key` and a web address as `model` are refused (set
keys in the provider's environment variable). `judge: anthropic` is shorthand for
`judge: {provider: anthropic}`. **A config file is trusted code**: `target:` entries are
imported and may be called. Every `parameters[].component` must also name a component declared under
`target.components`, or `adapt-agent train` fails at build time with
`references unknown component` — the config parses either way, so this one
only surfaces when you run it.

```bash
adapt-agent train train.yaml --check                      # validate only: imports and runs nothing
adapt-agent train train.yaml --save-config tuned.yaml     # or .json; same as optimize
adapt-agent validate train.yaml                           # same check as --check
```

Relative paths in the config (`dataset.path`, `val_path`) are looked for beside
the config file first, then in the directory you run from; the config's
directory is also importable, so a `target.entrypoint` module that sits next to
it is found. `examples/train.example.yaml` in the repository runs offline as it
stands. An unknown key anywhere in the config is an error (a typo such as
`max_eval:` no longer falls back to the default silently).

Or from Python: `load_training_config(path)` → `run_training(config)`. Unknown
metric/provider/optimizer names raise `TrainingConfigError`; `temperature`
bounds outside 0 to 2 (or the parameter's `max_temperature`) are clamped with a
warning rather than crashing.

## CLI

```bash
adapt-agent optimize "myapp.agents:build()" --data golden.jsonl --val-data holdout.jsonl \
    --metric token_f1 --judge openai --optimizer default --max-evals 60 \
    --alpha 0.05 --repeats 3 --holdout-fraction 0.25 \
    --extract-output --save-config best.yaml

adapt-agent optimize myapp.app:orchestrate \
    --component researcher=myapp.agents:researcher \
    --component writer=myapp.agents:writer \
    --data golden.jsonl --metric checks --judge gemini
```

With `--component`, the positional target (or `--runner`) is the entrypoint
that drives the system and the components supply the tunable knobs.

`--alpha`, `--repeats` and `--holdout-fraction` set the acceptance options above
(`--holdout-fraction` applies only when `--val-data` is not given). The run prints
whether the gain is significant, and `--json` reports `improved`, `baseline_score`,
`best_score`, `improvement`, `validation_score`, `n_evals` and `best_config`; on a
toy dataset expect `improved: false`.

`--save-config FILE` writes the winner where `load_tuned_config` reads it back:
`.json` as flat `{"component.knob": value}`, `.yaml` / `.yml` nested by component.
Values that cannot round-trip (live tool lists, callables, SDK objects) are **not
written**: a stand-in string would break the agent when re-applied. They are named
under `_provenance.unexportable` (JSON) or a comment header (YAML) and on the
console. `adapt-agent train --save-config` does the same. Both forms carry a
`_provenance` block with the library version and baseline fingerprints; in JSON,
which has no comment header, it also records whether the result was significant,
its p-value, interval and row count, so a reviewer can see what the file's values
were based on.

**The CLI does not keep the winner unless you ask.** The tuned agent lives in
the process that ran the search; without `--save-config` the run prints
`NOT SAVED` and the configuration is gone when it exits. The path is checked
before the run starts (extension, parent directory), so a typo costs nothing.

| Flag (`optimize` and `train`) | Effect |
| --- | --- |
| `--save-config FILE` | write the winning configuration (`.json`, `.yaml`, `.yml`) |
| `--output FILE` | write the full result as JSON: scores, verdict, trials, recommendations, gates |
| `--fail-if-not-improved` | exit `7` unless `improved` is true (a significant gain, not rejected on held-out rows) |
| `--fail-if-not-verified` | stricter: exit `7` unless `verified` is true (confirmed on held-out rows) |
| `--max-agent-calls N` / `--max-seconds S` / `--max-tokens N` / `--max-cost USD` | stop the search by what it has spent; the verdict still runs on the best found and the summary prints `stopped by` |
| `--timeout S` | give up on one agent call after `S` seconds (the row is an error) |
| `--checkpoint PATH` | JSON Lines log of every measurement; re-running the same command resumes. A file from a different run is refused (`CheckpointMismatchError`, exit 1) |
| `--checkpoint-tag LABEL` | label the checkpoint must carry (e.g. the agent's version); a file under another label is refused |
| `--verify cv` / `--cv-folds K` | confirm by K-fold cross-validation (default 5) when the set is too small for a hold-out; costs K + 1 searches; reported as `significance_basis: held_out_cv` |
| `--constraint "MEASURE<=LIMIT"` | guardrail a candidate must keep (repeatable): `latency`, `latency_p95`, `cost`, `tokens`, `judge_cost`, `judge_tokens`, `total_cost`, `total_tokens`, a metric or usage key; relative to the baseline unless `:absolute` is appended |
| `adapt calibrate labels.jsonl --judge P --min-kappa 0.6` | check a judge against human labels before trusting it; exit 3 below the bar |

The same limits can be set in a training config under `optimizer:` as
`max_agent_calls`, `max_seconds`, `max_tokens`, `max_cost`, `timeout`, `checkpoint_path`,
`checkpoint_tag`, `verify`, `cv_folds` and `constraints`
(`constraints: {latency_p95: "<= 1.2"}`); a flag overrides the config's value.
A hung agent (`HungAgentError`) exits 4; `restore_failed: true` in the result
means the agent could not be put back and must be rebuilt.

The summary prints, under `significant:`, `verified` (yes only for a held-out
gain), `headline` (the gain to quote), `inconclusive` (a held-out gain that could
not be confirmed), `detectable` (the smallest gain the check could have confirmed,
with the adjusted figure for the best of N candidates beside it when they differ)
and `stopped by` (a run limit); `spent` lists calls, tokens and cost for the
agent, the judge and the proposers. On `Ctrl-C` or an error mid-run the agent is
restored, the best configuration found so far is printed as *not verified, not
applied*, `--save-config` is not written, and `--output` gets the partial result.

Exit codes: `0` ran, `1` could not run (bad target, dataset or judge, nothing
tunable) or failed mid-run, `2` usage, `4` every agent call failed on the
baseline (nothing was measured), `7` a `--fail-if-not-*` gate not met, `130`
interrupted.

## Practical notes

- **Measure before you tune.** Run an eval first; if the baseline is already
  perfect on your data, the dataset is too easy to optimize against.
- **Hold data back.** `split(0.8)` plus `val_dataset=` is the difference
  between a real improvement and memorised training rows.
- **Read-only knobs are skipped**, not fatal. A knob that can be written but
  refuses a particular value is a failed candidate (`Trial.error`), and stays in
  the search.
- **A skipped knob has a fallback, not a silence.** Whatever no trial varied is
  listed in `result.untuned_parameters` and in the run's warnings: look there before
  concluding a prompt "could not be improved".
- **Default model IDs live in `adapt_agent.optimization.providers`**
  (`ANTHROPIC_DEFAULT_MODEL = "claude-opus-5-5"`, `OPENAI_DEFAULT_MODEL`,
  `GEMINI_DEFAULT_MODEL`, `DEFAULT_MODELS`). Pass `model=` to pin one; the default
  can move with a library upgrade. Providers absent from `DEFAULT_MODELS` (Azure,
  Groq, Together, OpenRouter, Ollama, Hugging Face) require `model=`.
- **Provider and judge errors are not scores.** A truncated, refused or empty judge
  response, an out-of-range or NaN score, and a configuration error surface as
  errors rather than a plausible number; SDK clients are built with
  `max_retries=0` so the library's own retry is the only one.
- **Budget is per-run**: `max_evals` counts trials, and each trial runs the whole
  dataset at least once — reduce with `dataset.sample(n, seed=0)` while
  iterating.

## Exporting the winning configuration

`result.best_config` is applied to the live components in place and dies with
the process. For a project whose prompts are version-controlled, that is the
wrong end state — and an LLM-rewritten prompt reaching production without a
human reading the diff is worse than losing a tuning run.

```python
result = CoordinateAscentOptimizer(harness, judge=judge).optimize(target, dataset)
result.to_config("specialists/.config/tuned.yaml")
```

The file nests by component, because parameter names follow
`"<component>.<knob>"`:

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

So the loop becomes **optimize → diff → review → commit**, and the application
keeps loading prompts from the YAML it always did. `header=False` drops the
comments and the `_provenance` block; a parameter with no `.` prefix stays at the
top level. The header records whether the gain was significant; a configuration
the validation gate rejected is never exported.

Round-trip it with `load_tuned_config`, which flattens the file back into the
form `OptimizableAgent.apply` expects:

```python
from adapt_agent.optimization import load_tuned_config

config = load_tuned_config("specialists/.config/tuned.yaml", agent=target)  # warns on drift
target.apply(config)     # strict: a renamed or read-only knob raises ConfigApplyError
```

`apply()` is strict: a key that names no parameter, a read-only parameter, or a
value outside `bounds` raises `ConfigApplyError` before anything is written, and a
write that fails part-way is rolled back. `apply(config, strict=False)` skips such
keys. `agent=` compares the file's baseline fingerprints with the live agent and
warns when its other settings have moved on.
