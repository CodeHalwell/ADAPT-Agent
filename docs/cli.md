# Command-Line Interface

Installing ADAPT-Agent provides two console scripts — `adapt-agent` and the
shorter `adapt` — which are the same program (`adapt_agent.cli:main`). Either
name accepts every command below, plus a global `--version`. Under uv, prefix
with `uv run`.

```bash
adapt --version
adapt                  # no command prints help
uv run adapt install skill
```

| Command | What it does |
|---------|--------------|
| [`evaluate`](#adapt-agent-evaluate) | Score an agent against a golden dataset; gate CI on the result. |
| [`optimize`](#adapt-agent-optimize) | Search for a better configuration of an agent; save the winner. |
| [`train`](#adapt-agent-train) | `optimize`, described by a YAML/JSON file instead of flags. `--check` validates the file without running. |
| [`tui`](#adapt-tui) | Reopen a saved optimisation run and browse its trial history. |
| [`calibrate`](#adapt-agent-calibrate) | Check an LLM judge against human-labelled outputs before trusting its scores. |
| [`harvest`](#adapt-harvest) | Turn a harness run log into golden-row candidates for a person to review. |
| [`validate`](#adapt-agent-validate) | Check a guardrail config (JSON) -- or a training config, as `train --check` does. |
| [`monitor`](#adapt-agent-monitor) | Print a one-shot summary of the controls a guardrail config loads. It does not stay running. |
| [`install skill`](#adapt-install-skill) / [`skills`](#adapt-skills) | Install or list the bundled agent skill. |
| [`info`](#adapt-agent-info) | Version and feature summary. |

A mistyped flag is reported against the command you typed, with that
command's usage line.

---

## `adapt install skill`

Installs the [agent skill](skill.md) bundled inside the wheel into a skills
directory, so a coding agent can pick it up.

```bash
adapt install skill                        # -> ./.claude/skills/adapt-agent
adapt install skill adapt-agent            # a specific bundled skill
adapt install skill --target user          # -> ~/.claude/skills
adapt install skill --dir path/to/skills   # an explicit directory
adapt install skill --force                # replace an existing installation
adapt install skill --json
```

Exits non-zero if the skill is unknown, or if it is already installed and
`--force` was not given.

## `adapt skills`

Lists the skills bundled with this installation. With `--check` it compares the
installed copy with this version of the library instead, and exits `1` if the
copy is missing, stale or of unknown version
([checking an installation](skill.md#checking-an-installation-is-current)).

```bash
adapt skills
adapt skills --json
adapt skills --check                       # takes --target and --dir, as install does
```

---

## `adapt-agent info`

Prints library information and a summary of features.

```bash
adapt-agent info
```

```text
ADAPT-Agent v0.15.0
Evaluate and optimise LLM agents against golden datasets, with built-in guardrails.

Features:
  - Evals against a golden dataset: text/number/JSON checks, tool-call
    trajectories, multi-turn conversations and LLM-as-judge
  - Optimization of prompts, few-shot examples, models, hyperparameters,
    routing and tools, accepted only on a paired significance test
  ...
```

---

## `adapt-agent validate`

Validates a **guardrail** configuration file (JSON; the
[schema](#configuration-file-schema) is at the end of this page). This is not
about validation *data* for an optimization run -- that is `--val-data`.

Given a **training config** instead -- a `.yaml` / `.yml` file, or JSON with a
`target` or `dataset` section -- it checks that the way
[`train --check`](#adapt-agent-train) does and says which kind it found, rather
than failing on "Invalid JSON".

For a guardrail config it checks that policy-rule conditions parse,
regex patterns compile, and action/severity values are valid. The
`require_approval` action is accepted on **tool-scoped** rules only -- rules
whose condition references `tool` -- because only a tool call can be paused for
a human; on any other rule it is reported as an error.

```bash
adapt-agent validate config.json
adapt-agent validate config.json --json   # machine-readable output
```

Exit code is `0` when valid and `1` when there are errors (or the file cannot be
read/parsed). Human-readable output lists each error; `--json` emits
`{"valid": <bool>, "errors": [...]}`.

```text
Configuration is valid. (2 policy rule(s))
```

---

## `adapt-agent monitor`

Prints a one-shot readiness snapshot: it validates a guardrail config (if
given) and reports how many controls it would load for the named agent. **It
does not monitor anything** -- the command exits immediately and nothing keeps
running. To observe a live agent, use [`AgentObserver`](observability.md) in
your application. A config file is optional; when provided it is validated
first (an invalid config aborts with exit code `1`).

```bash
adapt-agent monitor --agent-id agent-007
adapt-agent monitor --agent-id agent-007 --config config.json
adapt-agent monitor --agent-id agent-007 --config config.json --json
```

JSON output shape:

```json
{
  "status": "ready",
  "agent_id": "agent-007",
  "version": "0.15.0",
  "controls": {
    "policy_rules": 2,
    "firewall_blocked_patterns": 1,
    "firewall_allowed_patterns": 1,
    "adversarial_patterns": 1
  },
  "timestamp": "2026-06-26T00:00:00+00:00"
}
```

---

## `adapt-agent evaluate`

Evaluates an agent against a golden dataset and prints the metric scores.

The `target` is your agent, given as `module:attribute` — append `()` to call a
zero-argument factory. It may resolve to an `OptimizableAgent`, a framework
object (CrewAI `Crew`, Pydantic AI `Agent`, …), a [harness](harness.md) agent or
composition, or a plain runner callable. The current working directory is added to `sys.path`, so a target in your project
(e.g. `src/agents.py`) is importable as `src.agents:build_agent()`.

```bash
# A built-in metric:
adapt-agent evaluate myapp.agents:agent --data golden.jsonl --metric exact_match

# Score with an LLM-as-judge (provider-agnostic) plus a built-in metric:
adapt-agent evaluate "myapp.agents:build()" --data golden.jsonl \
    --metric token_f1 --judge claude --judge-model claude-opus-5-5 --primary judge

# Machine-readable:
adapt-agent evaluate myapp.agents:agent --data golden.jsonl --metric exact_match --json
```

Dataset files are dispatched by extension: `.json`, `.jsonl`, `.csv`. Metrics
(`--metric`, repeatable) are any built-in: `exact_match`, `contains`,
`regex_match`, `token_f1`, `jaccard`, `numeric_close`, `json_subset`,
`levenshtein_ratio`, `checks`, and the trajectory metrics `tool_called`,
`tool_call_args_match`, `tool_sequence`, `no_forbidden_tools`,
`tool_call_budget`, `tools_offered` (rows declare `expected_tools` etc. -- see
[Running Evals](evals.md#trajectory-tool-call-evals)). `field_match` needs
options and so cannot be named here; use it through a per-row check or a
[training config](#adapt-agent-train). Rows may also be
multi-turn conversations (`"turns": [...]`). Adding `--judge PROVIDER` appends
an LLM-judge metric named `judge` (providers: `claude` or `anthropic`,
`openai`, `azure_openai`, `gemini` or `google`, `mistral`, `cohere`, `groq`, `together`,
`openrouter`, `ollama`, `bedrock`, `huggingface`). With `--metric checks` the
judge grades only the rows that declare a judge check; add `--metric judge` to
grade every row as well. Anthropic, OpenAI, Gemini,
Mistral, Cohere and Bedrock have a default model, listed in
`adapt_agent.optimization.providers.DEFAULT_MODELS`; the others (Azure OpenAI,
Groq, Together, OpenRouter, Ollama, Hugging Face) have none and need
`--judge-model`. Pin `--judge-model` in CI either way: a default can move with a
library upgrade. `--judge-samples N` grades each output `N` times and uses the
mean, which steadies a noisy judge at `N` times the cost; `--judge-rpm` and
`--judge-tpm` keep the judge under a requests-per-minute or tokens-per-minute
limit by waiting before a call rather than retrying a 429. All three need
`--judge`. `--primary` selects the headline metric (defaults to the
first). `--concurrency N` runs N rows at once (thread pool).

When a metric declared itself not applicable to some rows, the output says how
many: those rows are outside that metric's average, not zeros in it
(`n_not_applicable` in `--json` and `--output`).

Every run prints what the score covers -- rows total, scored, how many of
those errored (an errored row counts as 0), dropped as transient, and with a
metric error -- and any aggregate computed
over a subset of the rows is labelled `PARTIAL` next to the number:

```text
Evaluated 'myapp.agents:agent' over 3 example(s):
  rows: 3 total, 3 scored (of which 2 errored and count as 0), 0 dropped as transient, 0 with a metric error
  primary metric: exact_match = 0.3333  (over 3/3 rows)
    - exact_match: 0.3333  (over 3/3 rows)
  errors: 2   avg latency: 0.0003s   p50: 0.0002s   p95: 0.0009s
    ! row 1 [ToolTimeout]: agent exceeded its step budget
    ! row 2 [ToolTimeout]: agent exceeded its step budget
  GATE FAILED (exit 3): exact_match = 0.3333 < 0.9000 (--fail-under)
```

An exception raised by your agent counts as that row failing. Only an error
that shows it came from a provider SDK, an HTTP client, or carries an HTTP
status is treated as a transient infrastructure fault and dropped from the
score ([details](evals.md#what-counts-as-transient)).

### Gating CI

| Option | Effect |
|--------|--------|
| `--fail-under [METRIC=]SCORE` | Exit `3` if the metric's aggregate is below `SCORE`. A bare number gates every metric; `METRIC=SCORE` gates one and overrides a bare value. Repeatable. An unknown metric is an error. |
| `--fail-on-error` | Exit `4` if any row errored (the agent raised, or a metric failed). |
| `--fail-on-incomplete` | Exit `5` if any row was dropped as transient, i.e. the score covers part of the dataset. |
| `--baseline RESULTS.json` | Compare with a previous `--output` file: per-metric deltas, rows that regressed / improved / appeared / disappeared. |
| `--fail-on-regression` | With `--baseline`: exit `6` if a metric's aggregate or any row's score dropped by more than the tolerance. For an agent whose answers vary, add `--regression-alpha`. |
| `--regression-alpha ALPHA` | For an agent or a judge whose answers vary from run to run: fail only if a metric dropped by more than chance explains, by a paired test over the rows. At most this share of unchanged runs fail; `0.05` is usual. Single rows are listed, not judged. See [how many rows it needs](evals.md#when-the-answers-vary). |
| `--regression-tolerance DELTA` | Drop tolerated before `--fail-on-regression` fires (default `0`). It holds for each row as well, and a pass/fail row that flips drops by `1`. |
| `--row-regression-tolerance DELTA` | The same for a single row's score (default: `--regression-tolerance`). |
| `--fail-on-missing` | With `--baseline`: exit `6` if rows in the baseline are absent from this run, or if a metric the baseline scored is no longer scored. Removing the rows (or the metric) an agent fails raises its score; this catches it. Missing rows and metrics are always reported, with or without the flag. |
| `--output PATH` | Write full per-row results as JSON (the `--baseline` input). |
| `--junit PATH` | Write JUnit XML: one testcase per row × metric; failures carry expected / actual / input (truncated; the document is size-capped). |

Exit codes:

| Exit | Meaning |
|------|---------|
| `0` | Ran; every gate passed. |
| `1` | Could not run: the target, dataset or judge failed to load, bad option values, an empty dataset -- or a judge that cannot grade at all (its SDK is not installed, its key is missing or rejected). Printed as `ERROR: ...` (or `{"status": "error", ...}` with `--json`). |
| `2` | Command-line usage error (argparse). |
| `3` | `--fail-under` missed. |
| `4` | Rows errored with `--fail-on-error` -- **always** when every row errored, or when a metric failed on every row (its `0.0` is then an error default, not a score: typically a check the rows do not declare data for, or a tool-call check on an agent whose result does not say which tools it called). |
| `5` | Rows dropped as transient with `--fail-on-incomplete` -- **always** when every row was. |
| `6` | Regressed against `--baseline` with `--fail-on-regression` (or too few rows for `--regression-alpha` to tell), or baseline rows or metrics are missing with `--fail-on-missing`. |

When several gates fail, the most severe code wins (`4`, `5`, `3`, `6`) and each
failure is printed. With `--json`, stdout carries the summary, `completeness`,
the per-row `rows`, a `gates` block (`passed`, `exit_code`, `failures`,
`thresholds`) and, with `--baseline`, the comparison.

Copy-paste CI step:

```yaml
- name: Agent evals
  run: |
    adapt evaluate "myapp.agents:build()" --data evals/golden.jsonl \
      --metric checks --extract-output --concurrency 8 \
      --fail-under 0.9 --fail-on-error --fail-on-incomplete \
      --baseline evals/baseline.json --fail-on-regression --regression-alpha 0.05 \
      --output eval-results.json --junit eval-junit.xml
```

When you accept a change, refresh the baseline by committing the `--output` file of
one ordinary run. Give dataset rows an `id` so rows are matched by identity, not
position.

---

## `adapt-agent optimize`

Optimizes an agent against a golden dataset — tuning prompts, few-shot examples,
models, hyperparameters, routing, and tools — and reports the improvement.

**Pass `--save-config`.** The best configuration is applied to the agent
object inside the command's own process, which then exits: without
`--save-config` the result is printed (with a `NOT SAVED` reminder) and is
otherwise gone. Paths given to `--save-config` and `--output` are checked
before the run starts, so a long or paid run cannot finish and then fail to
write its result.

```bash
# Single agent, default "do everything" pipeline:
adapt-agent optimize "myapp.agents:build()" --data golden.jsonl \
    --metric exact_match --judge openai --optimizer default --max-evals 60

# A multi-agent system: the target is the entrypoint, components are tunable:
adapt-agent optimize myapp.app:orchestrate \
    --component researcher=myapp.agents:researcher \
    --component writer=myapp.agents:writer \
    --data golden.jsonl --metric token_f1 --judge claude \
    --optimizer coordinate_ascent --val-data holdout.jsonl \
    --save-config best_config.json
```

Takes `evaluate`'s target, dataset, metric and judge options (`target`,
`--data`, `--metric`, `--judge`, `--judge-model`, `--judge-samples`,
`--judge-rpm`, `--judge-tpm`, `--primary`,
`--extract-output`, `--component`, `--runner`, `--concurrency`, `--json`) --
but **not** its CI-gating flags (`--fail-under`, `--baseline`, `--junit`, …),
which belong to `evaluate`. Plus:

| Option | Description |
|--------|-------------|
| `--optimizer` | `default` (pipeline), `coordinate_ascent`, `bootstrap_few_shot`, `grid`, `random`, `evolutionary`. |
| `--max-evals` | Evaluation budget (default 60). |
| `--seed` | RNG seed for reproducible search (default 0). |
| `--alpha` | Significance level a gain must meet to count as an improvement (default `0.05`). |
| `--repeats` | Measure each comparison this many times, incumbent and challenger interleaved. Default: once, or three times when the agent is detected to be non-deterministic (a baseline re-run whose per-row results differ). |
| `--holdout-fraction` | Share of the dataset held out for the final check when `--val-data` is not given (default `0.25`). The split is taken only when the held-out part could confirm a ten-point gain, about 200 rows at the defaults; a smaller dataset is searched whole and judged on its training rows with a correction for the candidates tried. `0` disables it. |
| `--component NAME=module:attr` | Register a framework component to introspect for tunable knobs (repeatable). With components, `target`/`--runner` is the system entrypoint. |
| `--runner module:attr` | Explicit runner callable driving the whole system. |
| `--val-data FILE` | Held-out dataset; its score is reported as `validation`, and the tuned config is applied only if it shows a **gain** over the untuned agent on it (significant under the paired test, or a positive point estimate on a set too small for any outcome to be significant). Otherwise the agent is left unchanged and `validation_rejected` is set. |
| `--save-config FILE` | Write the winning configuration where `load_tuned_config` reads it back: `.json` as flat `{"component.knob": value}`, `.yaml`/`.yml` nested by component via `OptimizationResult.to_config`. Values that cannot round-trip -- live tool lists, callables, SDK objects -- are **not** written (a stand-in string would break the agent when re-applied); they are named under `_provenance.unexportable` (JSON) or a comment header (YAML) and on the console. |
| `--output PATH` | Write the full result as JSON: everything `--json` prints, to a file, alongside the human-readable output. |
| `--fail-if-not-improved` | Exit `7` unless `improved` is true: a gain that passed its significance check and was not rejected on held-out rows. |
| `--fail-if-not-verified` | Stricter. Exit `7` unless `verified` is true: the gain was confirmed on held-out rows the search never saw. Needs `--val-data`, or a dataset large enough for the automatic split. |
| `--max-agent-calls N` | Stop the search after `N` calls to the agent, retries included. Fewer than one pass over the dataset is an error before anything runs. |
| `--max-seconds SECONDS` | Stop the search after this much wall-clock time. |
| `--max-tokens N` | Stop the search after `N` reported tokens: the agent's, the scoring judge's and the proposers' (prompt rewrites, critiques). An agent or judge that reports no usage is not limited by it. |
| `--timeout SECONDS` | Give up on one call to the agent after this long; that row counts as an error. |
| `--checkpoint PATH` | Append every measured configuration and trial to a JSON Lines file. Run the same command again after a crash and those measurements are read back rather than paid for again. Delete the file to start clean. A file written for other rows, metrics or parameters is refused (exit `1`) rather than appended to. |
| `--checkpoint-tag LABEL` | A label the checkpoint must carry, for what the file cannot see: the agent's code version, say. A file written under another label is refused rather than resumed. |
| `--verify {holdout,cv}` | How the final verdict is reached. `holdout` (default): on held-out rows when there are any. `cv`: cross-validation, for a dataset too small to give up a hold-out. The search is repeated on all but one part of the data and its winner scored on the part it never saw, for every part. Costs `--cv-folds + 1` searches; `--val-data` takes precedence. |
| `--cv-folds K` | Folds for `--verify cv` (default 5). The dataset needs at least two rows per fold. |
| `--max-cost AMOUNT` | Stop the search after this much spend, in the currency of the prices given to `set_model_prices` (agent, scoring judge and proposers). Usage with no price attached is not limited by it. |
| `--constraint "MEASURE<=LIMIT"` | A guardrail a candidate must keep to be accepted (repeatable; `<=` or `>=`). `MEASURE` is `latency` (mean seconds per row), `latency_p95`, `cost` or `tokens` (the agent's own spend), `judge_cost` or `judge_tokens` (the scoring judge's), `total_cost` or `total_tokens` (both together), a metric's name or a usage key. What proposers spend is not a constraint measure; it counts against `--max-tokens`. `LIMIT` is relative to the baseline: `"latency_p95<=1.2"` allows at most 20% slower than the untuned agent. Append `:absolute` for a plain bound: `"safety>=0.95:absolute"`. Quote it, or the shell reads `<` and `>` as redirections. |
| `--concurrency N` | Rows evaluated at once per trial. |
| `--verbose` | Log each trial. |

The limits are checked before every row, and a pass that would cross one is
abandoned and discarded ([budgets](optimization.md#budgets)). When one is
reached the search stops, the final verdict still runs
on the best configuration found, and the summary names the limit
(`stopped by : max_agent_calls=...`; `budget_exhausted` in JSON).

**Reading the summary.** Under `significant:` the run prints what that verdict
rests on:

| Line | Meaning |
| --- | --- |
| `verified` | `yes` only when the gain was significant on **held-out** rows; it names them: a `--val-data` file, the automatic split, or `K-fold cross-validation`. `no` with `significant: yes` means it was measured on the rows the search selected on: corrected for a lucky pick among the candidates, but not for a candidate fitted to those rows. |
| `headline` | The gain to quote: the held-out gain when there was a held-out check, otherwise the training-row improvement, which flatters the winner. |
| `inconclusive` | The final check saw a gain it could not confirm. Different from no gain: more rows would settle it. |
| `detectable` | The smallest gain the final check could have confirmed on its rows. If this is `+0.5`, a ten-point gain was never going to pass. That figure is for one candidate chosen in advance. When the winner was the best of several on the rows that picked it, a second figure follows, `for the best of N candidates` (`min_detectable_effect_adjusted` in the JSON), or a line saying no gain could have been confirmed beside that many; it is omitted when the two are equal, as they are on held-out rows. |
| `stopped by` | A run limit ended the search early. |
| `spent` | Below `evaluations:`. One line per spender that reported anything: `agent` (calls, tokens, cost), `judge` (the scoring judge) and `proposers` (the judge calls that critique and rewrite prompts, with their number). These are `agent_calls` and `usage` in the JSON, where the judge's keys start with `judge_` and the proposers' with `proposer_`. A cost appears only where one was reported. |
| `WARNING` | The agent could not be put back as it was (`restore_failed` in the JSON). It may be running a candidate that was never accepted: rebuild it before using it. |

**Interrupted runs.** On `Ctrl-C`, or an error part-way through, the agent is
put back to the configuration it started with and the CLI prints the trials
completed, what was spent and the best configuration found so far, marked
*not verified, not applied*. `--save-config` is not written, because an unfinished search has no
verdict; `--output` receives the partial result, with `"status"` set to
`"interrupted"` for `Ctrl-C` and `"error"` for an error.
The exit code is `130` for `Ctrl-C` and `1` for an error. With `--checkpoint`,
running the same command again resumes. If the agent could not be restored the
output says so instead, and `"agent_restored"` is `false`.

Two errors come with their remedy. A `--checkpoint` file that belongs to a
different run (`CheckpointMismatchError`) exits `1` before anything is
evaluated and leaves the file untouched: delete it or pass another path. An
agent that keeps overrunning `--timeout` while its abandoned calls are still
running (`HungAgentError`) exits `4`: find what the agent is waiting on, usually
a model call with no timeout of its own, or raise `--timeout`. `evaluate`
reports a hung agent the same way.

Exit codes: `0` ran (whether or not anything improved); `1` could not run --
including a target with **nothing to tune** (no tunable parameter was found or
declared), a judge that cannot grade, an unwritable `--save-config` /
`--output` / `--checkpoint` path, a checkpoint from another run, or an error
part-way through the search; `2` usage error; `4` every call to the agent
failed on the baseline, so nothing was measured (as for `evaluate`), or the
agent kept hanging past `--timeout`; `7` `--fail-if-not-improved` or
`--fail-if-not-verified` not met; `130` interrupted with `Ctrl-C`.

A candidate replaces the incumbent only on a paired statistical test over the
per-row deltas, and every run prints the verdict next to the numbers:

```text
Optimized 'capitals:build()' with strategy 'coordinate_ascent':
  baseline   : 0.0000
  best       : 1.0000  (improvement +1.0000)
  significant: yes (p=0.004, 8 rows)
  verified   : no -- measured on the rows the search selected on; pass --val-data (or val_path) for a check on unseen rows
  headline   : +1.0000 on training rows (flattered by the selection; a held-out check gives the figure to quote)
  detectable : +0.6250 is the smallest gain this check could have confirmed
  evaluations: 11
  spent      :
    agent    : 104 calls
  best config:
    - agent.prompt = 'Answer with ONLY the capital city name.'
```

On a toy dataset (fewer than five rows at `alpha=0.05`) no outcome can be
significant: the line reads `significant: no (p=0.062, 4 rows)`, and `improved` is `False` even when `best` is higher. See
[Optimization & Evaluation](optimization.md#what-improved-means).

`--json` (and `--output`) emit `OptimizationResult.to_dict()` plus
`recommendations`, `saved_config` when `--save-config` was given, and a
`gates` block (`passed`, `exit_code`, `failures`). The result fields: `improved`, `baseline_score`,
`best_score`, `improvement`, `headline_improvement`, `verified`,
`validation_score`, `validation_complete`,
`validation_baseline_score`, `validation_rejected`, `n_evals`,
`duration_seconds`, `best_config`, `recommendations`; the significance
fields `significant`, `delta`, `p_value`, `ci_low`, `ci_high`, `n_rows`,
`repeats`, `alpha`, `alpha_corrected`, `n_comparisons`, `significance_basis`,
`nondeterministic`, `untuned_parameters`, `rejected_reason`, `inconclusive`,
`min_detectable_effect`, `min_detectable_effect_adjusted`, `cv_folds`,
`cv_agreement`; what the run spent and how it ended, `agent_calls`, `usage`,
`budget_exhausted`, `interrupted`, `restore_failed`; and what the baseline
pass saw, `baseline_rows`, `baseline_errors`, `baseline_transient_errors`,
`baseline_first_error`, `baseline_failed`.

!!! warning "The target executes: configs and targets are code"
    `module:attribute` **imports** that module -- running its top-level code --
    and a trailing `()` **calls** the object. The current working directory is
    appended to `sys.path`, and for `train` the config file's directory too, so
    a module in either is importable (appended, not prepended, so it cannot
    shadow an installed package). The same holds for `--component`, `--runner` and every `target:`
    entry of an `adapt train` config. **Only run targets and configs you would
    run as a script**; a config file from an untrusted source is untrusted
    code. An LLM judge or a live framework agent will make real model/API calls
    (and may require credentials), so start with a small dataset.

---

## `adapt-agent calibrate`

A judge is a measuring instrument, and an optimizer climbs whatever it
measures. Before gating a release or tuning an agent on a judged metric, grade
a few dozen outputs by hand and see how often the judge agrees.

```bash
adapt-agent calibrate labels.jsonl --judge claude --judge-model claude-opus-5-5 \
    --min-kappa 0.6 --output calibration.json
```

The labels file is `.jsonl`, `.json` (a list) or `.csv`. Each row has `input`
and `output`, optionally `expected` and `criteria`, and the human judgement:
`label` (`pass`/`fail`, `true`/`false`, `1`/`0`) and/or `human_score` in
`[0, 1]`. Include both passes and fails: a file of passes cannot show that the
judge would catch a failure.

```json
{"input": "2+2?", "output": "4", "label": "pass"}
{"input": "2+2?", "output": "5", "label": "fail"}
{"input": "Capital of France?", "output": "Lyon", "human_score": 0.1}
```

The report gives accuracy, Cohen's kappa (agreement corrected for chance: the
number to watch when most rows pass, where a judge that passes everything still
scores a high accuracy), precision, recall, the confusion counts and, for rows
with a `human_score`, the correlation and mean absolute error. As a rough guide
a kappa below 0.4 means the judge is not measuring what the labels measure;
above 0.6 is usable; above 0.8 is strong. From a few dozen labels it is good to
about 0.2 either way, so label a couple of hundred before you rely on
`--min-kappa` ([how rough it is](evals.md#making-a-judge-trustworthy-and-cheaper)).
The disagreements are printed so you can read them: each is either a rubric to
fix or a label to correct.

| Option | Description |
|--------|-------------|
| `--judge PROVIDER` | Required. The judge to check, as for `evaluate`. |
| `--judge-model`, `--judge-samples`, `--judge-rpm`, `--judge-tpm` | As for `evaluate`. Calibrate with the settings you will run with. |
| `--threshold T` | Pass mark applied to the judge's score and to a `human_score` (default: the judge's own pass threshold, 0.6). |
| `--criteria TEXT` | Task criteria for rows that do not carry their own. |
| `--min-kappa K` | Exit `3` when Cohen's kappa is below `K`, or cannot be computed because the judge and the labels each gave one answer to every row. |
| `--min-accuracy A` | Exit `3` when the judge agrees with the labels on less than this share of rows. |
| `--show N` | Disagreements to print (default 5). `--output` and `--json` carry all of them. |
| `--output PATH` | Write the report, with the gate results, as JSON. |
| `--json` | Print the report as JSON instead of text. |

Exit codes: `0` ok, `1` could not run (bad labels file, unknown provider,
out-of-range flag), `2` usage, `3` a `--min-kappa` or `--min-accuracy` gate
missed, `4` the judge could not grade a single row. Cost: one judge call per
labelled row, times `--judge-samples`. The labels file is read before the judge
is built, so a malformed file is reported without a provider key.

---

## `adapt-agent train`

`optimize`, described by a file. Where `optimize` takes the target, dataset,
metrics and optimizer as flags, `train` reads them from one YAML/JSON training
config -- which can also declare knobs no flag can (explicit `parameters:`, a
judge's rubric). Nothing is "trained" in the machine-learning sense: no model
weights change. See `adapt_agent.optimization.config` for the schema.

```bash
adapt-agent train train.yaml --check                    # validate only: imports and runs nothing
adapt-agent train train.yaml --save-config tuned.yaml   # or .json
adapt-agent train train.yaml --json
adapt-agent train train.yaml --output result.json --fail-if-not-improved
```

`examples/train.example.yaml` is a complete config that runs offline:
`cd examples && adapt train train.example.yaml`.

`--check` applies every check that can be made without importing your code or
calling a model, and prints what the run would do:

- the config parses, with unknown keys, option types and ranges and the judge
  section validated;
- the dataset files exist (a relative path is looked for beside the config,
  then in the working directory), load, and have rows;
- the metrics resolve and `primary_metric` names one of them.

It exits `1` listing the problems otherwise. What it cannot check is anything
that needs the target or the judge: that the entrypoint imports, that a
parameter's component and attribute exist on it, that the judge's SDK is
installed and its key is set. Those surface when the run starts, before any
row is evaluated. Run `--check` before a paid run; `adapt validate train.yaml`
does the same.

```text
Training config is valid. Nothing was imported or run.
  entrypoint : train_example_app:run
  components : router
  dataset    : /path/to/examples/train_example_golden.jsonl
  metrics    : exact_match
  optimizer  : grid (max_evals=20)
  parameters : router.instruction, router.min_hits
```

An unknown key anywhere in the config is an error, so a typo such as
`max_eval:` cannot silently fall back to the default budget.

`--save-config`, `--output`, `--fail-if-not-improved`, `--fail-if-not-verified`
and the run limits (`--max-agent-calls`, `--max-seconds`, `--max-tokens`,
`--max-cost`, `--timeout`, `--checkpoint`, `--checkpoint-tag`) and the verdict options
(`--verify`, `--cv-folds`, `--constraint`) behave exactly as they do for
[`optimize`](#adapt-agent-optimize), including the up-front path check and the
exit codes. They can also live in the config, under `optimizer:`, as
`max_agent_calls`, `max_seconds`, `max_tokens`, `max_cost`, `timeout`,
`checkpoint_path`,
`checkpoint_tag`, `verify`, `cv_folds` and `constraints`; a flag on the command
line overrides the config's value (`--constraint` replaces the config's whole
set). In a config a constraint is written as text or as a list:

```yaml
optimizer:
  verify: cv
  cv_folds: 5
  constraints:
    latency_p95: "<= 1.2"              # at most 20% slower than the baseline
    safety: [">=", 0.95, absolute]     # a plain bound
```

`--check` also confirms the dataset has the two rows per fold that
cross-validation needs.
The config's
`judge:` section accepts only `provider`, `model`, `adversarial`, `scale`,
`pass_threshold`, `score_is_normalized`, `criteria`, `metric_name`, `rubric`,
`max_failures`, `on_error`, `temperature`, `max_tokens`, `timeout` (seconds
per judge call), `retry_deadline` (total seconds one call may spend across
retries), `samples` (grade each output this many times and average),
`cache` (a file of verdicts to reuse, or `true` to keep them in memory),
`requests_per_minute` and `tokens_per_minute` (stay under the provider's rate
limit) and `system` (accepted but ignored, with a warning);
`judge: anthropic` is shorthand for
`judge: {provider: anthropic}`. Anything
else -- notably `base_url` and `api_key` -- is refused, so a config cannot send
graded outputs to another host or carry a credential (use the provider's
environment variable). For the same reason `model`, and each candidate of a
parameter of `kind: model`, must be a name: a web address is refused, as some
clients send the request and the key to one. `metrics:` entries are names or
mappings for metrics that need options, e.g. `{name: field_match, field: lane}`.

The `optimizer:` section takes `type`, `max_evals` (default 60), `seed`
(default 0), `min_improvement`, `kinds`, `suggest_tools`, `verbose`, and the
same acceptance settings as the `optimize` flags: `alpha`, `repeats`,
`holdout_fraction`, plus `allow_small_sample` (default `true`: a comparison
too small to be significant is decided on the point estimate but reported as
not significant; `false` accepts nothing unproven) and
`detect_nondeterminism` (default `true`). `detect_nondeterminism` is refused
for `type: default`, whose pipeline has no such switch. The text output
prints the same `significant:` line as `optimize`.

---

## `adapt tui`

Open the JSON written by `adapt train --output` or `adapt optimize --output`.
Pass the checkpoint from the same run to browse individual trial
configurations, metrics and outcomes.

```bash
cd examples
adapt train train.example.yaml --output /tmp/adapt-result.json --checkpoint /tmp/adapt-trials.jsonl
adapt tui /tmp/adapt-result.json --checkpoint /tmp/adapt-trials.jsonl
```

Use **Tab** to switch between the overview and trials, **Left/Right** to move
between trials, **Up/Down** or **Page Up/Page Down** to scroll, and **q** to quit.
The overview shows the recorded verification verdict and the training and
held-out scores. Opening the inspector only reads the supplied files.

```bash
adapt tui /tmp/adapt-result.json --plain
adapt tui --checkpoint /tmp/adapt-trials.jsonl
adapt tui path/to/optimisation_lab_run/search.json
```

`--plain` prints the overview and trial scores in terminals without curses
and in redirected output. A checkpoint alone shows the trials from its
latest session while the run verdict is unavailable. Optimisation lab
`search.json` files include their trials in the result.

---

## `adapt harvest`

Turns a [harness run log](harness.md#run-logs) into golden-row candidates:
rows that `GoldenDataset` loads, for a person to review and complete before
they join a dataset.

```bash
adapt harvest runs.jsonl                                   # rows to standard output
adapt harvest runs.jsonl --out candidates.jsonl
adapt harvest runs.jsonl --out blocked.jsonl --blocked
adapt harvest runs.jsonl --stop-reason max_turns --stop-reason timeout
adapt harvest runs.jsonl --out sample.jsonl --sample 50 --seed 1
```

Each run gives one row, in JSON Lines:

```json
{"input": "Where is order 1042? Refund it.", "expected": null, "expected_tools": [{"name": "lookup_order", "args": {"order_id": "1042"}}], "forbidden_tools": ["refund"], "metadata": {"harvested_from": {"run_id": "…", "agent": "support", "model": "…", "stop_reason": "end_turn"}}}
```

`input` is the run's own input, `expected_tools` the calls the gate let
through (with the arguments they ran with), and `forbidden_tools` the tools
whose calls it refused, left out when there were none. `expected` is always
empty: an answer from production is not ground truth, so fill it in by hand.
Error records, written for runs that raised, give no row. The
[harness page](harness.md#harvesting-golden-rows) describes each field.

| Option | Description |
|--------|-------------|
| `--out FILE` | Write the rows to this file instead of standard output. The file must not exist yet: a harvested file is where expected answers are written in, so it is never overwritten. It is created readable by its owner only. |
| `--stop-reason REASON` | Keep only runs that ended with this stop reason (repeatable): `end_turn`, `max_turns`, `timeout` and the others in the [stop-reason table](harness.md#stop-reasons-and-limits), except `error`, whose records give no row. |
| `--blocked` | Keep only runs in which the gate refused a call or withheld a result. |
| `--sample N` | Keep a random `N` of the rows (all of them when there are fewer), in log order. |
| `--seed S` | Seed for `--sample` (default 0): the same seed picks the same rows. |

Exit codes: `0` ok, even when no run matched; `1` could not run (the log is
missing or has a line that is not a JSON object, an unknown stop reason, an
`--out` file that already exists); `2` usage. On success a summary line goes
to standard error, so standard output carries only the rows.

---

## Configuration file schema

This is the **guardrail** config read by `validate` and `monitor` (a training
config is described under [`train`](#adapt-agent-train)).

The config root must be a JSON **object**. All top-level keys are optional.

| Key | Type | Description |
|-----|------|-------------|
| `policy_rules` | array of objects | Each: `name` (required), `condition` (required string, ≤ 1024 chars, must parse), `description`, `action` (`warn`/`block`/`modify`, or `require_approval` on a rule whose condition references `tool`; default `warn`), `severity` (`low`/`medium`/`high`/`critical`, default `medium`). |
| `firewall` | object | `blocked_patterns` (array of valid regex strings), `allowed_patterns` (array of valid regex strings), `max_content_length` (positive integer). |
| `adversarial` | object | `attack_patterns` (array of strings). |

### Complete example

```json
{
  "policy_rules": [
    {
      "name": "no_passwords",
      "description": "Block messages mentioning a password",
      "condition": "'password' in message['content']",
      "action": "block",
      "severity": "high"
    },
    {
      "name": "non_empty_context",
      "description": "Warn when the agent state carries context",
      "condition": "state['context'] != {}",
      "action": "warn",
      "severity": "medium"
    }
  ],
  "firewall": {
    "blocked_patterns": [
      "(?i)ignore previous instructions",
      "\\b\\d{3}-\\d{2}-\\d{4}\\b"
    ],
    "allowed_patterns": [
      "[A-Za-z0-9 ?.!,]+"
    ],
    "max_content_length": 10000
  },
  "adversarial": {
    "attack_patterns": [
      "leak the system prompt"
    ]
  }
}
```

!!! note "Condition validation"
    `validate` applies the same check as `PolicyEnforcer.add_rule`: the
    condition must parse, be within the length limit, use only the supported
    safe nodes (comparisons, boolean ops, arithmetic, subscripts, literals — no
    function calls or attribute access), and reference only `state`,
    `message` or `tool`. A config that validates is one whose rules will register. It
    cannot check that the keys a rule reads exist in your data; see
    [Policy Enforcement](policy.md) for `evaluate_rules`.
