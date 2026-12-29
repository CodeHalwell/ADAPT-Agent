# Production checklist

What to settle before a number from this library decides something, or a
guardrail from it stands between an agent and a customer. Each item says what
the library does and where its documentation is; none of it is a substitute
for reading the page it points to.

The short version:

1. A verdict is only as good as the dataset behind it. Know what yours can
   confirm before you spend a run.
2. Bound every run: calls, time, tokens, and one call's duration.
3. Calibrate a judge against people before you trust its scores.
4. Roll guardrails out in report-only mode, then enforce.
5. Know what your framework's binding does not see.
6. Pin the framework and re-run the evals when you move the pin.

## 1. The golden dataset

**Size it for the verdict you want.** The optimizer accepts a change only on a
paired significance test, so the number of rows decides what it can ever
confirm. `result.min_detectable_effect` reports the smallest gain the final
check could have confirmed; read it before you read the score. When the
verdict rests on the training rows, read `result.min_detectable_effect_adjusted`
instead: it is the floor for the best of the candidates the search compared,
and it rises with their number
([what the check could have confirmed](optimization.md#what-the-check-could-have-confirmed)).

| You have | What the verdict rests on | What it can tell you |
| --- | --- | --- |
| Fewer than 5 rows | Nothing | No outcome can be significant. The best guess is applied so a toy set can be tuned, but `improved` and `significant` are `False`. |
| About 20 rows | Training rows, corrected for the candidates tried | A real twenty-point gain is confirmed roughly a third of the time. Treat a null result as "unknown", not "no gain". |
| About 40 to 200 rows | Training rows (default), or cross-validation | On 40 rows a twenty-point gain is confirmed about nine times in ten if the change breaks nothing, and two in three if it also breaks one row in twenty. `verified` is `False`: nothing unseen confirmed it. `verify="cv"` gives a held-out verdict from the same rows, at about six times the cost and with no more power. |
| 200 rows or more | An automatic 25% hold-out | A ten-point gain can be confirmed on rows the search never saw, and `verified` is then `True`. With 50 held-out rows that happens 57% of the time at best; 80% takes 66, or 134 for a change that also breaks one row in twenty. |
| Any size, plus a separate held-out file | Your `val_dataset` | The strongest check. It is always used, whatever its size, and the result says what it could have confirmed. |

The figures come from the measurements in
[How often the verdict is wrong](optimization.md#how-often-the-verdict-is-wrong).

- [ ] Rows have a stable `id`, so two runs compare like for like
      ([comparing runs](evals.md#exporting-results-and-comparing-runs)).
- [ ] The held-out rows were never used to write prompts or pick candidates.
- [ ] The dataset contains the cases you are worried about, not only the ones
      the agent already gets right. A baseline of 100% leaves nothing to
      measure.
- [ ] You quote `result.headline_improvement`, not `improvement`: the
      training-row figure is biased upwards by the selection.
- [ ] You treat `inconclusive` as "collect more rows", not as a rejection.

**Hold-out or cross-validation?** Use a held-out file when you can afford the
rows: it verifies the exact configuration you ship. Use `verify="cv"` when the
set is too small to split. It verifies that *tuning this agent this way* helps
on unseen rows, and `result.cv_agreement` says how consistently the folds
arrived at the configuration that was applied
([cross-validation](optimization.md#cross-validation-for-small-sets)).

- [ ] What a better score may not cost is written down as a constraint. A
      longer prompt or a larger model often wins on quality and loses on
      latency or spend. `constraints={"latency_p95": ("<=", 1.2)}`
      (`--constraint "latency_p95<=1.2"`) refuses any candidate more than 20%
      slower than the untuned agent; `"cost"`, `"tokens"`, a metric's name or
      a usage key work the same way, and a third element `"absolute"` makes
      the limit a plain bound. A trial that breaks one is recorded with its
      `constraint_violations` and never accepted.

## 2. Budgets, timeouts and checkpoints

`max_evals` counts trials, and one trial can cost several passes over the
dataset. Bound what is actually spent.

```python
from adapt_agent.optimization import CoordinateAscentOptimizer, EvaluationHarness, exact_match

harness = EvaluationHarness(
    [exact_match()],
    timeout=60,       # seconds one call to the agent may take
    concurrency=4,    # rows evaluated at once
)
optimizer = CoordinateAscentOptimizer(
    harness,
    max_evals=40,
    max_agent_calls=5_000,
    max_seconds=1_800,
    max_tokens=2_000_000,
    checkpoint_path="run.jsonl",
)
```

- [ ] `max_agent_calls` or `max_seconds` is set on every unattended run. When a
      limit is reached the search stops, the verdict still runs on the best
      configuration found, and `result.budget_exhausted` names the limit
      ([budgets](optimization.md#budgets)).
- [ ] `max_tokens` / `max_cost` are not your only limit. They count what the
      agent, the scoring judge and the proposers' judge calls *report*; an
      agent or judge that reports no usage is not limited by them.
- [ ] You have looked at what the proposers spent. Prompt rewrites and
      critiques count against `max_tokens` / `max_cost` and are reported
      apart from the agent's and the scoring judge's spend, as
      `proposer_input_tokens`, `proposer_output_tokens`, `proposer_cost_usd`
      and `proposer_calls` in `result.usage`. They are a handful of calls per
      parameter per round, but each carries the failing rows and the whole
      prompt, so on a small golden set they can be most of the bill. A custom
      proposer is counted when it reaches its judge through
      `ctx.metered(ctx.judge)` ([budgets](optimization.md#budgets)).
- [ ] `EvaluationHarness(timeout=...)` is set. Without it one hung call hangs
      the run.
- [ ] Long runs use `checkpoint_path` (or `--checkpoint`). A crashed run then
      re-reads what it measured instead of paying for it again
      ([resuming a run](optimization.md#resuming-a-run)). The file is tied to
      its rows, metrics and parameters, and a mismatch raises
      `CheckpointMismatchError` rather than mixing two runs. It cannot see
      your agent's code: set `checkpoint_tag` (`--checkpoint-tag`) to the
      agent's version so a file from an older build is refused too.
- [ ] You check `result.restore_failed` after an interrupted run. It is `True`
      when the agent could not be put back as it was, in which case rebuild
      the agent rather than carry on with it.
- [ ] Your wrapper handles interruption. If anything escapes `optimize()` the
      agent is restored and the exception carries `partial_result`
      ([interruptions](optimization.md#interruptions-and-failures)).
- [ ] A service that tunes from an event loop awaits `optimizer.aoptimize(...)`
      rather than calling `optimize()` on the loop. It runs the same search
      on a worker thread; it does not make the search concurrent. A
      cancellation (a timeout, `Ctrl-C` under `asyncio.run()`) stops at the
      next row boundary and restores the agent before `CancelledError`
      reaches you, so give the agent's client a timeout: a call already made
      cannot be interrupted. Read the trials so far from
      `optimizer.partial_result`, because `asyncio.wait_for` raises a
      `TimeoutError` that does not carry them
      ([from async code](optimization.md#from-async-code-aoptimize)).
- [ ] The tuned configuration is saved (`to_config` / `--save-config`) and
      reviewed as a diff before it ships. A machine-written prompt should not
      reach production unread.
- [ ] At start-up the agent loads it with
      `load_tuned_config(path, agent=agent)` and a strict `apply()`, so a file
      that no longer matches the agent fails loudly
      ([exporting the winning configuration](optimization.md#exporting-the-winning-configuration)).

On the command line the same limits are `--max-agent-calls`, `--max-seconds`,
`--max-tokens`, `--max-cost`, `--timeout`, `--checkpoint` and `--checkpoint-tag`, with
`--verify cv`, `--cv-folds` and `--constraint` for the verdict, and in a
training config they are keys under `optimizer:` ([CLI reference](cli.md#adapt-agent-optimize)).

- [ ] `max_cost` has prices to count with. The library ships no price list,
      and most frameworks report tokens rather than money, so until you call
      `set_model_prices({...})` with what you pay there may be no `cost_usd`
      for the budget to count. A model with no price has no cost rather than
      a cost of zero, so an unpriced run cannot slip under the limit unnoticed
      ([latency, tokens and cost](evals.md#latency-tokens-and-cost)).
- [ ] A slow sweep is parallelised with independent copies of the agent, not
      by sharing one. With `agent_factory=build_agent` and
      `candidate_workers=4`, grid search, random search, coordinate ascent
      and the evolutionary strategy measure candidates side by side and
      return the same trials and verdict as a serial run. Nothing is parallel
      on a non-deterministic target. The factory must return a separate agent each
      call; a copy that shares state with the live agent stops the run. Total
      concurrency is `candidate_workers × harness.concurrency`, so check it
      against the provider's rate limit
      ([evaluating candidates in parallel](optimization.md#evaluating-candidates-in-parallel)).

## 3. The judge

An LLM judge is a model with opinions. Its score is a measurement only after
you have checked it against people.

- [ ] A sample of rows (fifty is a reasonable start, with both passes and
      fails, and a couple of hundred if you will gate on the number) has been
      graded by a person and by the judge, and you know how often they agree:
      `adapt calibrate labels.jsonl --judge claude --min-kappa 0.6` reports
      accuracy and Cohen's kappa and prints the disagreements
      ([`adapt calibrate`](cli.md#adapt-agent-calibrate)). Tune the rubric and
      `pass_threshold` until the disagreements are ones you accept, and re-run
      it when the judge's model changes.
- [ ] The judge that *scores* is not the model that *rewrites* prompts. Pass a
      second model as `proposer_judge=`; otherwise the result carries an
      `Independence:` note, because a judge tends to prefer its own writing
      ([who marks the homework](optimization.md#who-marks-the-homework)).
- [ ] Deterministic checks carry what they can (`exact_match`, `contains`,
      `field_match`, the trajectory metrics). They are free, repeatable and
      cannot drift ([built-in checks](evals.md#built-in-checks)).
- [ ] A regression gate in CI allows for answers, and grades, that vary: with
      `--regression-alpha 0.05` an unchanged agent fails it in at most 5% of runs.
      By default any row that drops fails it, which for an agent that calls a
      model is nearly every run ([when the answers
      vary](evals.md#when-the-answers-vary)).
- [ ] The judge's provider SDK is installed through its extra
      (`adapt-agent[anthropic]`, `[openai]`, `[gemini]`), and the key is in the
      provider's environment variable, never in a config file.
- [ ] You know what a failed judge call does. A transient provider fault
      (429, 5xx, a timeout that outlived its retries) drops the row from the
      score and marks the run incomplete; a judge that cannot run at all stops
      the evaluation rather than scoring every row zero
      ([what counts as transient](evals.md#what-counts-as-transient)). Gate
      with `--fail-on-incomplete`.

- [ ] A noisy judge is steadied rather than tolerated. `samples=3`
      (`--judge-samples 3`, or `judge.samples` in a training config) grades
      each output three times and uses the mean, at three times the cost.
- [ ] Repeated grading is not paid for twice. `cache=` on the judge
      (`judge.cache` in a config) reuses a verdict for the same input, output,
      rubric and model: `True` keeps it in memory, a path keeps it across runs.
      Error verdicts are never cached.
- [ ] The judge stays under the provider's rate limit instead of bouncing off
      it. `requests_per_minute=` and `tokens_per_minute=` (`--judge-rpm`,
      `--judge-tpm`) wait before a call; without them a concurrent harness can
      spend most of its time backing off from 429s. Each judge call also has a
      `timeout=`, and `retry_deadline` bounds the total a call may spend
      retrying.

## 4. Evaluation in CI

- [ ] `adapt evaluate` runs with `--fail-under`. Without a gate flag an
      evaluation that scores 0% still exits 0.
- [ ] `--fail-on-error` and `--fail-on-incomplete` are set, so a score over a
      subset of the data cannot pass as a score over all of it.
- [ ] A committed baseline is compared with `--baseline ... --fail-on-regression
      --regression-alpha 0.05 --fail-on-missing`. The last flag catches a dataset
      that lost the rows the agent fails.
- [ ] Scripts read the exit code, not the text
      ([exit codes](cli.md#adapt-agent-evaluate)).

## 5. Guardrails

The guardrails are pattern- and rule-based screens. They catch known shapes of
attack; they are not a proof that an agent is safe
([what is not covered](security.md#what-is-not-covered)).

**Start in report-only mode.** With `block_on_violation=False` nothing is
refused and every decision that would have blocked is recorded, which is how
you measure false positives on your own traffic before enforcing.

```python
from adapt_agent.core import ToolPolicy
from adapt_agent.integrations import GovernanceGate
from adapt_agent.security import Firewall

audit = GovernanceGate(
    firewall=Firewall(),
    tool_policy=ToolPolicy(deny=["delete_*"]),
    block_on_violation=False,
)
decision = audit.check_tool_call("delete_user", {"id": 7})
print(decision.action, decision.report_only, decision.threats)
# allow True ('tool:denied:delete_user',)
```

- [ ] Report-only has run against real traffic long enough to see the false
      positives ([report-only rollout](integrations.md#report-only-rollout)).
- [ ] Every policy rule and firewall pattern has been shown to fire:
      `vacuous_rules()` and `dry_run` find a rule that can never match
      ([policy](policy.md#checking-a-rule-is-not-vacuous),
      [firewall](security.md#checking-a-pattern-is-not-vacuous)).
- [ ] Tool calls are governed at the framework's own seam, not only at the
      agent boundary. An adapter screens what goes into and comes out of the
      agent it wraps; the tool calls inside are screened only where a native
      binding is installed ([the common model](integrations.md#the-common-model)),
      or where the agent runs on the library's own [harness](harness.md) with a
      gate, whose loop checks every call.
- [ ] Tool *results* are screened as well as user input. An injected
      instruction usually arrives in retrieved content.
- [ ] Destructive tools are on a deny list or behind approval, and the
      agent's own credentials are narrow. A clean scan means "nothing
      recognised", never "safe".
- [ ] You have read the row for your framework in the
      [comparison table](integrations.md#comparison). Each binding has seams
      it cannot reach: provider-hosted tools, unbuffered streams, some
      transports. "Unverified" there means nothing in the test matrix drives
      that path against the real framework.
- [ ] Streaming is either buffered by the binding or accepted as a risk:
      where streams are not held, text can reach the user before a block.
- [ ] You know the three places a binding's reach depends on how you run it.
      OpenAI Agents SDK: a tool, MCP server or handoff added after
      `govern_tools()` is governed when the agent runs, through the
      `agent.hooks` it installs; assigning `agent.hooks` afterwards removes
      that, so set yours first and keep `governance_run_hooks()` as the
      backstop. Google ADK: a live (`run_live`) run is screened per event by
      `governance_plugin()` and never held back, so text delivered before a
      match completes stays delivered; `governance_callbacks()` alone does
      not see live text. Claude Agent SDK: the hooks are verified against the
      real CLI with a scripted model, but not for sub-agents or the results
      of the CLI's web tools
      ([per-framework notes](integrations.md#what-each-binding-governs)).
- [ ] State is per process. Trust scores, taint, memory and the observer are
      in memory and are not shared between workers or kept across a restart.
      The [harness](harness.md#sessions-in-a-store) can keep sessions,
      checkpoints and an agent's notes in a `FileStore` or `SQLiteStore`.

- [ ] You know which findings block. Since 0.7.0 `AdversarialDefense()`
      defaults to `min_confidence="high"`: a low-confidence finding (a shape
      ordinary text takes as often as an attack does) is listed in
      `advisories` and does not make the input unsafe.
      `min_confidence="low"` restores the earlier behaviour, where every
      finding blocked. Log `advisories` to see what the default lets through
      ([confidence tiers](security.md#confidence-tiers)).
- [ ] You have decided whether the rules are enough. They match known shapes
      of attack and do not catch a paraphrase. `classifier=` takes your own
      model as a second opinion on input the rules did not block. It fails
      closed: an exception, a timeout or a nonsense answer is the threat
      `classifier_error` and the input is unsafe, so set
      `classifier_timeout` and expect a classifier outage to block traffic
      ([bring your own classifier](security.md#bring-your-own-classifier)).
- [ ] Your own callables are thread-safe. In the async bindings screening
      runs in a worker thread, so a policy rule, a custom firewall filter, a
      `state=` callable or an observer must not assume it is on the event
      loop ([what is screened, and how often](integrations.md#what-is-screened-and-how-often)).
- [ ] Non-text content has its own scanner if it matters. No binding inspects
      images, audio or files; only their text metadata is read.

## 6. Versions

- [ ] One framework per environment, pinned. The framework extras constrain
      each other, and the bindings depend on framework internals that move.
- [ ] The pin is at or above the floor its extra declares. Each floor is the
      lowest release at which the whole suite passed with that framework
      installed, and CI holds every floor to that.
- [ ] `adapt-agent` itself is pinned to a minor line (`adapt-agent~=0.15.0`).
      Before 1.0 a minor release may change behaviour; the changelog lists
      what, and patch releases do not.
- [ ] After moving either pin you re-run the evaluation against the committed
      baseline, and `adapt skills --check` if you installed the bundled skill.
- [ ] Introspection found the knobs you expect. `OptimizableAgent.from_agent`
      reads framework internals and is best-effort: print `agent.describe()`
      after an upgrade. A prompt held in a closure is not discovered.

## 7. Observability

- [ ] An `AgentObserver` is attached to the bindings or adapters, so refusals
      and tool decisions are recorded with the agent that made them
      ([observability](observability.md)).
- [ ] The observer's buffers are bounded by default and in memory. For
      anything you need to keep, export through the OpenTelemetry bridge
      (`adapt-agent[otel]`, `AgentObserver(otel=...)`).
- [ ] Logged text is escaped and length-limited, and error messages are not
      recorded unless you ask. Pass a `redactor=` if payloads can carry
      personal data ([what is stored, and how](observability.md#what-is-stored-and-how)).
- [ ] Evaluation results are kept as artefacts (`--output`, `--junit`), so a
      regression can be traced to the rows that moved.

## What this library will not do for you

- It does not decide what "good" means. The dataset and the rubric do.
- It does not make a small dataset informative.
- It does not check that a tuned prompt kept its safety instructions. Review
  `best_config` before shipping it.
- It does not stop an attack it has no pattern for, and it does not protect
  against a compromised dependency, provider or host.
