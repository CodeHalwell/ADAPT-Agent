# API Reference

A concise reference for every public symbol exported from `adapt_agent`
(`adapt_agent.__all__`), plus the governance core and the evaluation and
optimization modules most code reaches for. Import the top-level names
directly:

```python
from adapt_agent import (
    TrustManager, PolicyEnforcer, MemorySystem, Middleware,
    Firewall, TaintTracker, TaintLevel, TaintSource,
    AdversarialDefense, AgentEvaluator, AgentObserver, AgentOptimizer,
    PatchManager, BaseAdapter,
)
```

`__version__` is also exported.

## Names that are easy to confuse

| Name | What it is | What it is not |
| --- | --- | --- |
| `evaluate_agent`, `EvaluationHarness` (`adapt_agent.evaluation`, `adapt_agent.optimization`) | Scores an agent against a golden dataset. This is the eval entry point. | |
| `AgentEvaluator` (top level) | A small in-process recorder for metrics you compute yourself at run time. | It does not read a dataset or run an agent. |
| The optimizers: `GridSearchOptimizer`, `CoordinateAscentOptimizer`, `make_default_optimizer`, ... (`adapt_agent.optimization`) | Search an agent's prompts, models and parameters against a golden dataset. | |
| `AgentOptimizer` (top level) | Records run times and token counts and suggests where to look. | It changes nothing and searches nothing. |
| `adapt validate` | Checks a config file's structure. | It does not validate an agent or use validation data. |
| `val_dataset=`, `--val-data` | Held-out rows used to confirm an optimizer's winner. | Nothing to do with `adapt validate`. |
| `adapt optimize` / `adapt train` | The same search; `optimize` takes flags, `train` takes a YAML or JSON file. | No model weights are trained by either. |
| `adapt monitor` | Prints one snapshot of the metrics in the current process and exits. | It does not stay running or watch a deployed agent. |

---

## Core

### TrustManager

`TrustManager(initial_trust=0.5, min_trust=0.0, max_trust=1.0, max_history=1000, max_agents=1000, distrust_floor=0.25)`

Tracks per-agent trust scores, clamped to `[min_trust, max_trust]`, with bounded
history and a bounded number of tracked agents.

Key methods:

- `get_trust_score(agent_id) -> float`
- `update_trust_score(agent_id, delta, reason="", factors=None) -> float`
- `evaluate_agent_state(agent_id, state) -> TrustScore` — derives a score from
  state factors (e.g. penalizes `policy_violations`). It deliberately ignores any
  agent-self-reported `trust_score` to prevent privilege escalation.
- `is_trusted(agent_id, threshold=0.6) -> bool`
- `get_trust_history(agent_id) -> list[TrustScore]`

### PolicyEnforcer

`PolicyEnforcer(max_violations=1000, fail_closed=True, strict_lookups=False)`

Evaluates declarative rules written in a safe, restricted expression language
against messages and state. See [Policy Enforcement](policy.md).

`fail_closed` decides what a rule that **cannot be evaluated** at run time
means: a violation (`True`, the default since 0.5.0) or no violation (`False`).
`strict_lookups=True` makes looking up a key that is not there such an error;
by default the lookup gives `None`.

`revision` is an integer that goes up whenever the rules or a setting change.
The bindings compare it to decide whether text already screened clean must be
judged again; `Firewall` and `AdversarialDefense` carry the same attribute.

Key methods:

- `add_rule(name, description, condition, action="warn", severity="medium")` —
  raises `ValueError` if `condition` exceeds 1024 chars, or could never be
  evaluated (a function call, attribute access, an unsupported operator, or a
  name other than `state` / `message` / `tool`); if `action` is not in
  `VALID_ACTIONS` or `severity` not in `VALID_SEVERITIES`; or if the action is
  `"require_approval"` and the condition does not name `tool`.
- `check_tool(tool, state=None) -> list[str]` — evaluate the **tool-scoped**
  rules (conditions naming `tool`) against `tool = {"name": ..., "arguments": ...}`
  and an optional `state`. Tool-scoped rules are skipped by `check_state` and
  `check_message`. `GovernanceGate.check_tool_call` calls this.
- `evaluate_rules(*, state=None, message=None, tool=None) -> dict[str, str]` —
  dry-run every rule against an example; `"violation"`, `"pass"` or `"error"`
  per rule, with no side effects.
- `get_rule_stats() -> dict[str, dict[str, int]]` — per-rule counts of
  `violation` / `pass` / `error` / `unresolved` outcomes.
- `vacuous_rules() -> list[str]` — rules that have been evaluated and have never
  once seen the data they read.
- `remove_rule(name) -> bool`, `get_rule(name) -> PolicyRule | None`,
  `list_rules() -> list[PolicyRule]`
- `register_handler(action, handler)` — raises `ValueError` for an action not in
  `VALID_ACTIONS`.
- `check_message(message) -> list[str]` (context var: `message`)
- `check_state(state) -> list[str]` (context var: `state`)
- `get_violations(severity=None, limit=None) -> list[dict]`

Module constants in `adapt_agent.core.policy`:
`VALID_ACTIONS = {"warn", "block", "modify", "require_approval"}` and
`VALID_SEVERITIES = {"low", "medium", "high", "critical"}` (frozensets).

### GovernanceGate

`GovernanceGate(*, firewall=None, defense=None, policy_enforcer=None, block_on_violation=True, agent_id="agent", tool_policy=None, max_payload_chars=4_000_000, max_scan_seconds=30.0, trusted_roles=())`

From `adapt_agent.core` (also re-exported by `adapt_agent` and
`adapt_agent.integrations`). The one implementation of the security controls
that every adapter and native
binding runs. See [Native framework bindings](integrations.md#the-common-model).

- `scan_input(payload) -> list[str]`, `scan_output(payload) -> list[str]` —
  threats found; never raise.
- `review_input(payload, *, state=None) -> list[str]`,
  `review_output(payload) -> list[str]` — the same, raising
  `SecurityBlockedError` when blocking.
- `policy_violations(state) -> list[str]` — the blocking rules `state` violates.
- `check_tool_call(tool_name, arguments=None, *, state=None) -> ToolDecision` —
  tool policy, then firewall + defense over the arguments, then tool-scoped
  policy rules. Never raises.
- `check_tool_result(tool_name, result, *, state=None) -> ToolDecision` — the
  result screened as input (the indirect-injection seam); `"allow"` or
  `"block"` only. Never raises.
- `review_tool_call(...)`, `review_tool_result(...)` — the same, raising
  `SecurityBlockedError` on a block (an `"ask"` is returned).
- `areview_input(payload, *, state=None)`, `areview_output(payload)`,
  `acheck_tool_call(tool_name, arguments=None, *, state=None)`,
  `acheck_tool_result(tool_name, result, *, state=None)` — async twins of the
  four above, with the same results and exceptions. They run the gate in a
  worker thread, so a large payload or a slow classifier does not stall the
  event loop. Policy rules, custom filters and `state=` callables therefore
  run off the loop and must be thread-safe.

`max_scan_seconds` (default 30; `None` for no limit) bounds the time one
payload's scan may take. `trusted_roles` names message roles whose text the
adversarial defense does not analyse when screening input, typically
`("system", "developer")`: the application's own instructions, which a phrase
matcher would otherwise flag on every request. The firewall still screens
them. It is empty by default; set it only when the application, not the
caller, writes those messages.

`max_payload_chars` bounds the distinct text of one payload: over it, nothing is
scanned and the threat is `"payload_too_large"` (`None` disables the bound). A
payload the walk cannot read in full — too deep, too many objects, or holding a
one-shot stream — yields `"unscannable"`. Both are blocking threats like any
other. Constants: `DEFAULT_MAX_PAYLOAD_CHARS`, `DEFAULT_MAX_SCAN_SECONDS`, the
threat labels `UNSCANNABLE`, `PAYLOAD_TOO_LARGE`, `SCAN_TIMEOUT`,
`POLICY_ERROR` and `INVALID_TOOL_NAME`, and the actions `ALLOW`, `BLOCK`, `ASK`
(`adapt_agent.core.governance`).

### ToolDecision

`ToolDecision(action, tool_name, threats=(), report_only=False, agent_id="")`
(frozen dataclass, from `adapt_agent.core`)

- `action` — `"allow"`, `"block"` or `"ask"` (pause for a human).
- `threats` — e.g. `"tool:denied:<name>"`, `"tool:not_allowed:<name>"`,
  `"tool:approval:<name>"`, `"tool:invalid_name"`, `"firewall"`,
  `"prompt_injection"`, `"policy:<rule>"`.
- `report_only` — the gate is report-only and would otherwise have blocked or
  asked; `action` is then `"allow"`.
- `.allowed`, `.blocked`, `.needs_approval`
- `.reason` — one line naming the tool and the threat labels, never the
  arguments or result; safe to show the model.
- `.resolve(*, approvals_supported) -> str` — the action to take; an `"ask"`
  becomes `"block"` when the framework cannot pause for approval.

### ToolPolicy

`ToolPolicy(*, allow=None, deny=(), require_approval=())` (from `adapt_agent.core`)

Shell-style glob lists over tool names, matched case-sensitively. Precedence:
deny, then allow-list (`None` = no restriction, `[]` = refuse every tool), then
approval. A bare string instead of a collection raises `TypeError`.
`verdict(tool_name) -> (action, threat_label | None)`.

### walk_texts / TextExtraction

`walk_texts(data, *, deep=False) -> TextExtraction` (`adapt_agent.core.governance`)

Collects every string reachable in a payload — mappings (keys too), sized
collections, `bytes` (decoded as UTF-8), the declared fields of dataclasses,
Pydantic, attrs and msgspec models, `__slots__`, `to_dict()`, and well-known
text attributes — walking each object once. On any other object it reads the
attributes that hold strings, bytes or built-in containers; `deep=True` follows
every attribute. Never raises and never consumes a
one-shot iterator. `TextExtraction(texts, incomplete)` reports what was missed:
`incomplete` holds `"depth"`, `"budget"`, `"stream"`, `"opaque"` or `"error"`,
and `.complete` is `True` when it is empty. `extract_texts(data)` returns the texts
alone.

### MemorySystem

`MemorySystem(short_term_capacity=100, long_term_capacity=10000)`

Bounded short-term and long-term key/value memory. Long-term eviction drops the
least-accessed item.

Key methods:

- `store_short_term(key, value, metadata=None)`
- `store_long_term(key, value, metadata=None, access_count=0)`
- `retrieve(key, from_long_term=False) -> Any | None`
- `search(query, from_long_term=False, limit=10) -> list[dict]` (substring match)
- `consolidate() -> int` — promotes frequently accessed short-term items
- `clear_short_term()`, `clear_long_term()`, `get_stats() -> dict`

### Middleware

`Middleware(fail_closed=False)`

Composable pre/post processing pipeline over `dict` payloads. Middleware are
sorted by `priority` (higher runs first). A middleware that raises is logged and
skipped (the pipeline continues); with `fail_closed=True` its exception is
re-raised and the call is aborted.

Key methods:

- `add_pre_middleware(middleware, name=None, priority=0)`
- `add_post_middleware(middleware, name=None, priority=0)`
- `remove_middleware(name) -> bool`
- `process_input(data) -> dict`, `process_output(data) -> dict`
- `wrap_function(func) -> Callable`
- `list_middleware() -> list[dict]`

---

## Security

### Firewall

`Firewall(max_content_length=None, max_events=1000, whitelist_mode=False, normalize=False)`

Input/output screening with a `search` blocklist, fail-closed custom filters, a
length cap that no allowed pattern can waive, a `fullmatch` allowlist, and
bounded events. Block-first by default; `whitelist_mode=True` lets a matching
allowed pattern skip the blocklist and filters; `normalize=True` also matches
patterns against a normalized view of the text. See
[Security Model](security.md).

Key methods:

- `add_blocked_pattern(pattern, flags=0)`, `add_allowed_pattern(pattern, flags=0)`
- `add_custom_filter(filter_func)` — `filter_func(content) -> bool` (True blocks)
- `check_input(content) -> bool`, `check_output(content) -> bool`
  (True = allowed)
- `check_message(message) -> bool`
- `sanitize(content, replacement="[REDACTED]") -> str`
- `dry_run(content) -> dict` — `{"allowed", "reason", "pattern"}`: the decision
  `check_input` would make, recording nothing.
- `get_pattern_hits() -> dict[str, int]` — how many times each blocked pattern
  has blocked content.
- `get_security_events(severity=None, limit=None) -> list[SecurityEvent]`
- `get_stats() -> dict`
- `revision` — an integer that goes up when a pattern, a filter or a setting
  changes (see [PolicyEnforcer](#policyenforcer)).

### TaintTracker

`TaintTracker(max_propagations=1000, max_tracked_items=1000, unknown_source_level=TaintLevel.CRITICAL)`

Tracks taint across data flow using the `TaintLevel` lattice, with bounded
sources, tainted-data map, and propagation history.

Key methods:

- `register_source(source_id, source_type, level=TaintLevel.MEDIUM, metadata=None) -> TaintSource`
- `mark_tainted(data_id, source_ids)`
- `is_tainted(data_id) -> bool`
- `get_taint_level(data_id) -> TaintLevel` (highest among sources)
- `get_taint_sources(data_id) -> list[TaintSource]`
- `propagate_taint(from_data_id, to_data_id, operation="unknown")`
- `sanitize(data_id)` — clears taint
- `reset()` — forget every source, taint record and saturation state
- `get_taint_flow(data_id) -> list[dict]`, `get_stats() -> dict`

### TaintLevel

`Enum` with members `UNTAINTED`, `LOW`, `MEDIUM`, `HIGH`, `CRITICAL` (string
values match the member names lowercased).

### TaintSource

`TaintSource(source_id, source_type, level, metadata=None)`

Value object describing a taint origin. Attributes: `source_id`, `source_type`,
`level` (a `TaintLevel`), `metadata`, `timestamp`.

---

## Adversarial / Evaluation / Observability / Optimization

### AdversarialDefense

`AdversarialDefense(max_attacks=1000, max_content_length=100_000, min_confidence="high", classifier=None, classifier_threshold=0.5, classifier_timeout=None)`

Detects prompt injection, jailbreaks, and custom patterns; bounds the attack
store and sanitizes recorded content against log poisoning. See
[Security Model](security.md).

- `min_confidence` — `"high"` (the default since 0.7.0) or `"low"`. Every
  finding is high or low confidence. At `"high"` a low-confidence finding is
  listed under `advisories` in the report and does not make the input unsafe;
  at `"low"` every finding is a threat, as before 0.7.0. See
  [confidence tiers](security.md#confidence-tiers).
- `adapt_agent.adversarial.llm_classifier(complete, *, prompt=..., chunk_chars=...)`
  wraps any plain or async prompt-to-reply callable as a `classifier`; it
  raises on a reply it cannot read, so the defense fails closed. See
  `docs/security.md`. `adapt_agent.adversarial.SCAN_TIMEOUT` is the threat
  label reported when `max_scan_seconds` runs out.
- `classifier` — your own model as a second opinion: a plain or async callable
  taking the text and returning a bool (`True` = attack) or a score in
  `[0, 1]`. It is asked only about
  input the rules did not block. A score at or above `classifier_threshold`
  is the threat `classifier`. It fails closed: an exception, a timeout
  (`classifier_timeout` seconds; `None` waits) or an answer that is not a
  bool or a finite number is the threat `classifier_error`. See
  [bring your own classifier](security.md#bring-your-own-classifier).
- `revision` — an integer that goes up when a pattern or a setting changes.

Key methods:

- `detect_prompt_injection(prompt, prompt_normalized=None) -> bool`
- `detect_jailbreak(prompt, prompt_normalized=None) -> bool`
- `detect_custom_pattern(prompt, prompt_normalized=None) -> bool`
- `detect_role_spoofing(prompt) -> bool` — forged role turns and tags
- `analyze_input(input_text) -> dict` (`is_safe`, `threats_detected`,
  `advisories`, `details`, ...); input over `max_content_length` is reported
  as `content_too_long`
- `await aanalyze_input(input_text) -> dict` — the same from async code. Use it
  with an async `classifier`: `analyze_input` reports `classifier_error`
  rather than block a running event loop.
- `add_attack_pattern(pattern)`
- `get_detected_attacks(attack_type=None, limit=None) -> list[dict]`

### AgentEvaluator

`AgentEvaluator(max_results=1000, store_payloads=True)`

Records scores from metric functions you register and aggregates them, in
process. To score an agent against a golden dataset, use `evaluate_agent`
(below) instead. See [Observability](observability.md#agentevaluator).

Key methods:

- `register_metric(name, metric_func)` — `metric_func(output, expected) -> float`
- `evaluate_response(agent_id, input_data, output_data, expected_output=None) -> dict`
- `compute_aggregate_metrics(agent_id=None) -> dict[str, float]`
- `get_evaluation_results(agent_id=None, limit=None) -> list[dict]`

### evaluate_agent and the eval toolkit

`evaluate_agent(agent, data, *, metrics=None, judge=None, judge_criteria=None, judge_rubric=None, primary_metric=None, input_adapter="auto", output_extractor="auto", input_key=None, expected_key=None, capture_output=True, max_results=10_000, failure_threshold=1.0, concurrency=1, conversation_input="messages", deps=None) -> EvaluationReport`

One-call golden-dataset evals for any supported framework agent (or callable):
loads the dataset, discovers the framework run method, adapts inputs
(LangGraph), unwraps framework-native outputs, and scores with deterministic
checks, the per-row `checks` dispatcher, and/or an LLM-as-judge. `deps` is for
a [harness](harness.md) agent or composition: it is given to every run and
never recorded; with any other agent it raises `TypeError`. See
[Running Evals](evals.md).

Companion utilities (importable from `adapt_agent.evaluation` and
`adapt_agent.optimization`):

- `extract_output_text(value)` — best-effort, dependency-free unwrapping of
  framework results (`AgentRunResult`, `AgentRunResponse`, LangGraph state,
  ADK events, `CrewOutput`, `RunResult`, message streams) to final text;
  unrecognised values pass through unchanged.
- `register_extractor(name, predicate, unwrap)` / `available_extractors()` —
  extend extraction for custom result types.
- `framework_runner(agent, *, input_adapter="auto", output_extractor=...)` —
  wrap any supported agent as a plain `input -> text` callable. An evaluation
  still reads the tool calls, tokens and cost from the agent's own result.
- `langgraph_inputs(value)` — the string → message-state input adapter.
- `adk_runner(target, *, app_name=..., user_id=..., message_factory=None, output_extractor=...)`
  — drive a Google ADK agent (or prebuilt `Runner`) synchronously with a fresh
  session per call.
- `openai_agents_runner(agent, *, runner=None, run_kwargs=None, output_extractor=...)`
  and `claude_agent_runner(options, *, query_fn=None, output_extractor=...)` —
  the same for an OpenAI Agents SDK `Agent` and for Claude Agent SDK options.
- `GoldenDataset` and `Example(inputs, expected=None, metadata={})` — the
  dataset and its rows, also exported from `adapt_agent`. Load one with
  `from_list`, `from_json`, `from_jsonl` or `from_csv`.
- `checks(*, default="exact_match", judge=None, aggregate="min")` — the per-row
  check dispatcher metric (rows declare `{"check": ...}` in metadata).
- `EvaluationHarness(metrics, ..., output_extractor=None, timeout=None, max_hung_calls=8)`
  — the underlying measurement engine; see
  [Optimization & Evaluation](optimization.md). `timeout` bounds one call to
  the agent in seconds. A synchronous call that overruns cannot be killed,
  only abandoned on its thread; once `max_hung_calls` abandoned calls are
  still running the evaluation stops with `HungAgentError`. `cache=True` is
  deprecated: it has never cached anything, warns with a `DeprecationWarning`
  and will be removed rather than implemented, because the harness cannot see
  when the agent behind its callable was reconfigured
  ([why](optimization.md#evaluation-reports)). Cache the judge's verdicts
  with `LLMJudge(cache=...)` instead.
- `EvaluationReport.n_not_applicable` — `{metric: rows}` for rows a metric
  declared itself not applicable to by raising `MetricNotApplicable` (the
  reference metrics do so for a row with no `expected`). Those rows are
  outside that metric's mean rather than zeros in it. Raise it from a custom
  metric for the same effect; it subclasses `ValueError`.
- `EvaluationReport.unmeasured_metrics` — the metrics that failed on every answer
  they were given. Their aggregate is an error default, not a score, so
  `adapt evaluate` exits with 4 and an optimiser refuses a constraint on one.

### Judges: sampling, caching and calibration

`LLMJudge(complete, *, rubric=..., pass_threshold=0.6, scale=10, max_failures=8, on_error=0.0, adversarial=False, score_is_normalized=False, retry=None, samples=1, cache=None)`

- `samples` — grade each output this many times and report the mean. Costs
  `samples` calls per row.
- `cache` — reuse verdicts instead of paying for them again: `True` for an
  in-memory cache, a path for one kept on disk, or a `VerdictCache`. Error
  verdicts are never cached. A judge given as a function needs a name for a cache
  on disk (`CallableProvider(function, model="my-judge-1")`), else `ValueError`.
- `VerdictCache(path=None)` — the cache itself, to share between judges.
  `path` is a JSON Lines file, appended to and safe to delete; `None` keeps
  it in memory. Thread-safe; `hits` and `misses` count lookups.
- `calibrate_judge(judge, rows, *, threshold=None, criteria=None) -> JudgeCalibration`
  — grade human-labelled rows (`input`, `output`, and `label` and/or
  `human_score`) and report the agreement. `threshold` defaults to the judge's
  `pass_threshold`.
  `calibrate_judge_from_file(judge, path, *, threshold=None, criteria=None)`
  (from `adapt_agent.optimization.calibration`) reads the rows from a
  `.jsonl`, `.json` or `.csv` file; it is what
  [`adapt calibrate`](cli.md#adapt-agent-calibrate) runs.
- `JudgeCalibration` — `n`, `threshold`, `accuracy`, `cohen_kappa`,
  `precision`, `recall`, the confusion counts `true_positive`,
  `false_positive`, `true_negative`, `false_negative`, `correlation` and
  `mean_abs_error` (rows with a `human_score`), `n_errors` (rows the judge
  could not grade), `disagreements`, and `to_dict()`.

See [Running Evals](evals.md).

### Trajectory metrics

`adapt_agent.optimization.trajectory` (also importable from
`adapt_agent.evaluation`) scores what an agent *did*: the tool calls it made, in
order, with their arguments. See [Running Evals](evals.md#trajectory-tool-call-evals).

- Metric factories: `tool_called(name=None, *, min_times=1)`,
  `tool_call_args_match(expected_tools=None, *, check="exact_match")`,
  `tool_sequence(expected_tools=None, *, mode="in_order", check_args=False, check="exact_match")`,
  `no_forbidden_tools(forbidden=None)`,
  `tool_call_budget(max_calls=None, *, max_steps=None)`. Expectations come from
  the factory arguments or the row (`expected_tools`, `forbidden_tools`,
  `max_tool_calls`, `max_steps`); a row declaring none is an error for that row,
  never a silent pass. So is a result that
  [does not say which tools were called](evals.md#trajectory-tool-call-evals).
- `tools_offered(expected_tools=None)` scores what the model *could* have
  called: the share of the expected tools a harness run offered it. It does not
  apply (`MetricNotApplicable`) to a row that expects no tools, or to a result
  that is not a harness run's.
- `extract_trajectory(value) -> Trajectory` — recover the calls from a
  framework-native result; `Trajectory(tool_calls, steps)`,
  `ToolCall(name, arguments, result, id, type)`. `type` is the framework's word for
  a call that [the model's provider ran](evals.md#trajectory-tool-call-evals), such
  as `web_search_call`.

### Reporting: exporting and comparing runs

`adapt_agent.optimization.reporting` (also importable from
`adapt_agent.evaluation`) — what `adapt evaluate --output`, `--junit` and
`--baseline` are built on. See [Running Evals](evals.md#exporting-results-and-comparing-runs).

- `results_document(report, *, max_field_chars=4000, metadata=None) -> dict`,
  `to_json(report, path=None, ...) -> str` — the full run as JSON.
- `to_junit(report, path=None, *, thresholds=None, ...) -> str` — JUnit XML, one
  test case per row × metric.
- `load_results(path) -> dict`;
  `compare_runs(current, baseline, *, tolerance=0.0, row_tolerance=None, fail_on_missing=False, alpha=None) -> RunComparison`
  — per-metric deltas and the rows that regressed or improved. With `alpha=0.05`
  only a drop that chance does not explain is a regression, and `p_values` has the
  paired test's result for each metric.
  `RunComparison.missing_rows` and `missing_metrics` list what the baseline
  scored and the current run did not; with `fail_on_missing=True` either makes
  `has_regression` true.

### AgentObserver

`AgentObserver(max_logs=1000, max_traces=1000, max_metrics=1000, max_events_per_trace=1000, max_metric_names=1000, *, max_text_length=10000, max_error_length=200, redactor=None, otel=False, record_error_messages=False)`

Records traces, events, logs, metrics, refusals, tool verdicts and model calls with bounded
storage and log-poisoning defenses. `otel=True` (or a `Tracer`, or an
`OTelBridge`) mirrors them into OpenTelemetry spans; it needs the `otel` extra.
See [Observability](observability.md#agentobserver).

Key methods:

- `start_trace(trace_id, agent_id, operation, metadata=None, *, parent_id=None) -> dict`
- `end_trace(trace_id, status="completed", result=None, *, threats=None, error=None, report_only=False)`
- `record_refusal(agent_id, operation, threats=None, *, stage="input", reason=None, error=None, report_only=False, parent_id=None, metadata=None) -> dict`
  — a request refused before any trace was opened; read them back with
  `get_refusals(agent_id=None, limit=None)`.
- `tool_span(agent_id, tool_name, *, parent_id=None, tool_call_id=None, metadata=None)`
  — context manager timing one tool call; `span.record(decision, phase)`.
- `record_tool_decision(agent_id, decision, *, phase="call", parent_id=None, tool_call_id=None, metadata=None) -> dict`
  — one `ToolDecision` as a zero-length tool span; read them back with
  `get_tool_decisions(agent_id=None, tool_name=None, limit=None)`.
- `chat_span(agent_id, model, *, provider=None, operation="chat", parent_id=None, purpose=None, metadata=None)`
  — context manager timing one model call; `span.record(response)`; read them
  back with `get_model_calls(agent_id=None, limit=None)`.
- `log_event(trace_id, event_type, description, metadata=None)`
- `log(level, message, agent_id=None, metadata=None)`
- `record_metric(metric_name, value)` — rejects NaN and infinity
- `get_traces(agent_id=None, status=None, limit=None) -> list[dict]`
- `get_logs(level=None, agent_id=None, limit=None) -> list[dict]`
- `get_metric_stats(metric_name) -> dict[str, float]`, `get_stats() -> dict[str, int]`

Getters return snapshots: mutating them does not change what is stored.

### OptimizableAgent

`OptimizableAgent(runner, *, parameters=None, components=None, name="agent", exclude=None, replace=False)`
is what the optimizers tune: a way to run the agent and the
`Parameter(name, kind, value=None, candidates=None, bounds=None, ...)` objects
bound to it, each of a `ParameterKind` (`PROMPT`, `FEW_SHOT`, `MODEL`,
`HYPERPARAM`, `ROUTING`, `TOOL`, `SKILL`). Build one with `from_agent`,
`from_components` or `from_callable`. All three names are exported from
`adapt_agent` and `adapt_agent.optimization`. See
[Wrapping any architecture](optimization.md#wrapping-any-architecture).

### AgentWorkflow

`AgentWorkflow(components, *, runners=None, trace=False)` composes named SDK
agents, Python callables, existing `OptimizableAgent` objects and
[harness](harness.md) agents or compositions into one optimisation target. It is
exported from `adapt_agent` and
`adapt_agent.optimization`.

```python
from adapt_agent import AgentWorkflow

team = AgentWorkflow({"reader": reader, "writer": writer})
target = team.sequence("reader", "writer")  # an OptimizableAgent
```

- `components` — `{name: component}`. Each component's tunable parameters are
  discovered and keep their live bindings, under the step's name.
- `runners` — `{name: callable}` to override how a step is called: adapt its
  input, keep its native output or open a fresh session per call. By default
  an SDK step is driven through `framework_runner` and returns final text, and
  a callable is called as it is.
- `trace` — return `{"answer", "stages", "final_component"}` (plus `steps` when
  a component runs more than once) instead of the bare answer, for
  `ComponentOptimizer` and for checks on intermediate outputs.

Each method returns an `OptimizableAgent`:

- `sequence(*names)` — each step's output is the next step's input.
- `fan_out(*names, join=...)` — runs the branches in parallel on copies of the
  input. `join` is a callable or a step name, and receives
  `{branch: output}` in the order given.
- `group_chat(*speakers, max_turns, until=None)` — speakers take turns on a
  fresh text transcript until `until(speaker, reply)` is true or `max_turns`
  is reached. The last reply is the answer.
- `graph(start, route, *, max_steps=32)` — `route(node, output)` names the next
  node, or returns `None` to finish. Cycles are allowed. Routing to an unknown
  node raises `ValueError`, and running past `max_steps` raises `RuntimeError`.

See [Composing a workflow](optimization.md#composing-a-workflow).

### Optimizers

`GridSearchOptimizer`, `RandomSearchOptimizer`, `CoordinateAscentOptimizer`,
`ComponentOptimizer`, `BootstrapFewShotOptimizer`, `EvolutionaryOptimizer`,
`PipelineOptimizer` and `make_default_optimizer(harness, ...)`. See
[Optimization & Evaluation](optimization.md).

`ComponentOptimizer` is coordinate ascent that tries first the parameters of
the workflow components most often blamed for failed training rows. It takes
two options of its own: `attribute(row, example)`, which names the component(s)
responsible for a failed row (by default, the first step whose output differs
from `example.metadata["stages"]`, or else the step that produced the final
answer), and `max_pair_trials=0`, the number of
trials that may change two parameters together. `diagnose(report, dataset)`
returns the per-component failure counts. See
[Choosing which component to tune](optimization.md#choosing-which-component-to-tune).

Shared constructor options (keyword-only): `max_evals=50`, `seed=0`,
`min_improvement=1e-3`, `judge=None`, `suggest_tools=False`,
`cache_evaluations=True`, `verbose=False`, and:

- `validation_gate=True` — with a held-out set (`val_dataset`, or the automatic
  split), apply the winner only if it shows a **gain** over the untuned agent
  there.
- `alpha=0.05` — significance level of the paired sign-flip test every
  acceptance rests on.
- `repeats=None`, `detect_nondeterminism=True` — measure a non-deterministic
  target several times per comparison (`DEFAULT_NONDETERMINISTIC_REPEATS = 3`
  once noise is detected).
- `holdout_fraction=0.25`, `min_holdout_rows=10`, `holdout_mde=0.1` — the
  automatic held-out split. It is taken only when it could confirm a gain of
  `holdout_mde` (`None` leaves only the row minimum).
- `allow_small_sample=True` — decide comparisons too small to be significant on
  the point estimate (reported `significant=False`); `False` accepts nothing
  unproven.
- `correct_multiple_comparisons=True` — on the training basis, correct the
  p-value for the number of candidates compared, whether or not the target is
  deterministic.
- `allow_empty_search=False` — `True` returns the baseline when there is
  nothing to tune, instead of raising `NoTunableParametersError`.
- `on_trial=None` — called with each `Trial` as it is recorded.
- `proposer_judge=None` — a separate judge for critique and prompt rewriting, so
  the model that writes a candidate is not the one that scores it.
- `verify="holdout"`, `cv_folds=5` — how the final verdict is reached.
  `"holdout"` uses held-out rows when there are any. `"cv"` cross-validates,
  for a set too small to give up a hold-out: the search is repeated on all but
  one part of the data and its winner scored on the part it never saw, for
  every part. It costs `cv_folds + 1` searches and needs two rows per fold; an
  explicit `val_dataset` takes precedence.
- `constraints=None` — guardrails a candidate must keep to be accepted,
  `{measure: (op, limit)}` with `op` `"<="` or `">="`. `measure` is
  `"latency"` (mean seconds per row), `"latency_p95"`, `"cost"` or `"tokens"`
  (the agent's own spend per pass), `"judge_cost"` or `"judge_tokens"` (what
  the scoring judge spent grading that pass), `"total_cost"` or
  `"total_tokens"` (both together), a metric's name or a usage key. `limit`
  is relative to the baseline, so `{"latency_p95": ("<=", 1.2)}` allows 20%
  slower; a third element `"absolute"` makes it a plain bound. A trial that
  breaks one records `Trial.constraint_violations` and is never accepted.
  What proposers spend is a cost of the run, not of a candidate: it counts
  against the run limits below, not against a constraint. See
  [guardrails](optimization.md#guardrails-constraints-relative-to-the-baseline).
- `objective="score"`, `margin=0.02` — `"cost"` searches for a cheaper
  configuration instead: one whose runs cost less, and whose score a paired
  test shows is not worse than the untuned agent's by more than `margin`. That
  takes at least 149 rows at the default margin, and 29 at `margin=0.1`. Needs
  a known cost for every run (`ValueError` otherwise), and fills in
  `OptimizationResult.baseline_cost`, `best_cost`, `cost_p_value`,
  `validation_baseline_cost` and `validation_cost`. See
  [optimising for cost](optimization.md#optimising-for-cost).
- `agent_factory=None`, `candidate_workers=4` — a callable returning a fresh,
  independent copy of the agent. With it, grid search, random search,
  coordinate ascent and the evolutionary strategy measure candidates side by
  side, each on its own copy; the trials and the verdict are identical to a
  serial run, and the same seed gives the same trials with or without
  workers. Proposing stays serial, and nothing is parallel on a
  non-deterministic target or with `cache_evaluations=False`. See
  [evaluating candidates in parallel](optimization.md#evaluating-candidates-in-parallel).
- `max_agent_calls`, `max_seconds`, `max_tokens`, `max_cost` (all `None`) — run
  limits. `max_tokens` and `max_cost` count three spenders: the agent, the
  scoring judge, and the proposers' judge calls (critiques, prompt rewrites,
  tool suggestions). Each counts only what is reported; an agent or judge
  that reports no usage is not limited by them. `max_cost` counts the
  `cost_usd` a framework reports itself, and otherwise needs a price for the
  model, given with `set_model_prices`. See
  [budgets](optimization.md#budgets).
- `checkpoint_path=None`, `checkpoint_tag=None` — append every measurement to
  a JSON Lines file and read it back on a re-run. A file written for other
  rows, metrics, parameters or another `checkpoint_tag` raises
  `CheckpointMismatchError` before anything is evaluated.

`validation_tolerance` is no longer used; passing it emits a `FutureWarning`.

`optimize(agent, dataset, *, val_dataset=None, ...) -> OptimizationResult`

`await aoptimize(agent, dataset, *, val_dataset=None, ...) -> OptimizationResult`
— the same call for code that lives in an event loop. It runs `optimize()` on
a worker thread so the loop stays free; nothing about the search becomes
concurrent. A cancellation stops the run at the next row boundary (rows in
flight finish), puts the agent back to the configuration it arrived with, and
only then raises `asyncio.CancelledError`. A second `aoptimize()` on an
instance that is running raises `RuntimeError`. See
[from async code](optimization.md#from-async-code-aoptimize).

`optimizer.partial_result` — the `OptimizationResult` of the last interrupted
run (`optimize()` or `aoptimize()`): the history so far, with the best
configuration found in `rejected_config`. The exception carries the same
object as `exc.partial_result`, but under asyncio the exception that reaches
you is often a different one (`asyncio.wait_for` raises `TimeoutError`), so
read it here. `None` again once a run finishes.

`OptimizationResult` reports the verdict's evidence: `significant`, `delta`,
`p_value`, `ci_low`, `ci_high`, `n_rows`, `repeats`, `alpha`,
`significance_basis`, `nondeterministic`, `untuned_parameters`, and the
validation-gate fields `validation_baseline_score`, `validation_rejected`,
`rejected_config`, `rejected_reason`. `improved` is `True` only for a
significant gain. See [Optimization](optimization.md#what-improved-means).

- `verified` — `True` when the gain was confirmed on rows the search never saw.
- `headline_improvement` — the gain to quote: the held-out one when there was a
  held-out check, otherwise the training one.
- `inconclusive` — a held-out gain was seen but could not be confirmed.
- `n_comparisons` — how many candidates the p-value was corrected for (`1` on
  held-out rows). `alpha_corrected` — the significance level the verdict used.
- `interrupted` — on a partial result, the class name of the exception that
  stopped the run.

- `min_detectable_effect` — the smallest mean gain the final check could have
  confirmed on its rows, for a single candidate chosen in advance.
- `min_detectable_effect_adjusted` — the same floor for what the check
  actually tested: the best of `n_comparisons` candidates, on the rows that
  picked it. Equal to `min_detectable_effect` on a held-out basis or with one
  candidate; larger on the training basis, the more candidates were compared.
  `None` when no gain could have been confirmed beside that many. Both are
  floors, not power
  ([what the check could have confirmed](optimization.md#what-the-check-could-have-confirmed)).
- `agent_calls`, `usage` — what the run spent: calls to the agent (retries
  included) and the summed usage where it was reported. `usage` keeps the
  three spenders apart: the agent's `input_tokens`, `output_tokens` (or
  `total_tokens`) and `cost_usd`; the scoring judge's `judge_input_tokens`,
  `judge_output_tokens` and `judge_cost_usd`; the proposers'
  `proposer_input_tokens`, `proposer_output_tokens`, `proposer_cost_usd` and
  `proposer_calls`. A proposer judge that is a bare callable reports nothing
  and is counted as `proposer_calls` only.
- `budget_exhausted` — which run limit stopped the search, if one did.
- `significance_basis` — where the verdict was measured: `"training"`,
  `"held_out"` (a `val_dataset`), `"held_out_auto"` (the automatic split) or
  `"held_out_cv"` (cross-validation; `cv_folds` and `cv_agreement` say how).
- `baseline_rows`, `baseline_errors`, `baseline_transient_errors`,
  `baseline_first_error` — how the baseline pass went: rows run, rows on which
  the agent raised (scored 0), rows dropped as transient provider failures,
  and the first error message. `baseline_failed` is `True` when every baseline
  row errored, so no score exists to improve on.
- `restore_failed` — `True` when a run that stopped early could not put the
  agent back as it was. Rebuild the agent rather than carry on with it.

Training configs (`adapt_agent.optimization.config`):
`validate_training_config(config)` runs every check that needs no import of
user code, no file and no network, and raises `TrainingConfigError`;
`parse_training_config` calls it, and so does `adapt train --check`.
`parse_constraint_specs(raw)` turns a config's `constraints` mapping
(`"<= 1.2"`, `["<=", 1.2]` or `[">=", 0.95, "absolute"]`) into the mapping the
optimizers take.

Proposers (`adapt_agent.optimization.proposers`): a custom `Proposer` receives
a `ProposalContext`. Reach its judge through `ctx.metered(ctx.judge)` — as the
built-in proposers do — so that what the call spends is added to
`result.usage` under `proposer_*` and counted by `max_tokens` / `max_cost`.
`metered()` returns the judge itself when there is none or when no optimizer
is metering the context (`ctx.judge_meter` is `None`); a call made once a run
budget is spent raises `BudgetExhaustedError`, which ends the search, so let
it propagate.

### Significance testing

`adapt_agent.optimization.significance` — the paired test behind every
acceptance. `compare_rows(incumbent, challenger, *, alpha=0.05, min_effect=0.0, exclude=(), repeats=1, interval=False, seed=0) -> PairedComparison`
compares per-row scores with an exact sign-flip test (a seeded Monte Carlo or a
normal approximation takes over for long runs of continuous deltas).
`PairedComparison` carries `delta`, `p_value`, `n_rows`, `n_better`, `n_worse`,
`ci_low`, `ci_high`; `min_rows_for_significance(alpha)` is the smallest row
count that could ever be significant (5 at `alpha=0.05`). `PairedComparison`
and `compare_rows` are also importable from `adapt_agent.optimization`.

`selection_adjusted_min_detectable_effect(family, n_rows, alpha, *, seed=0) -> float | None`
is the smallest clean gain (`k` rows fixed, none broken, returned as
`k / n_rows`) whose selection-adjusted p-value could have reached `alpha`
beside the candidates in `family`: the per-row deltas against the baseline of
every candidate the search compared, each of length `n_rows`. It is never
below `min_detectable_effect(n_rows, alpha)`, and `None` when no gain on those
rows could have been confirmed at all. It is what
`OptimizationResult.min_detectable_effect_adjusted` reports.

### Model providers

`get_provider(name, **kwargs) -> ModelProvider` (from `adapt_agent`, or
`adapt_agent.optimization.providers`). `DEFAULT_MODELS` maps each provider name
to the model used when none is given (`"anthropic": "claude-opus-5-5"`, ...).
Azure OpenAI, Groq, Together, OpenRouter, Ollama and Hugging Face have no
default and raise without `model=`. `openai_responses` (the OpenAI Responses
API) uses the same default as `openai`. A
`ModelProvider(model, *, temperature=0.0, max_tokens=None, system=None, timeout=None, requests_per_minute=None, tokens_per_minute=None, rate_limiter=None)` offers:

- `complete(prompt, **overrides) -> str`, and `acomplete(...)`, its async twin.
- `complete_json(prompt, schema, **overrides) -> str` — output constrained to a
  JSON schema; raises `StructuredOutputUnsupported` (a `NotImplementedError`)
  before any request when the provider or its SDK cannot do it.
- `respond(messages, *, tools=(), system=None, **settings) -> ModelResponse`,
  and `arespond(...)`, its async twin — one turn of a conversation with tool
  calling, which is what drives the [harness](harness.md). The message types are
  in `adapt_agent.core.messages`. `supports_tools` says whether a provider has
  it; one without raises `ToolCallingUnsupported` (a `NotImplementedError`).
- `tunable_settings() -> list[SettingSpec]` — the request settings an optimizer
  may search for this provider's model.
- `last_usage` / `usage` — `TokenUsage(input_tokens, output_tokens, calls, cost_usd)`
  for the latest call and the running total; `cost_usd` is `None` without a price.

A call that succeeded but produced no usable answer raises a
`ProviderResponseError` (attributes `kind`, `provider`, `model`, `stop_reason`,
`partial_text`, `usage`) subclass: `TruncatedResponseError`, `RefusedResponseError` or
`EmptyResponseError`. Messages never quote the model's text. `usage` is the
call's `TokenUsage` when the provider reported it before `respond` rejected the
answer: the call was billed, and a harness run's budget counts it.

Rate limits and prices:

- `requests_per_minute`, `tokens_per_minute` — stay under the provider's limit
  by waiting before a call instead of retrying a 429. `None` means no limit.
- `RateLimiter(requests_per_minute=None, tokens_per_minute=None)` — the limiter
  itself. Pass one as `rate_limiter=` to several providers that draw on the
  same account limit; it cannot be combined with the two options above.
- `set_model_prices(prices, *, replace=False)` — tell the library what you pay,
  in USD per million tokens: `{"model": (input, output)}` or
  `{"model": {"input": ..., "output": ...}}`, with `"*"` for any model not
  listed. No price list is shipped. Once set, `cost_usd` appears wherever
  tokens do, and an optimizer's `max_cost` has something to count.
- `usage_cost(model, usage, prices=None) -> float | None` — the cost of one
  usage record, or `None` for a model with no price (never zero).

Both are importable from `adapt_agent.optimization`. See
[latency, tokens and cost](evals.md#latency-tokens-and-cost).

### AgentOptimizer

`AgentOptimizer(max_metrics=1000, max_suggestions=1000)`

Records performance samples and suggests where to look (slow execution, high
token usage). It is a runtime hint collector: it does not change the agent. The
classes that search prompts, models and parameters are the
[optimizers](#optimizers). See [Observability](observability.md#agentoptimizer).

Key methods:

- `analyze_performance(agent_id, execution_time, token_usage=None, success=True) -> dict`
- `suggest_optimizations(agent_id) -> list[dict]`

---

## Agent harness (experimental)

`adapt_agent.harness` is outside the recorded public API while it settles, so
any release may change it. The [harness guide](harness.md) documents all of it;
this is an index of the names it exports.

| Names | For | Guide |
| --- | --- | --- |
| `Agent`, `RunResult`, `GateVerdict` | The agent, and what a run returns. | [Quick start](harness.md#quick-start), [the result](harness.md#the-result) |
| `tool`, `Tool`, `ToolDefinitionError` | Turning a function into a tool. | [Tools](harness.md#tools) |
| `PendingCall` | A call that has not run: one a paused run waits on, or one a dry run would have made. | [Dry runs](harness.md#dry-runs), [pausing and resuming](harness.md#pausing-and-resuming) |
| `RunContext` | Dependencies and state a tool may read and the model never sees. | [Run context](harness.md#dependencies-and-the-run-context) |
| `Hooks`, `HookContext`, `ModelRequest` | Your own code at fixed points in a run. | [Hooks](harness.md#hooks) |
| `Approver`, `DEFER`, `Checkpoint` | Approving a call, or pausing the run until a person decides. | [Approvals](harness.md#approvals), [pausing and resuming](harness.md#pausing-and-resuming) |
| `Budget` | A limit on a run's tokens or cost. | [Budgets](harness.md#budgets), [the other limits](harness.md#stop-reasons-and-limits) |
| `Router`, `Route`, `Ask`, `RoutingDecision` | Lighter models for easy runs, questions about tool calls, and what was decided. | [Fast and slow thinking](harness.md#fast-and-slow-thinking) |
| `SystemOne`, `DecisionModel`, `Decision`, `YesNo`, `Choice`, `Score`, `YesNoAnswer`, `ChoiceAnswer`, `ScoreAnswer`, `ScriptedDecisions` | The model that decides, its questions and answers, and a scripted one for tests. | [Fast and slow thinking](harness.md#fast-and-slow-thinking) |
| `RetryOutput` | Sending a typed answer back to be corrected. | [Typed output](harness.md#typed-output) |
| `Event`, `TextEvent`, `TextWithheld`, `ToolStarted`, `ToolFinished`, `Summarized`, `RunFinished` | What a streamed run yields. | [Streaming](harness.md#streaming) |
| `Session`, `SessionBusyError`, `SessionSaveError` | A conversation carried from run to run. | [Sessions](harness.md#sessions) |
| `Store`, `MemoryStore`, `FileStore`, `SQLiteStore` | Where sessions, checkpoints and notes are kept. | [Sessions in a store](harness.md#sessions-in-a-store) |
| `Summarize`, `Summary`, `ServerCompaction`, `ClearToolResults` | Keeping a long conversation inside the context window. | [Context management](harness.md#context-management) |
| `Memory`, `ContextProvider` | Notes that outlast a run, and other text and tools added to one. | [Memory](harness.md#memory-and-context-providers) |
| `MCPServer`, `MCPServerError` | Tools from an MCP server. | [MCP tools](harness.md#mcp-tools) |
| `DotFetchTools`, `DotFetchSkills`, `DotFetchError` | The tools and skills of a dotfetch registry that fit each run's input. | [Tools from dotfetch](harness.md#tools-from-dotfetch) |
| `Retrieval`, `Offered` | What such a source chose for a run (`RunResult.retrieval`). | [Tools from dotfetch](harness.md#tools-from-dotfetch) |
| `CodeInterpreter`, `CodeInterpreterError` | A tool that runs the model's Python in a sandbox, with the gate on every call it makes. | [Code interpreter](harness.md#code-interpreter) |
| `AgentTool` | What `agent.as_tool()` returns: an agent as another agent's tool. | [Sub-agents](harness.md#sub-agents) |
| `sequence`, `parallel`, `handoff`, `Composition`, `CompositionResult`, `CompositionCheckpoint` | Several agents run as one. `loop` is in `adapt_agent.harness.composition`. | [Composition](harness.md#composition) |
| `RunLog` | A JSONL record of each run. | [Run logs](harness.md#run-logs) |
| `TuningReport` | What `agent.optimize()` returns. | [Tuning in one call](harness.md#tuning-in-one-call) |
| `Reward`, `Grade`, `check_reward`, `RewardCheckError` | Scoring a run by what it did, and testing that score. | [Tasks, worlds and rewards](training.md#tasks-worlds-and-rewards) |
| `collect`, `acollect`, `Collected`, `Group`, `ScoredRun` | Running each task several times and scoring the runs. | [Collect the runs](training.md#collect-the-runs) |
| `compare`, `Comparison` | Whether a trained agent beats the others on tasks it has not seen. | [Was it worth it?](training.md#was-it-worth-it) |
| `SampledPolicy`, `Sample`, `Rollout`, `Segment`, `SampledCall` | A model that works in tokens, and the record of a run on one. `adapt_agent.harness.tinker` has the one for Tinker. | [The record of a run](training.md#the-record-of-a-run), [Sample many runs at once](training.md#sample-many-runs-at-once), [Train on Tinker](training.md#train-on-tinker) |
| `ScriptedPolicy` | A scripted model that leaves such a record, for tests. | [The record of a run](training.md#the-record-of-a-run) |
| `ScriptedProvider` | A scripted model, for tests and examples. `reply` and `tool_calls` are in `adapt_agent.harness.testing`. | [Testing](harness.md#testing-with-a-scripted-model) |
| `Message`, `ModelResponse`, `ToolSpec`, `WITHHELD` | The conversation as the harness holds it, and the placeholder for text the gate withheld. | [Streaming](harness.md#streaming) |

## Patches & Adapters

### PatchManager

`PatchManager()`

Registers and applies framework patches, tracking which have been applied
**per target** (idempotent re-apply to the same target; a raising patch returns
`False`). A patch registered with a `version_requirement` is applied only when
the `version` passed to `apply_patch` satisfies it.

Key methods:

- `register_patch(patch_id, framework, description, patch_func, version_requirement=None)`
- `apply_patch(patch_id, target, version=None) -> bool`
- `list_patches(framework=None) -> list[dict]`
- `is_applied(patch_id, target=None) -> bool`

### BaseAdapter

`BaseAdapter(config=None)` (abstract)

The contract all framework adapters implement. See
[Framework Adapters](adapters.md).

Abstract methods: `wrap_agent(agent) -> Agent`,
`extract_state(agent) -> AgentState`,
`inject_middleware(agent, middleware) -> Any`.
Concrete helpers: `validate_agent(agent) -> bool`,
`get_framework_name() -> str`.

All concrete adapters subclass `GovernedAdapter`, which implements the shared
governance pipeline. Its keyword-only constructor takes `firewall`, `defense`,
`policy_enforcer`, `observer`, `middleware`, `agent_id`, `block_on_violation`,
`tool_policy`, `max_payload_chars`, `max_scan_seconds`, `trusted_roles` and
`run_timeout` (seconds one run may take before it is cancelled with
`TimeoutError`, wherever the framework call is awaited; a framework's own
blocking run method cannot be interrupted, so a synchronous entry point is not
timed; `None` sets no limit), and
exposes them as one `gate` (`GovernanceGate`). The detector's threshold is set
on the `defense` you pass in (`AdversarialDefense(min_confidence=...)`), not on
the adapter; findings below it are logged as advisories and never block. A wrapped agent's `execute(input_data, **run_kwargs)` /
`aexecute(...)` forward the keyword arguments to the framework's run method.
Available from `adapt_agent.adapters`: `LangGraphAdapter`,
`MicrosoftAgentFrameworkAdapter`, `GoogleADKAdapter`, `PydanticAIAdapter`,
`CrewAIAdapter`, `OpenAIAgentsAdapter`, `ClaudeAgentSDKAdapter`.

---

## Types

Exported from `adapt_agent` (defined in `adapt_agent.core.types`):

| Type | Kind | Shape |
|------|------|-------|
| `Agent` | Protocol | `execute(input_data) -> dict`, `get_state() -> AgentState` |
| `Adapter` | Protocol | `wrap_agent(agent) -> Agent`, `extract_state(agent) -> AgentState` |
| `AgentMessage` | TypedDict | `role: str`, `content: str`, `metadata?: dict` |
| `AgentState` | TypedDict | `messages: list[AgentMessage]`, `context: dict`, `trust_score?: float`, `policy_violations?: list[str]` |
| `TrustScore` | TypedDict | `score: float`, `confidence: float`, `factors: dict[str, float]`, `timestamp: str` |
| `PolicyRule` | TypedDict | `name`, `description`, `condition`, `action`, `severity` (all `str`) |
| `SecurityEvent` | TypedDict | `event_type`, `severity`, `description`, `timestamp` (`str`), `metadata: dict` |

---

## Exceptions

From `adapt_agent.exceptions`:

- `AdaptError` — base class for all ADAPT-Agent errors.
- `SecurityBlockedError(reason, threats=None)` — raised when a control blocks
  input/output. Attributes: `reason: str`, `threats: list[str]`.
- `AdapterError` — base class for adapter errors (e.g. wrapping a non-graph).
- `MissingDependencyError(package, extra)` — raised when an optional framework
  dependency is required but not installed.
- `IncompleteEvaluationError` — an evaluation could not score every row and the
  caller needs all of them (an optimizer's baseline that stays incomplete).
- `SkillError` — installing or reading a bundled agent skill failed.
- `CheckpointMismatchError` (also a `ValueError`) — a `checkpoint_path` file
  belongs to a different optimisation: other rows, metrics, parameters or
  `checkpoint_tag`. Raised before anything is evaluated; the file is left as
  it was.
- `BudgetExhaustedError`, `NoTunableParametersError`, `ConfigApplyError`,
  `ParameterWriteError`, `FatalEvaluationError` — see
  [Optimization & Evaluation](optimization.md).

From `adapt_agent.optimization`:

- `HungAgentError` (a `FatalEvaluationError`) — too many calls to the agent
  overran the harness `timeout` and are still running
  (`EvaluationHarness(max_hung_calls=)`).
- `RowTimeoutError` — one call overran the harness `timeout`. Its row is
  recorded as a failure (`error_type`) and is not retried.
- `MetricNotApplicable` (a `ValueError`) — a metric has nothing to measure on
  this row; the harness leaves the row out of that metric's mean and counts it
  in `EvaluationReport.n_not_applicable`.
- `RunPausedError` — the row's [harness](harness.md#evaluation-and-optimisation)
  run paused for a person. The row counts as failed and the run is never resumed.

`ProviderResponseError` and its subclasses live in
`adapt_agent.optimization.providers` (see [Model providers](#model-providers)).
