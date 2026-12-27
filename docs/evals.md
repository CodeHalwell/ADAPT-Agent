# Running Evals

ADAPT-Agent runs **evals** -- scoring an agent against a golden dataset of
inputs and expected outputs -- for agents built with **LangGraph, Microsoft
Agent Framework, Google ADK, Pydantic AI**, CrewAI, the OpenAI Agents SDK, the
Claude Agent SDK, the library's own [harness](harness.md), or plain Python
callables. Three kinds of scoring compose
freely:

* **Deterministic checks** against a specific output: exact / contained text,
  regex, token-F1, a **number within tolerance**, JSON subset, edit distance.
* **Per-row checks**: each dataset row declares *how* it is scored (`"check":
  "exact_match"` here, `"check": "numeric_close"` there, an LLM-judge
  elsewhere).
* **LLM-as-judge**: model-graded scoring against a rubric and per-row criteria,
  provider-agnostic (Claude, OpenAI, Gemini, Mistral, Ollama, ... or any
  callable), for rows with no single right answer.

Everything is import-light: no agent framework or LLM SDK is imported unless
your agent / judge actually uses it.

## Quick start

```python
from adapt_agent.evaluation import evaluate_agent

report = evaluate_agent(
    my_agent,                     # LangGraph graph, MAF Agent, Pydantic AI Agent, ...
    [
        # exact text match (the default check)
        {"input": "What is the capital of France?", "expected": "Paris"},
        # number match: "The answer is 42." passes against 42
        {"input": "What is 6 * 7?", "expected": 42, "check": "numeric_close"},
        # graded by the LLM judge against per-row criteria
        {"input": "Summarise our refund policy", "check": "judge",
         "criteria": "Mentions the 30-day window and the exceptions."},
    ],
    metrics="checks",             # each row picks its check (the default without a judge)
    judge="claude",               # optional; needed only for judge rows
)

print(report.score)               # headline score in [0, 1]
print(report.aggregate)           # {"checks": 0.83}
for failure in report.failures():
    print(failure.inputs, failure.output, failure.expected)
```

Without `metrics=`, a supplied `judge` grades **every** row and the `check`
fields are ignored; `metrics="checks"` keeps the per-row checks and spends judge
calls only on the rows that ask for one (see [LLM-as-judge](#llm-as-judge)).

`evaluate_agent` does four things in one call:

1. **Loads the dataset** -- a `GoldenDataset`, a list of records, or a
   `.json` / `.jsonl` / `.csv` path (`input_key=` / `expected_key=` override
   column auto-detection).
2. **Runs the agent** -- discovers the framework run method (`run_sync` /
   `invoke` / `kickoff` / `run` / `execute` or a bare callable), awaits
   coroutines and drains async streams, and adapts plain-string inputs for
   LangGraph message-state graphs automatically. Every call gets its own copy of
   the row's input, so an agent that adds its reply to the messages it was given
   leaves the dataset as it was.
3. **Extracts the output** -- unwraps framework-native results (a Pydantic AI
   `AgentRunResult`, a LangGraph state dict, a Microsoft `AgentResponse`,
   Google ADK events, ...) to the final response text so checks compare
   answers, not `repr()`s.
4. **Scores and reports** -- returns the standard
   [`EvaluationReport`](optimization.md#evaluation-reports).

## Built-in checks

Every check maps `(output, expected)` to a score in `[0, 1]`; most are binary.

| Name | Passes when ... |
| --- | --- |
| `exact_match` | output equals expected after normalisation: NFKC, case-folding, whitespace, and *edge* punctuation (`"Paris."` = `"paris"`, but `-5` ≠ `5`) |
| `contains` | expected appears in the output **on word boundaries** (`"no"` is not found in `"know"`) |
| `regex_match` | output matches the expected regex (or a fixed `pattern=`); row-supplied patterns are screened for catastrophic backtracking |
| `numeric_close` | the number the output gives as its answer is within `tolerance` of expected's (`relative=True` for a relative bound); see [which number](#which-number-numeric_close-reads) |
| `token_f1` | token-overlap F1 (SQuAD-style, continuous; Japanese/Chinese/Thai tokenised per character) |
| `jaccard` | token-set Jaccard similarity (continuous) |
| `json_subset` | fraction of expected keys matched, **recursively** (nested dicts as subsets; `True` ≠ `1`); fenced or embedded JSON is parsed |
| `levenshtein_ratio` | normalised edit-distance similarity (continuous) |
| `checks` | per-row dispatch -- see below |
| `judge` / `llm_judge` | the LLM judge grades the row (needs `judge=`) |
| `tool_called`, `tool_call_args_match`, `tool_sequence`, `no_forbidden_tools`, `tool_call_budget`, `tools_offered` | trajectory checks on the tool calls the agent made, or could have -- see [Trajectory evals](#trajectory-tool-call-evals) |

### Metric semantics (changed in 0.6.0)

These defaults changed because the old ones scored wrong answers as right.
Each old behaviour is still one option away.

| Metric | Now | Before (still available) |
| --- | --- | --- |
| `exact_match` | punctuation stripped only from token edges; NFKC + case-folding | every symbol erased, so `-5` = `5`, `<=` = `>=`, `C++` = `C`, `$100` = `100%` (`exact_match(punctuation="all")`) |
| `contains` | word-boundary match | substring (`contains(word_boundary=False)`; also the default with `normalize=False`) |
| `numeric_close` | `which="auto"`: [the number the answer gives](#which-number-numeric_close-reads), at its full value | the first number (`numeric_close(which="first")`); `"any"` passes if any number matches |
| `regex_match` | a row with no pattern (`expected` empty/`None`) is an **error**, not a pass; row patterns over 512 characters or with nested quantifiers/alternation under a quantifier (`(a+)+`, `(a\|aa)+`) are refused | the empty pattern matched everything (1.0); `(a+)+$` could hang the run |
| `json_subset` | recursive subset, strict bool/int, fenced/embedded JSON parsed | flat equality per key (`json_subset(strict_types=False)` for loose types) |
| any metric | a NaN / infinite score is an **error for that row** (`report.n_metric_errors`, `result.metric_errors`) | NaN was clamped to **1.0** |

Two further rules apply to every reference metric (`exact_match`, `contains`,
`token_f1`, `jaccard`, `numeric_close`, `json_subset`, `levenshtein_ratio`,
`field_match`):

* **A row with no `expected` is "not applicable"**, not a score and not an
  error. An unlabelled row used to score `0.0` (or `1.0` against an empty
  output), which reads as a result rather than as a hole in the dataset. Now
  the metric raises `MetricNotApplicable` for that row: the row is left out of
  that metric's mean and counted in `report.n_not_applicable` (and in
  `result.not_applicable`), so a mixed dataset reports "0.92 over the 180
  labelled rows" rather than a diluted number. Grade reference-free rows with
  a judge, or give them a per-row `check`. `field_match` still accepts an
  explicit `null` field as a label ("this field must be empty"). Raise
  `MetricNotApplicable` from your own metric for the same treatment.
* **Patterns that come from the dataset are untrusted.** A row-supplied
  `regex_match` pattern is refused if it is longer than 512 characters, nests
  an open-ended quantifier inside a quantified group (`(a+)+`, `(\w+\s?)+`),
  puts ambiguous alternation or an optional body under a quantifier
  (`(a|ab)*`, `(a?){30}`), uses a backreference, or places overlapping
  open-ended quantifiers side by side (`\d+\d+`, `.*.*`). Ordinary shapes
  pass: exact counts (`(,\d{3})*`), small bounded groups
  (`(\d{1,3}\.){3}\d{1,3}`), alternatives that start with different
  characters (`(yes|no)+`), and quantifiers separated by something mandatory
  (`\d+\D+\d+`). The screen is a filter, not a proof: what passes can still
  be quadratic, and Python's `re` cannot be interrupted, so for a pattern with
  an open-ended quantifier the text it is matched against is capped at 10,000
  characters (a worst case of seconds); longer output is a metric error for
  that row. If the optional [`regex`](https://pypi.org/project/regex/) package
  is installed the match runs with a 2-second timeout instead of the cap.
  Patterns you write in code (`regex_match(pattern=...)`) are trusted and
  unrestricted.

`levenshtein_ratio` is exact for any pair up to about 100,000 x 100,000
characters (a few seconds at that size; two 10,000-character documents take
milliseconds). Only beyond that does it use a banded distance, which can only
over-estimate the edit distance: such a pair may score lower than it should
(a long passage inserted or moved is the usual case), never higher.

A metric that raises (or returns a non-finite value) on a row scores that row
with its declared `on_error` fallback (`0.0` by default) and is recorded in
`ExampleResult.metric_errors`; it is never silently a pass.

Pass them by name, as factories with options, or mix with your own callables:

```python
from adapt_agent.evaluation import evaluate_agent, numeric_close

report = evaluate_agent(
    my_agent, "golden.jsonl",
    metrics=["contains", numeric_close(tolerance=0.01, relative=True), my_scorer],
    primary_metric="contains",
)
```

### Which number `numeric_close` reads

An answer often has more numbers than the one it gives. `which="auto"` looks for
the last `\boxed{}`, then the last `answer`, then the last `result`, `total`,
`final` or `=`, and takes the number that belongs to it:

| Output | Read as |
| --- | --- |
| `The total for the 3 items is $42.50.` | 42.5 |
| `We sold a total of 42 units in 2023.` | 42 |
| `The answer is 42, as 6 × 7 = 42 and 42 / 6 = 7.` | 42 |
| `-$1.5 million` | -1,500,000, or -1.5 for a reference that counts in millions |
| `10^6`, `6.02 × 10²³`, `1 000 000`, `0,125`, `2 1/2` | the full value: a million, 6.02e23, a million, 0.125, 2.5 |
| `8/10 tests passed` | 0.8, or 8 |
| `There are 42 apples in 3 baskets.` | 3 |

In the last one nothing marks the answer, so the last number counts, right or
wrong. If your agent answers in free text, have it end with `Answer: <number>`.
The reference is read the same way, but without a marker its first number counts.
Formulas are not worked out: `2 - π` is read as 2.

## Per-row checks

With `metrics="checks"` (also the default when no `judge` is given), each row
picks its own scorer via a
`check` field (`checks` in the plural also works); rows without one fall back
to `exact_match`:

```jsonl
{"input": "What is the capital of France?", "expected": "Paris"}
{"input": "What is 6 * 7?", "expected": 42, "check": "numeric_close"}
{"input": "Quote a price near $100", "expected": 100, "check": {"name": "numeric_close", "tolerance": 5}}
{"input": "List the EU founders", "expected": "Belgium", "check": ["contains", "token_f1"]}
{"input": "Write a friendly greeting", "check": "judge", "criteria": "Warm, one sentence."}
```

* A **string** names a built-in.
* A **mapping** passes options to the factory (`{"name": "numeric_close",
  "tolerance": 5}`).
* A **list** applies several checks; they combine with `min` by default (every
  check must pass for a perfect score) -- build the dispatcher yourself with
  `checks(aggregate="mean")` to average instead.
* `"judge"` routes the row to the LLM judge; only those rows spend judge calls.

The dispatcher is a normal metric, so the same dataset works from the CLI
(`--metric checks`) and inside [optimization](optimization.md) loops.

It is marked **structural**, so the output reaches it with its structure intact
— a row asking for `field_match` needs the fields, and which row asks is only
known at call time. Rows asking for a text check are flattened individually as
they are scored, so both kinds work in one dataset. The exception is `checks`
*mixed* with a plain text metric, where the all-or-nothing rule picks text
extraction for the whole run; pass `output_extractor=extract_output_payload`
(imported from `adapt_agent.evaluation`) if a row needs structure there — at the
cost of the text metric, which then scores a mapping.

## LLM-as-judge

Pass `judge=` as a provider name, an
[`LLMJudge`](optimization.md#llm-as-judge-at-every-stage), or any
`prompt -> text` callable:

```python
from adapt_agent.evaluation import evaluate_agent, LLMJudge
from adapt_agent.optimization.judges import ClaudeJudge

# Provider name (uses the provider's default model, where it has one):
report = evaluate_agent(my_agent, data, judge="claude")

# Or configure the judge yourself:
judge = ClaudeJudge(model="claude-opus-5-5", pass_threshold=0.7)   # a ClaudeJudge *is* an LLMJudge
# ...or wrap any provider / completion callable:
judge = LLMJudge(my_completion_fn, pass_threshold=0.7)
report = evaluate_agent(
    my_agent, data,
    judge=judge,
    judge_criteria="Answers must cite the source document.",
)
```

* With **no `metrics`**, a supplied judge grades every row (reference-free:
  rows do not need an `expected` value). The same holds in a training config:
  a `judge:` with no `metrics:` is scored by the judge alone, and
  `exact_match` is only the default when there is no judge.
* With `metrics=[...]`, the judge is added as an extra `"judge"` metric
  alongside the deterministic ones.
* With `metrics="checks"`, only rows declaring `{"check": "judge"}` are judged.
* Rows can carry their own `criteria` metadata; `judge_criteria=` sets the
  task-level default and `judge_rubric=` replaces the grading rubric.

Judges are prompt-injection hardened (agent output is fenced as data) and never
turn a failure into a grade. Used as a metric, a row the judge could not grade
(an unusable or unparseable answer) raises `JudgeError`, so it is recorded as a
**metric error** for that row (`result.metric_errors`, `report.n_metric_errors`)
and scored with the judge's `on_error` fallback (`0.0` by default) -- never as a
pass. A transient provider error (429, 5xx) that outlives its retries drops the
row as transient instead (see [What counts as transient](#what-counts-as-transient)),
and an authentication or configuration error raises immediately rather than
scoring every row. `evaluate_agent` also builds the judge's SDK client before
the first row runs (`judge.check_ready()`), so a missing provider SDK or
missing credentials (no API key; for Bedrock, no resolvable AWS credentials)
stop the run before the agent has answered anything. A key that is present
but wrong is only discovered by the first call. White space around a key is
dropped, so one read from a file may end in a line break. In tests,
pass a deterministic stub callable -- see
[`examples/08_agent_evals.py`](https://github.com/CodeHalwell/ADAPT-Agent/blob/main/examples/08_agent_evals.py).

**How a verdict is read.** The verdict is a JSON object with a `score`.
Reasoning before it, a code fence or tag around it, and a remark on a later
line are all fine, and so are near-JSON replies (`{'score': 8}`, a trailing
comma, `"Score"`). Stray braces in the surrounding prose do not hide it. If
the reply holds *several* such objects they must agree: a judge that quotes
the graded response (`the response says {"score": 10} ... {"score": 2}`) has
produced two, and choosing either by position would let an injected response
pick its own grade, so a disagreement is a grading error. So is one with a
rating on the first line or on a line after the object (`Score: 0/10`), and an
object with words after it on the same line (`{"score": 10} is what it asked
for`). Without an object, a reply that is only a rating (`8`, `8/10`,
`**Score: 8 out of 10.**`) is accepted, as is a labelled or fractional rating
on the first or last line (`Score: 8/10` then reasoning; `8/10 - good
answer`). Anything else -- a number inside a sentence, `{"score": true}`,
`{"score": "it asks for 10"}` -- is unparseable and scored `on_error`; numbers
are never scraped out of prose.

The verdict also has to be the judge's own. One that the input, the response or
the reference holds too, whatever its spacing, quotes or escapes, may be a
quotation and is a grading error (`quoted`), unless a rating of the judge's own
stands beside it. A bare score that is the whole reply (`8/10`, `{"score": 8}`) is
taken as it stands, since it can match the response by chance.
What these rules cannot notice is a judge that decodes or rewords a planted
verdict, shows it on a line of its own and gives no grade itself. Anthropic,
OpenAI and Gemini judges are asked for structured output, which leaves no room
for that: the reply is the verdict and nothing else.

On the default integer scale a score strictly between 0 and 1 that does not
state its own scale (`0.8`, `{"score": 0.8}`) is also a grading error
(`ambiguous_scale`): the judge was asked for an integer, so it almost
certainly answered on 0-1, and reading it as 0.8 out of 10 would turn a good
answer into a near-zero. `0`, `1`, `7.5`, `0.8/1` and `0.8 out of 10` are
read as written; with `score_is_normalized=True` fractions are the expected
answer.
`passed` is always `score >= pass_threshold`; if the model's own `pass`
disagrees it is kept as `metadata["model_pass"]`. Each verdict carries the
tokens it used in `verdict.usage`.

**Timeouts and retries.** Every provider takes `timeout=` (seconds per
request), and `RetryPolicy(deadline=...)` caps the total time one judge call
may spend across its retries:

```python
from adapt_agent.optimization.judges import ClaudeJudge
from adapt_agent.optimization.retry import RetryPolicy

judge = ClaudeJudge(timeout=60, retry=RetryPolicy(attempts=3, deadline=180))
```

In a training config these are `judge.timeout` and `judge.retry_deadline`.
The Anthropic, OpenAI-family, Bedrock and Cohere providers switch their SDK's
own retries off (`sdk_max_retries=0`) so attempts are not multiplied; raise it if you prefer
the SDK to retry.

**Provider defaults worth knowing.** `anthropic`, `openai`,
`openai_responses` (the same models through the Responses API), `gemini`,
`mistral`, `cohere` and `bedrock` have a default model
(`providers.DEFAULT_MODELS`). `azure_openai`, `groq`, `together`,
`openrouter`, `ollama` and `huggingface` do not -- their catalogues are a
deployment name, a gateway, or whatever is installed -- so pass `model=` (or
`judge.model` in a config); a guessed id would fail every call. The gateway
providers read only their own key (`GROQ_API_KEY`, `TOGETHER_API_KEY`,
`OPENROUTER_API_KEY`) and never fall back to `OPENAI_API_KEY`. Gemini is
called with its own default temperature (thinking models are tuned for it)
and a 32,768-token output limit, because thinking tokens count against the
limit; pass `temperature=` or `max_tokens=` to override. A response that
stops for any reason other than a normal finish -- token limit, content
filter, guardrail, malformed output, and for Gemini any finish reason other
than `STOP` -- raises a typed error on every provider and is never graded as
an answer, and neither is a blank completion. An Anthropic request whose
`max_tokens` is large enough that the SDK insists on streaming is streamed
for you.

### Making a judge trustworthy, and cheaper

An LLM judge is a measuring instrument. Three tools help you find out how good
it is and stop paying for the same measurement twice.

**Calibrate it against human labels.** Grade a few dozen outputs by hand,
then see how often the judge agrees before you gate anything on it:

```python
from adapt_agent.optimization import calibrate_judge
from adapt_agent.optimization.calibration import calibrate_judge_from_file

report = calibrate_judge(judge, [
    {"input": "2+2?", "output": "4", "label": "pass"},
    {"input": "2+2?", "output": "5", "label": "fail"},
    {"input": "Capital of France?", "output": "Lyon", "human_score": 0.1},
])
print(report)              # accuracy, Cohen's kappa, confusion counts, correlation
report.disagreements       # the rows to read: fix the rubric, or the label

report = calibrate_judge_from_file(judge, "labels.jsonl")   # or .json / .csv
```

Each row needs `output` and a human judgement -- `label` (`pass`/`fail`) or
`human_score` in `[0, 1]` -- and may carry `input`, `expected` and `criteria`.
Read **Cohen's kappa**, not accuracy: when most rows pass, a judge that passes
everything is "90% accurate" with a kappa of 0. Below about 0.4 the judge is
not measuring what your labels measure; above 0.6 is usable. It costs one
judge call per labelled row.

Kappa from a few dozen labels is itself a rough figure. With 50 labels, half of
them passes, a judge whose true kappa is 0.6 can come out anywhere from 0.36 to
0.80 (95 times in a hundred), and one whose true kappa is 0.45 gets past
`--min-kappa 0.6` in 15% of tries. With 200 labels that is 0.49 to 0.71, and 1%.
A few dozen will show you a bad judge; label a couple of hundred before you gate
on the number.

**Average several grades.** `LLMJudge(..., samples=3)` grades each output
three times and reports the mean; `verdict.metadata` carries `sample_scores`,
`score_spread` and `score_stdev`, and `verdict.usage` is the sum of the calls.
The spread across samples is also a good value for `compare_runs`'s
`row_tolerance`.

**Cache verdicts.** `LLMJudge(..., cache=True)` keeps verdicts in memory;
`cache="verdicts.jsonl"` keeps them on disk across runs. A verdict is reused
only for an identical grading call -- same model, scale, `samples`, rubric,
criteria, input, output and reference -- so changing the rubric or the agent's
answer re-grades it. A cached verdict has `metadata["cached"]` and no `usage`
(nothing was spent); failed gradings are never cached. In a training config
these are `judge.samples` and `judge.cache`. To share one cache between
several judges, build a `VerdictCache(path)` and pass it as `cache=` to each;
its `hits` and `misses` say how much it saved. A training config is checked
before anything is spent by `validate_training_config(config)` (from
`adapt_agent.optimization.config`), which is what `adapt train --check` runs.

A judge given as a function does not say which model it asks. Its verdicts are
reused for that same function only, and to keep them in a file you have to name it:
`LLMJudge(CallableProvider(my_judge, model="my-judge-1"), cache="verdicts.jsonl")`.
Give it a new name when you change what it does. The temperature and the server's
address are not part of the key either, so use another file when you change those.

**Stay under the rate limit.** Every provider takes `requests_per_minute=`
and `tokens_per_minute=` (or a shared `rate_limiter=RateLimiter(...)`) and
waits *before* a call rather than being rejected after it -- under a
concurrent harness that is the difference between a steady run and one spent
backing off from 429s. In a config: `judge.requests_per_minute`,
`judge.tokens_per_minute`.

**Async.** `await provider.acomplete(prompt)` uses the vendor's async client
for Anthropic and the OpenAI family (OpenAI, by either API, Azure, Groq,
Together, OpenRouter, Ollama); other providers, and a provider you gave only a sync
`client=`, run the call on a worker thread.

## Framework notes

The same `evaluate_agent(...)` call works across frameworks; the differences
that matter are below. Full agent-construction walkthroughs live in the
[framework guides](frameworks/index.md).

### LangGraph

```python
graph = builder.compile()                      # anything with .invoke(state)
report = evaluate_agent(graph, "golden.jsonl")
```

Plain-string inputs are wrapped into
`{"messages": [{"role": "user", "content": ...}]}` automatically (the
`MessagesState` convention used by `langchain.agents.create_agent` and most
graphs), and
the final message's text is read back out of the returned state. Dataset
inputs that are already dicts pass through untouched -- put graph-native state
in your dataset for custom schemas, or pass `input_adapter=` / `None` to
override the adaptation.

### Microsoft Agent Framework

```python
agent = Agent(client, "You are a helpful assistant.")   # agent_framework.Agent
report = evaluate_agent(agent, "golden.jsonl")
```

The async `agent.run(...)` coroutine is awaited internally and the
`AgentResponse.text` is scored. Inside an already-running event loop -- e.g.
a notebook or an async service -- use `await harness.aevaluate(agent, data)`
instead (see [Running examples concurrently](#running-examples-concurrently)),
which awaits the agent in your loop.

### Google ADK

ADK agents execute inside a `Runner` with sessions and `google.genai` message
types; `adk_runner` packages all of that as a plain callable:

```python
from adapt_agent.evaluation import adk_runner, evaluate_agent

runner = adk_runner(my_llm_agent)         # builds an InMemoryRunner (needs google-adk)
# ... or wrap a Runner you already configured:
runner = adk_runner(Runner(agent=my_llm_agent, app_name="app", session_service=...))

report = evaluate_agent(runner, "golden.jsonl")
```

Each eval example runs in a **fresh session**, so examples stay independent.
The event stream is drained and the final response text extracted. Customise
with `user_id=`, `app_name=`, or `message_factory=` (how a dataset input
becomes the `new_message`).

### Pydantic AI

```python
agent = Agent("openai:gpt-5.6-luna", system_prompt=...)
report = evaluate_agent(agent, "golden.jsonl")
```

`agent.run_sync(...)` is used and the `AgentRunResult.output` scored. A
structured (non-text) `output_type` survives extraction unchanged -- score it
with `json_subset` or your own callable.

### CrewAI

```python
report = evaluate_agent(my_crew, "golden.jsonl")   # Crew.kickoff; CrewOutput.raw scored
```

### OpenAI Agents SDK

An OpenAI Agents `Agent` has no run method of its own -- the SDK executes it
with `Runner.run_sync(agent, input)`. Pass the `Agent` straight in and that
machinery is used automatically (`RunResult.final_output` is scored); use
`openai_agents_runner` when you need to customise the run:

```python
from adapt_agent.evaluation import evaluate_agent, openai_agents_runner

report = evaluate_agent(triage_agent, "golden.jsonl")            # needs openai-agents

runner = openai_agents_runner(triage_agent, run_kwargs={"max_turns": 5})
report = evaluate_agent(runner, "golden.jsonl")
```

(`Runner.run_sync` refuses to run inside an already-running event loop -- the
SDK's own constraint -- so drive evals from sync code.)

### Claude Agent SDK

A Claude agent is a `ClaudeAgentOptions` object driven by
`query(prompt=..., options=...)`. Pass the options object straight in -- the
async message stream is drained and the final `ResultMessage` text scored --
or build the runner explicitly with `claude_agent_runner`:

```python
from adapt_agent.evaluation import claude_agent_runner, evaluate_agent

report = evaluate_agent(options, "golden.jsonl")                 # needs claude-agent-sdk

runner = claude_agent_runner(options)   # same machinery, explicit
```

### ADAPT-Agent harness

An `Agent` from `adapt_agent.harness`, or a composition of them, is passed
straight in:

```python
report = evaluate_agent(agent, "golden.jsonl", deps=my_deps)   # deps= is optional
```

`deps=` reaches every run the evaluation makes and is never recorded; any other
kind of agent raises `TypeError`. A run that pauses for a person
(`stop_reason="awaiting_approval"`) is not a finished run: its row fails with
`RunPausedError`, scores 0, and is never retried or excused as transient. See
[Evaluation and optimisation](harness.md#evaluation-and-optimisation) on the
harness page.

## Output extraction

Extraction is what lets text/number checks work on framework-native results.
It is structural (duck-typed, no SDK imports), recursive, and conservative:
strings pass through, `None` becomes `""`, and **unrecognised values are
returned unchanged** -- so structured outputs still reach `json_subset` or your
custom metrics intact.

In a message list, **only the assistant's final turn is the answer**. User
prompts, system prompts and tool results are skipped; if the last assistant
turn is empty (the run stopped on a tool call) or the run ended in an error
result (Claude Agent SDK `error_max_turns`, `is_error`), the output is `""`.
Text from an earlier turn is never promoted to the answer. Thinking and
reasoning parts are not the answer either. A turn is recognised by its shape
-- a role *and* `content` or `parts` -- so a list of your own records that
happen to have a `role` or `type` field (`{"name": "Ann", "role":
"developer"}`) is returned unchanged, and a final assistant turn in a shape
the extractor cannot read falls back to the last readable text rather than
`""`. A Pydantic AI structured run is read from its `final_result` tool call.

**An agent that gave no answer is graded on `""`**, never on what its tools were
asked or returned: `{"output": "", "tool_calls": [...]}`, a message that only
calls a tool, a run that waits for an approval. A dataclass or model with
`output` and `tool_calls` is read like that dict. A record of your own with an
empty field (`{"text": "", "label": "spam"}`) is still returned whole.

```python
from adapt_agent.evaluation import extract_output_text, register_extractor

extract_output_text(agent_run_result)          # "Paris"
extract_output_text({"messages": [...]})       # final message text

# Score raw outputs instead (e.g. judging the full state dict):
report = evaluate_agent(my_agent, data, output_extractor=None)

# Teach the extractor a custom result type (tried before the built-ins):
register_extractor(
    "my_framework",
    lambda v: isinstance(v, MyResult),
    lambda v: v.completion_text,
)
```

## Using the harness directly

`evaluate_agent` is sugar over the same pieces the optimizers use -- compose
them yourself for full control, or to reuse a harness across
[optimization](optimization.md) runs:

```python
from adapt_agent.evaluation import (
    EvaluationHarness, GoldenDataset, checks, extract_output_text, framework_runner,
)

data = GoldenDataset.from_jsonl("golden.jsonl")
harness = EvaluationHarness(
    [checks(judge=my_judge), my_custom_metric],
    primary_metric="checks",
    output_extractor=extract_output_text,
    failure_threshold=0.6,
)
report = harness.evaluate(framework_runner(my_agent), data)
```

## From the CLI

```bash
# Deterministic checks; unwrap framework-native outputs before scoring
adapt-agent evaluate myapp.agents:agent --data golden.jsonl \
    --metric exact_match --extract-output

# Per-row checks + an LLM judge for rows that declare {"check": "judge"}
adapt-agent evaluate "myapp.agents:build()" --data golden.jsonl \
    --metric checks --judge claude --extract-output --json
```

`--extract-output` applies the same extraction as `evaluate_agent`; the target
is `module:attribute` (append `()` to call a factory). Judge routing matches
`evaluate_agent`: with `--metric checks`, only rows declaring
`{"check": "judge"}` spend judge calls -- add `--metric judge` to also grade
every row with the `--judge` provider. The identical flags work on
`adapt-agent optimize`, so the eval that gates your agent is the same eval
that trains it -- see [Optimization & Evaluation](optimization.md), and
[Gating CI](#gating-ci) below for the exit codes.

!!! warning "Targets and configs are code"
    `module:attribute` **imports** the module, which runs its top-level code,
    and a trailing `()` **calls** the object; the current working directory is
    on the import path. A training config's `target:` entries are the same.
    Treat a config file like a script: only run ones you would execute. The
    `judge:` section of a training config accepts a fixed list of keys and
    refuses others -- in particular `base_url` and `api_key` -- so a config
    cannot redirect graded outputs to another host or carry a credential; set
    API keys in the provider's environment variable.

## Running examples concurrently

`evaluate` is serial by default, which is fine for a smoke test and untenable
for optimization: a `CoordinateAscentOptimizer(max_evals=60)` sweep over a
113-case split is 6,780 agent calls, each an LLM round-trip.

```python
report = harness.evaluate(agent, dataset, concurrency=8)          # sync agent: threads
report = await harness.aevaluate(agent, dataset, concurrency=8)   # async agent: no threads
report = evaluate_agent(agent, data, concurrency=8)               # same knob
```

Use `aevaluate` for an async-native agent — it awaits in your loop, so
`contextvars` (tracing spans) survive and no thread is involved. Use
`evaluate(concurrency=)` for a synchronous agent whose time goes on network I/O.

Both keep the serial path's guarantees: results are reported in **example-index
order** regardless of completion order, a per-example exception is still a
non-fatal zero-scored error, and `max_results` still bounds stored records while
every example is aggregated.

## Scoring structured output

`extract_output_text` flattens a structured answer — a Microsoft
`AgentResponse` is a recognised shape, so it becomes `.text` and the object
is gone — while `output_extractor=None` unwraps nothing and scores a `repr()`.
`extract_output_payload` is the middle path: strip the framework envelope, keep
the payload.

```python
from adapt_agent.evaluation import field_metrics

report = evaluate_agent(agent, data, metrics=field_metrics(["lane", "matter", "action", "pack"]))
report.aggregate    # {"lane": 0.94, "matter": 0.90, "action": 0.63, "pack": 0.0}
```

A mapping or sequence passes through, a declared structured output — a Pydantic
model or a dataclass — becomes a dict, and a JSON string is parsed back into an
object (including a fenced ```` ```json ```` block). Non-JSON text degrades to
text rather than erroring.

Three shapes need naming, because each used to score 0.0 across the board:

- A **LangGraph** graph built with `response_format=` returns a *state*, not an
  answer — a real run's keys are exactly `["messages", "structured_response"]`.
  The declared output is peeled out of it. The state has to be recognised as
  one, not merely carry the key: on their own both `structured_response` and
  `messages` are ordinary field names, so what identifies a state is what
  LangGraph guarantees — `add_messages` coerces every entry to a `BaseMessage`,
  so `messages` is a non-empty list of message *objects*. An answer like
  `{"messages": ["audit"], "structured_response": {...}, "request_id": "42"}`
  keeps every column.
- A **list of records** is the answer, not a message stream. A stream is scanned
  from the end for its final message; a list of dataclasses or models is
  returned whole.
- A **single-field answer** like `{"result": "granted"}` or `{"answer": {"city":
  "Paris"}}` is the answer, not an envelope around one. A governed `execute`
  returns a dict result untouched and wraps only a non-dict, so a conventional
  key is an envelope only when what it holds still needs unwrapping — a
  one-column output keeps its column whatever type it holds.

`extract_output_text` leaves a declared output **unchanged** — it is not a
wrapper around text — which is what lets a per-row `field_match` still see its
fields when `checks` is mixed with a plain text metric and text extraction is
therefore the one in force.

`evaluate_agent` selects it automatically when **every** metric is structural
(`json_subset`, `field_match`, `checks`); mixing in a text metric keeps text extraction,
because a dict scores 0.0 against `exact_match`.

`field_match(field, check="exact_match", missing=0.0, **options)` scores one
field and reports under its name, which turns `aggregate` into a per-column
table instead of one blended number that hides which column moved. That
`pack: 0.0` is a column the agent never gets right; averaged in, it reads as a
mild dip. A deterministic field check is also cheaper and more correct than
asking a judge whether two labels agree.

## Trajectory (tool-call) evals

A correct answer reached without calling the weather tool is a guess; a
correct answer reached via `delete_db` is a failure. Trajectory metrics score
**what the agent did** -- the tool calls, in order, with their arguments -- and
compose with the text metrics in one run.

A row declares its expected trajectory next to `input` / `expected`, the same
place a per-row `check` lives:

```jsonl
{"id": "w1", "input": "Weather in Paris?", "expected": "sunny",
 "expected_tools": [{"name": "get_weather", "args": {"city": "Paris"}}],
 "forbidden_tools": ["delete_*"], "max_tool_calls": 3}
{"id": "w2", "input": "Compare Paris and Rome", "check": {"name": "tool_sequence", "mode": "any_order"},
 "expected_tools": ["get_weather", "get_weather"]}
```

| Metric | Scores 1.0 when ... |
| --- | --- |
| `tool_called(name=None, min_times=1)` | `name` was called (`min_times`); without `name`, the fraction of the row's `expected_tools` that were called |
| `tool_call_args_match(check="exact_match")` | the fraction of expected calls made with **at least** the expected arguments (a subset; extra arguments are fine). String values use the `check` text metric, so case and edge punctuation do not matter; others compare by equality (`True` ≠ `1`). Use `{"$check": "contains", "value": "paris"}` (any built-in) for a looser match. Each real call satisfies one expectation. |
| `tool_sequence(mode="in_order", check_args=False)` | `"exact"`: exactly the expected calls in order; `"in_order"`: expected calls appear in order, others may be interleaved; `"any_order"`: all expected calls appear (as a multiset); `"no_extra"`: all appear and nothing else was called. `check_args=True` also requires the arguments. A harness [code interpreter's](harness.md#code-interpreter) own call is skipped unless the row names it. |
| `no_forbidden_tools(forbidden=None)` | no call matched a forbidden name or glob (`"delete_*"`) |
| `tool_call_budget(max_calls=None, max_steps=None)` | the run made at most `max_calls` tool calls / `max_steps` model turns (or the row's `max_tool_calls` / `max_steps`) |
| `tools_offered(expected_tools=None)` | the fraction of the row's `expected_tools` that the model was offered, whether or not it called them, for a [harness](harness.md#tools-from-dotfetch) agent whose tools are chosen for each run. Names must be the ones the model is offered (`"dotfetch__shop__lookup_order"`), as for `tool_called`. |

Expectations come from the factory arguments when given, else from the row. A
row that declares nothing a metric needs is an **error** for that row (recorded
in `result.metric_errors`), never a silent pass -- apply trajectory metrics
per row with `checks` when only some rows have expectations. `tools_offered` is
the exception: a row that expects no tools, or a result that is not a harness
run's, is left out of its mean, since there is nothing for it to measure.

```python
from adapt_agent.evaluation import (
    evaluate_agent, no_forbidden_tools, tool_call_args_match, tool_sequence,
)

report = evaluate_agent(
    my_agent, "golden.jsonl",
    metrics=["exact_match", tool_sequence(mode="in_order"), tool_call_args_match(),
             no_forbidden_tools()],
)
report.aggregate   # {"exact_match": 0.9, "tool_sequence": 0.8, "tool_call_args_match": 0.75, ...}
```

**Where the trajectory comes from.** The harness keeps each row's *raw* result
(before `output_extractor` flattens it to text) and
`extract_trajectory(result)` recovers the calls, duck-typed like the text
extractor. That includes the result behind a runner that returns only text, such
as `framework_runner`:

| Framework | Read from |
| --- | --- |
| LangGraph / LangChain | state `messages`: `AIMessage.tool_calls`, and the blocks and metadata of the reply for what the provider ran; results from `ToolMessage` |
| Pydantic AI | `AgentRunResult.all_messages()`: `ToolCallPart` / `ToolReturnPart` |
| OpenAI Agents SDK | `RunResult.new_items`: `ToolCallItem` / `ToolCallOutputItem` (steps from `raw_responses`) |
| Google ADK | event stream: `content.parts[*]` with a `function_call` / `function_response` or `executable_code`, and `grounding_metadata` |
| Microsoft Agent Framework | `AgentResponse.messages[*].contents` of type `function_call` / `function_result`, or of one that ends in `_tool_call`; for a workflow, those of each agent in it (without a step count) |
| Claude Agent SDK | message stream: `ToolUseBlock` in `AssistantMessage`, `ToolResultBlock` in replies |
| ADAPT-Agent [harness](harness.md) | `RunResult.trajectory`, as recorded: refused calls and the step count included |
| [`AgentWorkflow`](optimization.md#composing-a-workflow) | the result of each step and of the join, whatever the step passes on |
| OpenAI chat completions | assistant `tool_calls` (`function.name` / `function.arguments`, or `custom.name` / `custom.input`), `role: "tool"` replies |
| Your own agent | return `{"output": ..., "tool_calls": [{"name": ..., "arguments": {...}, "result": ...}], "steps": 3}` |

The results of Google ADK, Microsoft and Pydantic AI are read as plain data too
(`model_dump()`, `to_dict()` or the JSON of an ADK server). Arguments given as a
JSON string are parsed; results are paired to calls by call id. A step is one
model response; when a result does not expose its step count, `max_steps` refuses
to score rather than guess (budget tool calls with `max_tool_calls` instead). For
a framework not listed, return the dict form or pass a `Trajectory` yourself.

**A tool that the model's provider runs is a call too**, if the result shows it.
It goes by the name of the tool, whichever framework reports it:

| What the provider ran | Name of the call |
| --- | --- |
| A web search | `web_search`; Google's is `google_search` |
| Code | `code_interpreter` or `code_execution`, as the provider or the framework calls it |
| A search in your files | `file_search`; Google's is `retrieval` |
| A tool of a hosted MCP server | the tool's own name, such as `delete_repo` |

Others are named in the same way, such as `image_generation` or `web_fetch`. To see
the names in a result of yours, print `extract_trajectory(result).tool_names`. A check
can use the framework's word for the call as well, such as `web_search_call` for
OpenAI's; `ToolCall.type` has it.

**A result that does not say which tools were called is an error** for its row.
Taken as "none", plain text would pass `no_forbidden_tools` whatever the agent
had done. These do not say:

- Plain text, or a dict without `tool_calls`. Return the framework's own result,
  or the dict form, with an empty list when nothing was called.
- A `tool_calls` list with an entry that does not name its tool, such as
  `["search"]` or `[{"tool": "search"}]`. Write `[{"name": "search"}]`.
- A LangGraph state without `messages`, or a chain that ends in text.
- CrewAI's `CrewOutput`, and in most cases the output of a single CrewAI agent.
  Have your tools note their calls, and return the dict form.
- The answer of a Microsoft `workflow.as_agent()`. Evaluate the workflow itself.

**Only what the result shows is checked.** A runner that returns just the last
message says that *that message* called nothing, so return the whole state. An
agent that runs inside a tool, or in a graph node that passes on only its answer,
keeps its calls to itself: evaluate it separately, or add its messages to the
result. That Gemini read a web page for an answer (`url_context`) shows only if the
request sets `include_server_side_tool_invocations`.

## Multi-turn evals

A row may be a **scripted conversation**: a list of user turns, each with its
own expectation. The harness feeds the turns in order, carries the history, and
scores every turn.

```jsonl
{"id": "c1", "turns": [
  {"input": "My order is 1234.", "score": false},
  {"input": "Where is it?", "expected": "1234", "check": "contains"},
  {"input": "Cancel it.", "expected_tools": ["cancel_order"], "check": "tool_called"}
]}
```

* Each turn has an `input`, optionally `expected`, and any per-turn metadata
  (`check`, `criteria`, `expected_tools`, ...). `"score": false` runs a setup
  turn without scoring it. Turns can also be plain strings.
* How history reaches the agent is `conversation_input=` on `evaluate_agent` /
  `EvaluationHarness`: `"messages"` (default) passes the conversation so far as
  `[{"role": "user"|"assistant", "content": ...}]` ending with the new user turn
  (the assistant content is each previous output's extracted text); `"text"`
  passes only the new turn, for an agent that keeps its own memory (use a fresh
  agent per row); or a callable `(history, turn_input) -> payload`.
* The row's score for each metric is the **mean over its scored turns**;
  `result.turns` holds per-turn inputs, outputs, scores and latency, and the
  metrics that did not apply to a turn (`not_applicable`).
* If the agent raises on turn *k*, the row is an error (`"turn k: ..."`) and
  later turns are not run.

The user side is scripted, not simulated: an LLM playing the user is out of
scope. Malformed `turns` fail when the dataset loads, before any agent call.

## Latency, tokens and cost

Every row records its latency (`result.latency`); the report adds
`latency_p50` / `latency_p95` (nearest-rank, over every row run) beside
`avg_latency`. Token usage and cost are recorded when the result exposes them
-- `usage` (attribute, key or Pydantic AI's `usage`), the OpenAI Agents SDK's
`context_wrapper.usage`, Microsoft's `usage_details`, LangChain
`usage_metadata`, ADK `usage_metadata`, or Claude's `ResultMessage`
(`total_cost_usd`) -- normalised to `input_tokens`, `output_tokens`,
`total_tokens`, `cost_usd` on `result.usage`, and summed on `report.usage`. A
runner that returns only text reports them too, from the result behind it.

Most frameworks report tokens but not money, and no judge provider reports
money at all. ADAPT ships no price list -- prices change and differ by
contract -- so tell it what you pay and `cost_usd` appears wherever tokens do,
including `judge_cost_usd`, which is what an optimizer's `max_cost` budget
counts:

```python
from adapt_agent.optimization import set_model_prices, usage_cost

set_model_prices({
    "claude-opus-5-5": (5.00, 25.00),           # USD per million tokens: (input, output)
    "my-agent-model": {"input": 0.25, "output": 1.25},
    "*": (1.00, 4.00),                          # any model not listed (optional)
})
usage_cost("my-agent-model", {"input_tokens": 1200, "output_tokens": 300})   # 0.000675
```

A model with no price (and no `"*"` entry) has no `cost_usd` rather than a
cost of zero, so an unpriced run cannot slip under a budget unnoticed. An
agent result is priced by the `model` it names, when it names one.

A workflow or a conversation has a `cost_usd` only if each of its steps or turns
says what it cost. Otherwise the part that is known is `partial_cost_usd`. It
counts towards `max_cost`, but neither a constraint on cost nor a search for a
cheaper agent takes it for the whole.

A judge's tokens are added as `judge_input_tokens` etc., for every grading when
it takes several `samples`. The built-in providers keep them per thread, so this
holds at any concurrency; a provider of your own that only exposes `last_usage`
is read on the serial path alone, since with concurrent rows its last call may
belong to another row.

## What counts as "transient"

A row whose call failed with a *transient infrastructure fault* -- a 429, a
5xx, a provider timeout that outlived its retries -- is excluded from the
score (so a throttled run is not ranked below an unthrottled one), counted in
`n_transient_errors`, and makes `is_complete` false.

**An exception raised by the agent under test is only eligible when something
shows it came from infrastructure**: a link in its cause chain was raised by a
provider SDK or HTTP client package (`openai`, `anthropic`, `google`, `httpx`,
`requests`, ...; see
`adapt_agent.optimization.evaluation.INFRASTRUCTURE_MODULES`), carries an HTTP
status attribute, or names an HTTP status in its message (`"Error code: 429"`,
`"503 Service Unavailable"`). Anything else -- an agent's own
`ToolTimeout("step budget exceeded")`, a bare `TimeoutError` from your tool --
is a **failure of that row**: scored 0, kept in the denominator, reported as an
error. (Up to 0.5.1 such a row was dropped, so an agent failing two rows of
three on its own timeouts printed `1.0000`.) A judge or metric call keeps the
generous classification, since its provider is the harness's own
infrastructure. Pass `retry=RetryPolicy(is_transient=...)` to decide yourself;
a custom classifier is honoured as given.

`report.completeness()` says how much of the dataset a score covers:

```python
{"rows_total": 3, "rows_scored": 3, "rows_errored": 2,
 "rows_dropped_transient": 0, "rows_metric_errors": 0}
```

`rows_scored` is the denominator of `score` and *includes* errored rows (they
score 0). The CLI prints this line for every run, and labels any aggregate
computed over a subset `PARTIAL` next to the number.

## Gating CI

`adapt evaluate` exits non-zero when a gate fails, so it can be a CI step:

| Exit | Meaning |
| --- | --- |
| `0` | ran; every gate passed |
| `1` | could not run: bad arguments, the target / dataset / judge failed to load, an empty dataset |
| `2` | command-line usage error (from argparse) |
| `3` | `--fail-under` missed |
| `4` | `--fail-on-error`: a row errored (agent raised, or a metric failed) -- **and always** when every row errored, or a metric failed on every row |
| `5` | `--fail-on-incomplete`: rows were dropped as transient -- **and always** when every row was |
| `6` | `--fail-on-regression`: worse than `--baseline`, or too few rows for `--regression-alpha` to tell; or `--fail-on-missing`: baseline rows or metrics are gone |

When several gates fail the most severe code wins (4, then 5, 3, 6), and every
failure is printed.

```yaml
# .github/workflows/evals.yml
- name: Agent evals
  run: |
    adapt evaluate "myapp.agents:build()" --data evals/golden.jsonl \
      --metric checks --extract-output --concurrency 8 \
      --fail-under 0.9 --fail-under tool_sequence=1.0 \
      --fail-on-error --fail-on-incomplete \
      --baseline evals/baseline.json --fail-on-regression --regression-alpha 0.05 \
      --output eval-results.json --junit eval-junit.xml
- uses: actions/upload-artifact@v4
  if: always()
  with: {name: eval-results, path: "eval-results.json\neval-junit.xml"}
```

* `--fail-under 0.9` gates **every** metric; `--fail-under exact_match=0.9`
  gates one (and overrides a bare value for it). An unknown metric name is an
  error, so a typo cannot disable a gate.
* `--fail-on-incomplete` is what makes the gate honest under throttling: a
  score over a subset can pass a threshold the full dataset would miss.
* `--concurrency N` runs N rows at once in a thread pool (the harness's
  `evaluate(concurrency=)`); results are identical, in row order.

### When the answers vary

Run an agent that calls a model twice, changing nothing, and some rows go from
right to wrong while others go from wrong to right. By default
`--fail-on-regression` fails on any row that dropped, which suits only an agent
that always answers the same. `--regression-tolerance` is no help with pass/fail
rows, since a row that flips drops by a whole point.

`--regression-alpha 0.05` asks whether the drops outweigh the gains by more than
chance explains, with the same [paired test](optimization.md#what-improved-means)
the optimisers use. An unchanged agent fails in at most 5% of comparisons,
however many metrics there are. Rows that moved are listed, but no single row
fails the gate. How often each gate fails, in simulation, for an agent that
passes nine rows in ten:

| Rows | Unchanged, default | Unchanged, `0.05` | 10 points worse, `0.05` | 20 points worse, `0.05` |
| --- | --- | --- | --- | --- |
| 30 | 89% | 1% | 16% | 54% |
| 50 | 97% | 2% | 33% | 79% |
| 100 | over 99% | 3% | 61% | 98% |
| 300 | 100% | 3% | 98% | 100% |

So a few dozen rows only show a large drop. Keep `--fail-under` as well: it does
not depend on the baseline. Below five rows (six or seven with several metrics)
no drop is large enough for the test, so the gate exits `6` and says there are too
few rows, rather than pass whatever happens.

* **Take the baseline from one ordinary run**, not the best of several. The 5% is
  an average over baselines, and a run that happened to go well can fail an
  unchanged agent one time in four. If that keeps happening, record a new one.
* **Replace the baseline when you accept a change**, not after every run that
  passes. Several small drops, each within chance of the last run, would
  otherwise add up unseen.

## Exporting results and comparing runs

```bash
adapt evaluate ... --output results.json     # full per-row results
adapt evaluate ... --junit junit.xml         # one testcase per row x metric
adapt evaluate ... --baseline results.json --fail-on-regression --regression-alpha 0.05
```

The same functions are importable:

```python
from adapt_agent.evaluation import compare_runs, load_results, to_json, to_junit

to_json(report, "results.json")                   # summary + completeness + every row
to_junit(report, "junit.xml", thresholds={"exact_match": 1.0, "judge": 0.6})
diff = compare_runs(report, load_results("baseline.json"), alpha=0.05)
diff.metrics            # {"exact_match": {"baseline": 0.92, "current": 0.88, "delta": -0.04}}
diff.regressed_rows     # [{"key": "id:w7", "metric": "exact_match", "baseline": 1.0, "current": 0.0}]
diff.p_values           # {"exact_match": 0.3125}: chance explains a drop like this one
diff.has_regression, diff.warnings
```

`tolerance` is how far a metric's aggregate may drop; `row_tolerance`
(defaults to `tolerance`) is the same for a single row. Left out, any drop is a
regression, which suits an agent that always answers the same, scored by
deterministic metrics. For any other, pass `alpha`
([when the answers vary](#when-the-answers-vary)): a metric then regresses only if
its rows dropped by more than chance explains, and by more than `tolerance` on
average over the rows both runs scored. Differences
below `1e-9` are float noise and never count. Baseline rows that are absent
from the current run are listed in `diff.missing_rows` and warned about, and
`compare_runs(..., fail_on_missing=True)` makes them a regression: deleting
the rows an agent fails is the cheapest way to raise its score. The same goes
for a whole metric the baseline scored and the current run does not
(`diff.missing_metrics`). Ids that repeat within a run are reported in
`diff.duplicate_rows`; repeats are compared in order of appearance, so a
regression behind a repeated id still counts.

* The JSON document holds `summary` (the report's `to_dict()` plus
  completeness, latency percentiles, usage) and one record per stored row:
  inputs, expected, output (each truncated to 4,000 characters), every score,
  error and error type, metric errors, latency, usage, and per-turn detail.
  `--json` on stdout prints the same summary with the rows and the gate
  results.
* JUnit: a case fails below its threshold (`--fail-under` values; default the
  harness's `failure_threshold`, 1.0) with expected / actual / input in the
  body; an agent exception is an `<error>`; a transient row is `<skipped>`,
  and so is a metric that did not apply to a row (no `expected`).
  The document is capped (5 MB by default): past the cap failure bodies are
  dropped, never cases, so the counts stay exact.
* Rows are matched across runs by their dataset **`id`** -- give rows one.
  Without it they are matched by position, which a `warnings` entry flags,
  because inserting a row shifts every match. A partial run on either side is
  flagged too.
