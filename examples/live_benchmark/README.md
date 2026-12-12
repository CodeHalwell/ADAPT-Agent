# Optimising a workflow with a local model

Start with the [measured results](RESULTS.md). The most useful example is a
customer support graph. A model chooses an order lookup or an account lookup.
ADAPT tests a different way to request that choice, saves the setting and
replays it on a new graph. The score depends on the record the tool returns.

## Try the routing experiment

Run from the repository root with Python 3.12 and Ollama on localhost. Check
`ollama list` for `qwen3.5:2b`, or pass another installed tag with `--model`.
The routing experiment requires JSON schema output. The runner never pulls
models. The examples use synthetic tickets and log complete prompts and replies.

The following commands use isolated SDK environments. Choose new output
directories on each run. Each full routing run makes 84 local model calls.

```bash
export OTEL_SDK_DISABLED=true LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
uv run --isolated --no-project --python 3.12 --with '.[langgraph]' \
  python -m examples.live_benchmark --framework langgraph --study routing \
  --mode full --max-calls 84 --output dist/routing/langgraph

uv run --isolated --no-project --python 3.12 --with '.[microsoft-agent-framework]' \
  python -m examples.live_benchmark --framework microsoft --study routing \
  --mode full --max-calls 84 --output dist/routing/microsoft

python -m examples.live_benchmark.compare dist/routing/langgraph dist/routing/microsoft \
  --output dist/routing/comparison.md
```

Use the same commands with any extra in the table. The comparison accepts
two to seven matching runs. Give it the reference directory first.

| Extra | `--framework` | How each workflow runs |
| --- | --- | --- |
| `langgraph` | `langgraph` | Compiled StateGraph with live model nodes |
| `microsoft-agent-framework` | `microsoft` | WorkflowBuilder with Agent executors and a local chat client |
| `google-adk` | `google-adk` | ADAPT AgentWorkflow with LlmAgent and an in-memory session |
| `openai-agents` | `openai-agents` | AgentWorkflow with the SDK Runner and a custom Model |
| `pydantic-ai` | `pydantic-ai` | AgentWorkflow with Agent and FunctionModel |
| `crewai` | `crewai` | AgentWorkflow with standalone agents and a local BaseLLM |
| `claude-agent` | `claude-agent` | AgentWorkflow with ClaudeAgentOptions and an injected query stream. This bypasses the Claude CLI. |

The adapters pass the same model instructions and user text to Ollama.
For example, the ADK callback removes the extra identity string it normally
adds. The SDKs orchestrate local model calls. No provider credentials are needed.

## Try the six workflows

The default pilot takes two cases from each split. It exercises the whole
workflow including configuration reload and cannot promote a setting.

```bash
uv run --isolated --no-project --python 3.12 --with '.[langgraph]' \
  python -m examples.live_benchmark --framework langgraph --mode pilot \
  --max-calls 176 --output dist/workflow-pilot/langgraph
```

Use `--shape` to select one row. For the complete prompt comparison use
`--mode full --max-calls 624` and a fresh directory. The runner checks the
worst-case call count before starting. Invalid routes can end a workflow early.

| Shape | Behaviour | Prompt varied |
| --- | --- | --- |
| `single` | Page on-call staff or queue a ticket | Triage |
| `sequence` | Extract the outstanding invoice amount, then apply a £500 threshold | Extractor |
| `group_chat` | Researcher, critic and editor take one turn each in a shared transcript | Researcher |
| `fan_out` | Read currency and payment terms concurrently, then join both fields | Payment terms |
| `graph` | Choose a lookup and return the matching record | Router |
| `hierarchy` | Delegate a ticket to a refunds or shipping specialist | Manager |

## Tune individual components

Use `--study components` for any of the six shapes. ADAPT tries one change at
a time on the current best workflow. It tests each role's alternative prompt,
a separate constraint on tool or specialist names where applicable and a
separate clarification of the graph routing request. The order follows
the first labelled errors on failed training cases. Once a change passes, the
next component is chosen from the remaining errors.

```bash
uv run --isolated --no-project --python 3.12 --with '.[langgraph]' \
  python -m examples.live_benchmark --framework langgraph --study components \
  --shape graph --check-previous-router --mode full --max-calls 164 \
  --output dist/components/langgraph

uv run --isolated --no-project --python 3.12 --with '.[microsoft-agent-framework]' \
  python -m examples.live_benchmark --framework microsoft --study components \
  --shape graph --check-previous-router --mode full --max-calls 164 \
  --output dist/components/microsoft

python -m examples.live_benchmark.compare dist/components/langgraph dist/components/microsoft
```

The graph trains on the eight original training tickets plus six earlier
challenge cases. Its 36 [mixed-intent cases](data/routing_components.jsonl)
are separate from the earlier study. The first 128 calls cover search,
validation and replay. The optional `--check-previous-router` spends 36 more
calls to run the earlier constrained policy against the same held-out cases.
It requires significant gains over that policy on validation and test, with
no newly wrong answers on any held-out split. The report records this under
`previous_router` in `graph/summary.json`.

For the manager and specialists, use `--shape hierarchy --max-calls 160`
and omit `--check-previous-router`. Other shapes reuse the original cases.
The entire six-shape component study allows up to 824 calls per SDK.

Inspect `search.json` for the order of the trials, component failure counts
and acceptance decisions. `trials.jsonl` contains each measurement and the
settings that produced it. If validation rejects a change, the runner still
replays it for diagnosis. If no change was accepted in training, it probes the
highest training score among the alternatives. Neither case can promote.

See the [offline example](../18_component_optimisation.py) for a two-trial
search with automatic workflow tracing and no model server.

## Try two changes together

The [booking example](../19_joint_optimisation.py) runs offline. For a local
model, use `--study joint` with any workflow. The graph command below uses the
same 14 training tickets as the component experiment and [36 fresh cases](data/routing_joint.jsonl)
for validation, test and challenge.

```bash
uv run --isolated --no-project --python 3.12 --with '.[langgraph]' \
  python -m examples.live_benchmark --framework langgraph --study joint \
  --shape graph --check-previous-router --mode full --max-calls 256 \
  --output dist/joint/langgraph

uv run --isolated --no-project --python 3.12 --with '.[microsoft-agent-framework]' \
  python -m examples.live_benchmark --framework microsoft --study joint \
  --shape graph --check-previous-router --mode full --max-calls 256 \
  --output dist/joint/microsoft

python -m examples.live_benchmark.compare dist/joint/langgraph dist/joint/microsoft
```

The runner first searches one setting at a time and stores that run under
`singles/`. It then allows one additional trial combining two settings.
If both searches need the same workflow settings on the same input, the
second uses the first measurement. The `reused` field in `trials.jsonl`
marks these rows. This keeps a different model draw from deciding the
comparison. The call limit is an upper bound before reuse.

The control uses the original workflow if the optimiser rejects all changes.
When the joint search also fails to verify a change, the report labels the
challenger as a diagnostic replay. Check `challenger.json` for the exact settings.
This can be a single change if it scored better than the pair in training.
A joint recommendation requires significant validation and test gains over
the control, with no new losses on validation, test or challenge. The
`--check-previous-router` flag adds the stronger routing policy as a second
control. Read `single_changes`, `previous_router` and `reasons` in
`graph/summary.json`. The Markdown comparison puts the scores side by side.

To test an actual two-agent handoff, use `--shape sequence --max-calls 216`,
omit `--check-previous-router` and choose a fresh output directory. This
reuses the invoice cases from the original prompt study.

To check joint search on all six workflows without a model server, run
the [scripted SDK tests](../../tests/test_live_component_search.py). Substitute
any SDK extra and its framework name from the table above.

```bash
uv run --isolated --no-project --python 3.12 --with '.[langgraph]' --with pytest \
  python -m pytest -q -o addopts= tests/test_live_component_search.py -k 'langgraph and joint'
```

## How to read a run

- For the prompt study, [tasks.py](tasks.py) defines each baseline and a single challenger. The
  [runner](experiment.py) gives ADAPT the live parameter for one component.
  It trains on one split and validates on another. Input duplicates are rejected
  after case and whitespace normalisation.
- For `--study routing`, both arms use the same router system instruction.
  Turning on `router.constrained` wraps the ticket in a classification request
  and limits JSON output to `orders` or `accounts`. The baseline uses the raw ticket
  and free text. Both tools have a record for each reference. Labels, critical
  flags and records stay out of the model input.
- `search.json` records the optimiser verdict. `challenger.json` stores the
  preselected alternative even if it failed validation, so failed changes
  can also be studied. Fresh agents replay both arms, alternating which runs
  first on successive test and challenge cases.
- `rows.jsonl` records answers, actual model requests, tool calls and elapsed
  times. `summary.json` records per-split paired scores, critical failures,
  intermediate errors, route hits, truncated replies and token usage. False
  endorsements count explicit support for an unknown or contradicted delivery
  claim. This measure covers only that error.
- `--max-mean-tokens` and `--max-mean-ms` constrain the challenger on each
  held-out split. `--gbp-per-million INPUT OUTPUT` estimates cost at the supplied
  token rates. Otherwise cost is left blank. Token counts come from Ollama.
- A full run can recommend `promote` only after ADAPT verifies validation and
  the paired test gain is significant at 5%. Validation, test and challenge
  must have no critical misses, newly wrong answers, drop in routing accuracy,
  truncated challenger replies or exceeded limits. The combined verdict also
  requires all SDKs to pass and agree on test and challenge answers and tools.
  This writes reports only. It never changes a deployed agent.

Keep the final test set separate when developing alternatives. Once a failure
has informed a change, collect fresh cases to measure the new version.
