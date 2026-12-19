# Does the saved configuration improve the agent?

Run from the repository root with Python 3.11 or newer. The first command uses
the published package in an isolated environment. The second uses this checkout.

```bash
uv run --no-project --with adapt-agent==0.7.0 python examples/16_measure_performance.py suppliers --require-gain
PYTHONPATH=. uv run --no-project --with adapt-agent==0.7.0 python examples/16_measure_performance.py suppliers --require-gain
```

The script prints the imported package path. With the wheel already installed
in `.venv`, run `.venv/bin/python -E examples/16_measure_performance.py suppliers`.
Use `--output dist/my-run` to retain results. Give each run a new directory.

## What happened on 12 December 2026

Both examples use synthetic cases. Each split has 16 distinct inputs. Scores
count correct decisions. The last column tests the difference between the two
agents on the same final cases using ADAPT's one-sided paired test.

| Agent on 0.7.0 | Train | Validation | Final test after reload | Final p |
|---|---:|---:|---:|---:|
| Supplier matcher | 8 → 15 | 8 → 13 | **8 → 14** | 0.015625 |
| Local Qwen 3.5 2B | 8 → 13 | 8 → 13 | **8 → 12** | 0.0625 |

**Supplier matching.** The [matcher](suppliers.py) uses Python's
`get_close_matches` against a fixed supplier directory. It sees only the
invoice name. The search compared five thresholds and moved the cut-off from
0.60 to 0.85. Six incorrect links went to manual review and no correct link was
lost. Two lookalikes still slipped through. Windmill Engineering matched
Tidemill Engineering and Eastgate Stationery matched Westgate Stationery.

**On-call triage.** The [agent](on_call.py) decides whether to page the
payments team or queue a ticket. It sends no notifications. The policy pages
for a failed overnight settlement or a complete loss of payments in production.
The grid tested four supplied prompts with and without a keyword filter.
The selected configuration kept the original prompt and queued unrelated
tickets before calling the model. This saved four model calls on the final
set (16 → 12). The accuracy gain was inconclusive at 5%. The four remaining
errors were unnecessary pages.

## Try the local model and challenge the result

Use a running local Ollama instance with `qwen3.5:2b` already available.
The script calls only the local [chat endpoint](https://docs.ollama.com/api/chat)
on port 11434. It uses temperature 0, seed 7, one measurement per setting
and up to eight generated tokens per ticket. The run uses at most 192 agent
calls on these cases, including validation and final replay. The filter can
answer without calling the model.

```bash
.venv/bin/python -E examples/16_measure_performance.py on_call --output dist/desk
.venv/bin/python -E examples/16_measure_performance.py on_call \
  --replay dist/desk/candidate.json --data examples/performance/on_call_challenge.jsonl \
  --output dist/challenge
```

The second command needs a candidate that passed validation. It skips search.
The [eight extra tickets](on_call_challenge.jsonl) deliberately avoid the
filter's keywords. On the recorded run the original agent got 5/8 right and
the candidate got 4/8. **It missed all four genuine outages.** Keep the
baseline for this task. These targeted cases show a failure mode and do
not estimate its frequency.

## How to read a run

1. [The experiment](experiment.py) checks for repeated inputs across all splits,
   ignoring case and extra spaces. It rejects failed rows and incomplete reports.
2. `GridSearchOptimizer` compares candidates on `train`. Each trial's p-value
   compares it with the incumbent at that point. `search.json` records all settings.
3. The optimiser checks the selected candidate against the original agent on
   `validation`. Only a verified candidate gets a `candidate.json`. If none
   qualifies, the test cases stay unused.
4. Two fresh agents run on `test`. One loads the saved settings. `baseline.json`
   and `replay.json` contain every answer, score and latency. `comparison.json`
   records wins, losses, the paired p-value and a 90% interval for the change.
   `--require-gain` exits 1 unless this last test confirms a gain at 5%.
   A saved candidate alone means it passed validation.

Use `--data` to substitute a JSONL file in the format of
[suppliers.jsonl](suppliers.jsonl) or [on_call.jsonl](on_call.jsonl).
Each row needs a text `input`, an `expected` decision and a `split` of
`train`, `validation` or `test`. For `--replay`, supply only new `test` rows.
Keep related cases together and use fresh test cases after changing the
agent in response to results. With 16 final cases even four wins and no
losses fall short of the threshold.

See the [0.7.0 code review](REVIEW.md) for four runnable checks covering
validation leaks, missing row scores, stale checkpoints and repeated folds.

## Workflow coverage

From this checkout, try all five versions of the supplier task or inspect a
single shape. Pick a new directory each time you keep reports.

```bash
PYTHONPATH=. .venv/bin/python examples/17_workflow_optimisation.py --output dist/teams
PYTHONPATH=. .venv/bin/python examples/17_workflow_optimisation.py fan_out
```

The [example](../17_workflow_optimisation.py) uses the same 48 cases in each
shape. All five selected 0.85, passed validation at 13/16 versus 8/16, and
scored 14/16 versus 8/16 after reload. These are five integrations of the
same task. They do not establish that a larger team improves on one agent.

| Shape | What happens |
|---|---|
| `single` | One matcher chooses a supplier or asks for review. |
| `sequence` | Normalise the name before looking it up. |
| `fan_out` | Check exact and approximate matches concurrently, then prefer the exact match. |
| `group_chat` | A matcher proposes a name and a reviewer checks catalogue membership. |
| `graph` | Stop on a known supplier and route other names to the matcher. |

### Reproduce the SDK checks

The test matrix in `tests/test_framework_workflows.py` runs those five shapes
using real SDK objects with deterministic local responses. Multi-agent cases
use two separate SDK instances and change only the writer's prompt or goal.
Five training and five distinct validation inputs exercise selection, restoration,
export and replay. The Claude test injects the query stream. No live model,
CLI login or paid API is used. Scores in these tests measure whether a setting
reaches the intended component. Use a separate dataset to assess model quality.

| Extra | Minimum tested | Latest tested on 12 December 2026 |
|---|---|---|
| `microsoft-agent-framework` | core 1.20.0 | core 1.27.0 |
| `langgraph` | 1.2.12 with LangChain 1.2.11 | 1.3.3 with LangChain 1.6.0 |
| `google-adk` | 2.8.0 | 2.16.1 |
| `openai-agents` | 0.22.1 | 0.27.0 |
| `pydantic-ai` | 2.62.0 | 2.81.0 |
| `crewai` | 1.0.0 | 1.15.52 |
| `claude-agent` | SDK 0.2.177 | SDK 0.2.193 |

Use one environment per framework. For example, from the repository root run

```bash
uv run --isolated --extra dev --extra langgraph python -m pytest -q -o addopts= \
  tests/test_framework_workflows.py tests/test_real_langgraph_workflows.py -k langgraph
```

The matrix uses ADAPT's `AgentWorkflow`. To test a native SDK workflow, use
the corresponding file from the [test directory](../../tests/) and filter
in the command above.

| Native SDK workflow | Test file | Filter |
| --- | --- | --- |
| Microsoft workflows, including group chat and concurrent builders with `agent-framework-orchestrations` 1.4.2 | `tests/test_real_microsoft_workflows.py` | `-k microsoft` |
| Google ADK teams and graphs | `tests/test_real_adk_workflows.py` | `-k "adk or google"` |
| Pydantic Graph | `tests/test_real_pydantic_graph.py` | `-k pydantic` |
| Compiled LangGraph graphs | `tests/test_real_langgraph_workflows.py` | `-k langgraph` |
| OpenAI handoffs | `tests/test_real_openai_handoff.py` | `-k openai` |
| Standalone CrewAI agent | `tests/test_real_crewai_single.py` | `-k crewai` |

The [Claude CLI test](../../tests/test_real_claude_cli.py) uses the SDK's
bundled binary and checks the actual system prompt sent to a local HTTP stub.
It needs permission to listen on loopback. It uses a temporary home and a
placeholder key.
