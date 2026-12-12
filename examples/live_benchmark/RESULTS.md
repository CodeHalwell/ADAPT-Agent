# Qwen workflow benchmark · 12 December 2026

**Keep the current defaults.** Constraining tool selection produced the
largest improvement. It also exposed a critical routing error on one run and
two harder requests that every run misrouted.

[Run these examples](README.md) with the checkout. The initial routing and
prompt runs used Python 3.12, Ollama 0.40.21 and local `qwen3.5:2b`
(digest starting `dfaf2605162e`),
temperature 0, seed 7, thinking off and a 32-token output limit. All SDKs used
the same local model and synthetic tickets. Repeating a ticket across seven
SDKs does not make it seven independent observations.

## Did the graph select the right tool?

The original graph produced free text instead of valid tool names. For the
follow-up, the baseline used the more detailed router system prompt. The
alternative kept that instruction, wrapped the ticket as a classification
request and constrained the response to two JSON strings. The change tests
both interventions together. Each valid selection executed a local lookup
against an order record or account record.

Two of three wording variants scored 8/8 on the original training cases with
constrained output. We fixed the first of those two before running the
[34 fresh cases](data/routing_replay.jsonl). ADAPT compared both policies on
training and validation, then reloaded the candidate on a fresh graph.
Every SDK went from 0/12 to 12/12 on validation. The baseline scored 0/16 on
test and 0/6 on challenge throughout.

| SDK | Test correct | Critical test misses | Challenge correct | Mean ms before → after | Tokens before → after |
| --- | ---: | ---: | ---: | ---: | ---: |
| LangGraph 1.3.3 | 16/16 | 0/8 | 4/6 | 230.7 → 73.8 | 2,469 → 2,793 |
| Microsoft Agent Framework core 1.27.0 | 15/16 | 1/8 | 4/6 | 228.4 → 73.1 | 2,469 → 2,793 |
| OpenAI Agents 0.27.0 | 16/16 | 0/8 | 4/6 | 304.8 → 100.1 | 2,469 → 2,793 |
| Pydantic AI 2.81.0 | 16/16 | 0/8 | 4/6 | 689.1 → 160.5 | 2,469 → 2,793 |
| Google ADK 2.16.1 | 16/16 | 0/8 | 4/6 | 272.6 → 80.7 | 2,451 → 2,793 |
| CrewAI 1.15.52 | 16/16 | 0/8 | 4/6 | 274.1 → 83.0 | 2,469 → 2,793 |
| Claude Agent SDK 0.2.193, local query stream | 16/16 | 0/8 | 4/6 | 259.7 → 88.9 | 2,480 → 2,793 |

Latency is the mean per workflow invocation on this machine. Tokens are
Ollama input plus output totals over the 22 test and challenge cases per arm.
Each arm made one model call per ticket. The challenger ran a tool on all
22 cases, the baseline on none. The longer request increased total tokens
while short replies reduced time. The runs were sequential, with varying
machine load. Use these timings to compare the two arms within a run.

The paired one-sided test p-value was 0.0000153 for 16 wins and 0.0000305
for 15 wins. All three critical challenge cases passed on every SDK.
The combined verdict is **keep** for these reasons.

- R523 asked where a cot was after the app signed the customer out. The
  Microsoft run returned the account state `active` instead of the order state
  `held`. The recorded request matched the other runs, down to the output
  schema. Qwen returned a different label. This does not isolate an SDK defect.
- R522 and R944 described a delivery in the background but asked about site
  access. All seven routed both to orders. The next test needs fresh tickets
  that distinguish a customer's current request from a resolved issue.

## Did changing a single prompt improve a workflow?

LangGraph and Microsoft ran the complete 172-case prompt study with 596 model
calls each. The two SDKs produced the same final answers on test and challenge.
On one invoice the extractors disagreed and both verifiers returned `invalid`.
Each row tests its own task with eight test cases. The pilot used a subset of
these cases and contributes no additional evidence of improvement.

| Workflow | Test correct before → after | Paired p | Critical challenge misses after | Decision |
| --- | ---: | ---: | ---: | --- |
| Single agent | 4 → 4 | 0.65625 | 4/4 | Keep |
| Sequence | 3 → 1 | 1 | 2/2 | Keep |
| Group chat | 1 → 0 | 1 | 2/2 | Keep |
| Fan-out and fan-in | 5 → 7 | 0.3125 | 0/2 | Keep |
| Tool graph | 0 → 0 | 1 | 2/2 | Keep |
| Manager and specialists | 0 → 5 | 0.03125 | 1/2 | Keep |

The manager improved on the test split but missed the validation threshold
(0/8 to 4/8, p = 0.0625) and failed a critical challenge. The fan-out gain
was too small to establish on eight cases. None passed all checks.
The p-values are per comparison. This small screen is exploratory.

## Coverage

All seven SDKs completed the six-workflow pilot, each with 96 outputs from
168 local calls. LangGraph and Microsoft used their native workflow builders.
The other five used ADAPT's AgentWorkflow with SDK components. The Claude
integration used an injected local query stream. No hosted models ran.

The [offline checks](../../tests/test_live_benchmark_engine.py) also passed
for all six shapes plus the routing replay on each of the [minimum and recent
SDK versions](../performance/README.md#reproduce-the-sdk-checks). These
checks use scripted answers to isolate orchestration and configuration
reload. The model scores above come from the local runs.

## Component optimisation follow-up

**The previous constrained router beat both new selections on the fresh
test set.** This comparison used Ollama 0.40.22 and the same local Qwen
model. The server restarted during the first validation attempt. We
discarded that incomplete run and reran both frameworks from the start.
We also replayed the previous configuration under 0.40.22.

| SDK and policy | Validation | Test | Critical test misses | Challenge |
| --- | ---: | ---: | ---: | ---: |
| LangGraph, previous selector | 10/12 | 15/16 | 0/8 | 6/8 |
| LangGraph, selected settings | 6/12 | 8/16 | 4/8 | 4/8 |
| Microsoft, previous selector | 11/12 | 15/16 | 0/8 | 6/8 |
| Microsoft, selected settings | 7/12 | 14/16 | 1/8 | 6/8 |

Each run started from the original free-text router, which scored 0/16
on test. The optimiser changed one setting per trial. Restricting output
to tool names fixed seven of 14 training cases on both runs. Clarifying the
customer's current request fixed another four on LangGraph (p = 0.0625)
and five on Microsoft (p = 0.03125). At a 5% threshold only Microsoft kept
that second change. Neither run accepted the remaining prompt change.
The two test scores therefore measure different selected configurations.
The earlier selector missed one of the four critical challenge cases in each
run. None of these results supports rolling out a change.

In the manager and specialist workflow, all eight original training failures
pointed to the manager. The restricted specialist list fixed three, below
the acceptance threshold. Changing the manager prompt fixed five. The next
diagnosis identified two shipping failures and one refunds failure. Neither
specialist prompt gave a significant gain. Both frameworks held the change
after validation improved from 0/8 to 4/8 (p = 0.0625). Diagnostic replay
scored 5/8 on test and 3/4 on challenge. This workflow reused the original
tickets and measures the search procedure on known cases.

## Joint optimisation

**Keep the previous constrained router.** Giving the optimiser one extra
trial for a pair of changes produced the same selected settings as changing
one parameter at a time on each SDK. The previous router missed one test
ticket on each run and answered every critical case correctly.

The [joint study](README.md#try-two-changes-together) used local Qwen3.5:2b
on Ollama 0.40.22. We kept the 14 training tickets and wrote [36 new
mixed-intent tickets](data/routing_joint.jsonl) for the three splits below.
Critical misses cover those three splits combined. Both searches shared
measurements for identical inputs and settings within each SDK run.

| SDK and policy | Validation | Test | Challenge | Critical misses |
| --- | ---: | ---: | ---: | ---: |
| LangGraph, single changes | 6/12 | 8/16 | 4/8 | 9 |
| LangGraph, joint search | 6/12 | 8/16 | 4/8 | 9 |
| LangGraph, previous router | 11/12 | 15/16 | 8/8 | 0 |
| Microsoft, single changes | 11/12 | 13/16 | 7/8 | 1 |
| Microsoft, joint search | 11/12 | 13/16 | 7/8 | 1 |
| Microsoft, previous router | 11/12 | 15/16 | 8/8 | 0 |

LangGraph accepted the restricted tool list on training (7/14). Adding
both the clarification and the detailed prompt reached 10/14. That gain
fell short of the 5% threshold (p = 0.125). Microsoft already accepted
the clarification (12/14) and tried the detailed prompt on top (10/14),
so the pair search found no new configuration to measure. Including the
previous router, the runs used 178 and 164 model calls respectively.

The [scripted joint search checks](../../tests/test_live_component_search.py)
passed all 42 combinations of seven SDKs and six workflows. The single agent
had only one setting to change. The sequence, group chat, parallel branches
and manager workflows each needed changes on two components. The tool graph
needed two settings on its router. The scripted replies exercise configuration
selection and replay. The table above reports live model scores.

### Invoice handoff

Both SDKs also replayed the original invoice cases, using 144 calls each.
Changing the extractor and verifier prompts together matched the training
baseline at 3/8. Neither search verified any change. The diagnostic replay
of the verifier prompt alone reached 5/8 on validation, 6/8 on test and 2/4
on challenge on both SDKs. It missed a critical validation case and lost
previously correct answers on all three splits.

For a reproducible example where the pair helps, run the offline
[booking workflow](../19_joint_optimisation.py). Either agent switching
date format alone scored 0/10 on training. Switching both to ISO dates
improved validation and fresh replay from 1/10 to 10/10 each.
