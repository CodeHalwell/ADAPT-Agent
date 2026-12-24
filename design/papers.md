# Papers worth building on

**Status:** ideas; nothing here is built · **Date:** 23 December 2026

These came up while the library's principles were being checked against the
literature ([`docs/principles.md`](../docs/principles.md)). They are ranked by
what each would add for the work it takes. Most of the papers are preprints, and
their figures are the authors' own, on their own models and tasks.

*Small* means one module, and no change to what a run does unless asked. *Medium*
means several modules, or a new default. *Large* means a change to how a verdict
is reached.

| | Idea | Where | Size |
| --- | --- | --- | --- |
| 1 | [Protected rows](#1-protected-rows) | `optimization/optimizers.py` | small |
| 2 | [A margin of error for the judge](#2-a-margin-of-error-for-the-judge) | `optimization/calibration.py` | small |
| 3 | [Check the rows before the agent](#3-check-the-rows-before-the-agent) | `optimization/evaluation.py` | small |
| 4 | [Approval by default for MCP tools](#4-approval-by-default-for-mcp-tools) | `harness/mcp.py` | small, then medium |
| 5 | [Summaries that keep the user's words](#5-summaries-that-keep-the-users-words) | `harness/context.py` | small |
| 6 | [One strict reading of a call](#6-one-strict-reading-of-a-call) | `core/messages.py`, `harness/tools.py` | small |
| 7 | [Copied answers in rewritten prompts](#7-copied-answers-in-rewritten-prompts) | `optimization/proposers.py` | medium |
| 8 | [Break the reward on purpose](#8-break-the-reward-on-purpose) | `harness/rewards.py` | medium |
| 9 | [Charge for length only where it teaches](#9-charge-for-length-only-where-it-teaches) | `harness/tinker.py` | small |
| 10 | [How big the gain is](#10-how-big-the-gain-is) | `optimization/significance.py` | medium |
| 11 | [A run log that can refuse](#11-a-run-log-that-can-refuse) | `harness/runlog.py` | medium |
| 12 | [Cheaper candidates in order](#12-cheaper-candidates-in-order) | `optimization/optimizers.py` | large |
| 13 | [Stopping early](#13-stopping-early) | `optimization/optimizers.py` | large |

## 1. Protected rows

**Found:** a prompt optimiser raised average accuracy in four of five runs, and
all five runs lost 3 to 17 of the 59 safety cases that the first prompt had got
right. When every candidate that failed a named check the first prompt had passed
was turned down, one run ended on a better prompt with two such losses, and the
other four kept the first prompt ([gepa-guard](https://arxiv.org/abs/2612.27693)).

**Here:** mark rows as protected. A candidate that fails one the untuned agent
passes is not accepted, in the search or in the final verdict, and the result
names the row. `constraints=` bounds an average, so today one lost safety case can
hide behind it.

**Not shown:** the data was synthetic and the model small (1.7B), and four of the
five guarded runs found nothing better than the first prompt. An agent that
answers differently each time needs a rule for what counts as failing. Nor are
rows enough: where safeguards overlap, one can be deleted with no harm to see
until the model changes, and two of three prompts that kept every safety rule word
for word still failed under a weaker model
([Masked Erosion](https://arxiv.org/abs/2610.38392)).

## 2. A margin of error for the judge

**Found:** a judge's pass rate can be corrected from its error rates on labelled
rows, with an interval that counts the doubt in both
([Lee et al.](https://arxiv.org/abs/2511.21140), after
[Rogan and Gladen, 1978](https://doi.org/10.1093/oxfordjournals.aje.a112510)). One
published attack rate moved from 34.0% to 27.0%, with an interval of 15.1% to
39.0%, six times as wide as the one that ignored the judge's mistakes
([Rizzuto et al.](https://arxiv.org/abs/2612.25066)).

**Here:** `JudgeCalibration` would carry an interval for kappa, and
`adapt calibrate --min-kappa` could ask for the low end of it. A second function
would take a report and a calibration and give the corrected rate.

**Not shown:** the correction holds only while the labelled rows look like the ones
being graded. A new prompt changes what the judge sees.

## 3. Check the rows before the agent

**Found:** to train INTELLECT-4, a synthetic science task had to give its reference
solution 1 and an empty answer 0. A coding task's tests had to pass the reference
solution, and turn down the unchanged code, plausible wrong patches and known
cheats. Rows and graders can matter more than models: the authors' repaired copy
of one public benchmark gave the same six models 15 to 24 points more than the
original, where 14.5 points lay between the best and the worst
([INTELLECT-4](https://arxiv.org/abs/2612.35428)).

**Here:** before the agent runs, `adapt evaluate --check-rows` would score three
answers to each row: the expected one, an empty one, and the one expected of
another row. The first should get full marks and the others none, and any row or
metric where they do not would be listed. With plain metrics this costs nothing.
`check_reward` does the same for training, with scripts you write.

**Not shown:** what the checks were worth is not measured, and the two sets of
scores may differ in more than the repairs. Rows that share an answer, or have
more than one, need an exception.

## 4. Approval by default for MCP tools

**Found:** 60.7% of the pairs of destructive tool and application studied could run
with nobody asked. If applications asked about every tool not marked read-only or
non-destructive, 5.4% could
([Yao et al.](https://arxiv.org/abs/2611.02527)). An approval also goes stale: more
than a quarter of 21,902 recorded changes to servers let a tool accept arguments
its approved version refused, and eight of nine hosts remembered approvals by name
([Luo et al.](https://arxiv.org/abs/2612.25397)).

**Here:** first, `MCPServer` would read `readOnlyHint` and `destructiveHint`, and
could be told to ask for approval of anything not marked read-only. Then it could
save each tool's approved description and schema, ask again when the description
changes, and go on checking arguments against the approved schema.

**Not shown:** hints are the server's own word, so they may only tighten the gate.
A saved definition says nothing of code that changed behind it
([Kan et al.](https://arxiv.org/abs/2611.01976)).

## 5. Summaries that keep the user's words

**Found:** an instruction not to delete without approval was gone after
summarising in 28 of the 30 sessions that went wrong. Repeating it straight
afterwards cut violations from 30% to 13%
([Wang et al.](https://arxiv.org/abs/2608.11242)). When permissions were worked out
from a summary, an attacker's account number was allowed in 91% of cases; from the
user's own words, in none ([Fei et al.](https://arxiv.org/abs/2611.32194)).

**Here:** `Summarize(keep_user_messages=True)` would carry the user's earlier
messages word for word beside the summary, up to a size, and mark which is which.

**Not shown:** 13% is not none. Limits that matter belong in a policy rule.

## 6. One strict reading of a call

**Found:** the guard, the framework and the tool may each read the same JSON
differently, for example where a field appears twice, so a guard can approve one
call while another runs. 558 of 4,693 published MCP schemas gave different
arguments or verdicts from one component to the next. Reading the call once,
keeping only the fields that were approved and handing on that copy stopped all
7,412 test inputs ([Oops! I Parsed It Again](https://arxiv.org/abs/2611.30624)).

**Here:** the arguments are already read only once. What is missing is refusing a
repeated field, where the last copy counts today, and dropping or refusing fields
that an MCP tool's schema does not declare, which are passed on today.

**Not shown:** some tools rely on undeclared fields, so this needs a switch.

## 7. Copied answers in rewritten prompts

**Found:** nearly half of one winning prompt was a memorised answer key, which
earned nothing even on the questions it came from. What carried over to new topics
was feedback given per criterion; with a single score, the gain on new topics was
negative ([Lumer et al.](https://arxiv.org/abs/2610.12601)).

**Here:** the proposer is shown failing rows with their expected answers. Compare
each rewritten prompt with those answers, report the matches, and leave the
matching rows out of the comparison, as is done for few-shot blocks. Pass each
metric's own score to the proposer as well as the headline one.

**Not shown:** it is one agent on one task, with three seeds.

## 8. Break the reward on purpose

**Found:** altering stored correct runs and asking whether the grader still passed
them turned up 527 places to look at in one benchmark
([Jang](https://arxiv.org/abs/2612.25276)). Which loophole a model found first
was predicted by how often the untrained model tried it, times how often the judge
paid for it, in 12 of 12 runs ([Lyu et al.](https://arxiv.org/abs/2611.29651)). A
model set to attack a grader, with another to mend it, closed holes that stronger
models would have used ([Zeng et al.](https://arxiv.org/abs/2610.15924)).

**Here:** `check_reward` plays the cheats you write. It could also make some, by
dropping, repeating and altering the calls of an honest run, and list those that
still score 1. A dry run of the untrained policy could show which are likely.

**Not shown:** an altered run may still be right, so each one needs reading.

## 9. Charge for length only where it teaches

**Found:** in training INTELLECT-4, a run lost a little of its reward for each token
it wrote or newly read, but only in groups where some runs passed and some failed.
Where all fail, such a charge pays for giving up early. A run that hit a limit got
a fixed -1, below any honest failure. At the highest effort, the pass rate rose by
10 points over the first 600 steps while tokens fell by 17%; after that both rose
([INTELLECT-4](https://arxiv.org/abs/2612.35428)).

**Here:** a `Reward` looks at what a run did, not at what it took.
`Training(token_cost=...)` could take the charge off in `trajectory_group`, which
sees all the runs of a task together. `Collected.summary` could show the tokens of
solved and unsolved runs, to set it by. A run that reaches a limit is graded on what
it left behind today, and would need a floor of its own.

**Not shown:** no run without these exceptions is reported. The price of a token was
fitted to one model's own trade between passes and tokens.

## 10. How big the gain is

**Found:** the score a search ends on overstates the gain, by 13 to 20 points with
16 rows and 1 to 5 with 256 ([Hu and Tang](https://arxiv.org/abs/2610.09239)). A
lower bound that allows for the selection can be had from the same rows, by
tilting the data and taking the largest statistic
([Rink and Brannath](https://arxiv.org/abs/2210.13206)).

**Here:** when the p-value is corrected, no interval is given, because the plain
one would contradict the verdict. This would supply one: "at least 4 points" says
more than `improved=True`. The same method would put an interval on a cost run's
loss.

**Not shown:** tilting breaks down when no row changed, so it needs the same worst
case that the margin test adds.

## 11. A run log that can refuse

**Found:** confirming a decision before its record was safely stored lost records
in each of five crashes, and the log still passed its integrity check. Storing it
first lost none, and took about 45% of the time of a decision
([Shaw](https://arxiv.org/abs/2611.40782)).

**Here:** `RunLog(required=True)` would write each decision before the call runs,
and block the call if it cannot. The default would stay as it is.

**Not shown:** the cost was measured on one database design.

## 12. Cheaper candidates in order

**Found:** use some rows to pick the best trade-offs and put them in order, then
test them on the others, one after another at the full level, until one fails.
There is then no charge for how many were tried
([Pareto Testing](https://arxiv.org/abs/2210.07913), building on
[Learn then Test](https://arxiv.org/abs/2110.01052)).

**Here:** a run for cost divides `alpha` by the number of candidates, so the best
of 20 needs 297 rows where one alone needs 149.

**Not shown:** the experiments had thousands of rows. Splitting a few hundred could
lose more than it saves, so measure it with `scripts/verdict_error_rates.py`
first.

## 13. Stopping early

**Found:** tests exist that may be looked at after every row without raising the
error rate, for comparing two agents
([Bielakova](https://arxiv.org/abs/2612.17256)), for ranking several
([Gao et al.](https://arxiv.org/abs/2609.32248)) and for deciding when a
self-improving loop has stopped improving
([Yin et al.](https://arxiv.org/abs/2610.04756)).

**Here:** a hopeless candidate could be dropped after a few rows, which is where
most of a search's cost goes.

**Not shown:** such tests need more rows than a fixed one to reach the same
verdict, and the correction for many candidates would have to be worked out again.

## Also considered

- **A fence:** take the risky tools away at the first untrusted read and never give
  them back, which is proved safe for a wide class of attacks
  ([Dongol](https://arxiv.org/abs/2611.11506)). A policy rule on
  `state['tainted']` does this already; a shorter way to write it might help.
- **A check for skills that say not to ask**
  ([Sanko and Tian](https://arxiv.org/abs/2610.37734)). Useful as a warning, but
  existing scanners caught at most 46% of them, and a model given the authors' own
  definitions 61%.
- **Trying a command in a sandbox before approving it**
  ([Caper](https://arxiv.org/abs/2610.40753)). It gave the lowest rate of harm of
  seven systems, but needs a sandbox, which this library leaves to others.
- **Signed, independently checkable records**
  ([Tracekit](https://arxiv.org/abs/2609.35659)). The signer has to live outside the
  agent's process, so it is a separate tool.
- **Exact intervals for matched pairs**
  ([2602.20498](https://arxiv.org/abs/2602.20498)). Not suitable: it assumes one
  outcome per pair member, and here every row is scored under both settings.
- **Letting the model call tools from code** ([INTELLECT-4](https://arxiv.org/abs/2612.35428)).
  The same weights passed 72% of a set of terminal tasks this way, and 63% and 67%
  in two ordinary harnesses, but it is the way they were trained. It needs a
  sandbox, which this library leaves to others.
