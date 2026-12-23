# Principles and Evidence

What this library takes to be true about measuring, guarding and running agents,
and what the research says about it. Each rule was checked against the
literature in December 2026. Where the library did not live up to one it was
changed, and that is marked **Changed**. Where it still falls short, that is
marked **Open**.

Two cautions. Most of the papers are recent preprints, and their figures are the
authors' own, on their own models and tasks. The figures for this library come
from made-up agents whose true quality is known; `scripts/verdict_error_rates.py`
measures most of them again.

---

## Measuring and tuning

### A higher average is not an improvement

An optimiser keeps a change only when a [paired test](optimization.md#what-improved-means)
says the gain is more than chance would give. On a public leaderboard, 11 of 40
comparisons between models were too close for its own questions to settle
([Kotawala, 2026](https://arxiv.org/abs/2605.30315)).

On pass/fail scores the test asks for nothing but independent rows, and answers
the question that matters, whether the average moved
([Sudijono et al., 2026](https://arxiv.org/abs/2611.24821)).

**Changed:** the guide now says what the test assumes about graded scores. It
takes gains and losses to be alike in size, so a few rare, large losses can slip
past it.

### The row is the unit, not the run

Asking the same question ten times shows how steady the agent is on that
question, not how it does on others. In several studies the answers to one
question had a correlation of 0.3 to 0.7
([Bielakova, 2026](https://arxiv.org/abs/2612.17256)). So `repeats=` averages a
row's runs into one number, and the test counts rows.

### The best of many flatters itself

Pick the best of fifty prompts and its score is partly luck, even if all fifty
are equal. In one study, self-improving loops finished 13 to 20 points above
their score on new questions when they chose on 16 questions, and 1 to 5 points
above when they chose on 256
([Hu and Tang, 2026](https://arxiv.org/abs/2610.09239)). The winner is therefore
tested as the best of everything tried, by the max-statistic method of Westfall
and Young (1993), with each gain in units of its own noise as Hansen
([2005](https://doi.org/10.1198/073500105000000063)) advises.

**Changed:** an agent that does not answer the same way twice used to be exempt,
because its final scores are measured afresh. That removes the luck of the
answers but not of the rows. With nothing better to find, 10% to 21% of runs
still reported an improvement; now at most 4% do.

### Rows the search never saw count for more, if there are enough

Across 21 settings where an optimised agent had gained significantly, at least
54% of the gain was, on average, overfitting to the tasks it was tuned on
([Ding et al., 2026](https://arxiv.org/abs/2610.22466)). So only a gain on
held-out rows is called `verified`. A hold-out too small to confirm anything is
not taken, as it would mostly throw real gains away.

**Changed:** the guide recommended [cross-validation](optimization.md#cross-validation-for-small-sets)
where there are many candidates. It confirms a real gain less often there than
the corrected test on the training rows (44% of runs against 57%), and the guide
now says so.

### "As good as" needs a test of its own

Finding no difference is not the same as showing there is none. To call a cheaper
agent as good, the test asks how likely its scores would be from one that loses
exactly the `margin`, as Tango (1998) and
[Lloyd and Moldovan (2008)](https://doi.org/10.1002/sim.3229) do for paired
pass/fail results. That takes many rows: 149 for a margin of 0.02, even if no
answer changes.

**Changed:** the earlier test let a few unchanged answers stand as proof. A
candidate that really lost the margin was reported as an improvement in 6% to 27%
of runs, and now in about 3% or less. The saving was not tested at all, so the
cheapest of five that cost the same came out as a saving in 83% of runs, and now
in about 4%. Savings do need checking. When five methods were set to make
agents cheaper, only 3 of the 15 pairs of method and benchmark that reached the
final test used fewer tokens at equal or better quality
([Li et al., 2026](https://arxiv.org/abs/2612.22689)).

### A judge is an instrument, with an error of its own

- **It is not steady.** With the version pinned and the temperature at zero,
  judges changed from 0.13% to 9.7% of their verdicts from one run to the next
  ([Ayyagari, 2026](https://arxiv.org/abs/2609.33044)). `samples=` averages
  several.
- **It favours its own.** In one study all eight judges ranked their own model's
  answers higher than other judges did
  ([Ansari et al., 2026](https://arxiv.org/abs/2611.18616)). The model that
  [rewrites prompts](optimization.md#who-marks-the-homework) should not be the
  one that marks them.
- **It is wrong some of the time.** Correcting for that can move a result a long
  way, and widens its margin of error: a reported attack rate of 34% became 27%,
  give or take 12 points
  ([Rizzuto et al., 2026](https://arxiv.org/abs/2612.25066)).
  [Calibrate it](evals.md#making-a-judge-trustworthy-and-cheaper) against people
  first.

**Changed:** the guide now says how rough an agreement figure from fifty labels
is. **Open:** the calibration report gives no margin of error, and a judge's pass
rate is not corrected for its mistakes.

### An agent must not be marked on answers it was shown

Few-shot examples are copied from the dataset, so the rows a block copied are
[left out](optimization.md#few-shot-demonstrations-are-scored-on-other-rows) when
it is judged. Rewritten prompts are harder to police. In one optimised prompt
nearly half the text was a memorised answer key, which earned nothing even on the
questions it came from
([Lumer et al., 2026](https://arxiv.org/abs/2610.12601)).

**Open:** nothing here looks for copied answers in a rewritten prompt. Read
`best_config` before you ship it.

---

## Guardrails

### Detection is a filter, not the boundary

Attackers who adapted to the defence in front of them beat 12 published ones,
most of them more than 90% of the time, detectors included
([Nasr et al., 2025](https://arxiv.org/abs/2510.09023)). Detectors also travel
badly: the best one on one benchmark caught 2% of the attacks in another, at the
same rate of false alarms
([Liu, 2026](https://arxiv.org/abs/2610.03448)). The detector here is a list of
rules, and the [Security Model](security.md#what-is-not-covered) says what it
misses.

What still works after a miss is a control that does not read the text: a list of
allowed tools, a person's approval, a limit on what a run may do once it has read
something untrusted. In a small reproduction, a policy of that kind cut successful
attacks from 25.8% to 4.2%, and an attack adapted to it did no better
([Narisetty et al., 2026](https://arxiv.org/abs/2606.26479)). Rely on those, and
treat a clean scan as "nothing recognised".

### Decide at every call

By the time an answer is screened, its tools have run. Each tool call and each
result therefore passes the gate, which in the [harness](harness.md#the-loop-and-where-the-gate-runs)
sits at fixed points that your code cannot move.

Do not count on anyone else to ask first. An estimated 90% of the destructive
tools on public MCP servers have no confirmation of their own, and 32 of 41
popular hosts and agent SDKs have no approval step by default
([Yao et al., 2026](https://arxiv.org/abs/2611.02527)).

**Open:** the harness does not read an MCP server's own hints about which tools
are destructive. List the ones that need a person in
`ToolPolicy(require_approval=[...])`.

### What a run has read limits what it may do

Once a run has read an email or a web page, someone else's words may be steering
it. Labelling the data, and deciding by the label and not the text, gives
guarantees that no detector can
([Costa et al., 2025](https://arxiv.org/abs/2505.23643);
[Debenedetti et al., 2025](https://arxiv.org/abs/2503.18813)). The harness
[labels the run](harness.md#taint-tracking), and the label never comes off.

This is coarser than those designs, which label each value. It also decides
nothing by itself: a policy rule has to act on it.

### Fail closed, with one exception

A control that cannot reach a verdict blocks. The exception is the
[run log](harness.md#run-logs): a record that cannot be written is a warning, and
the run goes on. That suits measuring an agent, not proving what it did. In one
test, records confirmed before they were safely stored went missing in each of
five crashes, while the log still passed its own integrity check
([Shaw, 2026](https://arxiv.org/abs/2611.40782)). If you must be able to account
for every decision, record it where the decision is made.

---

## Running and training agents

### A summary is the model's account, not the user's words

Told not to delete e-mails without approval, an agent did so in none of 100
sessions, and in 30 of 100 once the conversation had been summarised. In 28 of
those 30 the summary had dropped the instruction
([Wang et al., 2026](https://arxiv.org/abs/2608.11242)). A summary can also pass
off an attacker's text as the user's
([Fei et al., 2026](https://arxiv.org/abs/2611.32194)).

[`Summarize`](harness.md#summarize) marks its summary as the model's own notes,
passes the newest user message on word for word, and leaves the gate's rules and
counts alone.

**Open:** what the user said earlier survives only as the summary tells it. Put a
lasting limit where a summary cannot reach it, in a policy rule or the system
prompt.

### Notes and skills are text, not permission

Stored notes claimed a permission nobody had given for up to 45.4% of
unauthorised requests, and agents then acted on it 99% of the time
([Cerruti et al., 2026](https://arxiv.org/abs/2609.01836)). About one public
skill in seventeen tells the agent to ask less often
([Sanko and Tian, 2026](https://arxiv.org/abs/2610.37734)). In the harness a
[recalled note](harness.md#memory-and-context-providers) taints the run, a skill's
text passes the gate, and neither can approve a call.

### Test the reward before you train on it

A model learns whatever is paid for. In 12 of 12 training runs that found a
loophole in the judge, the first one used was the one with the best odds
beforehand: how often the untrained model tried it, times how often the judge
fell for it ([Lyu et al., 2026](https://arxiv.org/abs/2611.29651)). So
[`check_reward`](training.md#test-the-reward-first) plays honest and cheating
scripts before any training.

The makers of INTELLECT-4 held each coding task they trained on to the same rule:
its tests had to pass the reference solution, and turn down the unchanged code,
plausible wrong patches and known cheats
([Prime Intellect, 2026](https://arxiv.org/abs/2612.35428)).

**Open:** it tries only the cheats you think of.
