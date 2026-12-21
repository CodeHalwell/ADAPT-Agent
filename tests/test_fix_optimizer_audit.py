"""Regression tests for the independent audit of the optimiser core.

Each test fails on the code the audit reviewed. They are grouped by finding:
the selection-adjusted test's power, checkpoints, interruption, budgets,
timeouts, aliasing, and the consistency of the reported verdict.
"""

from __future__ import annotations

import asyncio
import random
import threading
import time
import warnings

import pytest

from adapt_agent.exceptions import BudgetExhaustedError, CheckpointMismatchError
from adapt_agent.optimization import (
    EvaluationHarness,
    Example,
    GoldenDataset,
    GridSearchOptimizer,
    OptimizableAgent,
    Parameter,
    ParameterKind,
)
from adapt_agent.optimization.metrics import exact_match
from adapt_agent.optimization.optimizers import (
    PipelineOptimizer,
    Trial,
    fingerprint_value,
)
from adapt_agent.optimization.retry import RetryPolicy
from adapt_agent.optimization.significance import (
    compare_rows,
    selection_adjusted_p_value,
    sign_flip_p_value,
)


def harness(**kw) -> EvaluationHarness:
    return EvaluationHarness(exact_match(), **kw)


def rows(n: int, expected: str = "yes", prefix: str = "q") -> GoldenDataset:
    return GoldenDataset([Example(inputs=f"{prefix}{i}", expected=expected) for i in range(n)])


def prompt_agent(candidates=("p0", "good", "p2", "p3"), hook=None, answer=None):
    """An agent that says "yes" only under the prompt "good" (or per ``answer``)."""
    state = {"a.prompt": candidates[0]}
    calls = {"n": 0}

    def run(question):
        calls["n"] += 1
        if hook is not None:
            hook(state, question, calls)
        if answer is not None:
            return answer(state["a.prompt"], question)
        return "yes" if state["a.prompt"] == "good" else "no"

    agent = OptimizableAgent.from_callable(
        run,
        parameters=[
            Parameter(
                name="a.prompt",
                kind=ParameterKind.PROMPT,
                candidates=list(candidates),
                getter=lambda: state["a.prompt"],
                setter=lambda value: state.__setitem__("a.prompt", value),
            )
        ],
    )
    return state, calls, agent


# -- 1. the selection-adjusted test is studentised --------------------------------


def clean_winner_and_noisy_rivals(rng, n=60, fixes=12, rivals=49):
    base = [1.0 if rng.random() < 0.6 else 0.0 for _ in range(n)]
    failures = [i for i, b in enumerate(base) if b == 0.0]
    best = [0.0] * n
    for i in rng.sample(failures, fixes):
        best[i] = 1.0  # fixes twelve failures, breaks nothing
    family = [[(1.0 if rng.random() < 0.6 else 0.0) - b for b in base] for _ in range(rivals)]
    return best, family


def test_noisy_no_effect_rivals_do_not_mask_a_clean_gain():
    """60 rows, 50 candidates: one fixes 12 rows and breaks none (p = 0.5 ** 12).

    The other 49 just flip about 29 rows each way. Comparing raw sums, the
    rivals' swings under the null dwarfed the winner's and it was discarded.
    """
    rng = random.Random(0)
    for _ in range(20):
        best, family = clean_winner_and_noisy_rivals(rng)
        adjusted = selection_adjusted_p_value(best, family)
        assert adjusted <= 0.05
        assert adjusted >= sign_flip_p_value(best)  # never better than unadjusted
        # ... and no weaker than simply dividing the level by the family size.
        assert sign_flip_p_value(best) * 50 <= 0.05


def test_the_adjusted_test_holds_its_level_when_nothing_has_an_effect():
    rng = random.Random(1)
    false_positives = 0
    runs = 300
    for _ in range(runs):
        # Candidates of very different "noisiness": dense, sparse, graded.
        family = []
        for j in range(12):
            density = (0.9, 0.5, 0.15)[j % 3]
            scale = (1.0, 0.5, 0.25)[j % 3]
            family.append(
                [
                    (rng.choice([-1.0, 1.0]) * scale if rng.random() < density else 0.0)
                    for _ in range(24)
                ]
            )
        best = max(family, key=sum)  # how a search picks: the highest mean
        if sum(best) <= 0:
            continue
        false_positives += selection_adjusted_p_value(best, family) <= 0.05
    assert false_positives / runs <= 0.07


def test_the_adjustment_does_not_depend_on_a_rivals_scale():
    rng = random.Random(2)
    best, family = clean_winner_and_noisy_rivals(rng, n=40, fixes=8, rivals=9)
    scaled = [[d * 0.01 for d in rival] for rival in family]
    assert selection_adjusted_p_value(best, family) == selection_adjusted_p_value(best, scaled)


def test_a_single_candidate_is_still_the_plain_sign_flip_test():
    deltas = [1.0, 1.0, 1.0, -1.0, 1.0, 0.0, 1.0, 0.5, -0.5, 1.0]
    assert selection_adjusted_p_value(deltas, []) == pytest.approx(
        sign_flip_p_value(deltas), abs=0.02
    )


def test_a_clean_gain_among_fifty_candidates_is_applied():
    # End to end: the search finds the candidate and the verdict keeps it.
    def answer(prompt, question):
        rng = random.Random(f"{prompt}|{question}")
        base = random.Random(f"p0|{question}").random() < 0.6
        if prompt == "p1":
            return "yes" if base or random.Random(f"fix|{question}").random() < 0.55 else "no"
        return "yes" if rng.random() < 0.6 else "no"

    state, _calls, agent = prompt_agent([f"p{i}" for i in range(51)], answer=answer)
    result = GridSearchOptimizer(harness(), max_evals=60, max_configs=60).optimize(agent, rows(80))
    assert result.improved and state["a.prompt"] == "p1"
    assert result.n_comparisons >= 40
    assert result.p_value <= 0.05


# -- 2. checkpoints and live objects ---------------------------------------------


class _Tool:
    def __init__(self, name, good=False):
        self.name = name
        self.good = good
        self._lock = threading.Lock()  # what an SDK client holds: not copyable


def tool_agent(candidates, initial):
    state = {"tools": initial}
    calls = {"n": 0}

    def run(question):
        calls["n"] += 1
        return "yes" if any(tool.good for tool in state["tools"]) else "no"

    agent = OptimizableAgent.from_callable(
        run,
        parameters=[
            Parameter(
                name="a.tools",
                kind=ParameterKind.TOOL,
                candidates=candidates,
                getter=lambda: state["tools"],
                setter=lambda value: state.__setitem__("tools", value),
            )
        ],
    )
    return state, calls, agent


def test_a_trial_holding_a_live_object_can_be_serialised():
    tool = _Tool("search")
    record = Trial(config={"a.tools": [tool]}, score=0.5, strategy="grid").to_dict()
    assert record["score"] == 0.5 and record["strategy"] == "grid"
    assert isinstance(record["config"]["a.tools"], list)
    assert tool not in record["config"]["a.tools"]  # described, not carried


def test_a_checkpointed_run_survives_candidates_that_hold_live_objects(tmp_path):
    search, calc, mail = _Tool("search"), _Tool("calc", good=True), _Tool("mail")
    state, _calls, agent = tool_agent([[search], [search, calc], [mail]], [search])
    logged = []
    result = GridSearchOptimizer(
        harness(),
        max_evals=5,
        checkpoint_path=tmp_path / "run.jsonl",
        on_trial=lambda trial: logged.append(trial.to_dict()),
    ).optimize(agent, rows(10))
    assert result.improved and [t.name for t in state["tools"]] == ["search", "calc"]
    assert len(logged) == len(result.history) > 0


def test_different_live_objects_never_share_a_checkpointed_score(tmp_path):
    """Tuples of unnamed objects used to render alike.

    The second and third candidates were then "resumed" from the first one's
    score within one run.
    """
    bad1, bad2, good = _Tool("t"), _Tool("t"), _Tool("t", good=True)
    state, calls, agent = tool_agent([(bad1,), (bad2,), (good,)], (bad1,))
    result = GridSearchOptimizer(
        harness(), max_evals=5, checkpoint_path=tmp_path / "t.jsonl"
    ).optimize(agent, rows(20))
    assert [t.score for t in result.history][-1] == 1.0
    assert result.improved and state["tools"] == (good,)
    assert calls["n"] >= 60  # every candidate was really measured


def test_a_checkpoint_from_a_changed_agent_is_refused_not_replayed(tmp_path):
    """The agent's code changes, so "good" becomes the bad prompt.

    Same parameters, same values, same dataset: nothing in the header differs.
    """
    path = tmp_path / "run.jsonl"
    for kw in ({}, {"detect_nondeterminism": False}):
        if path.exists():
            path.unlink()
        _state, _calls, agent = prompt_agent(("p0", "good"))
        first = GridSearchOptimizer(harness(), max_evals=5, checkpoint_path=path, **kw).optimize(
            agent, rows(20)
        )
        assert first.improved
        flipped = lambda prompt, question: "no" if prompt == "good" else "yes"  # noqa: E731
        state, _calls, agent = prompt_agent(("p0", "good"), answer=flipped)
        with pytest.raises(CheckpointMismatchError, match="does not describe this agent"):
            GridSearchOptimizer(harness(), max_evals=5, checkpoint_path=path, **kw).optimize(
                agent, rows(20)
            )
        assert state["a.prompt"] == "p0"  # and the agent is left alone


def test_a_checkpoint_from_a_different_harness_is_refused(tmp_path):
    path = tmp_path / "run.jsonl"
    data = rows(20, expected="YES")
    _state, _calls, agent = prompt_agent(("p0", "good"))
    GridSearchOptimizer(harness(), max_evals=5, checkpoint_path=path).optimize(agent, data)
    _state, calls, agent = prompt_agent(("p0", "good"))
    other = harness(output_extractor=lambda raw: raw.upper())
    with pytest.raises(CheckpointMismatchError, match="harness"):
        GridSearchOptimizer(other, max_evals=5, checkpoint_path=path).optimize(agent, data)
    assert calls["n"] == 0


def test_a_checkpoint_tag_versions_a_checkpoint(tmp_path):
    path = tmp_path / "run.jsonl"
    _state, _calls, agent = prompt_agent(("p0", "good"))
    GridSearchOptimizer(
        harness(), max_evals=5, checkpoint_path=path, checkpoint_tag="model-v1"
    ).optimize(agent, rows(20))
    _state, _calls, agent = prompt_agent(("p0", "good"))
    with pytest.raises(CheckpointMismatchError, match="checkpoint tag"):
        GridSearchOptimizer(
            harness(), max_evals=5, checkpoint_path=path, checkpoint_tag="model-v2"
        ).optimize(agent, rows(20))


def test_an_unchanged_run_still_resumes_after_its_one_check(tmp_path):
    path = tmp_path / "run.jsonl"
    _state, first_calls, agent = prompt_agent()
    GridSearchOptimizer(harness(), max_evals=8, checkpoint_path=path).optimize(agent, rows(20))
    state, calls, agent = prompt_agent()
    result = GridSearchOptimizer(harness(), max_evals=8, checkpoint_path=path).optimize(
        agent, rows(20)
    )
    assert result.improved and state["a.prompt"] == "good"
    assert not result.nondeterministic
    # One stored evaluation is measured again to check the file; the rest are read back.
    assert calls["n"] < first_calls["n"]


# -- 3. interruption --------------------------------------------------------------


def test_a_pipeline_interrupted_mid_stage_keeps_that_stages_trials():
    def hook(state, question, calls):
        if state["a.prompt"] == "p3":  # "good" has been measured by now
            raise KeyboardInterrupt

    candidates = ("p0", "p1", "good", "p3", "p4", "p5")
    state, calls, agent = prompt_agent(candidates, hook=hook)
    pipeline = PipelineOptimizer(
        harness(), [GridSearchOptimizer(harness(), max_evals=10)], max_evals=10
    )
    with pytest.raises(KeyboardInterrupt) as info:
        pipeline.optimize(agent, rows(10))
    partial = info.value.partial_result
    state2, _calls, agent2 = prompt_agent(candidates, hook=hook)
    with pytest.raises(KeyboardInterrupt) as bare:
        GridSearchOptimizer(harness(), max_evals=10).optimize(agent2, rows(10))
    assert state["a.prompt"] == "p0"
    assert len(partial.history) == len(bare.value.partial_result.history) > 0
    assert partial.rejected_config == bare.value.partial_result.rejected_config
    assert partial.rejected_config == {"a.prompt": "good"}
    assert partial.interrupted == "KeyboardInterrupt"
    # The row that was running when the interrupt landed made its call too.
    assert partial.agent_calls == calls["n"]


def test_a_partial_result_says_when_the_agent_could_not_be_restored():
    state = {"a.prompt": "p0", "locked": False}

    def setter(value):
        if state["locked"]:
            raise RuntimeError("framework object frozen")
        state["a.prompt"] = value

    def run(question):
        if state["a.prompt"] == "good":
            state["locked"] = True
            raise KeyboardInterrupt
        return "no"

    agent = OptimizableAgent.from_callable(
        run,
        parameters=[
            Parameter(
                name="a.prompt",
                kind=ParameterKind.PROMPT,
                candidates=["p0", "good"],
                getter=lambda: state["a.prompt"],
                setter=setter,
            )
        ],
    )
    with pytest.raises(KeyboardInterrupt) as info:
        GridSearchOptimizer(harness(), max_evals=5).optimize(agent, rows(10))
    partial = info.value.partial_result
    assert state["a.prompt"] == "good"  # really was left holding the candidate
    assert partial.restore_failed is True
    assert "could NOT be restored" in partial.recommendations[0]
    assert partial.to_dict()["restore_failed"] is True


def test_a_run_that_fails_to_start_leaves_nothing_on_the_optimizer(tmp_path):
    _state, _calls, agent = prompt_agent()
    optimizer = GridSearchOptimizer(
        harness(), max_evals=10, checkpoint_path=tmp_path, max_seconds=30
    )  # the path is a directory
    with pytest.raises(OSError):
        optimizer.optimize(agent, rows(10))
    assert optimizer._budget is None and optimizer._checkpoint is None
    assert optimizer._eval_cache is None and optimizer._trial_rows is None
    # Fixed and re-run: a new clock, a real checkpoint, the adjusted verdict.
    optimizer.checkpoint_path = tmp_path / "run.jsonl"
    result = optimizer.optimize(agent, rows(10))
    assert result.improved and not result.budget_exhausted
    assert (tmp_path / "run.jsonl").exists()
    assert optimizer._eval_cache is None


def test_one_optimizer_refuses_two_runs_at_once():
    started = threading.Event()
    release = threading.Event()

    def hook(state, question, calls):
        started.set()
        release.wait(5)

    _state, _calls, slow = prompt_agent(hook=hook)
    optimizer = GridSearchOptimizer(harness(), max_evals=5)
    outcome = {}
    thread = threading.Thread(
        target=lambda: outcome.setdefault("first", optimizer.optimize(slow, rows(6)))
    )
    thread.start()
    try:
        assert started.wait(5)
        _state, calls, other = prompt_agent()
        with pytest.raises(RuntimeError, match="already running"):
            optimizer.optimize(other, rows(6))
        assert calls["n"] == 0
    finally:
        release.set()
        thread.join(10)
    assert outcome["first"].improved
    # ... and it is usable again once the first run is over.
    _state, _calls, again = prompt_agent()
    assert optimizer.optimize(again, rows(6)).best_config == {"a.prompt": "good"}


# -- 4. budgets -------------------------------------------------------------------


def noisy_agent(seed=1, n_candidates=20):
    rng = random.Random(seed)
    return prompt_agent(
        [f"p{i}" for i in range(n_candidates)],
        answer=lambda prompt, question: "yes" if rng.random() < 0.5 else "no",
    )


@pytest.mark.parametrize("limit", [100, 250, 730])
def test_a_call_budget_is_never_exceeded_even_on_a_noisy_target(limit):
    _state, calls, agent = noisy_agent()
    result = GridSearchOptimizer(harness(), max_evals=30, max_agent_calls=limit).optimize(
        agent, rows(100)
    )
    assert calls["n"] <= limit
    assert result.agent_calls == calls["n"]
    assert result.budget_exhausted.startswith(f"max_agent_calls={limit}")


def test_a_call_budget_covers_the_held_out_check_too():
    _state, calls, agent = noisy_agent()
    GridSearchOptimizer(harness(), max_evals=30, max_agent_calls=900, repeats=2).optimize(
        agent, rows(40), val_dataset=rows(100, prefix="h")
    )
    assert calls["n"] <= 900


def test_a_budget_too_small_for_the_final_check_says_so():
    _state, calls, agent = noisy_agent()
    with pytest.raises(BudgetExhaustedError, match="the final check alone needs"):
        GridSearchOptimizer(harness(), max_evals=30, max_agent_calls=250, repeats=5).optimize(
            agent, rows(100)
        )
    assert calls["n"] == 0


# -- 5. timeouts ------------------------------------------------------------------


class _ProviderTimeout(TimeoutError):
    status_code = 504


@pytest.mark.parametrize("timeout", [None, 30])
def test_an_async_agents_own_timeout_error_is_not_relabelled(timeout):
    async def agent(question):
        raise _ProviderTimeout("504 gateway timeout")

    policy = RetryPolicy(attempts=2, initial_backoff=0.0)
    report = asyncio.run(
        EvaluationHarness(exact_match(), timeout=timeout, retry=policy).aevaluate(agent, rows(3))
    )
    first = report.results[0]
    assert first.error_type == "_ProviderTimeout"
    assert first.transient is True and first.attempts == 2
    assert report.is_complete is False


@pytest.mark.timing
def test_the_async_timeout_still_stops_a_call_that_yields():
    async def agent(question):
        await asyncio.sleep(5)
        return "yes"

    started = time.perf_counter()
    report = asyncio.run(harness(timeout=0.05).aevaluate(agent, rows(2)))
    assert time.perf_counter() - started < 2
    assert [r.error_type for r in report.results] == ["RowTimeoutError"] * 2


@pytest.mark.timing
def test_a_blocking_agent_under_aevaluate_is_called_out():
    def blocking(question):
        time.sleep(0.3)
        return "yes"

    with pytest.warns(RuntimeWarning, match="blocks it"):
        report = asyncio.run(harness(timeout=0.05).aevaluate(blocking, rows(2)))
    assert report.score == 1.0  # the calls did finish; the timeout could not fire


# -- 6. snapshots and candidates do not alias the agent's own containers ----------


class _Holder:
    def __init__(self):
        self.examples = ["base-demo"]


def test_a_snapshot_survives_a_setter_that_writes_in_place():
    holder = _Holder()

    def setter(value):
        holder.examples[:] = value

    param = Parameter(
        name="a.few_shot",
        kind=ParameterKind.FEW_SHOT,
        candidates=[["base-demo"], ["d1", "d2"]],
        getter=lambda: holder.examples,
        setter=setter,
    )
    target = OptimizableAgent.from_callable(lambda q: "no", parameters=[param])
    snapshot = target.snapshot()
    target.apply({"a.few_shot": ["d1", "d2"]})
    assert snapshot == {"a.few_shot": ["base-demo"]}
    target.restore(snapshot)
    assert holder.examples == ["base-demo"]


def test_an_optimisation_reports_the_real_baseline_for_an_in_place_setter():
    holder = _Holder()

    def setter(value):
        holder.examples[:] = value

    param = Parameter(
        name="a.few_shot",
        kind=ParameterKind.FEW_SHOT,
        candidates=[["base-demo"], ["d1", "d2"], ["zzz"]],
        getter=lambda: holder.examples,
        setter=setter,
    )
    target = OptimizableAgent.from_callable(
        lambda q: "yes" if holder.examples == ["d1", "d2"] else "no", parameters=[param]
    )
    result = GridSearchOptimizer(harness(), max_evals=5).optimize(target, rows(10))
    assert result.baseline_config == {"a.few_shot": ["base-demo"]}
    assert result.best_config == {"a.few_shot": ["d1", "d2"]}
    assert result.baseline_score == 0.0 and result.best_score == 1.0


def test_an_agent_mutating_its_value_does_not_edit_the_search_space():
    holder = _Holder()
    candidates = [["base"], ["d1"]]
    param = Parameter(
        name="b.few_shot",
        kind=ParameterKind.FEW_SHOT,
        candidates=candidates,
        getter=lambda: holder.examples,
        setter=lambda value: setattr(holder, "examples", value),
    )
    target = OptimizableAgent.from_callable(
        lambda q: (holder.examples.append("turn-memory"), "no")[1], parameters=[param]
    )
    config = {"b.few_shot": candidates[1]}
    target.apply(config)
    target.run("x")
    assert candidates == [["base"], ["d1"]]
    assert config == {"b.few_shot": ["d1"]}


# -- 7. the verdict's figures agree with each other -------------------------------


def test_untracked_trials_cannot_turn_a_weak_gain_into_an_accepted_one():
    """One of six rows improved: p = 0.5.

    Dividing alpha for trials without per-row results used to make the
    comparison "undecidable" (six rows cannot reach alpha/4), and an
    undecidable gain is applied on its point estimate. More unknown trials
    must never make acceptance easier.
    """
    optimizer = GridSearchOptimizer(harness(), max_evals=5)
    incumbent, challenger = [0.0] * 6, [1.0, 0, 0, 0, 0, 0]
    for untracked in (0, 3):
        optimizer._trial_rows = [tuple(challenger)] + [None] * untracked
        plain = compare_rows(incumbent, challenger, alpha=0.05, interval=True)
        adjusted, _alpha, _note = optimizer._selection_adjusted(
            plain, incumbent, challenger, frozenset(), 1 + untracked
        )
        assert adjusted.decidable is True
        assert adjusted.alpha == 0.05 and adjusted.confidence == pytest.approx(0.90)
        assert optimizer._passes(adjusted) is False
        assert adjusted.p_value >= plain.p_value
        # The division is reported, and charged to the p-value instead.
        assert _alpha == pytest.approx(0.05 / (1 + untracked))
        assert adjusted.p_value == pytest.approx(min(1.0, plain.p_value * (1 + untracked)))
        assert ("had no complete per-row results" in _note) is bool(untracked)


def test_with_no_candidate_rows_at_all_the_verdict_falls_back_to_bonferroni():
    """Trials recorded some other way leave nothing for the max-statistic test.

    The p-value is then multiplied by the family size.
    """
    optimizer = GridSearchOptimizer(harness(), max_evals=5)
    incumbent = [0.0] * 12
    challenger = [1.0] * 8 + [0.0] * 4  # one-sided p = 1/256
    plain = compare_rows(incumbent, challenger, alpha=0.05, interval=True)
    assert plain.p_value == pytest.approx(1 / 256) and plain.ci_low > 0
    for family, significant in ((4, True), (20, False), (500, False)):
        optimizer._trial_rows = [None] * family
        adjusted, alpha_used, note = optimizer._selection_adjusted(
            plain, incumbent, challenger, frozenset(), family
        )
        assert alpha_used == pytest.approx(0.05 / family)
        assert adjusted.p_value == pytest.approx(min(1.0, plain.p_value * family))
        assert adjusted.significant is significant
        # Same verdict as testing the plain p-value at the divided level.
        assert adjusted.significant is (plain.p_value <= alpha_used)
        assert adjusted.alpha == 0.05 and adjusted.ci_low is None
        assert "Bonferroni" in note and f"0.05/{family}" in note


def test_the_result_carries_the_level_the_verdict_was_reached_at():
    state, _calls, agent = prompt_agent(("p0", "p1", "good", "p3", "p4"))
    result = GridSearchOptimizer(harness(), max_evals=8).optimize(agent, rows(12))
    assert result.improved and state["a.prompt"] == "good"
    assert result.n_comparisons == 4
    # Every candidate's rows were kept, so nothing was divided.
    assert result.alpha_corrected == result.alpha == 0.05
    assert result.to_dict()["alpha_corrected"] == 0.05

    class Untracked(GridSearchOptimizer):
        def _note_candidate(self, rows, complete):  # records nothing per row
            super()._note_candidate(None, False)

    state, _calls, agent = prompt_agent(("p0", "p1", "good", "p3", "p4"))
    result = Untracked(harness(), max_evals=8).optimize(agent, rows(12))
    assert result.n_comparisons == 4
    assert result.alpha_corrected == pytest.approx(0.05 / 4)
    assert result.to_dict()["alpha_corrected"] == pytest.approx(0.0125)
    # 12 of 12 rows fixed: p = 1/4096, times four, is still well under 0.05.
    assert result.p_value == pytest.approx(4 / 4096)
    assert result.improved and state["a.prompt"] == "good"
    assert any("Bonferroni" in note for note in result.recommendations)


def test_the_interval_is_not_reported_beside_an_adjusted_p_value_it_contradicts():
    """The winner alone: 9 better, 2 worse of 30, p ~ 0.03 and a 90% interval excluding zero.

    As the best of thirty no-effect candidates it is not significant, and the
    interval (computed for one pre-chosen candidate) used to be reported
    beside that verdict, still excluding zero.
    """
    rng = random.Random(4)
    incumbent = [0.0] * 30
    challenger = [1.0] * 9 + [-1.0] * 2 + [0.0] * 19
    rivals = [tuple(rng.choice([-1.0, 0.0, 1.0]) for _ in range(30)) for _ in range(29)]
    optimizer = GridSearchOptimizer(harness(), max_evals=5)
    optimizer._trial_rows = [tuple(challenger), *rivals]
    plain = compare_rows(incumbent, challenger, alpha=0.05, interval=True)
    assert plain.p_value <= 0.05 and plain.ci_low > 0
    adjusted, _alpha, note = optimizer._selection_adjusted(
        plain, incumbent, challenger, frozenset(), 30
    )
    assert adjusted.p_value > 0.05 and not adjusted.significant
    assert adjusted.ci_low is None and adjusted.ci_high is None
    assert "adjusted for that selection" in note
    # Nothing to adjust for: the interval stays.
    optimizer._trial_rows = [tuple(challenger)]
    alone, _alpha, _note = optimizer._selection_adjusted(
        plain, incumbent, challenger, frozenset(), 1
    )
    assert alone.p_value == plain.p_value and alone.ci_low == plain.ci_low


def test_a_discarded_run_quotes_no_improvement():
    def answer(prompt, question):
        if question.startswith("h"):
            return "no"  # the training winner does nothing on unseen rows
        return "yes" if prompt == "good" else "no"

    state, _calls, agent = prompt_agent(answer=answer)
    result = GridSearchOptimizer(harness(), max_evals=8).optimize(
        agent, rows(20), val_dataset=rows(20, prefix="h")
    )
    assert result.validation_rejected and result.best_config == {}
    assert state["a.prompt"] == "p0"
    assert result.headline_improvement == 0.0


# -- 8. datasets and fingerprints -------------------------------------------------


def categorised(sizes):
    examples = []
    for name, size in sizes.items():
        examples += [
            Example(inputs=f"{name}-{i}", expected="y", metadata={"category": name})
            for i in range(size)
        ]
    return GoldenDataset(examples)


def test_a_stratified_split_has_the_size_of_a_plain_one():
    data = categorised({f"c{i}": 2 for i in range(100)})
    train, held = data.split(0.75, seed=0, stratify_by="category")
    assert (len(train), len(held)) == (150, 50)  # was (200, 0)
    data = categorised({f"c{i}": 6 for i in range(33)})
    train, held = data.split(0.75, seed=0, stratify_by="category")
    assert (len(train), len(held)) == tuple(len(part) for part in data.split(0.75, seed=0))
    per_category = {}
    for example in held:
        per_category[example.metadata["category"]] = (
            per_category.get(example.metadata["category"], 0) + 1
        )
    assert set(per_category.values()) <= {1, 2} and len(per_category) == 33


def test_a_stratified_split_shares_the_hold_out_in_proportion():
    data = categorised({"big": 190, **{f"rare{i}": 1 for i in range(10)}})
    train, held = data.split(0.75, seed=0, stratify_by="category")
    assert len(held) == 50 and len(train) == 150
    rare = sum(1 for example in held if example.metadata["category"] != "big")
    assert 1 <= rare <= 4  # 10 of 200 rows are rare: about 2.5 of the 50 held out


def test_whole_numbers_fingerprint_alike_whatever_their_type():
    assert fingerprint_value(0) == fingerprint_value(0.0)
    assert fingerprint_value([1, 2.0]) == fingerprint_value([1.0, 2])
    assert fingerprint_value(0.5) != fingerprint_value(0)
    assert fingerprint_value(True) != fingerprint_value(1)
    assert fingerprint_value("1") != fingerprint_value(1)


def test_integer_and_float_zero_are_not_reported_as_drift(tmp_path):
    from adapt_agent.optimization import CoordinateAscentOptimizer
    from adapt_agent.optimization.optimizers import load_tuned_config

    def build(values):
        return OptimizableAgent.from_callable(
            lambda q: "yes" if values["a.prompt"] == "good" else "no",
            parameters=[
                Parameter(
                    name="a.prompt",
                    kind=ParameterKind.PROMPT,
                    candidates=["p0", "good"],
                    getter=lambda: values["a.prompt"],
                    setter=lambda v: values.__setitem__("a.prompt", v),
                ),
                Parameter(
                    name="a.temperature",
                    kind=ParameterKind.HYPERPARAM,
                    getter=lambda: values["a.temperature"],
                    setter=lambda v: values.__setitem__("a.temperature", v),
                ),
            ],
        )

    result = CoordinateAscentOptimizer(
        harness(), max_evals=5, kinds=(ParameterKind.PROMPT,)
    ).optimize(build({"a.prompt": "p0", "a.temperature": 0}), rows(20))
    path = tmp_path / "tuned.json"
    result.to_config(path)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        config = load_tuned_config(path, agent=build({"a.prompt": "p0", "a.temperature": 0.0}))
    assert config.check_baseline(build({"a.prompt": "p0", "a.temperature": 0.0})) == []
    assert config.check_baseline(build({"a.prompt": "p0", "a.temperature": 0.7})) == [
        "a.temperature"
    ]


# -- 9. the cost budget counts what the judge spends ------------------------------


class _PricedProvider:
    """A judge provider that reports per-thread usage with a cost."""

    def __init__(self, cost_per_call):
        self._local = threading.local()
        self.cost_per_call = cost_per_call
        self.calls = 0

    def _reset_thread_usage(self):
        self._local.usage = None

    def _thread_usage(self):
        return getattr(self._local, "usage", None)

    def __call__(self, text):
        self.calls += 1
        self._local.usage = {"input_tokens": 10, "output_tokens": 1, "cost_usd": self.cost_per_call}
        return "1"


def judged_harness(provider):
    from adapt_agent.optimization.metrics import Metric

    class Judge:
        complete = provider

    def grade(output, expected):
        provider(str(output))
        return 1.0 if output == expected else 0.0

    metric = Metric(name="judge", fn=grade)
    metric.judge = Judge()
    return EvaluationHarness(metric)


def test_judge_cost_is_reported_and_counts_towards_max_cost():
    """Only the judge spends: the agent reports no cost at all.

    Ten rows cost 0.10 a pass, so a 0.35 budget allows the baseline, its
    re-run and at most one candidate, not the whole grid.
    """
    provider = _PricedProvider(cost_per_call=0.01)
    report = judged_harness(provider).evaluate(lambda q: "yes", rows(5))
    assert report.usage["judge_cost_usd"] == pytest.approx(0.05)

    provider = _PricedProvider(cost_per_call=0.01)
    _state, calls, agent = prompt_agent(("p0", "p1", "p2", "p3", "p4", "good"))
    result = GridSearchOptimizer(judged_harness(provider), max_evals=10, max_cost=0.35).optimize(
        agent, rows(10)
    )
    assert result.budget_exhausted.startswith("max_cost=0.35")
    assert result.usage["judge_cost_usd"] <= 0.35 + 1e-9
    assert provider.calls <= 35 and calls["n"] <= 35
    assert len(result.history) < 6


# -- 10. what the baseline pass ran into is on the result ---------------------------


def test_a_baseline_where_every_call_failed_is_reported_on_the_result():
    def broken(prompt, question):
        raise ValueError("no API key")

    _state, _calls, agent = prompt_agent(answer=broken)
    result = GridSearchOptimizer(harness(), max_evals=4).optimize(agent, rows(6))
    assert (result.baseline_rows, result.baseline_errors) == (6, 6)
    assert result.baseline_transient_errors == 0
    assert "no API key" in result.baseline_first_error
    assert result.baseline_failed is True
    assert result.to_dict()["baseline_failed"] is True
    assert result.to_dict()["baseline_errors"] == 6


def test_a_partly_failing_and_a_clean_baseline_are_told_apart():
    def flaky(prompt, question):
        if question == "q1" and prompt == "p0":
            raise ValueError("bad row")
        return "yes" if prompt == "good" else "no"

    _state, _calls, agent = prompt_agent(answer=flaky)
    result = GridSearchOptimizer(harness(), max_evals=4).optimize(agent, rows(6))
    assert (result.baseline_rows, result.baseline_errors) == (6, 1)
    assert "bad row" in result.baseline_first_error and result.baseline_failed is False
    # Later candidates' errors are not the baseline's.
    _state, _calls, agent = prompt_agent(
        answer=lambda prompt, question: 1 / 0 if prompt == "p2" else "no"
    )
    clean = GridSearchOptimizer(harness(), max_evals=4).optimize(agent, rows(6))
    assert (clean.baseline_rows, clean.baseline_errors, clean.baseline_first_error) == (6, 0, "")
    assert clean.baseline_failed is False


def test_a_pipeline_and_an_interrupted_run_report_the_baseline_too():
    def broken(prompt, question):
        raise ValueError("no API key")

    _state, _calls, agent = prompt_agent(answer=broken)
    pipeline = PipelineOptimizer(harness(), [GridSearchOptimizer(harness(), max_evals=4)])
    result = pipeline.optimize(agent, rows(6))
    assert result.baseline_failed and result.baseline_errors == 6

    def hook(state, question, calls):
        if state["a.prompt"] == "p3":
            raise KeyboardInterrupt
        if state["a.prompt"] == "p0" and question in {"q0", "q2"}:
            raise ValueError("bad row")

    _state, _calls, agent = prompt_agent(hook=hook)
    with pytest.raises(KeyboardInterrupt) as info:
        GridSearchOptimizer(harness(), max_evals=6).optimize(agent, rows(6))
    partial = info.value.partial_result
    assert (partial.baseline_rows, partial.baseline_errors) == (6, 2)


def test_a_baseline_lost_to_transient_failures_is_reported_on_the_error():
    from adapt_agent.exceptions import IncompleteEvaluationError

    class RateLimitError(Exception):
        status_code = 429

    def throttled(prompt, question):
        raise RateLimitError("slow down")

    _state, _calls, agent = prompt_agent(answer=throttled)
    quick = harness(retry=RetryPolicy(attempts=1, initial_backoff=0.0))
    with pytest.raises(IncompleteEvaluationError) as info:
        GridSearchOptimizer(quick, max_evals=4).optimize(agent, rows(4))
    partial = info.value.partial_result
    assert partial.baseline_transient_errors == partial.baseline_rows == 4
    assert partial.baseline_errors == 0 and partial.baseline_failed is True
