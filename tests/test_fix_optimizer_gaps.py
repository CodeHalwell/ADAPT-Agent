"""Regression tests for the gaps closed after the optimiser audit.

``aoptimize()`` and its cancellation, candidates in parallel for random search
and the evolutionary strategy, the proposer's judge calls under the run
budgets, a cross-validated run interrupted inside a fold, the selection-
adjusted minimum detectable effect, judge spend in constraints, and what
``EvaluationHarness(cache=True)`` says about itself.
"""

from __future__ import annotations

import asyncio
import dataclasses
import random
import sys
import threading
import time

import pytest

from adapt_agent.optimization import (
    CoordinateAscentOptimizer,
    EvaluationHarness,
    EvolutionaryOptimizer,
    Example,
    GoldenDataset,
    GridSearchOptimizer,
    OptimizableAgent,
    Parameter,
    ParameterKind,
    PipelineOptimizer,
    RandomSearchOptimizer,
)
from adapt_agent.optimization.metrics import Metric, exact_match
from adapt_agent.optimization.optimizers import _Budget, _measure
from adapt_agent.optimization.proposers import (
    CandidateProposer,
    LLMProposer,
    ProposalContext,
    Proposer,
)
from adapt_agent.optimization.significance import (
    min_detectable_effect,
    selection_adjusted_min_detectable_effect,
    selection_adjusted_p_value,
)


def harness(**kw) -> EvaluationHarness:
    return EvaluationHarness(exact_match(), **kw)


def rows(n: int, expected: str = "GOOD") -> GoldenDataset:
    return GoldenDataset([Example(inputs=f"q{i}", expected=expected) for i in range(n)])


def knob(state, name, *, kind=ParameterKind.PROMPT, **kw) -> Parameter:
    return Parameter(
        name=name,
        kind=kind,
        getter=lambda: state[name],
        setter=lambda value: state.__setitem__(name, value),
        **kw,
    )


CANDIDATES = ("BAD", "B1", "GOOD", "B3", "B4", "B5")


def prompt_agent(candidates=CANDIDATES, hook=None):
    """Answers with its prompt, so the prompt ``GOOD`` is right on every row."""
    state = {"a.prompt": candidates[0]}
    calls: list[str] = []

    def run(question):
        calls.append(state["a.prompt"])
        if hook is not None:
            hook(state, question, calls)
        return state["a.prompt"]

    agent = OptimizableAgent.from_callable(
        run, parameters=[knob(state, "a.prompt", candidates=list(candidates))]
    )
    return state, calls, agent


def _trials(result):
    return [(t.config, t.score, t.accepted, t.p_value) for t in result.history]


# -- 1. aoptimize() -----------------------------------------------------------------


def test_aoptimize_returns_what_optimize_returns():
    state, calls, agent = prompt_agent()
    result = asyncio.run(GridSearchOptimizer(harness()).aoptimize(agent, rows(10)))
    sync_state, sync_calls, sync_agent = prompt_agent()
    expected = GridSearchOptimizer(harness()).optimize(sync_agent, rows(10))

    assert state["a.prompt"] == sync_state["a.prompt"] == "GOOD"
    assert _trials(result) == _trials(expected)
    assert (result.best_config, result.p_value, result.significant) == (
        expected.best_config,
        expected.p_value,
        expected.significant,
    )
    assert result.agent_calls == expected.agent_calls == len(calls) == len(sync_calls)


def test_aoptimize_leaves_the_event_loop_free_while_the_search_runs():
    def slow(state, question, calls):
        time.sleep(0.002)

    _state, _calls, agent = prompt_agent(hook=slow)

    async def main():
        ticks = 0
        task = asyncio.ensure_future(GridSearchOptimizer(harness()).aoptimize(agent, rows(10)))
        while not task.done():
            ticks += 1
            await asyncio.sleep(0.001)
        return ticks, await task

    ticks, result = asyncio.run(main())
    assert result.best_config == {"a.prompt": "GOOD"}
    # A search that blocked the loop would let this coroutine run once or twice.
    assert ticks > 10


def test_aoptimize_drives_an_async_agent():
    state = {"a.prompt": "BAD"}
    loops: set[int] = set()

    async def run(question):
        loops.add(id(asyncio.get_running_loop()))
        await asyncio.sleep(0)
        return state["a.prompt"]

    agent = OptimizableAgent.from_callable(
        run, parameters=[knob(state, "a.prompt", candidates=["BAD", "GOOD"])]
    )

    async def main():
        result = await GridSearchOptimizer(harness()).aoptimize(agent, rows(10))
        return result, id(asyncio.get_running_loop())

    result, caller_loop = asyncio.run(main())
    assert result.best_config == {"a.prompt": "GOOD"} and state["a.prompt"] == "GOOD"
    # Documented: the agent runs on the worker thread's loop, not the caller's.
    assert loops and caller_loop not in loops


def _blocking_agent(block_under="B3"):
    """An agent that parks its first call under ``block_under`` until released."""
    entered = threading.Event()
    release = threading.Event()

    def hook(state, question, calls):
        if state["a.prompt"] == block_under and not entered.is_set():
            entered.set()
            assert release.wait(10)

    state, calls, agent = prompt_agent(hook=hook)
    return state, calls, agent, entered, release


async def _cancel_once_blocked(optimizer, agent, data, entered, release):
    task = asyncio.ensure_future(optimizer.aoptimize(agent, data))
    while not entered.is_set():
        await asyncio.sleep(0.001)
    task.cancel()
    await asyncio.sleep(0.01)
    # The call in flight cannot be interrupted, and the caller does not get
    # control back while the search thread may still be writing to the agent.
    assert not task.done()
    release.set()
    with pytest.raises(asyncio.CancelledError) as info:
        await task
    if sys.version_info >= (3, 11):
        # From 3.11 a cancelled task re-raises the exception it ended with.
        assert info.value.partial_result is optimizer.partial_result
    return optimizer.partial_result


def test_cancelling_aoptimize_stops_at_the_next_row_and_restores_the_agent():
    state, calls, agent, entered, release = _blocking_agent()
    optimizer = GridSearchOptimizer(harness())
    partial = asyncio.run(_cancel_once_blocked(optimizer, agent, rows(10), entered, release))

    assert state["a.prompt"] == "BAD"  # as it arrived, not the candidate being measured
    assert calls.count("B3") == 1  # the row in flight finished; no other was started
    assert "B4" not in calls
    assert partial.interrupted == "CancelledError"
    assert partial.rejected_config == {"a.prompt": "GOOD"}  # found, not verified, not applied
    assert partial.best_config == {}
    assert [t.config["a.prompt"] for t in partial.history] == ["BAD", "B1", "GOOD"]
    assert partial.agent_calls == len(calls)

    # The instance is free again, and an uncancelled run is unaffected.
    state2, _calls2, agent2 = prompt_agent()
    assert asyncio.run(optimizer.aoptimize(agent2, rows(10))).best_config == {"a.prompt": "GOOD"}
    assert state2["a.prompt"] == "GOOD"
    assert optimizer.partial_result is None  # belongs to the interrupted run only


def test_a_timeout_around_aoptimize_restores_the_agent_and_leaves_the_partial_result():
    # ``asyncio.wait_for`` cancels the call and raises TimeoutError in its
    # place, so the partial result cannot travel on the exception.
    state, _calls, agent, _entered, release = _blocking_agent()
    optimizer = GridSearchOptimizer(harness())

    async def main():
        loop = asyncio.get_running_loop()
        loop.call_later(0.15, release.set)  # after the timeout has fired
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(optimizer.aoptimize(agent, rows(10)), timeout=0.05)

    asyncio.run(main())
    assert state["a.prompt"] == "BAD"
    assert optimizer.partial_result is not None
    assert optimizer.partial_result.interrupted == "CancelledError"
    assert optimizer.partial_result.best_config == {}


def test_a_pipeline_stage_does_not_swallow_a_cancellation():
    # A stage that raises an ``Exception`` is skipped and the pipeline goes on;
    # a cancellation must not be mistaken for one.
    state, calls, agent, entered, release = _blocking_agent()
    pipeline = PipelineOptimizer(
        harness(),
        [GridSearchOptimizer(harness(), max_evals=10), GridSearchOptimizer(harness())],
        max_evals=20,
    )
    partial = asyncio.run(_cancel_once_blocked(pipeline, agent, rows(10), entered, release))
    assert state["a.prompt"] == "BAD"
    assert calls.count("B3") == 1 and "B4" not in calls
    assert partial.interrupted == "CancelledError"
    assert partial.rejected_config == {"a.prompt": "GOOD"}


def test_a_cancellation_that_arrives_after_the_run_finished_still_untunes_the_agent():
    state, _calls, agent = prompt_agent()
    optimizer = GridSearchOptimizer(harness())
    result = optimizer.optimize(agent, rows(10))
    assert state["a.prompt"] == "GOOD"
    undone = optimizer._undo_after_cancel(agent, result)
    assert state["a.prompt"] == "BAD"
    assert undone.best_config == {} and undone.rejected_config == {"a.prompt": "GOOD"}
    assert undone.interrupted == "CancelledError" and not undone.improved
    assert "taken back" in undone.recommendations[-1]


def test_a_second_aoptimize_on_a_running_instance_is_refused_without_disturbing_it():
    state, _calls, agent, entered, release = _blocking_agent()
    optimizer = GridSearchOptimizer(harness())

    async def main():
        first = asyncio.ensure_future(optimizer.aoptimize(agent, rows(10)))
        while not entered.is_set():
            await asyncio.sleep(0.001)
        _state2, _calls2, other = prompt_agent()
        with pytest.raises(RuntimeError, match="already running"):
            await optimizer.aoptimize(other, rows(10))
        release.set()
        return await first

    result = asyncio.run(main())
    assert result.best_config == {"a.prompt": "GOOD"} and not result.interrupted
    assert state["a.prompt"] == "GOOD"


# -- 2. parallel candidates: random search and the evolutionary strategy ------------


def _factory_agent(log):
    """``(state, agent, factory)``: two knobs; every copy has its own state."""
    lock = threading.Lock()

    def build():
        state = {"a.prompt": "BAD", "a.suffix": "!"}

        def run(question):
            with lock:
                log.append(id(state))
            # Right only for one combination, and only on some rows for others.
            if state["a.prompt"] == "GOOD":
                return "GOOD" if state["a.suffix"] != "?" or question.endswith("0") else "no"
            return "GOOD" if question.endswith(state["a.suffix"]) else "no"

        agent = OptimizableAgent.from_callable(
            run,
            parameters=[
                knob(state, "a.prompt", candidates=["BAD", "B1", "B2", "GOOD", "B4"]),
                knob(
                    state,
                    "a.suffix",
                    kind=ParameterKind.HYPERPARAM,
                    candidates=["!", "1", "2", "?", "3"],
                ),
            ],
        )
        return state, agent

    state, agent = build()
    return state, agent, lambda: build()[1]


def _evolutionary(**kw):
    return EvolutionaryOptimizer(
        harness(), proposers=[CandidateProposer()], population=6, generations=3, max_evals=30, **kw
    )


@pytest.mark.parametrize(
    "build",
    [lambda **kw: RandomSearchOptimizer(harness(), max_evals=20, **kw), _evolutionary],
    ids=["random", "evolutionary"],
)
@pytest.mark.parametrize("seed", [0, 3])
def test_parallel_candidates_give_the_serial_result(build, seed):
    serial_log: list = []
    serial_state, serial_agent, _ = _factory_agent(serial_log)
    serial = build(seed=seed).optimize(serial_agent, rows(20))

    log: list = []
    state, agent, factory = _factory_agent(log)
    parallel = build(seed=seed, agent_factory=factory, candidate_workers=3).optimize(
        agent, rows(20)
    )

    assert len(serial.history) > 3
    assert _trials(parallel) == _trials(serial)
    assert parallel.best_config == serial.best_config
    assert (parallel.significant, parallel.p_value, parallel.n_comparisons) == (
        serial.significant,
        serial.p_value,
        serial.n_comparisons,
    )
    assert state == serial_state
    # The candidates really were measured on copies, several of them.
    copies = {owner for owner in log if owner != id(state)}
    assert 1 < len(copies) <= 3
    assert set(serial_log) == {id(serial_state)}


def test_random_search_is_reproducible_from_its_seed():
    def run(seed):
        _state, agent, _ = _factory_agent([])
        return _trials(
            RandomSearchOptimizer(harness(), max_evals=12, seed=seed).optimize(agent, rows(20))
        )

    assert run(1) == run(1)
    assert run(1) != run(2)


# -- 3. the proposer's judge calls are budgeted -------------------------------------


class _MeteredProvider:
    """A judge provider that reports per-thread usage, with a cost per call."""

    def __init__(self, reply="GOOD", cost=0.5):
        self._local = threading.local()
        self.reply = reply
        self.cost = cost
        self.calls = 0

    def _reset_thread_usage(self):
        self._local.usage = None

    def _thread_usage(self):
        return getattr(self._local, "usage", None)

    def __call__(self, prompt, system=None):
        self.calls += 1
        self._local.usage = {"input_tokens": 100, "output_tokens": 20, "cost_usd": self.cost}
        return self.reply


class _Writer:
    """The two judge calls ``LLMProposer`` makes, over a metered provider."""

    def __init__(self, provider):
        self.complete = provider

    def critique(self, input_data, output, expected=None, **kw):
        return self.complete("critique")

    def improve_prompt(self, current, failures, **kw):
        return self.complete("rewrite")


def _llm_ascent(provider, **kw):
    return CoordinateAscentOptimizer(
        harness(), proposers=[LLMProposer(_Writer(provider), rewrites=1)], rounds=1, **kw
    )


def test_what_the_proposer_spends_is_in_the_runs_usage():
    provider = _MeteredProvider()
    state, _calls, agent = prompt_agent(("BAD",))
    result = _llm_ascent(provider).optimize(agent, rows(10))

    assert state["a.prompt"] == "GOOD"  # the rewrite was proposed, measured and applied
    assert provider.calls == 4  # three critiques and one rewrite
    assert result.usage["proposer_calls"] == 4
    assert result.usage["proposer_input_tokens"] == 400
    assert result.usage["proposer_output_tokens"] == 80
    assert result.usage["proposer_cost_usd"] == pytest.approx(2.0)
    assert result.to_dict()["usage"]["proposer_cost_usd"] == pytest.approx(2.0)


@pytest.mark.parametrize(
    ("limit", "calls_allowed"),
    [({"max_cost": 0.9}, 2), ({"max_tokens": 300}, 3), ({"max_cost": 0.4}, 1)],
)
def test_a_budget_is_checked_before_every_proposer_judge_call(limit, calls_allowed):
    provider = _MeteredProvider()
    state, _calls, agent = prompt_agent(("BAD",))
    result = _llm_ascent(provider, **limit).optimize(agent, rows(10))

    # The agent reports no usage, so the judge is the only spender: the limit
    # is crossed by a judge call and the next one is never made.
    assert provider.calls == calls_allowed
    assert result.usage["proposer_calls"] == calls_allowed
    assert result.budget_exhausted.startswith(next(iter(limit)))
    assert result.history == [] and result.best_config == {}
    assert state["a.prompt"] == "BAD"
    assert any(note.startswith("Budget:") for note in result.recommendations)


def test_a_spent_budget_stops_the_evolutionary_search_too():
    provider = _MeteredProvider()
    _state, _calls, agent = prompt_agent(("BAD",))
    optimizer = EvolutionaryOptimizer(
        harness(), proposers=[LLMProposer(_Writer(provider), rewrites=1)], max_cost=0.9
    )
    result = optimizer.optimize(agent, rows(10))
    assert provider.calls == 2
    assert result.budget_exhausted.startswith("max_cost")


def test_a_custom_proposer_meters_its_judge_through_the_context():
    provider = _MeteredProvider()
    seen: list[ProposalContext] = []

    class Asks(Proposer):
        name = "asks"

        def supports(self, parameter):
            return True

        def propose(self, ctx):
            seen.append(ctx)
            return [ctx.metered(ctx.judge).improve_prompt("x", [])]

    writer = _Writer(provider)
    _state, _calls, agent = prompt_agent(("BAD",))
    result = CoordinateAscentOptimizer(
        harness(), proposers=[Asks()], judge=writer, rounds=1
    ).optimize(agent, rows(10))
    assert result.usage["proposer_calls"] == 1
    assert result.usage["proposer_cost_usd"] == pytest.approx(0.5)
    assert seen[0].judge is writer  # the context still carries the judge itself

    # Outside an optimizer run there is nothing to charge: the judge comes back as it is.
    bare = dataclasses.replace(seen[0], judge_meter=None)
    assert bare.metered(writer) is writer and bare.metered(None) is None


def test_a_judge_that_reports_no_usage_is_still_counted_as_calls():
    class Silent:
        def critique(self, *a, **kw):
            return "c"

        def improve_prompt(self, *a, **kw):
            return "GOOD"

    _state, _calls, agent = prompt_agent(("BAD",))
    result = CoordinateAscentOptimizer(
        harness(), proposers=[LLMProposer(Silent(), rewrites=1)], rounds=1, max_cost=0.01
    ).optimize(agent, rows(10))
    assert result.usage == {"proposer_calls": 4.0}
    assert result.budget_exhausted == ""  # nothing reported, so nothing to limit
    assert result.best_config == {"a.prompt": "GOOD"}


class _ToolAdviser:
    def __init__(self, provider):
        self.complete = provider

    def suggest_tools(self, component, failures, current_tools, *, n=3):
        self.complete("suggest")
        return [{"name": "calculator", "description": "do sums"}]


def _tool_agent():
    state = {"a.tools": ["search", "browse"]}
    agent = OptimizableAgent.from_callable(
        lambda q: "no",
        parameters=[
            knob(
                state,
                "a.tools",
                kind=ParameterKind.TOOL,
                candidates=[["search", "browse"], ["search"]],
            )
        ],
    )
    return state, agent


def test_tool_suggestions_are_counted_and_skipped_once_a_budget_is_spent():
    provider = _MeteredProvider()
    _state, agent = _tool_agent()
    result = CoordinateAscentOptimizer(
        harness(), judge=_ToolAdviser(provider), suggest_tools=True, rounds=1
    ).optimize(agent, rows(10))
    # One call from the advisory proposer during the search, one after it.
    assert provider.calls == 2 and result.usage["proposer_calls"] == 2
    assert result.usage["proposer_cost_usd"] == pytest.approx(1.0)
    assert any("calculator" in note for note in result.recommendations)

    provider = _MeteredProvider()
    _state, agent = _tool_agent()
    result = CoordinateAscentOptimizer(
        harness(), judge=_ToolAdviser(provider), suggest_tools=True, rounds=1, max_cost=0.4
    ).optimize(agent, rows(10))
    assert provider.calls == 1  # the limit was reached; nothing more was asked of the judge
    assert result.budget_exhausted.startswith("max_cost")
    assert "Tool suggestions were skipped: the run had already reached max_cost=0.4." in (
        result.recommendations
    )


def test_token_totals_are_counted_per_source():
    # An agent that reports only a total used to vanish from the count as soon
    # as a judge reported the input/output split.
    budget = _Budget()
    budget.usage = {
        "total_tokens": 1000.0,
        "judge_input_tokens": 30.0,
        "judge_output_tokens": 5.0,
        "judge_total_tokens": 35.0,
        "proposer_input_tokens": 7.0,
    }
    assert budget.tokens() == 1042.0
    assert budget.tokens(evaluation_only=True) == 1035.0
    budget.usage = {"cost_usd": 1.0, "judge_cost_usd": 0.5, "proposer_cost_usd": 0.25}
    assert budget.cost() == 1.75 and budget.cost(evaluation_only=True) == 1.5


# -- 4. a cross-validated run interrupted inside a fold -----------------------------


def test_a_cv_run_interrupted_inside_a_fold_keeps_that_folds_trials():
    under_b3 = {"n": 0}

    def hook(state, question, calls):
        if state["a.prompt"] == "B3":
            under_b3["n"] += 1
            if under_b3["n"] > 32:  # the first fold's pass under B3 was 32 rows
                raise KeyboardInterrupt

    state, calls, agent = prompt_agent(hook=hook)
    optimizer = GridSearchOptimizer(harness(), verify="cv", max_evals=10)
    with pytest.raises(KeyboardInterrupt) as info:
        optimizer.optimize(agent, rows(40))
    partial = info.value.partial_result

    assert state["a.prompt"] == "BAD"
    # Fold one ran its whole grid; fold two had measured three configurations
    # when the interrupt landed in its fourth. Those three used to be thrown away.
    assert [t.config["a.prompt"] for t in partial.history] == [
        *("BAD", "B1", "GOOD", "B3", "B4", "B5"),
        *("BAD", "B1", "GOOD"),
    ]
    assert partial.rejected_config == {"a.prompt": "GOOD"}
    assert partial.interrupted == "KeyboardInterrupt"
    assert partial.agent_calls == len(calls)
    assert partial.baseline_rows == 40


def test_a_cv_run_interrupted_in_its_last_search_keeps_every_trial():
    def hook(state, question, calls):
        # Only the search on all 40 rows asks q-rows beyond a fold's 32 under B4...
        if state["a.prompt"] == "B4" and calls.count("B4") > 5 * 32:
            raise KeyboardInterrupt

    state, _calls, agent = prompt_agent(hook=hook)
    with pytest.raises(KeyboardInterrupt) as info:
        GridSearchOptimizer(harness(), verify="cv", max_evals=10).optimize(agent, rows(40))
    partial = info.value.partial_result
    assert state["a.prompt"] == "BAD"
    assert len(partial.history) == 5 * 6 + 4  # five folds, then BAD, B1, GOOD, B3
    assert partial.rejected_config == {"a.prompt": "GOOD"}


# -- 5. the minimum detectable effect after the selection adjustment ----------------


def _no_effect_family(rng, n, candidates, base_rate=0.6):
    base = [1.0 if rng.random() < base_rate else 0.0 for _ in range(n)]
    return [
        [(1.0 if rng.random() < base_rate else 0.0) - b for b in base] for _ in range(candidates)
    ]


def test_the_adjusted_floor_is_the_plain_one_when_nothing_was_selected():
    assert selection_adjusted_min_detectable_effect([], 50, 0.05) == min_detectable_effect(50, 0.05)
    # A family that never changes a row adds nothing to discount for.
    assert selection_adjusted_min_detectable_effect([[0.0] * 50] * 3, 50, 0.05) == 0.1
    assert selection_adjusted_min_detectable_effect([[1.0] * 4], 4, 0.05) is None


def test_the_adjusted_floor_grows_with_the_number_of_candidates():
    rng = random.Random(0)
    family = _no_effect_family(rng, 60, 50)
    plain = min_detectable_effect(60, 0.05)
    floors = [
        selection_adjusted_min_detectable_effect(family[:size], 60, 0.05) for size in (1, 5, 50)
    ]
    assert plain == pytest.approx(5 / 60)
    assert all(floor is not None and floor >= plain for floor in floors)
    assert floors == sorted(floors) and floors[-1] > floors[0]
    # A rival's scale does not matter: the statistic is studentised.
    scaled = [[3.0 * d for d in vector] for vector in family]
    assert selection_adjusted_min_detectable_effect(scaled, 60, 0.05) == floors[-1]


def test_no_gain_below_the_adjusted_floor_passes_the_adjusted_test():
    # Twelve rows, so both the floor and the test enumerate every sign
    # assignment and the bound is exact.
    rng = random.Random(4)
    checked = 0
    for _ in range(40):
        family = _no_effect_family(rng, 12, 6)
        floor = selection_adjusted_min_detectable_effect(family, 12, 0.05)
        limit = 13 if floor is None else round(floor * 12)
        assert limit >= 5
        for fixed in range(5, limit):
            for _ in range(5):
                best = [0.0] * 12
                for i in rng.sample(range(12), fixed):
                    best[i] = 1.0  # the most favourable gain of this size: nothing broken
                assert selection_adjusted_p_value(best, family) > 0.05
                checked += 1
    assert checked > 50


def _prompt_family_agent(n_candidates, seed=0, good=False):
    """Candidates right on a random 60% of rows; ``GOOD`` (optional) on all."""
    rng = random.Random(seed)
    answers: dict[tuple[str, str], str] = {}
    names = ["p0", *(f"p{i}" for i in range(1, n_candidates + 1))]
    if good:
        names.append("GOOD")
    state = {"a.prompt": "p0"}

    def run(question):
        prompt = state["a.prompt"]
        if prompt == "GOOD":
            return "GOOD"
        key = (prompt, question)
        if key not in answers:
            answers[key] = "GOOD" if rng.random() < 0.6 else "no"
        return answers[key]

    agent = OptimizableAgent.from_callable(
        run, parameters=[knob(state, "a.prompt", candidates=names)]
    )
    return state, agent


def test_the_result_reports_the_adjusted_floor_beside_the_plain_one():
    _state, agent = _prompt_family_agent(20, good=True)
    result = GridSearchOptimizer(harness(), max_evals=30).optimize(agent, rows(60))
    assert result.significance_basis == "training" and result.n_comparisons == 21
    assert result.min_detectable_effect == pytest.approx(5 / 60)
    assert result.min_detectable_effect_adjusted > result.min_detectable_effect
    assert result.to_dict()["min_detectable_effect_adjusted"] == (
        result.min_detectable_effect_adjusted
    )
    assert any("min_detectable_effect_adjusted" in note for note in result.recommendations)


def test_a_discarded_winner_is_told_what_could_have_been_confirmed():
    _state, agent = _prompt_family_agent(20, seed=5)
    result = GridSearchOptimizer(harness(), max_evals=30).optimize(agent, rows(30))
    assert result.significant is False
    assert result.min_detectable_effect == pytest.approx(5 / 30)
    adjusted = result.min_detectable_effect_adjusted
    assert adjusted is None or adjusted > result.min_detectable_effect


def test_one_candidate_or_a_held_out_check_has_nothing_to_adjust():
    _state, _calls, agent = prompt_agent(("BAD", "GOOD"))
    single = GridSearchOptimizer(harness()).optimize(agent, rows(20))
    assert single.n_comparisons == 1
    assert single.min_detectable_effect_adjusted == single.min_detectable_effect == 0.25

    _state, agent = _prompt_family_agent(10, good=True)
    held = GridSearchOptimizer(harness(), max_evals=20).optimize(
        agent,
        rows(40),
        val_dataset=GoldenDataset([Example(inputs=f"h{i}", expected="GOOD") for i in range(20)]),
    )
    assert held.significance_basis == "held_out"
    assert held.min_detectable_effect_adjusted == held.min_detectable_effect == 0.25

    _state, _calls, agent = prompt_agent()
    cv = GridSearchOptimizer(harness(), verify="cv", max_evals=10).optimize(agent, rows(40))
    assert cv.min_detectable_effect_adjusted == cv.min_detectable_effect == pytest.approx(5 / 40)


def test_the_uncorrected_test_reports_the_uncorrected_floor():
    _state, agent = _prompt_family_agent(20, good=True)
    result = GridSearchOptimizer(
        harness(), max_evals=30, correct_multiple_comparisons=False
    ).optimize(agent, rows(60))
    assert result.min_detectable_effect_adjusted == result.min_detectable_effect


# -- 6. constraints can count what the judge spends ---------------------------------


def _judged_harness(provider):
    class Judge:
        complete = provider

    def grade(output, expected):
        provider(str(output))
        return 1.0 if output == expected else 0.0

    metric = Metric(name="judge", fn=grade)
    metric.judge = Judge()
    return EvaluationHarness(metric)


class _PerCharacterProvider(_MeteredProvider):
    """A judge whose bill grows with the answer it is asked to grade."""

    def __call__(self, prompt, system=None):
        self.calls += 1
        self._local.usage = {
            "input_tokens": len(prompt),
            "output_tokens": 1,
            "cost_usd": 0.001 * len(prompt),
        }
        return "1"


def test_measures_separate_the_agents_spend_from_the_judges():
    report = _judged_harness(_MeteredProvider(cost=0.5)).evaluate(lambda q: "GOOD", rows(4))
    assert _measure(report, "cost") is None and _measure(report, "tokens") is None
    assert _measure(report, "judge_cost") == _measure(report, "total_cost") == pytest.approx(2.0)
    assert _measure(report, "judge_tokens") == _measure(report, "total_tokens") == 480

    both = dataclasses.replace(
        report,
        usage={**report.usage, "input_tokens": 10.0, "output_tokens": 5.0, "cost_usd": 0.25},
    )
    assert _measure(both, "cost") == 0.25 and _measure(both, "tokens") == 15
    assert _measure(both, "total_cost") == pytest.approx(2.25)
    assert _measure(both, "total_tokens") == 495

    # ``total_tokens`` is also a usage key some agents report. With no judge
    # usage it still reads exactly that figure.
    own = dataclasses.replace(report, usage={"total_tokens": 77.0, "input_tokens": 70.0})
    assert _measure(own, "total_tokens") == 77.0
    assert _measure(own, "total_cost") is None


def test_a_constraint_on_total_cost_sees_a_candidate_that_is_dearer_to_grade():
    def agent_for(state):
        return OptimizableAgent.from_callable(
            lambda q: "GOOD" if state["a.prompt"] == "long" else "no",
            parameters=[knob(state, "a.prompt", candidates=["short", "long"])],
        )

    # "GOOD" is four characters to grade where "no" is two.
    state = {"a.prompt": "short"}
    capped = GridSearchOptimizer(
        _judged_harness(_PerCharacterProvider()), constraints={"total_cost": ("<=", 1.5)}
    ).optimize(agent_for(state), rows(10))
    assert capped.best_config == {} and state["a.prompt"] == "short"
    assert "total_cost" in capped.history[-1].constraint_violations[0]

    state = {"a.prompt": "short"}
    roomy = GridSearchOptimizer(
        _judged_harness(_PerCharacterProvider()), constraints={"total_tokens": ("<=", 2.5)}
    ).optimize(agent_for(state), rows(10))
    assert roomy.best_config == {"a.prompt": "long"}

    # ``cost`` stays the agent's own, and this agent reports none.
    with pytest.raises(ValueError, match="total_cost"):
        GridSearchOptimizer(
            _judged_harness(_PerCharacterProvider()), constraints={"cost": ("<=", 1.5)}
        ).optimize(agent_for({"a.prompt": "short"}), rows(10))


# -- 7. EvaluationHarness(cache=True) -----------------------------------------------


def test_the_deprecated_harness_cache_says_why_and_never_serves_a_stale_report():
    with pytest.warns(DeprecationWarning, match="cannot see whether the agent's configuration"):
        cached = EvaluationHarness(exact_match(), cache=True)
    state, calls, agent = prompt_agent()
    data = rows(5)
    assert cached.evaluate(agent, data).score == 0.0
    state["a.prompt"] = "GOOD"  # reconfigured behind the same callable
    assert cached.evaluate(agent, data).score == 1.0
    assert len(calls) == 10  # both passes ran the agent
