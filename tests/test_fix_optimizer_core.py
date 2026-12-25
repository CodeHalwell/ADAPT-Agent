"""Regression tests for the optimiser-core review fixes.

Failed writes, strict apply, exception safety, the empty search space, run
budgets, progress callbacks, checkpoints and the exported file's provenance.
"""

from __future__ import annotations

import json
import warnings

import pytest

from adapt_agent.exceptions import (
    BudgetExhaustedError,
    ConfigApplyError,
    NoTunableParametersError,
    ParameterWriteError,
)
from adapt_agent.optimization import (
    CoordinateAscentOptimizer,
    EvaluationHarness,
    Example,
    GoldenDataset,
    GridSearchOptimizer,
    OptimizableAgent,
    Parameter,
    ParameterKind,
    PipelineOptimizer,
    RandomSearchOptimizer,
    TunedConfig,
    load_tuned_config,
    make_default_optimizer,
)
from adapt_agent.optimization.metrics import checks, exact_match, field_match, regex_match


def harness() -> EvaluationHarness:
    return EvaluationHarness(exact_match())


def rows(n: int, expected: str = "GOOD") -> GoldenDataset:
    return GoldenDataset([Example(inputs=f"q{i}", expected=expected) for i in range(n)])


def knob(state, name, *, kind=ParameterKind.PROMPT, setter=None, **kw) -> Parameter:
    return Parameter(
        name=name,
        kind=kind,
        getter=lambda: state[name],
        setter=setter or (lambda value: state.__setitem__(name, value)),
        **kw,
    )


def prompt_agent(candidates=("BAD", "GOOD"), start="BAD", calls=None):
    """Answers with its prompt, so the prompt ``GOOD`` is right on every row."""
    state = {"a.prompt": start}

    def run(question):
        if calls is not None:
            calls.append(state["a.prompt"])
        return state["a.prompt"]

    agent = OptimizableAgent.from_callable(
        run, parameters=[knob(state, "a.prompt", candidates=list(candidates))]
    )
    return state, agent


# -- a failed write is a failed candidate ------------------------------------


def test_a_setter_that_rejects_one_value_does_not_kill_the_parameter():
    """One refused value used to latch the knob off for the rest of the run."""
    state = {"a.temp": 0.0}

    def setter(value):
        if value == 0.5:
            raise ValueError("unsupported temperature")
        state["a.temp"] = value

    def run(question):
        return "GOOD" if state["a.temp"] == 1.0 else "BAD"

    agent = OptimizableAgent.from_callable(
        run,
        parameters=[
            knob(
                state,
                "a.temp",
                kind=ParameterKind.HYPERPARAM,
                setter=setter,
                candidates=[0.0, 0.5, 1.0],
            )
        ],
    )
    result = GridSearchOptimizer(harness()).optimize(agent, rows(8))

    failed = [t for t in result.history if t.error]
    assert [t.config for t in failed] == [{"a.temp": 0.5}]
    assert "unsupported temperature" in failed[0].error
    assert failed[0].accepted is False and failed[0].complete is False
    # The value after the refused one was still tried, and won.
    assert result.best_config == {"a.temp": 1.0}
    assert state["a.temp"] == 1.0
    assert agent.search_space["a.temp"].optimizable is True


def test_a_candidate_that_was_never_written_is_never_scored_as_if_it_had_been():
    """A no-op setter used to let the incumbent's score be credited to the candidate."""
    state = {"a.prompt": "GOOD"}
    agent = OptimizableAgent.from_callable(
        lambda question: state["a.prompt"],
        parameters=[
            knob(state, "a.prompt", setter=lambda value: None, candidates=["GOOD", "OTHER"])
        ],
    )
    result = GridSearchOptimizer(harness()).optimize(agent, rows(6))
    other = [t for t in result.history if t.config == {"a.prompt": "OTHER"}]
    assert other and all(t.error and "no effect" in t.error for t in other)
    assert result.best_config == {}
    assert state["a.prompt"] == "GOOD"


def test_write_reports_a_setter_that_has_no_effect():
    state = {"p": "a"}
    param = knob(state, "p", setter=lambda value: None)
    with pytest.raises(ParameterWriteError, match="had no effect"):
        param.write("b")
    assert param.value != "b"
    param.write("a")  # writing the value it already holds is not a failure


def test_a_setter_that_normalises_its_input_is_not_a_failed_write():
    state = {"p": "a"}
    param = knob(state, "p", setter=lambda value: state.__setitem__("p", value.strip()))
    param.write("  b ")
    assert state["p"] == "b"


# -- strict apply -------------------------------------------------------------


def test_apply_refuses_an_out_of_bounds_value_and_writes_nothing():
    state = {"a.prompt": "x", "a.temp": 0.2}
    agent = OptimizableAgent.from_callable(
        lambda q: q,
        parameters=[
            knob(state, "a.prompt"),
            knob(state, "a.temp", kind=ParameterKind.HYPERPARAM, bounds=(0.0, 1.0)),
        ],
    )
    with pytest.raises(ConfigApplyError) as info:
        agent.apply({"a.prompt": "y", "a.temp": 3.0})
    assert "a.temp" in info.value.out_of_bounds
    assert isinstance(info.value, ValueError)
    assert state == {"a.prompt": "x", "a.temp": 0.2}
    # Candidates are a search space, not a whitelist: a hand-picked value passes.
    agent.apply({"a.prompt": "something nobody proposed", "a.temp": 1.0})
    assert state == {"a.prompt": "something nobody proposed", "a.temp": 1.0}


def test_a_renamed_knob_in_a_tuned_file_fails_loudly(tmp_path):
    state, agent = prompt_agent()
    path = tmp_path / "tuned.yaml"
    path.write_text("a:\n  system_prompt: GOOD\n", encoding="utf-8")
    with pytest.raises(ConfigApplyError, match="a.system_prompt"):
        agent.apply(load_tuned_config(path))
    assert state["a.prompt"] == "BAD"


# -- exception safety ---------------------------------------------------------


class _Interrupting:
    """A harness wrapper that raises on its n-th dataset pass."""

    def __init__(self, inner, on_pass, exc):
        self.inner, self.on_pass, self.exc, self.passes = inner, on_pass, exc, 0

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def evaluate(self, target, dataset):
        self.passes += 1
        if self.passes == self.on_pass:
            raise self.exc
        return self.inner.evaluate(target, dataset)


@pytest.mark.parametrize("exc", [KeyboardInterrupt(), RuntimeError("provider went away")])
def test_an_interrupted_run_restores_the_agent_and_hands_back_the_history(exc):
    state, agent = prompt_agent(candidates=("BAD", "GOOD", "WORSE", "ALSO BAD"))
    interrupting = _Interrupting(harness(), on_pass=4, exc=exc)
    with pytest.raises(type(exc)) as info:
        GridSearchOptimizer(interrupting, detect_nondeterminism=False).optimize(agent, rows(8))
    # Not whichever candidate was being measured: the configuration it came with.
    assert state["a.prompt"] == "BAD"
    partial = info.value.partial_result
    assert partial.interrupted == type(exc).__name__
    assert partial.best_config == {} and partial.significant is False
    assert partial.history, "the trials already paid for are kept"
    assert partial.rejected_config == {"a.prompt": "GOOD"}  # found, not verified


def test_an_interrupt_in_the_middle_of_a_pass_restores_the_agent_too():
    """The interrupt lands inside the agent, five rows into a candidate's pass."""
    calls = []
    state = {"a.prompt": "BAD"}

    def run(question):
        calls.append((state["a.prompt"], question))
        if state["a.prompt"] == "WORSE" and question == "q4":
            raise KeyboardInterrupt
        return state["a.prompt"]

    agent = OptimizableAgent.from_callable(
        run, parameters=[knob(state, "a.prompt", candidates=["BAD", "GOOD", "WORSE", "LAST"])]
    )
    with pytest.raises(KeyboardInterrupt) as info:
        GridSearchOptimizer(harness(), detect_nondeterminism=False).optimize(agent, rows(8))
    assert state["a.prompt"] == "BAD"
    assert calls[-1] == ("WORSE", "q4") and not any(p == "LAST" for p, _ in calls)
    partial = info.value.partial_result
    assert partial.interrupted == "KeyboardInterrupt"
    assert partial.best_config == {} and partial.significant is False
    assert partial.rejected_config == {"a.prompt": "GOOD"}
    # The half-measured candidate is not a trial; the calls it made are counted.
    assert [t.config["a.prompt"] for t in partial.history] == ["BAD", "GOOD"]
    assert partial.agent_calls == len(calls)


def test_a_failing_pipeline_stage_is_skipped_and_the_run_continues():
    state, agent = prompt_agent()
    shared = harness()

    class Broken(GridSearchOptimizer):
        strategy_name = "broken"

        def _search(self, target, dataset, state):
            raise RuntimeError("stage blew up")

    pipeline = PipelineOptimizer(shared, [Broken(shared), GridSearchOptimizer(shared)])
    result = pipeline.optimize(agent, rows(8))
    assert result.best_config == {"a.prompt": "GOOD"}
    assert state["a.prompt"] == "GOOD"
    assert any("broken" in note and "stage blew up" in note for note in result.recommendations)


# -- nothing to tune ----------------------------------------------------------


@pytest.mark.parametrize(
    "build",
    [GridSearchOptimizer, RandomSearchOptimizer, CoordinateAscentOptimizer, make_default_optimizer],
)
def test_an_empty_search_space_is_an_error_before_anything_is_evaluated(build):
    calls = []

    def run(question):
        calls.append(question)
        return "x"

    agent = OptimizableAgent.from_callable(run, name="bare")
    with pytest.raises(NoTunableParametersError, match="nothing to optimize") as info:
        build(harness()).optimize(agent, rows(4))
    assert isinstance(info.value, ValueError)
    assert calls == []


def test_wrap_warns_when_its_arguments_are_ignored():
    from adapt_agent.optimization import target as target_module

    _, agent = prompt_agent()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert target_module.wrap(agent) is agent
    with pytest.warns(UserWarning, match="IGNORED"):
        assert target_module.wrap(agent, exclude=["a.prompt"]) is agent


# -- budgets, usage and progress ----------------------------------------------


def test_max_agent_calls_stops_the_search_and_still_reaches_a_verdict():
    calls = []
    state, agent = prompt_agent(candidates=["BAD"] + [f"B{i}" for i in range(20)], calls=calls)
    result = GridSearchOptimizer(harness(), max_agent_calls=40).optimize(agent, rows(8))
    assert "max_agent_calls=40" in result.budget_exhausted
    assert result.agent_calls == len(calls)
    # Never past the limit, nor far short: whole passes of eight, the last kept for the final check.
    assert 32 <= len(calls) <= 40
    assert result.n_evals <= 4
    assert any("budget" in note.lower() for note in result.recommendations)
    assert state["a.prompt"] == "BAD"


def test_a_call_budget_below_one_pass_is_refused_up_front():
    calls = []
    _, agent = prompt_agent(calls=calls)
    with pytest.raises(BudgetExhaustedError, match="max_agent_calls=3"):
        GridSearchOptimizer(harness(), max_agent_calls=3).optimize(agent, rows(8))
    assert calls == []


@pytest.mark.timing
def test_max_seconds_stops_the_search():
    import time

    state = {"a.prompt": "BAD"}

    def run(question):
        time.sleep(0.01)
        return state["a.prompt"]

    agent = OptimizableAgent.from_callable(
        run, parameters=[knob(state, "a.prompt", candidates=[f"B{i}" for i in range(30)])]
    )
    result = GridSearchOptimizer(harness(), max_seconds=0.2).optimize(agent, rows(5))
    assert "max_seconds" in result.budget_exhausted
    # A pass takes 0.05s, so 0.2s is four passes at most -- final check included.
    assert result.n_evals <= 4
    assert result.agent_calls <= 25
    assert result.duration_seconds < 0.5


def test_the_result_reports_what_the_run_spent():
    state = {"a.prompt": "BAD"}

    def run(question):
        return {"output": state["a.prompt"], "usage": {"input_tokens": 10, "output_tokens": 2}}

    agent = OptimizableAgent.from_callable(
        run, parameters=[knob(state, "a.prompt", candidates=["BAD", "GOOD"])]
    )
    evaluator = EvaluationHarness(
        exact_match(),
        output_extractor=lambda raw: raw["output"],
    )
    result = GridSearchOptimizer(evaluator).optimize(agent, rows(6))
    assert result.agent_calls > 0
    assert result.usage["input_tokens"] == 10 * result.agent_calls
    assert result.to_dict()["agent_calls"] == result.agent_calls

    state["a.prompt"] = "BAD"
    capped = GridSearchOptimizer(evaluator, max_tokens=100).optimize(agent, rows(6))
    assert "max_tokens=100" in capped.budget_exhausted


def test_on_trial_sees_every_trial_and_cannot_break_the_run():
    seen = []

    def callback(trial):
        seen.append(trial)
        raise RuntimeError("a broken progress bar")

    _, agent = prompt_agent(candidates=("BAD", "GOOD", "WORSE"))
    result = GridSearchOptimizer(harness(), on_trial=callback).optimize(agent, rows(8))
    assert [t.config for t in seen] == [t.config for t in result.history]
    assert result.best_config == {"a.prompt": "GOOD"}


def test_a_checkpoint_lets_a_killed_run_resume_without_paying_twice(tmp_path):
    path = tmp_path / "run.jsonl"
    candidates = ("BAD", "B1", "B2", "GOOD", "B4")

    first_calls = []
    _, agent = prompt_agent(candidates=candidates, calls=first_calls)
    interrupting = _Interrupting(harness(), on_pass=5, exc=KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        GridSearchOptimizer(interrupting, checkpoint_path=path).optimize(agent, rows(8))
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert any(line.get("type") == "trial" for line in lines)

    resumed_calls = []
    state, agent = prompt_agent(candidates=candidates, calls=resumed_calls)
    result = GridSearchOptimizer(harness(), checkpoint_path=path).optimize(agent, rows(8))
    assert result.best_config == {"a.prompt": "GOOD"} and state["a.prompt"] == "GOOD"

    fresh_calls = []
    _, agent = prompt_agent(candidates=candidates, calls=fresh_calls)
    GridSearchOptimizer(harness()).optimize(agent, rows(8))
    assert len(resumed_calls) < len(fresh_calls)
    # Configurations measured before the kill were not run again.
    assert "B1" not in resumed_calls


# -- the exported file --------------------------------------------------------


def tuned(tmp_path, name, **state_kw):
    state = {"a.prompt": "BAD", "a.lr": 0.1}

    def run(question):
        return "GOOD" if state["a.lr"] == 5e-05 else "BAD"

    agent = OptimizableAgent.from_callable(
        run,
        parameters=[
            knob(state, "a.prompt"),
            knob(state, "a.lr", kind=ParameterKind.HYPERPARAM, candidates=[0.1, 5e-05]),
        ],
    )
    result = GridSearchOptimizer(harness()).optimize(agent, rows(8))
    path = tmp_path / name
    result.to_config(path)
    return state, agent, result, path


def test_a_json_export_round_trips_small_floats_as_numbers(tmp_path):
    """YAML 1.1 reads ``5e-05`` as a string; a .json file is read as JSON."""
    _, _, result, path = tuned(tmp_path, "tuned.json")
    assert result.best_config == {"a.lr": 5e-05}
    loaded = load_tuned_config(path)
    assert loaded == {"a.lr": 5e-05} and isinstance(loaded["a.lr"], float)


def test_a_yaml_export_round_trips_small_floats_as_numbers(tmp_path):
    _, _, _, path = tuned(tmp_path, "tuned.yaml")
    loaded = load_tuned_config(path)
    assert loaded == {"a.lr": 5e-05} and isinstance(loaded["a.lr"], float)


def test_the_export_carries_provenance_and_detects_a_drifted_baseline(tmp_path):
    state, agent, result, path = tuned(tmp_path, "tuned.yaml")
    loaded = load_tuned_config(path)
    assert isinstance(loaded, TunedConfig)
    assert loaded.provenance["schema_version"] == 1
    assert set(loaded.provenance["baseline_fingerprint"]) == {"a.prompt", "a.lr"}
    assert "_provenance" not in loaded  # never applied as a component

    # Same agent, tuned value already applied: nothing drifted.
    assert loaded.check_baseline(agent) == []
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        load_tuned_config(path, agent=agent)

    # The prompt the config was tuned beside has since been edited.
    state["a.prompt"] = "a prompt nobody tuned against"
    assert loaded.check_baseline(agent) == ["a.prompt"]
    with pytest.warns(UserWarning, match="a.prompt"):
        load_tuned_config(path, agent=agent)


def test_a_file_from_a_newer_layout_is_refused(tmp_path):
    path = tmp_path / "tuned.yaml"
    path.write_text("_provenance:\n  schema_version: 99\na:\n  lr: 0.1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="schema_version=99"):
        load_tuned_config(path)


def test_the_header_leads_with_the_held_out_figure(tmp_path):
    state, agent = prompt_agent()
    validation = GoldenDataset(Example(f"v{i}", "GOOD") for i in range(12))
    result = GridSearchOptimizer(harness()).optimize(agent, rows(12), val_dataset=validation)
    assert result.verified is True
    assert result.headline_improvement == result.delta == 1.0
    path = tmp_path / "tuned.yaml"
    result.to_config(path)
    lines = path.read_text().splitlines()
    assert lines[1].startswith("# held-out rows:")
    assert lines[2].startswith("# training rows (selection-biased):")
    assert "verified=True" in path.read_text()
    assert repr(result).startswith("OptimizationResult(held_out_delta=+1.000")


# -- budgets are enforced between rows, not between passes ----------------------


def test_a_call_budget_is_never_overshot_and_a_partial_pass_is_not_scored():
    calls = []
    state, agent = prompt_agent(candidates=["BAD"] + [f"B{i}" for i in range(20)], calls=calls)
    result = GridSearchOptimizer(
        harness(), max_agent_calls=28, detect_nondeterminism=False
    ).optimize(agent, rows(8))
    assert len(calls) == 28 == result.agent_calls  # stopped mid-pass, on the row
    # Baseline (8), two whole trials (16), four rows of a third; the grid's first point is cached.
    assert result.n_evals == 3
    assert all(t.complete for t in result.history)
    assert state["a.prompt"] == "BAD"
    assert "max_agent_calls=28" in result.budget_exhausted


def test_the_search_leaves_room_for_the_held_out_check():
    calls = []
    state, agent = prompt_agent(candidates=["BAD", "B1", "GOOD", "B3", "B4"], calls=calls)
    validation = GoldenDataset(Example(f"v{i}", "GOOD") for i in range(10))
    result = GridSearchOptimizer(
        harness(), max_agent_calls=52, detect_nondeterminism=False
    ).optimize(agent, rows(8), val_dataset=validation)
    # 20 calls are kept for the two held-out passes, so the search has 32.
    assert len(calls) <= 52
    assert "kept for the final check" in result.budget_exhausted
    assert result.verified is True and state["a.prompt"] == "GOOD"


def test_a_budget_that_runs_out_during_the_baseline_raises_with_nothing_scored():
    calls = []
    _, agent = prompt_agent(calls=calls)

    def usage_agent(question):
        calls.append(question)
        return {"output": "x", "usage": {"input_tokens": 10, "output_tokens": 0}}

    target = OptimizableAgent.from_callable(usage_agent, parameters=agent.parameters)
    evaluator = EvaluationHarness(exact_match(), output_extractor=lambda raw: raw["output"])
    with pytest.raises(BudgetExhaustedError, match="part-way through") as info:
        GridSearchOptimizer(evaluator, max_tokens=35).optimize(target, rows(8))
    assert len(calls) == 4
    assert info.value.partial_result.history == []


def test_row_budgets_hold_under_harness_concurrency():
    calls = []
    lock = __import__("threading").Lock()
    state = {"a.prompt": "BAD"}

    def run(question):
        with lock:
            calls.append(question)
        return state["a.prompt"]

    agent = OptimizableAgent.from_callable(
        run, parameters=[knob(state, "a.prompt", candidates=[f"B{i}" for i in range(20)])]
    )
    evaluator = EvaluationHarness(exact_match(), concurrency=4)
    result = GridSearchOptimizer(
        evaluator, max_agent_calls=50, detect_nondeterminism=False
    ).optimize(agent, rows(16))
    # At most the rows already in flight (concurrency - 1) finish past the limit.
    assert 50 <= len(calls) <= 53
    assert result.agent_calls == len(calls)


# -- constraints: a gain that costs too much elsewhere is not accepted ----------


def costly_agent():
    """``GOOD`` is right everywhere but costs three times the tokens."""
    state = {"a.prompt": "BAD"}

    def run(question):
        tokens = 30 if state["a.prompt"] == "GOOD" else 10
        answer = "GOOD" if state["a.prompt"] in ("GOOD", "CHEAP") else "BAD"
        return {"output": answer, "usage": {"input_tokens": tokens, "output_tokens": 0}}

    agent = OptimizableAgent.from_callable(
        run, parameters=[knob(state, "a.prompt", candidates=["BAD", "GOOD", "CHEAP"])]
    )
    evaluator = EvaluationHarness(exact_match(), output_extractor=lambda raw: raw["output"])
    return state, agent, evaluator


def test_a_candidate_that_breaks_a_constraint_is_not_accepted():
    state, agent, evaluator = costly_agent()
    unconstrained = GridSearchOptimizer(evaluator).optimize(agent, rows(8))
    assert unconstrained.best_config == {"a.prompt": "GOOD"}

    state["a.prompt"] = "BAD"
    result = GridSearchOptimizer(evaluator, constraints={"tokens": ("<=", 1.5)}).optimize(
        agent, rows(8)
    )
    assert result.best_config == {"a.prompt": "CHEAP"} and state["a.prompt"] == "CHEAP"
    refused = next(t for t in result.history if t.config == {"a.prompt": "GOOD"})
    assert refused.accepted is False and refused.score == 1.0
    assert refused.constraint_violations == ["tokens 240 is not <= 1.5 x baseline 80"]
    assert refused.to_dict()["constraint_violations"]


def test_a_constraint_can_be_absolute_or_name_a_metric():
    state, agent, evaluator = costly_agent()
    result = GridSearchOptimizer(
        evaluator, constraints={"input_tokens": ("<=", 100, "absolute")}
    ).optimize(agent, rows(8))
    assert result.best_config == {"a.prompt": "CHEAP"}

    # A second metric as a guardrail: never give up brevity for accuracy.
    state = {"a.prompt": "BAD"}
    agent = OptimizableAgent.from_callable(
        lambda q: state["a.prompt"],
        parameters=[knob(state, "a.prompt", candidates=["BAD", "GOOD " * 50, "GOOD"])],
    )
    from adapt_agent.optimization.metrics import Metric

    accuracy = Metric(name="accuracy", fn=lambda out, ex: float("GOOD" in out))
    brevity = Metric(name="brevity", fn=lambda out, ex: float(len(out) < 20))
    result = GridSearchOptimizer(
        EvaluationHarness([accuracy, brevity]), constraints={"brevity": (">=", 1.0)}
    ).optimize(agent, rows(8))
    assert result.best_config == {"a.prompt": "GOOD"}


def test_constraints_hold_against_the_pipelines_baseline_in_every_stage():
    state, agent, evaluator = costly_agent()
    pipeline = PipelineOptimizer(
        evaluator,
        [GridSearchOptimizer(evaluator), GridSearchOptimizer(evaluator)],
        constraints={"tokens": ("<=", 1.5)},
    )
    result = pipeline.optimize(agent, rows(8))
    assert result.best_config == {"a.prompt": "CHEAP"}


@pytest.mark.parametrize(
    "bad",
    [{"tokens": 1.2}, {"tokens": ("<", 1.2)}, {"tokens": ("<=", "x")}, {"tokens": ("<=", 1, "?")}],
)
def test_a_malformed_constraint_is_refused(bad):
    with pytest.raises(ValueError, match="constraint"):
        GridSearchOptimizer(harness(), constraints=bad)


def test_a_constraint_on_a_measure_nobody_reports_is_refused_before_the_search():
    _, agent = prompt_agent()
    with pytest.raises(ValueError, match="cannot be checked"):
        GridSearchOptimizer(harness(), constraints={"cost": ("<=", 1.0)}).optimize(agent, rows(8))


# -- candidates in parallel, on copies of the agent ----------------------------


def factory_agent(log, arrive=lambda owner: None):
    """Returns ``(state, agent, factory)``; every copy has its own state. Each
    call starts with ``arrive(id(state))``."""
    import threading

    lock = threading.Lock()

    def build():
        state = {"a.prompt": "BAD"}

        def run(question):
            arrive(id(state))
            with lock:
                log.append((id(state), state["a.prompt"]))
            return state["a.prompt"]

        agent = OptimizableAgent.from_callable(
            run,
            parameters=[knob(state, "a.prompt", candidates=["BAD", "B1", "B2", "GOOD", "B4"])],
        )
        return state, agent

    state, agent = build()
    return state, agent, lambda: build()[1]


def test_agent_factory_gives_the_same_result_as_the_sequential_search():
    log: list = []
    state, agent, factory = factory_agent(log)
    parallel = GridSearchOptimizer(harness(), agent_factory=factory).optimize(agent, rows(8))
    assert state["a.prompt"] == "GOOD"
    copies = {owner for owner, _ in log if owner != id(state)}
    assert 1 < len(copies) <= 4  # candidates ran on copies, not on the caller's agent

    sequential_log: list = []
    seq_state, seq_agent, _ = factory_agent(sequential_log)
    sequential = GridSearchOptimizer(harness()).optimize(seq_agent, rows(8))
    assert [(t.config, t.score, t.accepted) for t in parallel.history] == [
        (t.config, t.score, t.accepted) for t in sequential.history
    ]
    assert parallel.p_value == sequential.p_value
    assert parallel.agent_calls == sequential.agent_calls == len(sequential_log)


def test_agent_factory_runs_candidates_concurrently():
    """Each copy's first call waits until all four copies are in one. Candidates
    measured one after another would never meet, however fast the machine."""
    import threading

    meeting = threading.Barrier(4)
    arrived: set = set()

    def arrive(owner):
        if owner != id(state) and owner not in arrived:
            arrived.add(owner)
            meeting.wait(timeout=30)

    state, agent, factory = factory_agent([], arrive)
    GridSearchOptimizer(harness(), agent_factory=factory, detect_nondeterminism=False).optimize(
        agent, rows(8)
    )
    assert len(arrived) == 4 and not meeting.broken
    assert state["a.prompt"] == "GOOD"


def test_an_agent_factory_that_shares_state_is_refused():
    state, agent = prompt_agent(candidates=("BAD", "B1", "GOOD"))
    with pytest.raises(ValueError, match="shares state"):
        GridSearchOptimizer(harness(), agent_factory=lambda: agent).optimize(agent, rows(8))
    assert state["a.prompt"] == "BAD"


def test_an_agent_factory_building_a_different_agent_is_refused():
    _, agent = prompt_agent(candidates=("BAD", "B1", "GOOD"))
    other = lambda: OptimizableAgent.from_callable(lambda q: q)  # noqa: E731
    with pytest.raises(ValueError, match="without the parameter"):
        GridSearchOptimizer(harness(), agent_factory=other).optimize(agent, rows(8))


def test_parallel_candidates_respect_the_call_budget():
    log: list = []
    _, agent, factory = factory_agent(log)
    result = GridSearchOptimizer(
        harness(), agent_factory=factory, max_agent_calls=30, detect_nondeterminism=False
    ).optimize(agent, rows(8))
    # At most the rows already in flight on other copies finish past the limit.
    assert len(log) <= 30 + 3 and result.agent_calls == len(log)
    assert all(t.complete for t in result.history)


# -- a checkpoint belongs to one optimisation -----------------------------------


def checkpointed(path, **kw):
    _, agent = prompt_agent(**kw)
    return GridSearchOptimizer(harness(), checkpoint_path=path), agent


def test_a_checkpoint_from_another_dataset_is_refused(tmp_path):
    from adapt_agent.exceptions import CheckpointMismatchError

    path = tmp_path / "run.jsonl"
    optimizer, agent = checkpointed(path)
    optimizer.optimize(agent, rows(8))
    before = path.read_text()

    calls = []
    optimizer, agent = checkpointed(path, calls=calls)
    with pytest.raises(CheckpointMismatchError, match="different dataset") as info:
        optimizer.optimize(agent, rows(9))
    assert isinstance(info.value, ValueError)
    assert calls == [] and path.read_text() == before  # nothing run, nothing appended


def test_a_checkpoint_from_other_metrics_or_another_search_space_is_refused(tmp_path):
    from adapt_agent.exceptions import CheckpointMismatchError
    from adapt_agent.optimization.metrics import contains

    path = tmp_path / "run.jsonl"
    optimizer, agent = checkpointed(path)
    optimizer.optimize(agent, rows(8))

    _, agent = prompt_agent()
    other = GridSearchOptimizer(EvaluationHarness(contains()), checkpoint_path=path)
    with pytest.raises(CheckpointMismatchError, match="metrics"):
        other.optimize(agent, rows(8))

    state = {"b.prompt": "BAD"}
    renamed = OptimizableAgent.from_callable(
        lambda q: state["b.prompt"],
        parameters=[knob(state, "b.prompt", candidates=["BAD", "GOOD"])],
    )
    with pytest.raises(CheckpointMismatchError, match="search space"):
        GridSearchOptimizer(harness(), checkpoint_path=path).optimize(renamed, rows(8))


def test_a_checkpoint_cut_off_mid_line_is_resumed_and_stays_readable(tmp_path):
    path = tmp_path / "run.jsonl"
    optimizer, agent = checkpointed(path, candidates=("BAD", "B1", "GOOD"))
    optimizer.optimize(agent, rows(8))
    whole = path.read_text()
    path.write_text(whole + '{"type": "evaluation", "key": "abc", "rep', encoding="utf-8")

    calls = []
    optimizer, agent = checkpointed(path, candidates=("BAD", "B1", "GOOD"), calls=calls)
    result = optimizer.optimize(agent, rows(8))
    assert result.best_config == {"a.prompt": "GOOD"}
    assert "B1" not in calls  # the finished evaluations were still reused
    lines = path.read_text().splitlines()
    unreadable = []
    for line in lines:
        try:
            json.loads(line)
        except ValueError:
            unreadable.append(line)
    assert len(unreadable) == 1  # only the torn line; the next record did not join it


# -- candidates of a closed choice are a whitelist ------------------------------


def test_strict_apply_refuses_a_value_outside_a_closed_choice():
    state = {"a.model": "small", "a.prompt": "x", "a.top_k": 5}
    agent = OptimizableAgent.from_callable(
        lambda q: q,
        parameters=[
            knob(state, "a.model", kind=ParameterKind.MODEL, candidates=["small", "large"]),
            knob(state, "a.prompt", candidates=["x", "y"]),
            knob(state, "a.top_k", kind=ParameterKind.HYPERPARAM, candidates=[3, 5, 8]),
        ],
    )
    with pytest.raises(ConfigApplyError, match="not one of the declared candidates") as info:
        agent.apply({"a.model": "lagre", "a.prompt": "y"})
    assert info.value.out_of_bounds == {"a.model": "lagre"}
    assert state["a.model"] == "small" and state["a.prompt"] == "x"
    # A prompt's candidates are a search space, a closed choice's are not.
    agent.apply({"a.model": "large", "a.prompt": "rewritten by hand", "a.top_k": 8})
    assert state == {"a.model": "large", "a.prompt": "rewritten by hand", "a.top_k": 8}
    agent.apply({"a.model": "lagre"}, strict=False)
    assert state["a.model"] == "lagre"
    agent.apply({"a.model": "lagre"})  # the value it already holds is always allowed


@pytest.mark.parametrize(
    "before,after,reason",
    [
        ((True, None), (False, None), "harness"),
        ((True, None), (True, "model-v1"), "checkpoint tag"),
        ((True, "model-v1"), (True, None), "checkpoint tag"),
    ],
)
def test_resume_checks_metric_options_and_tag_presence(tmp_path, before, after, reason):
    from adapt_agent.exceptions import CheckpointMismatchError

    def run(normalize, tag):
        _, target = prompt_agent()
        scoring = EvaluationHarness(exact_match(normalize=normalize))
        optimizer = GridSearchOptimizer(
            scoring, checkpoint_path=tmp_path / "resume.jsonl", checkpoint_tag=tag
        )
        return optimizer.optimize(target, rows(8)).best_score

    assert run(*before) == run(*before) == 1
    with pytest.raises(CheckpointMismatchError, match=reason):
        run(*after)


@pytest.mark.parametrize(
    "factory,expected",
    [
        (checks, "GOOD"),
        (regex_match, "GOOD"),
        (lambda: field_match("value", check="regex_match"), {"value": "GOOD"}),
    ],
)
def test_resume_with_warm_and_fresh_metric_caches(tmp_path, factory, expected):
    data = GoldenDataset(Example(f"q{i}", expected, {"check": "exact_match"}) for i in range(8))

    def run(scoring):
        calls = []
        _, agent = prompt_agent(calls=calls)
        target = agent
        if isinstance(expected, dict):
            target = OptimizableAgent.from_callable(
                lambda q: {"value": agent.run(q)}, parameters=agent.parameters
            )
        optimizer = GridSearchOptimizer(
            scoring, repeats=1, checkpoint_path=tmp_path / "resume.jsonl"
        )
        assert optimizer.optimize(target, data).best_score == 1
        return len(calls)

    harness = EvaluationHarness(factory())
    initial = run(harness)
    assert run(harness) == run(EvaluationHarness(factory())) < initial


@pytest.mark.parametrize(
    "first,changed",
    [
        (checks(), checks(aggregate="mean")),
        (checks(), checks(default=exact_match(normalize=False))),
        (regex_match(), regex_match(flags=0)),
        (regex_match("GOOD"), regex_match("BAD")),
        (regex_match("GOOD", untrusted=True), regex_match("BAD", untrusted=True)),
    ],
)
def test_resume_rejects_different_metric_settings_before_agent_calls(tmp_path, first, changed):
    from adapt_agent.exceptions import CheckpointMismatchError

    path = tmp_path / "resume.jsonl"
    _, target = prompt_agent()
    GridSearchOptimizer(EvaluationHarness(first), checkpoint_path=path).optimize(target, rows(8))
    calls = []
    _, fresh = prompt_agent(calls=calls)
    with pytest.raises(CheckpointMismatchError, match="harness"):
        GridSearchOptimizer(EvaluationHarness(changed), checkpoint_path=path).optimize(
            fresh, rows(8)
        )
    assert not calls
