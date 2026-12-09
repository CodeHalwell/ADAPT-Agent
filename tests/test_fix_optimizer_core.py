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
from adapt_agent.optimization.metrics import exact_match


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
    assert len(calls) < 21 * 8  # the grid was cut short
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
    assert result.n_evals < 30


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


def _tuned(tmp_path, name, **state_kw):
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
    _, _, result, path = _tuned(tmp_path, "tuned.json")
    assert result.best_config == {"a.lr": 5e-05}
    loaded = load_tuned_config(path)
    assert loaded == {"a.lr": 5e-05} and isinstance(loaded["a.lr"], float)


def test_a_yaml_export_round_trips_small_floats_as_numbers(tmp_path):
    _, _, _, path = _tuned(tmp_path, "tuned.yaml")
    loaded = load_tuned_config(path)
    assert loaded == {"a.lr": 5e-05} and isinstance(loaded["a.lr"], float)


def test_the_export_carries_provenance_and_detects_a_drifted_baseline(tmp_path):
    state, agent, result, path = _tuned(tmp_path, "tuned.yaml")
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
    result = GridSearchOptimizer(harness()).optimize(agent, rows(12), val_dataset=rows(12))
    assert result.verified is True
    assert result.headline_improvement == result.delta == 1.0
    path = tmp_path / "tuned.yaml"
    result.to_config(path)
    lines = path.read_text().splitlines()
    assert lines[1].startswith("# held-out rows:")
    assert lines[2].startswith("# training rows (selection-biased):")
    assert "verified=True" in path.read_text()
    assert repr(result).startswith("OptimizationResult(held_out_delta=+1.000")
