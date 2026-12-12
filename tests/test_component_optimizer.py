"""Stage labels guide search order. Only final answers decide acceptance."""

import pytest

from adapt_agent.optimization import (
    CandidateProposer,
    ComponentOptimizer,
    EvaluationHarness,
    Example,
    GoldenDataset,
    OptimizableAgent,
    Parameter,
    ParameterKind,
    field_match,
)


def rows(start=0, size=8, **metadata):
    return GoldenDataset(Example(i, {"answer": "ok"}, metadata) for i in range(start, start + size))


def knob(state, key, candidate="ok", kind=ParameterKind.PROMPT, component=None):
    return Parameter(
        key,
        kind,
        candidates=[candidate],
        getter=lambda: state[key],
        setter=lambda value: state.update({key: value}),
        component=component,
    )


def target(state, run):
    return OptimizableAgent.from_callable(run, parameters=[knob(state, name) for name in state])


def optimizer(budget=1, **kwargs):
    return ComponentOptimizer(
        EvaluationHarness(field_match("answer")),
        proposers=[CandidateProposer()],
        max_evals=budget,
        repeats=1,
        rounds=1,
        allow_small_sample=False,
        **kwargs,
    )


def test_one_trial_follows_the_first_gold_mismatch_only_on_failed_answers():
    state = {"writer.prompt": "bad", "extract.prompt": "bad"}
    calls = []

    def run(i):
        calls.append(i)
        extraction = state["extract.prompt"] if i < 6 else "ok"
        return {
            "answer": extraction,
            "stages": {"writer": state["writer.prompt"], "extract": extraction},
            "final_component": "writer",
        }

    data = rows(size=14, stages={"extract": "ok", "writer": "ok"})
    result = optimizer().optimize(target(state, run), data)
    assert len(calls) == 2 * len(data)
    assert result.n_evals == 1 and result.significant
    assert result.best_config == {"extract.prompt": "ok"}
    assert state == {"writer.prompt": "bad", "extract.prompt": "ok"}


def test_acceptance_reorders_remaining_components_within_the_same_round():
    state = {"unused.prompt": "bad", "editor.prompt": "bad", "extract.prompt": "bad"}

    def run(i):
        extracted = state["extract.prompt"]
        answer = extracted if i < 6 or extracted == "bad" else state["editor.prompt"]
        return {
            "answer": answer,
            "stages": {"extract": extracted},
            "final_component": "editor",
        }

    data = rows(size=12, stages={"extract": "ok"})
    result = optimizer(budget=2).optimize(target(state, run), data)
    first, second = result.history
    assert first.accepted and first.config == {"extract.prompt": "ok"}
    assert second.accepted and second.config == {**first.config, "editor.prompt": "ok"}
    assert [result.baseline_score, first.score, result.best_score] == [0, 0.5, 1]
    assert result.best_config == second.config and state["unused.prompt"] == "bad"


def test_unlabelled_training_rows_keep_declaration_order_despite_validation_labels():
    state = {"writer.prompt": "bad", "audit.prompt": "bad"}

    def run(i):
        return {"answer": state["writer.prompt"], "stages": {"audit": state["audit.prompt"]}}

    validation = rows(start=100, stages={"audit": "ok"})
    result = optimizer().optimize(target(state, run), rows(), val_dataset=validation)
    assert result.best_config == {"writer.prompt": "ok"}
    assert result.validation_score == 1 and result.significant


def test_repairing_a_stage_without_improving_the_answer_is_rejected():
    state = {"editor.prompt": "bad", "extract.prompt": "bad"}

    def run(i):
        return {"answer": "bad", "stages": {"extract": state["extract.prompt"]}}

    result = optimizer().optimize(target(state, run), rows(stages={"extract": "ok"}))
    (trial,) = result.history
    assert trial.config == {"extract.prompt": "ok"} and not trial.accepted
    assert result.best_config == {} and state == result.baseline_config


@pytest.mark.parametrize("multiple", [False, True])
def test_custom_attribution_sees_only_training_failures_and_holdout_can_veto(multiple):
    state = {"review.prompt": "bad", "route.prompt": "bad"}
    seen = []

    def attribute(row, example):
        seen.append((row.inputs, example.inputs))
        if example.inputs == 0:
            return None
        owner = example.metadata["owner"]
        return iter([owner]) if multiple else owner

    def run(i):
        if i == 7:
            return {"answer": "ok"}
        answer = state["route.prompt"] if i < 100 else "bad"
        return {"answer": answer, "final_component": "review"}

    result = optimizer(attribute=attribute).optimize(
        target(state, run), rows(owner="route"), val_dataset=rows(start=100, owner="review")
    )
    assert set(seen) == {(i, i) for i in range(7)}
    assert result.history[0].accepted and result.validation_rejected
    assert result.rejected_config == {"route.prompt": "ok"}
    assert result.best_config == {} and state == result.baseline_config


def test_diagnosis_counts_each_role_once_per_row_and_ignores_truncated_reports():
    def run(i):
        return {"answer": "bad", "owners": ["extract", "extract", "edit"] if i else ["edit"]}

    search = optimizer(attribute=lambda row, example: row.output["owners"])
    data = rows()
    complete = EvaluationHarness(field_match("answer")).evaluate(run, data)
    truncated = EvaluationHarness(field_match("answer"), max_results=2).evaluate(run, data)
    assert search.diagnose(complete, data) == {"edit": 8, "extract": 7}
    assert search.diagnose(truncated, data) == {}


@pytest.mark.parametrize(
    "kind,initial,candidate",
    [(ParameterKind.TOOL, [], ["orders"]), (ParameterKind.ROUTING, False, True)],
)
def test_explicit_component_binds_routing_and_tool_parameters(kind, initial, candidate):
    state = {"writer.prompt": "bad", "workflow.selection": initial}

    def run(i):
        answer = "ok" if state["workflow.selection"] == candidate else "bad"
        return {"answer": answer, "final_component": "dispatch"}

    params = [
        knob(state, "writer.prompt"),
        knob(state, "workflow.selection", candidate, kind, component="dispatch"),
    ]
    agent = OptimizableAgent.from_callable(run, parameters=params)
    result = optimizer().optimize(agent, rows())
    assert result.best_config == {"workflow.selection": candidate}
    assert state == {"writer.prompt": "bad", "workflow.selection": candidate}


def test_missing_trace_and_duplicate_indices_do_not_blame_a_component():
    search = optimizer()
    data = rows(stages={"read": "ok"})
    report = search.harness.evaluate(lambda _: {"answer": "bad"}, data)
    assert search.diagnose(report, data) == {}
    report = search.harness.evaluate(lambda _: {"answer": "bad", "stages": {"read": "bad"}}, data)
    assert search.diagnose(report, data) == {"read": 8}
    report.results[0].index = 1
    assert search.diagnose(report, data) == {}


def test_namespaced_agent_parameter_can_be_selected_by_workflow_role():
    state = {"idle.prompt": "bad", "reader.agent.prompt": "bad"}
    parameters = [knob(state, name, component="agent") for name in state]

    def run(_):
        return {"answer": state["reader.agent.prompt"], "final_component": "reader"}

    workflow = OptimizableAgent.from_callable(run, parameters=parameters)
    assert optimizer().optimize(workflow, rows()).best_config == {"reader.agent.prompt": "ok"}
