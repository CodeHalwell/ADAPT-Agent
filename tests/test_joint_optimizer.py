"""Bounded joint search on workflows where one change alone cannot help."""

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


def rows(size=8, start=0):
    return GoldenDataset(Example(i, {"answer": "ok"}) for i in range(start, start + size))


def search(max_evals=3, rounds=1, **options):
    return ComponentOptimizer(
        EvaluationHarness(field_match("answer")),
        proposers=[CandidateProposer()],
        repeats=1,
        allow_small_sample=False,
        rounds=rounds,
        max_evals=max_evals,
        **options,
    )


def target(state, succeeds, choices=None):
    def knob(name):
        return Parameter(
            name,
            ParameterKind.TOOL if name.endswith(".tools") else ParameterKind.ROUTING,
            component=name.partition(".")[0],
            candidates=(choices or {}).get(name, [True]),
            getter=lambda: state[name],
            setter=lambda value: state.update({name: value}),
        )

    def run(i):
        return {"answer": "ok" if succeeds(i) else "miss"}

    return OptimizableAgent.from_callable(run, parameters=[knob(name) for name in state])


def test_only_opted_in_search_can_combine_two_rejected_changes():
    state = {"read.enabled": False, "write.enabled": False}
    agent = target(state, lambda i: all(state.values()))
    ordinary = search().optimize(agent, rows())
    assert ordinary.n_evals == 2 and ordinary.best_config == {}
    assert state == ordinary.baseline_config

    result = search(max_pair_trials=1).optimize(agent, rows())
    assert [t.score for t in result.history] == [0, 0, 1]
    assert [t.accepted for t in result.history] == [False, False, True]
    assert result.significant and result.best_config == state == {
        "read.enabled": True,
        "write.enabled": True,
    }


def test_validation_veto_rolls_back_both_parameters():
    state = {"read.enabled": False, "write.enabled": False}
    agent = target(state, lambda i: i < 100 and all(state.values()))
    result = search(max_pair_trials=1).optimize(agent, rows(), val_dataset=rows(start=100))
    assert result.history[-1].accepted and result.validation_rejected
    assert result.rejected_config == {"read.enabled": True, "write.enabled": True}
    assert result.best_config == {} and state == result.baseline_config


def test_same_component_pair_deduplicates_unhashable_tool_choices():
    state = {"desk.tools": [], "desk.enabled": False}
    choices = {"desk.tools": [[], ["orders"], ["orders"]], "desk.enabled": [True, True]}
    agent = target(state, lambda i: all(state.values()), choices)
    result = search(max_evals=8, max_pair_trials=3).optimize(agent, rows())
    assert result.n_evals == 3
    assert result.best_config == state == {"desk.tools": ["orders"], "desk.enabled": True}


def test_tight_budget_gives_two_roles_a_single_before_spending_the_pair_slot():
    state = {"desk.tools": [], "desk.audit": False, "writer.enabled": False}
    choices = {"desk.tools": [["orders"], ["accounts"]]}
    agent = target(
        state, lambda i: state["desk.tools"] == ["orders"] and state["writer.enabled"], choices
    )
    result = search(max_pair_trials=20).optimize(agent, rows())
    assert [t.config for t in result.history[:2]] == [
        {"desk.tools": ["orders"]},
        {"writer.enabled": True},
    ]
    assert result.n_evals == 3
    assert result.best_config == {"desk.tools": ["orders"], "writer.enabled": True}


def test_no_gain_never_spends_more_than_the_pair_limit():
    state = dict.fromkeys(("a.enabled", "b.enabled", "c.enabled"), False)
    agent = target(state, lambda i: all(state.values()))
    result = search(max_evals=10, max_pair_trials=1).optimize(agent, rows())
    assert sorted(len(t.config) for t in result.history) == [1, 1, 1, 2]
    assert result.best_config == {} and state == result.baseline_config


@pytest.mark.parametrize("max_evals,call_cap", [(2, None), (3, 25)])
def test_pair_respects_trial_and_agent_call_limits(max_evals, call_cap):
    state = {"read.enabled": False, "write.enabled": False}
    calls = []

    def succeeds(i):
        calls.append(i)
        return all(state.values())

    agent = target(state, succeeds)
    result = search(max_evals, max_pair_trials=1, max_agent_calls=call_cap).optimize(agent, rows())
    assert len(calls) == (call_cap or 24)
    assert result.n_evals == 2 and state == result.baseline_config
    if call_cap:
        assert "max_agent_calls" in result.budget_exhausted


@pytest.mark.parametrize("helps", [True, False])
def test_pair_builds_on_the_current_winner_and_rejection_restores_it(helps):
    state = dict.fromkeys(("a.enabled", "b.enabled", "c.enabled"), False)

    def succeeds(i):
        return state["a.enabled"] and (i < 6 or (helps and all(state.values())))

    result = search(4, max_pair_trials=1).optimize(target(state, succeeds), rows(12))
    first, second, third, pair = result.history
    assert first.accepted and not second.accepted and not third.accepted
    assert pair.config == dict.fromkeys(state, True)
    assert pair.accepted is helps
    assert result.best_config == (pair.config if helps else first.config)
    assert state == {"a.enabled": True, "b.enabled": helps, "c.enabled": helps}


def test_accepted_pair_unlocks_a_later_single_trial():
    state = dict.fromkeys(("a.enabled", "b.enabled", "c.enabled"), False)

    def succeeds(i):
        return state["a.enabled"] and state["b.enabled"] and (i < 6 or state["c.enabled"])

    result = search(5, rounds=2, max_pair_trials=1).optimize(target(state, succeeds), rows(12))
    accepted = [trial for trial in result.history if trial.accepted]
    assert [trial.score for trial in accepted] == [0.5, 1]
    assert result.best_config == state == dict.fromkeys(state, True)


@pytest.mark.parametrize("bad_limit", [-1, 1.0, True, False])
def test_pair_budget_must_be_a_nonnegative_integer(bad_limit):
    with pytest.raises(ValueError, match="max_pair_trials"):
        search(max_pair_trials=bad_limit)


def test_large_pair_limit_does_not_starve_a_third_component():
    state = dict.fromkeys(("a.enabled", "b.enabled", "c.enabled"), False)
    agent = target(state, lambda _: state["b.enabled"] and state["c.enabled"])
    result = search(6, max_pair_trials=10).optimize(agent, rows())
    assert result.n_evals == 6
    assert result.best_config == {"b.enabled": True, "c.enabled": True}


def test_pair_can_revisit_an_earlier_rejected_change_on_top_of_a_later_winner():
    state = dict.fromkeys(("left.enabled", "right.enabled"), False)
    agent = target(state, lambda i: state["right.enabled"] and (i < 6 or state["left.enabled"]))
    result = search(3, max_pair_trials=1).optimize(agent, rows(12))
    assert [trial.score for trial in result.history] == [0, 0.5, 1]
    assert result.best_config == {"left.enabled": True, "right.enabled": True}
