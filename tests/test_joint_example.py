from importlib import import_module

from adapt_agent.optimization import EvaluationHarness, field_match

example = import_module("examples.19_joint_optimisation")


def test_only_the_joint_date_change_improves_the_handoff():
    harness = EvaluationHarness(field_match("answer"))
    ordinary = example.search(harness, 0)
    assert ordinary.baseline_score == ordinary.best_score == 0.1
    assert not ordinary.verified and not ordinary.best_config
    assert [trial.score for trial in ordinary.history] == [0, 0]

    joint = example.search(harness, 1)
    first, second, pair = joint.history
    assert first.config == {"booking.format": example.ISO}
    assert second.config == {"reminder.format": example.ISO}
    assert not first.accepted and not second.accepted
    assert pair.accepted and joint.verified
    assert pair.config == joint.best_config == first.config | second.config
    assert joint.best_score == joint.validation_score == 1


def test_example_reloads_the_winning_pair_on_fresh_bookings(capsys):
    example.main()
    output = capsys.readouterr().out
    assert "Single changes only, best training score 10.0%" in output
    assert "Validation 10.0% -> 100.0%" in output
    assert "Fresh replay on 10 bookings, 10.0% -> 100.0%" in output
