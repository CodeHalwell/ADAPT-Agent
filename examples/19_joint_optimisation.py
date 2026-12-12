"""Switch both sides of a booking handoff to ISO dates and replay the saved settings."""

from datetime import date, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from adapt_agent.optimization import (
    AgentWorkflow,
    CandidateProposer,
    ComponentOptimizer,
    EvaluationHarness,
    Example,
    GoldenDataset,
    OptimizableAgent,
    Parameter,
    ParameterKind,
    field_match,
    load_tuned_config,
)

ISO = "%Y-%m-%d"


def build():
    formats = {"booking": "%d/%m/%Y", "reminder": "%m/%d/%Y"}

    def agent(name, run):
        parameter = Parameter(
            "format",
            ParameterKind.ROUTING,
            candidates=[formats[name], ISO],
            getter=lambda: formats[name],
            setter=lambda value: formats.update({name: value}),
        )
        return OptimizableAgent.from_callable(run, parameters=[parameter])

    def book(visit):
        return date.fromisoformat(visit).strftime(formats["booking"])

    def remind(message):
        try:
            visit = datetime.strptime(message, formats["reminder"]).date()
        except ValueError:
            return "manual review"
        return (visit - timedelta(days=1)).isoformat()

    team = {"booking": agent("booking", book), "reminder": agent("reminder", remind)}
    return AgentWorkflow(team, trace=True).sequence("booking", "reminder")


def appointments(year):
    visits = (date(year, 4, day) for day in range(1, 11))
    return GoldenDataset(
        Example(
            visit.isoformat(),
            {"answer": (visit - timedelta(days=1)).isoformat()},
            {"stages": {"booking": visit.isoformat()}},
        )
        for visit in visits
    )


def search(harness, pairs):
    optimiser = ComponentOptimizer(
        harness,
        max_pair_trials=pairs,
        rounds=1,
        max_evals=3,
        proposers=[CandidateProposer()],
        repeats=1,
        allow_small_sample=False,
    )
    return optimiser.optimize(build(), appointments(2027), val_dataset=appointments(2028))


def main():
    harness = EvaluationHarness(field_match("answer"))
    ordinary = search(harness, 0)
    print(f"Single changes only, best training score {ordinary.best_score:.1%}")
    joint = search(harness, 1)
    for trial in joint.history:
        print(f"{trial.config} -> {trial.score:.1%}")
    if not joint.verified:
        raise SystemExit("No verified improvement")
    print(f"Validation {joint.validation_baseline_score:.1%} -> {joint.validation_score:.1%}")
    with TemporaryDirectory() as folder:
        path = Path(folder) / "settings.json"
        joint.to_config(path)
        fresh = build()
        fresh.apply(load_tuned_config(path, agent=fresh))
        test = appointments(2029)
        before, after = (harness.evaluate(team, test) for team in (build(), fresh))
        print(f"Fresh replay on {len(test)} bookings, {before.score:.1%} -> {after.score:.1%}")


if __name__ == "__main__":
    main()
