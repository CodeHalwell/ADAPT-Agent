"""Identify the failing step, tune it, then diagnose the remaining failures."""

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


def build():
    settings = {"amount": "total", "limit": 400}

    def step(name, kind, alternative, run):
        parameter = Parameter(
            name,
            kind,
            candidates=[settings[name], alternative],
            getter=lambda: settings[name],
            setter=lambda value: settings.update({name: value}),
        )
        return OptimizableAgent.from_callable(run, parameters=[parameter])

    reader = step("amount", ParameterKind.TOOL, "due", lambda bill: bill[settings["amount"]])
    policy = step(
        "limit",
        ParameterKind.ROUTING,
        500,
        lambda amount: "hold" if amount > settings["limit"] else "pay",
    )
    return AgentWorkflow({"read": reader, "policy": policy}, trace=True).sequence("read", "policy")


def invoices(offset):
    amounts = [(710 + i, 210 + i) for i in range(6)]
    amounts += [(410 + i, 410 + i) for i in range(8)]
    amounts += [(90, 90), (680, 680)]
    return GoldenDataset(
        Example(
            {"total": total + offset, "due": due + offset},
            {"answer": "hold" if due + offset > 500 else "pay"},
            {"stages": {"read": due + offset}},
        )
        for total, due in amounts
    )


def main():
    harness = EvaluationHarness(field_match("answer"))
    search = ComponentOptimizer(
        harness,
        proposers=[CandidateProposer()],
        rounds=1,
        max_evals=2,
        repeats=1,
        allow_small_sample=False,
    )
    result = search.optimize(build(), invoices(0), val_dataset=invoices(20))
    print(f"Training baseline {result.baseline_score:.1%}")
    for trial in result.history:
        print(f"{trial.config} -> {trial.score:.1%}")
    if not result.verified:
        raise SystemExit("No verified improvement")
    with TemporaryDirectory() as folder:
        path = Path(folder) / "settings.json"
        result.to_config(path)
        fresh = build()
        fresh.apply(load_tuned_config(path, agent=fresh))
        test = invoices(40)
        before, after = (harness.evaluate(team, test) for team in (build(), fresh))
        print(f"Fresh replay on {len(test)} invoices, {before.score:.1%} -> {after.score:.1%}")


if __name__ == "__main__":
    main()
