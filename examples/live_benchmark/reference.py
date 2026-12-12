"""Check whether a graph challenger beats the previous constrained selector."""

from dataclasses import replace

from .experiment import Experiment
from .results import compare_split
from .tasks import routing_study


def previous_router(framework, model, graph, cases, folder):
    old, _ = routing_study()
    task = replace(old, records=graph.records)
    holdout = [row for row in cases if row["split"] != "train"]
    folder.mkdir()
    reference = Experiment(framework, model, task, holdout, folder)
    agent = reference.target()
    agent.apply({"router.constrained": True})
    for row in holdout:
        agent.run(row["input"])
    return list(reference.rows.values())


def check_reference(result, measurements, previous, prices=None, *, name="previous router"):
    rows = [dict(r, arm="baseline") for r in previous]
    rows.extend(r for r in measurements if r["arm"] == "challenger")
    scores = {}
    for split in ("validation", "test", "challenge"):
        comparison = compare_split([row for row in rows if row["split"] == split], prices)
        scores[split] = comparison
        paired = comparison["paired"]
        if paired["n_worse"]:
            result["reasons"].append(f"regression against {name} on {split}")
        if split != "challenge" and not paired["significant"]:
            result["reasons"].append(f"no significant gain against {name} on {split}")
    result[name.replace(" ", "_")] = scores
    if result["reasons"]:
        result["decision"] = "keep"
