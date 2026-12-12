"""Find the next component to tune, then replay the selected configuration."""

import json
from dataclasses import replace
from time import perf_counter

from adapt_agent.optimization import (
    CandidateProposer,
    ComponentOptimizer,
    Example,
    GoldenDataset,
    OptimizableAgent,
    Parameter,
    ParameterKind,
    RetryPolicy,
    field_match,
)
from examples.performance.experiment import CompleteRuns

from .bindings import prompt_parameters
from .experiment import Experiment, Trace, save
from .tasks import BRANCHES, HERE, TASKS, read_rows, routing_study

ALTERNATIVES = {
    "verify": "Read the last extract line. If the number exceeds 500 output hold, otherwise pay. Output only hold or pay.",
    "critic": "Compare the weekday after researcher with the claim. Respond only same, different or missing.",
    "editor": "Translate the final critic label into a verdict. same -> supported, different -> contradicted, missing -> unknown. Return only that verdict.",
    "currency": "Return the three-letter ISO code for the settlement currency. Ignore comparison prices. One lowercase code only.",
    "refunds": "Approve only if unopened AND received no more than 30 days ago. Otherwise decline. Return approve or decline only.",
    "shipping": "Replace only if still missing AND overdue by 5 or more days. Otherwise wait. Reply replace or wait only.",
}
ROUTING = (
    "Which service can resolve the customer's CURRENT request? Ignore the background. "
    "Choose accounts for site access or sign-in and orders for purchase or delivery progress.\n"
    "<request>{q}</request>\nReturn just the tool name."
)


def component_graph(*, joint=False):
    old, previous = routing_study()
    train = [dict(r, split="train") for r in previous if r["split"] in ("train", "challenge")]
    filename = "routing_joint.jsonl" if joint else "routing_components.jsonl"
    fresh = read_rows(HERE / "data" / filename)
    records = {
        row["input"].partition(".")[0]: tuple(row["records"][role] for role in BRANCHES["graph"])
        for row in fresh
    }
    return replace(TASKS["graph"], records=old.records | records), train + fresh


def alternatives(task):
    prompts = {
        role: task.candidate if role == task.focus else ALTERNATIVES[role] for role in task.prompts
    }
    return {
        "prompts": prompts,
        "choices": BRANCHES.get(task.shape),
        "routing": ROUTING if task.shape == "graph" else None,
    }


def component_bound(datasets, *, joint=False):
    total = 0
    for name, cases in datasets.items():
        roles = len(TASKS[name].prompts)
        trials = roles + int(name in BRANCHES) + int(name == "graph")
        train = sum(row["split"] == "train" for row in cases)
        runs = (trials + 1) * train + 2 * (len(cases) - train)
        if joint:
            runs += (trials + 1) * train + len(cases) - train
        total += runs * (2 if name == "hierarchy" else roles)
    return total


class ComponentTrace(Trace):
    clarify = False

    def __call__(self, role, system, user):
        if role == self.task.focus and self.clarify:
            user = ROUTING.format(q=user)
        if role == self.task.focus and self.constrained:
            reply = self.model(system, user, choices=BRANCHES[self.task.shape])
        else:
            reply = self.model(system, user)
        self.calls.append(dict(role=role, system=system, user=user, **reply))
        return reply["output"]

    def switch(self, name, kind, field):
        role = self.task.focus
        return Parameter(
            f"{role}.{name}",
            kind,
            candidates=[False, True],
            component=role,
            getter=lambda: getattr(self, field),
            setter=lambda value: setattr(self, field, value),
        )

    def parameters(self, native):
        changes = alternatives(self.task)["prompts"]
        parameters = []
        if self.shape in BRANCHES:
            kind = ParameterKind.TOOL if self.shape == "graph" else ParameterKind.ROUTING
            parameters.append(self.switch("restrict_choices", kind, "constrained"))
        if self.shape == "graph":
            parameters.append(self.switch("clarify_request", ParameterKind.ROUTING, "clarify"))
        for role, bound in prompt_parameters(native, self.task).items():
            parameters.append(
                replace(
                    bound,
                    name=f"{role}.prompt",
                    component=role,
                    candidates=[bound.read(), changes[role]],
                )
            )
        return parameters

    def run(self, native, question, config):
        self.calls, self.tools = [], []
        start = perf_counter()
        output = native.run(question)
        elapsed = round(1000 * (perf_counter() - start), 3)
        stages = {call["role"]: call["output"] for call in self.calls}
        if any(c["system"] != config[c["role"] + ".prompt"] for c in self.calls):
            raise ValueError("A live instruction differed from its recorded setting")
        if not stages or len(stages) != len(self.calls):
            raise ValueError("Missing or repeated model invocation")
        return {
            "output": output,
            "latency_ms": elapsed,
            "calls": self.calls,
            "tools": self.tools,
            "stages": stages,
            "final_component": self.calls[-1]["role"] if self.shape != "fan_out" else None,
        }


class ComponentExperiment(Experiment):
    max_pair_trials = 0

    def __init__(self, framework, model, task, cases, folder):
        super().__init__(framework, model, task, cases, folder)
        self.harness = CompleteRuns(
            field_match("answer", normalize=False),
            retry=RetryPolicy(attempts=1),
            max_results=len(cases),
            concurrency=1,
        )
        self.measurements = {}
        self.shared = {}

    def dataset(self, split):
        return GoldenDataset(
            Example(q, {"answer": r["expected"]}, {"stages": r.get("stages", {})})
            for q, r in self.cases.items()
            if r["split"] == split
        )

    def target(self):
        trace = ComponentTrace(self.task, self.model)
        native = self.build(trace, trace)
        params = trace.parameters(native)

        def run(question):
            config = {p.name: p.read() for p in params}
            key = (question, json.dumps(config, sort_keys=True))
            if key in self.measurements:
                raise ValueError("Unexpected repeated trial")
            measured = self.shared.get(key)
            if measured is None:
                measured = trace.run(native, question, config)
            self.measurements[key] = measured
            with (self.folder / "trials.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(
                        {
                            "input": question,
                            "config": config,
                            "reused": key in self.shared,
                            **measured,
                        }
                    )
                    + "\n"
                )
            return {
                "answer": measured["output"],
                "stages": measured["stages"],
                "final_component": measured["final_component"],
            }

        return OptimizableAgent.from_callable(run, parameters=params, name=self.task.shape)

    def search(self):
        target = self.target()
        optimiser = ComponentOptimizer(
            self.harness,
            repeats=1,
            rounds=1,
            max_evals=len(target.parameters) + self.max_pair_trials,
            max_pair_trials=self.max_pair_trials,
            proposers=[CandidateProposer()],
            allow_small_sample=False,
            seed=7,
        )
        result = optimiser.optimize(
            target, self.dataset("train"), val_dataset=self.dataset("validation")
        )
        if not result.history or any(t.error or not t.complete for t in result.history):
            raise ValueError("Component search did not complete cleanly")
        save(
            self.folder / "search.json",
            dict(result.to_dict(), trials=[t.to_dict() for t in result.history]),
        )
        config = (
            result.best_config
            or result.rejected_config
            or max(result.history, key=lambda t: t.score).config
        )
        return self.replay(result, config)

    def measure(self):
        verified, challenger = self.search()
        arms = [("baseline", self.target()), ("challenger", challenger)]
        rows = []
        with (self.folder / "rows.jsonl").open("x", encoding="utf-8") as handle:
            for index, (question, case) in enumerate(self.cases.items()):
                for arm, agent in (reversed(arms) if index % 2 else arms):
                    key = (question, json.dumps(agent.snapshot(), sort_keys=True))
                    if key not in self.measurements:
                        agent.run(question)
                    measurement = self.measurements[key]
                    result = {
                        k: v
                        for k, v in measurement.items()
                        if k not in ("stages", "final_component")
                    }
                    row = dict(
                        case, **result, arm=arm, correct=result["output"] == case["expected"]
                    )
                    rows.append(row)
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        return verified, rows
