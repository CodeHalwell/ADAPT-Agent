"""Tune a live prompt or routing policy and replay both arms."""

import json
from dataclasses import dataclass, field
from functools import partial
from time import perf_counter

from adapt_agent.optimization import (
    Example,
    GoldenDataset,
    GridSearchOptimizer,
    OptimizableAgent,
    Parameter,
    ParameterKind,
    RetryPolicy,
    exact_match,
    load_tuned_config,
)
from examples.performance.experiment import CompleteRuns

from .adapters import build
from .bindings import prompt_parameters

SPLITS = ("train", "validation", "test", "challenge")
ARMS = ("baseline", "challenger")


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def select_cases(rows, mode):
    groups = {split: [] for split in SPLITS}
    seen = set()
    for row in rows:
        key = " ".join(row["input"].casefold().split())
        if not key or key in seen or not row["expected"].strip():
            raise ValueError(f"Repeated or empty case at {row['input']!r}")
        seen.add(key)
        groups[row["split"]].append(row)
    if not all(groups.values()):
        raise ValueError("Every task needs train, validation, test and challenge cases")
    size = 2 if mode == "pilot" else None
    return [row for group in groups.values() for row in group[:size]]


@dataclass
class Trace:
    task: object
    model: object
    calls: list = field(default_factory=list)
    tools: list = field(default_factory=list)
    constrained: bool = False

    def __getattr__(self, name):
        return getattr(self.task, name)

    def __call__(self, role, system, user):
        if self.constrained and role == self.task.focus:
            user = self.task.candidate.format(q=user)
            reply = self.model(system, user, choices=self.task.choices)
        else:
            reply = self.model(system, user)
        self.calls.append(dict(role=role, system=system, user=user, **reply))
        return reply["output"]

    def tool(self, name, question):
        answer = self.task.tool(name, question)
        self.tools.append({"name": name, "output": answer})
        return answer

    def run(self, target, case, arm):
        self.calls, self.tools = [], []
        start = perf_counter()
        output = target.run(case["input"])
        elapsed = round(1000 * (perf_counter() - start), 3)
        focus = self.task.focus
        prompt_changed = arm == "challenger" and not self.task.choices
        instruction = self.task.candidate if prompt_changed else self.task.prompts[focus]
        prompts = self.task.prompts | {focus: instruction}
        if [c["system"] for c in self.calls if c["role"] == focus] != [instruction]:
            raise ValueError(f"Expected one {arm} invocation of {focus}")
        if any(c["system"] != prompts[c["role"]] for c in self.calls):
            raise ValueError("A non-target instruction changed")
        if self.task.choices and self.constrained != (arm == "challenger"):
            raise ValueError("Unexpected routing policy")
        return dict(
            case,
            arm=arm,
            output=output,
            correct=output == case["expected"],
            latency_ms=elapsed,
            calls=self.calls,
            tools=self.tools,
        )

    def parameter(self, native):
        if self.task.choices:
            return Parameter(
                "router.constrained",
                ParameterKind.ROUTING,
                candidates=[False, True],
                getter=lambda: self.constrained,
                setter=lambda value: setattr(self, "constrained", value),
                component=self.task.focus,
            )
        focus = prompt_parameters(native, self.task)[self.task.focus]
        base = self.task.prompts[self.task.focus]
        if self.task.candidate == base:
            raise ValueError("Expected a fresh live prompt and a distinct challenger")
        focus.candidates = [base, self.task.candidate]
        return focus


class Experiment:
    def __init__(self, framework, model, task, cases, folder):
        self.build = partial(build, framework)
        self.model = model
        self.task = task
        self.cases = {row["input"]: row for row in cases}
        self.folder = folder
        self.rows = {}
        self.harness = CompleteRuns(
            exact_match(normalize=False),
            retry=RetryPolicy(attempts=1),
            max_results=len(cases),
            concurrency=1,
        )

    def target(self):
        trace = Trace(self.task, self.model)
        native = self.build(trace, trace)
        focus = trace.parameter(native)
        base = focus.read()

        def run(question):
            arm = "baseline" if focus.read() == base else "challenger"
            key = (arm, question)
            if key in self.rows:
                raise ValueError(f"Repeated measurement for {key}")
            row = trace.run(native, self.cases[question], arm)
            with (self.folder / "rows.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            self.rows[key] = row
            return row["output"]

        return OptimizableAgent.from_callable(run, parameters=[focus], name=self.task.shape)

    def dataset(self, split):
        return GoldenDataset(
            Example(question, row["expected"])
            for question, row in self.cases.items()
            if row["split"] == split
        )

    def search(self):
        target = self.target()
        (parameter,) = target.parameters
        optimiser = GridSearchOptimizer(
            self.harness, repeats=1, max_evals=1, allow_small_sample=False, seed=7
        )
        result = optimiser.optimize(
            target, self.dataset("train"), val_dataset=self.dataset("validation")
        )
        if len(result.history) != 1 or result.history[0].error:
            raise ValueError("Optimisation did not evaluate the designated challenger cleanly")
        save(self.folder / "search.json", dict(result.to_dict(), trial=result.history[0].to_dict()))
        config = {parameter.name: parameter.candidates[-1]}
        return self.replay(result, config)

    def replay(self, result, config):
        path = self.folder / "challenger.json"
        if result.verified:
            result.to_config(path)
        else:
            save(path, config)
        replay = self.target()
        loaded = load_tuned_config(path, agent=replay)
        if loaded != config or loaded.check_baseline(replay):
            raise ValueError("Challenger did not round-trip against a fresh baseline")
        replay.apply(loaded)
        return result.verified, replay

    def measure(self):
        verified, challenger = self.search()
        validation = self.dataset("validation")
        if not any(("challenger", row.inputs) in self.rows for row in validation):
            self.harness.evaluate(challenger, validation)
        baseline = self.target()
        for split in ("test", "challenge"):
            for index, row in enumerate(self.dataset(split)):
                pair = (baseline, challenger) if index % 2 == 0 else (challenger, baseline)
                for target in pair:
                    self.harness.evaluate(target, GoldenDataset([row]))
        expected = {(arm, question) for arm in ARMS for question in self.cases}
        if self.rows.keys() != expected:
            raise ValueError("Missing paired measurements")
        return verified, list(self.rows.values())
