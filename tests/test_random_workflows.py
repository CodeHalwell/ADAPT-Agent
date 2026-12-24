"""Random workflows whose steps note what they do, against what the harness counts.

Whatever the shape of a workflow, and however its steps hand their results on, a
report must give the calls, turns, tokens and cost that there were, or say that
they are not known.
"""

from __future__ import annotations

import random
from collections import Counter
from types import SimpleNamespace

import pytest

from adapt_agent.optimization import AgentWorkflow, OptimizableAgent, evaluate_agent
from adapt_agent.optimization.metrics import Metric
from adapt_agent.optimization.trajectory import known_trajectory

TOKENS, COST = 10.0, 2.0


class Ledger:
    """What each run really did, in the order of the workflow rather than of the clock."""

    def __init__(self):
        self.runs = {}
        self.times = Counter()

    def enter(self, place, calls, *, priced=True, says=True):
        self.times[place] += 1
        at = (place, self.times[place])
        names = [f"{place}-{at[1]}-{k}" for k in range(calls)]
        self.runs[at] = (names if says else None, priced)
        return names, {"input_tokens": TOKENS, **({"cost_usd": COST} if priced else {})}

    def calls(self):
        listed = [names for _, (names, _) in sorted(self.runs.items())]
        return None if None in listed else [name for names in listed for name in names]

    def usage(self):
        priced = sum(priced for _, priced in self.runs.values())
        total = {"input_tokens": TOKENS * len(self.runs)}
        if priced:
            complete = priced == len(self.runs)
            total["cost_usd" if complete else "partial_cost_usd"] = COST * priced
        return total


# -- agents, by the form of their results -------------------------------------------


def reply(names, usage):
    calls = [{"name": name, "args": {}, "id": name} for name in names]
    return SimpleNamespace(type="ai", content="x", tool_calls=calls, usage_metadata=usage)


def question():
    return SimpleNamespace(type="human", content="q")


def messages(value):
    """Those in a state, or in the states that the branches of a fan-out returned."""
    if not isinstance(value, dict):
        return []
    if "messages" in value:
        return value["messages"]
    return [each for state in value.values() for each in messages(state)]


def lists_calls(names, usage, value):
    return {"output": "x", "tool_calls": [{"name": n} for n in names], "steps": 1, "usage": usage}


def copies_the_state(names, usage, value):
    return {"messages": [*(messages(value) or [question()]), reply(names, usage)]}


def appends_to_the_state(names, usage, value):
    state = value if isinstance(value, dict) and "messages" in value else {"messages": []}
    state["messages"].append(reply(names, usage))
    return state


class History(SimpleNamespace):
    def all_messages(self):
        return list(self.kept)


def continues_a_history(names, usage, value):
    parts = [
        SimpleNamespace(part_kind="tool-call", tool_name=name, args={}, tool_call_id=name)
        for name in names
    ]
    before = value.kept if isinstance(value, History) else []
    kept = [*before, SimpleNamespace(kind="response", parts=parts)]
    return History(output="x", usage=SimpleNamespace(**usage), kept=kept)


def reports_usage_alone(names, usage, value):
    return {"output": "x", "usage": usage}


AGENTS = [lists_calls, copies_the_state, appends_to_the_state, continues_a_history]

# -- functions, which run nothing -----------------------------------------------------


def passes_on(value):
    return value


def rewords(value):
    return {**value, "output": "y"} if isinstance(value, dict) else value


def takes_the_last_message(value):
    return messages(value)[-1] if messages(value) else value


def asks_on(value):
    example = [question(), SimpleNamespace(type="ai", content="an example")]
    return {"messages": [*(messages(value) or example), question()]}


def writes_text(value):
    return "text"


def picks_a_branch(value):
    return next(iter(value.values())) if isinstance(value, dict) and value else value


FUNCTIONS = [passes_on, rewords, takes_the_last_message, asks_on, writes_text]


class Builder:
    """A random workflow, its description, and the ledger that its agents write to."""

    def __init__(self, seed):
        self.random = random.Random(seed)
        self.ledger = Ledger()
        self.places = 0

    def place(self):
        self.places += 1
        return self.places

    def agent(self, place):
        form = self.random.choice([*AGENTS, *AGENTS, reports_usage_alone])
        says, priced = form is not reports_usage_alone, self.random.random() < 0.9
        calls = self.random.randint(0, 2) if says else 0

        def run(value):
            return form(*self.ledger.enter(place, calls, priced=priced, says=says), value)

        kind = self.random.choice(["plain", "declared", "behind a function"])
        if kind == "declared":
            return OptimizableAgent(run), form.__name__
        if kind == "behind a function":
            inner = AgentWorkflow({"inner": run}).sequence("inner")
            return lambda value: inner.run(value), f"calls({form.__name__})"
        return run, form.__name__

    def step(self, place, functions=FUNCTIONS):
        if self.random.random() < 0.6:
            return self.agent(place)
        function = self.random.choice(functions)
        return function, function.__name__

    def node(self, depth):
        kinds = ["step", "step", "step", "sequence", "fan_out", "graph"] if depth else ["step"]
        kind = self.random.choice(kinds)
        return self.step(self.place()) if kind == "step" else getattr(self, kind)(depth - 1)

    def sequence(self, depth):
        steps = {f"s{i}": self.node(depth) for i in range(self.random.randint(1, 4))}
        team = AgentWorkflow({name: step for name, (step, _) in steps.items()})
        return team.sequence(*steps), " > ".join(text for _, text in steps.values()).join("[]")

    def fan_out(self, depth):
        steps = {f"s{i}": self.node(depth) for i in range(self.random.randint(1, 3))}
        join, text = self.step(self.place(), [picks_a_branch])
        team = AgentWorkflow({**{name: step for name, (step, _) in steps.items()}, "join": join})
        target = team.fan_out(*steps, join=self.random.choice([join, "join"]))
        return target, f"{{{' | '.join(each for _, each in steps.values())} => {text}}}"

    def graph(self, depth):
        """The same few steps in turn, again and again."""
        place, turns = self.place(), self.random.randint(1, 5)
        steps = [self.step(place) for _ in range(self.random.randint(1, 3))]
        names = [f"s{i}" for i in range(len(steps))]
        gone = Counter()

        def route(node, output):
            gone["steps"] += 1
            if gone["steps"] % turns == 0:
                return None
            return names[(names.index(node) + 1) % len(names)]

        team = AgentWorkflow({name: step for name, (step, _) in zip(names, steps, strict=True)})
        target = team.graph("s0", route)
        return target, f"{turns} of ({' ; '.join(text for _, text in steps)})"


@pytest.mark.parametrize("seed", range(5))
def test_a_report_says_what_there_was(seed):
    told = []

    def read(output, expected):
        try:
            told.append(known_trajectory(output))
        except ValueError:  # it does not say which tools were called
            told.append(None)
        return 1.0

    ran = 0
    for number in range(100):
        builder = Builder(seed * 1000 + number)
        target, text = builder.sequence(2)
        report = evaluate_agent(
            target, [{"input": "q", "expected": "x"}], metrics=[Metric("m", read)]
        )
        assert report.results[0].error is None, text
        ledger = builder.ledger
        if not ledger.runs:
            told.clear()
            continue
        ran += 1
        trajectory = told.pop()
        assert (trajectory and trajectory.tool_names) == ledger.calls(), text
        assert trajectory is None or trajectory.steps == len(ledger.runs), text
        assert report.usage == ledger.usage(), text
    assert ran > 60
