"""Tune one supplier matcher in five different applications, then replay the winner."""

import argparse
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

from performance.experiment import run
from performance.suppliers import CATALOGUE, SupplierMatcher

from adapt_agent.optimization import AgentWorkflow, OptimizableAgent

SHAPES = ("single", "sequence", "fan_out", "group_chat", "graph")


def normalise(name: str) -> str:
    return " ".join(name.split()).title()


def exact(name: str) -> str | None:
    return normalise(name) if normalise(name) in CATALOGUE else None


def review(transcript: str) -> str:
    proposal = transcript.splitlines()[-1].removeprefix("matcher: ")
    return proposal if proposal in CATALOGUE else "review"


def build(shape: str) -> OptimizableAgent:
    matcher = SupplierMatcher().agent()
    if shape == "single":
        return matcher
    if shape == "sequence":
        flow = AgentWorkflow({"clean": normalise, "matcher": matcher})
        return flow.sequence("clean", "matcher")
    if shape == "fan_out":
        flow = AgentWorkflow({"exact": exact, "fuzzy": matcher})
        return flow.fan_out("exact", "fuzzy", join=lambda hits: hits["exact"] or hits["fuzzy"])
    if shape == "group_chat":
        team = AgentWorkflow(
            {"matcher": matcher, "reviewer": review},
            runners={"matcher": lambda chat: matcher.run(chat.removeprefix("user: "))},
        )
        return team.group_chat("matcher", "reviewer", max_turns=2)
    graph = AgentWorkflow({"clean": normalise, "matcher": matcher})
    return graph.graph(
        "clean",
        lambda node, name: "matcher" if node == "clean" and name not in CATALOGUE else None,
        max_steps=2,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shape", nargs="?", choices=(*SHAPES, "all"), default="all")
    parser.add_argument("--output", type=Path, help="Keep reports in a new directory")
    args = parser.parse_args()
    data = Path(__file__).with_name("performance") / "suppliers.jsonl"
    with TemporaryDirectory() as tmp:
        root = args.output or Path(tmp)
        if args.output:
            root.mkdir(parents=True, exist_ok=False)
        for shape in SHAPES if args.shape == "all" else (args.shape,):
            folder = root / shape
            folder.mkdir()
            print(f"\n{shape}")
            if not run(partial(build, shape), data, folder):
                raise SystemExit(f"No confirmed gain for {shape}")


if __name__ == "__main__":
    main()
