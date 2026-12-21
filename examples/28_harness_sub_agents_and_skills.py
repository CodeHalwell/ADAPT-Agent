"""A lead agent with specialists to ask and house rules to follow.

A lab lead answers a question about replacing a solvent, using two features
that keep one agent's prompt short:

1. **Sub-agents.** ``agent.as_tool()`` turns an agent into a tool another agent
   can call. Each specialist has its own prompt, tools and gate, and its tokens
   count against the lead's budget. These two only look things up, so they are
   marked ``parallel_safe`` and run at the same time.
2. **Skills.** A skill is a folder with a ``SKILL.md``, the format Claude Code
   reads. Only its name and description go into the system prompt. The model
   calls ``load_skill`` when it needs the rest.

``ScriptedProvider`` plays each model, so the example needs no key, and the
skill is written to a temporary folder. The harness is experimental: its API
may change before it is declared stable.
"""

import dataclasses
import tempfile
import threading
from pathlib import Path

from adapt_agent.core import GovernanceGate, ToolPolicy
from adapt_agent.harness import Agent, AgentTool, Budget, ScriptedProvider, tool
from adapt_agent.harness.testing import reply, tool_calls

SKILL = """\
---
name: solvent-changes
description: Use before recommending that a method changes solvent.
---

Give the boiling point and the hazard class of both solvents.
A change needs a trial at small scale first.
"""

BOILING_POINT_C = {"dichloromethane": 40, "ethyl acetate": 77}
HAZARD = {
    "dichloromethane": "suspected carcinogen",
    "ethyl acetate": "highly flammable",
}

both_running = threading.Barrier(2, timeout=30)


@tool
def boiling_points(solvents: list[str]) -> dict:
    """Boiling points in degrees Celsius."""
    both_running.wait()
    return {name: BOILING_POINT_C[name] for name in solvents}


@tool
def hazards(solvents: list[str]) -> dict:
    """The main hazard of each solvent."""
    both_running.wait()
    return {name: HAZARD[name] for name in solvents}


def specialist(name: str, lookup, answer: str) -> AgentTool:
    """An agent with one lookup tool, offered as a tool of its own."""
    agent = Agent(
        name=name,
        model=ScriptedProvider(
            [
                tool_calls((lookup.name, {"solvents": list(HAZARD)}), usage=(200, 20)),
                reply(answer, usage=(260, 20)),
            ]
        ),
        system_prompt=f"Answer questions on {name}, in one line.",
        tools=[lookup],
        gate=GovernanceGate(tool_policy=ToolPolicy(allow=[lookup.name]), agent_id=name),
    )
    as_tool = agent.as_tool(description=f"Answers questions on {name}.")
    return dataclasses.replace(as_tool, parallel_safe=True)


def lab_lead(skills: Path) -> Agent:
    question = {"input": "Compare dichloromethane and ethyl acetate."}
    return Agent(
        name="lead",
        model=ScriptedProvider(
            [
                tool_calls(("load_skill", {"name": "solvent-changes"}), usage=(300, 15)),
                tool_calls(("properties", question), ("safety", question), usage=(380, 40)),
                reply(
                    "Ethyl acetate looks suitable. It boils at 77 C, not 40 C, and is highly "
                    "flammable rather than a suspected carcinogen. Run a small trial first.",
                    usage=(460, 45),
                ),
            ]
        ),
        system_prompt="You advise a chemistry lab.",
        tools=[
            specialist("properties", boiling_points, "They boil at 40 C and 77 C."),
            specialist("safety", hazards, "Suspected carcinogen; highly flammable."),
        ],
        skills=[skills],
        budget=Budget(tokens=10_000),
    )


def main() -> None:
    with tempfile.TemporaryDirectory() as folder:
        skill = Path(folder) / "solvent-changes"
        skill.mkdir()
        (skill / "SKILL.md").write_text(SKILL, encoding="utf-8")
        lead = lab_lead(Path(folder))
        result = lead.run("Can we replace dichloromethane with ethyl acetate for extractions?")

    first, second, third = lead.provider.requests
    print("== 1. A skill, loaded when it is needed ==")
    print(f"in the system prompt: {first.system.splitlines()[-1]}")
    print(f"the instructions, once loaded: {'small scale' in str(second.messages[-1])}")

    print("\n== 2. Two specialists at once ==")
    for answer in third.messages[-1].tool_results:
        print(f"  {answer.content}")
    print(f"answer: {result.output}")

    print("\n== 3. One bill ==")
    print(f"{result.usage.calls} model calls, {result.usage.total_tokens:,} tokens in all")


if __name__ == "__main__":
    main()
