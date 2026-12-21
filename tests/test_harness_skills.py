"""Skills: SKILL.md directories, the load_skill tool and the SKILL parameter."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest

from adapt_agent.core import GovernanceGate, ToolPolicy
from adapt_agent.exceptions import SkillError
from adapt_agent.harness import Agent, ScriptedProvider, tool
from adapt_agent.harness.skills import LOAD_SKILL, SKILLS_PROMPT, as_skills
from adapt_agent.harness.testing import tool_calls
from adapt_agent.optimization import OptimizableAgent
from adapt_agent.optimization.parameters import ParameterKind
from adapt_agent.skills import Skill, find_skills, get_skill


def write_skill(root: Path, name: str, description: str, body: str = "Do it well.") -> Path:
    directory = root / name
    directory.mkdir(parents=True)
    (directory / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: {description}\n---\n\n# {name}\n\n{body}\n",
        encoding="utf-8",
    )
    return directory


@pytest.fixture
def skills_dir(tmp_path: Path) -> Path:
    root = tmp_path / "skills"
    refunds = write_skill(
        root, "refunds", "How to refund an order. Use for any refund.", "Check the order first."
    )
    (refunds / "references").mkdir()
    (refunds / "references" / "policy.md").write_text("Refunds within 30 days.", encoding="utf-8")
    write_skill(root, "returns", "How to handle a return.")
    return root


@tool
def lookup(order_id: str) -> str:
    """Look an order up."""
    return "shipped"


def make_agent(script: Any, **kw: Any) -> tuple[Agent, ScriptedProvider]:
    model = ScriptedProvider(script)
    kw.setdefault("tools", [lookup])
    return Agent(model=model, **kw), model


# -- loading skills from disk ------------------------------------------------------


def test_a_skill_loads_from_its_directory(skills_dir: Path) -> None:
    skill = Skill.from_path(skills_dir / "refunds")
    assert skill.name == "refunds"
    assert skill.description == "How to refund an order. Use for any refund."
    assert skill.files == ("SKILL.md", "references/policy.md")
    assert skill.body == "# refunds\n\nCheck the order first."
    assert skill.read("references/policy.md") == "Refunds within 30 days."
    with pytest.raises(SkillError, match="no file"):
        skill.read("../returns/SKILL.md")


def test_hidden_files_and_linked_directories_are_left_out(skills_dir: Path) -> None:
    refunds = skills_dir / "refunds"
    (refunds / ".adapt-skill.json").write_text("{}", encoding="utf-8")
    (refunds / ".git").mkdir()
    (refunds / ".git" / "config").write_text("x", encoding="utf-8")
    elsewhere = skills_dir.parent / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "notes.md").write_text("n", encoding="utf-8")
    os.symlink(elsewhere, refunds / "linked", target_is_directory=True)
    os.symlink(refunds / "references" / "policy.md", refunds / "alias.md")  # stays inside
    assert Skill.from_path(refunds).files == ("SKILL.md", "alias.md", "references/policy.md")


def test_find_skills_takes_a_skill_or_a_directory_of_them(skills_dir: Path) -> None:
    assert [s.name for s in find_skills(skills_dir)] == ["refunds", "returns"]
    assert [s.name for s in find_skills(skills_dir / "returns")] == ["returns"]
    with pytest.raises(SkillError, match="holds no skills"):
        find_skills(skills_dir / "refunds" / "references")
    with pytest.raises(SkillError, match="not a directory"):
        find_skills(skills_dir / "missing")
    with pytest.raises(SkillError, match="no SKILL.md"):
        Skill.from_path(skills_dir)


def test_a_bundled_skill_still_reads_from_the_package() -> None:
    skill = get_skill("adapt-agent")
    assert skill.root is None
    assert skill.body.startswith("# ADAPT-Agent")


# -- the agent ---------------------------------------------------------------------


def test_skill_descriptions_go_into_the_system_prompt(skills_dir: Path) -> None:
    agent, model = make_agent(["ok"], system_prompt="Be brief.", skills=[skills_dir])
    agent.run("hi")
    (request,) = model.requests
    assert request.system == (
        "Be brief.\n\n"
        f"{SKILLS_PROMPT}\n\n"
        "- refunds: How to refund an order. Use for any refund.\n"
        "- returns: How to handle a return."
    )
    assert request.tool_names == ["lookup", LOAD_SKILL]
    load = request.tools[-1]
    assert load.input_schema["properties"]["name"]["enum"] == ["refunds", "returns"]


def test_load_skill_returns_the_instructions_and_names_the_files(skills_dir: Path) -> None:
    agent, model = make_agent(
        [
            tool_calls((LOAD_SKILL, {"name": "refunds"})),
            tool_calls((LOAD_SKILL, {"name": "refunds", "path": "references/policy.md"})),
            "done",
        ],
        skills=[skills_dir],
    )
    result = agent.run("refund 1042")
    first = model.requests[1].messages[-1].tool_results[0]
    assert first.content == (
        "# refunds\n\nCheck the order first.\n\n" "[Files in skill 'refunds': references/policy.md]"
    )
    second = model.requests[2].messages[-1].tool_results[0]
    assert second.content == "Refunds within 30 days."
    assert result.trajectory.tool_names == [LOAD_SKILL, LOAD_SKILL]


def test_load_skill_refuses_files_and_skills_it_does_not_have(skills_dir: Path) -> None:
    agent, model = make_agent(
        [
            tool_calls((LOAD_SKILL, {"name": "refunds", "path": "../returns/SKILL.md"})),
            tool_calls((LOAD_SKILL, {"name": "payroll"})),
            "done",
        ],
        skills=[skills_dir],
    )
    agent.run("hi")
    bad_path = model.requests[1].messages[-1].tool_results[0]
    assert bad_path.content == (
        "Skill 'refunds' has no file '../returns/SKILL.md'. "
        "Its files are: SKILL.md, references/policy.md"
    )
    bad_name = model.requests[2].messages[-1].tool_results[0]
    assert bad_name.is_error and "not run" in bad_name.content


def test_load_skill_goes_through_the_gate(skills_dir: Path) -> None:
    with pytest.warns(UserWarning, match="cannot read any skill"):
        agent, model = make_agent(
            [tool_calls((LOAD_SKILL, {"name": "refunds"})), "done"],
            skills=[skills_dir],
            gate=GovernanceGate(tool_policy=ToolPolicy(allow=["lookup"])),
        )
    result = agent.run("hi")
    (verdict,) = result.decisions
    assert verdict.tool_name == LOAD_SKILL and verdict.blocked
    assert "Check the order" not in str(model.requests[1].messages)


def test_an_allowed_skill_tool_raises_no_warning(skills_dir: Path, recwarn: Any) -> None:
    make_agent(
        ["ok"],
        skills=[skills_dir],
        gate=GovernanceGate(tool_policy=ToolPolicy(allow=["lookup", LOAD_SKILL])),
    )
    assert not [w for w in recwarn if issubclass(w.category, UserWarning)]


def test_without_skills_there_is_no_skill_tool_or_section() -> None:
    agent, model = make_agent(["ok"], system_prompt="Be brief.")
    agent.run("hi")
    assert model.requests[0].system == "Be brief."
    assert model.requests[0].tool_names == ["lookup"]


def test_skills_are_checked_when_the_agent_is_built(skills_dir: Path, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="two skills"):
        make_agent([], skills=[skills_dir, skills_dir / "refunds"])
    blank = write_skill(tmp_path / "other", "blank", '""')
    with pytest.raises(ValueError, match="no description"):
        make_agent([], skills=[blank])

    @tool(name=LOAD_SKILL)
    def mine(name: str) -> str:
        """Mine."""
        return name

    with pytest.raises(ValueError, match="skill tool"):
        make_agent([], tools=[mine], skills=[skills_dir])
    with pytest.raises(TypeError, match="paths"):
        as_skills([42])  # type: ignore[list-item]
    assert list(as_skills(str(skills_dir / "returns"))) == ["returns"]


def test_a_skill_object_works_as_well_as_a_path() -> None:
    agent, model = make_agent(["ok"], skills=[get_skill("adapt-agent")])
    agent.run("hi")
    assert "- adapt-agent: Evaluate, guard, and optimize" in (model.requests[0].system or "")


# -- parameters ----------------------------------------------------------------------


def test_skills_are_parameters(skills_dir: Path) -> None:
    agent, model = make_agent(["ok", "ok"], name="support", skills=[skills_dir])
    params = {p.name: p for p in agent.parameters()}
    chosen = params["support.skills"]
    assert chosen.kind is ParameterKind.SKILL
    assert chosen.candidates == [["refunds", "returns"], ["returns"], ["refunds"]]
    described = params["support.skill.refunds.description"]
    assert described.kind is ParameterKind.PROMPT

    chosen.write(["returns"])
    described.write("Refund policy and steps.")
    agent.run("hi")
    sent = model.requests[0]
    assert "- refunds" not in (sent.system or "")
    assert sent.tools[-1].input_schema["properties"]["name"]["enum"] == ["returns"]

    chosen.write(["refunds"])
    agent.run("hi")
    assert "- refunds: Refund policy and steps." in (model.requests[1].system or "")
    with pytest.raises(Exception, match="only choose among"):
        chosen.write(["payroll"])
    with pytest.raises(Exception, match="non-empty"):
        described.write("  ")


def test_dropping_every_skill_drops_the_tool(skills_dir: Path) -> None:
    agent, model = make_agent(["ok"], skills=[skills_dir])
    agent.skills = []
    agent.run("hi")
    assert model.requests[0].tool_names == ["lookup"]
    assert "Skills" not in (model.requests[0].system or "")


def test_the_optimizer_sees_the_skill_parameters(skills_dir: Path) -> None:
    agent, _ = make_agent([], name="support", skills=[skills_dir])
    target = OptimizableAgent.from_agent(agent, component_name="support")
    names = {p.name for p in target.parameters}
    assert {"support.skills", "support.skill.returns.description"} <= names
    snapshot = target.snapshot()
    target.apply({"support.skills": ["refunds"]})
    assert [s.name for s in agent.skills] == ["refunds"]
    target.restore(snapshot)
    assert [s.name for s in agent.skills] == ["refunds", "returns"]


def test_a_single_skill_has_no_subsets_to_search(skills_dir: Path) -> None:
    agent, _ = make_agent([], skills=[skills_dir / "refunds"])
    (chosen,) = [p for p in agent.parameters() if p.name == "agent.skills"]
    assert chosen.candidates is None
