"""Skills: instructions the model reads when a task calls for them.

A skill is a directory holding a ``SKILL.md`` -- YAML frontmatter with a
``name`` and a ``description``, then the instructions -- and any files the
instructions refer to (the format Claude Code and other agents read; see
:mod:`adapt_agent.skills`). Give an agent skills::

    agent = Agent(model=..., skills=["./skills/refunds", "./.claude/skills"])

and three things happen:

* each skill's name and description go into the system prompt, so the model
  knows what it can load;
* the agent gets a ``load_skill`` tool. The model calls it with a skill's name
  to read its instructions, and with ``path=`` to read one of its files;
* ``<name>.skills`` (which skills the agent has) and
  ``<name>.skill.<skill>.description`` become parameters an optimiser can
  tune, like the agent's tools and their descriptions.

**``load_skill`` is a tool like any other.** The gate checks each call and
screens what it returns, so a skill's instructions reach the model only after
the same result check as any tool's output. A gate whose tool policy has an
allow list must list ``load_skill``; the agent warns when it does not.

A skill hands over only its own files: the files are listed when the skill
is loaded, hidden files and links leading outside its directory are left
out, and ``path=`` must name one of them.
"""

from __future__ import annotations

import os
from collections.abc import Collection, Iterable, Sequence
from pathlib import Path
from typing import Any

from adapt_agent.harness.sources import Source
from adapt_agent.harness.tools import Tool
from adapt_agent.skills import SKILL_FILE, Skill, find_skills

#: The name of the tool that reads a skill.
LOAD_SKILL = "load_skill"

#: Opens the skills section of the system prompt.
SKILLS_PROMPT = (
    "## Skills\n\n"
    "These skills hold instructions for particular kinds of task. When a task matches a "
    f"skill's description, call `{LOAD_SKILL}` with the skill's name and follow the "
    "instructions it returns."
)

#: An item ``Agent(skills=...)`` takes.
SkillSource = Skill | str | os.PathLike[str]


class SkillLibrary(Source):
    """A source of skills: an item ``Agent(skills=...)`` takes, whose skills a
    run reads with ``load_skill`` as it does the agent's own."""

    untrusted = False

    def offers(self, name: str) -> bool:
        return name == LOAD_SKILL


def split_skills(
    items: Iterable[SkillSource | SkillLibrary], *, taken: Collection[str]
) -> tuple[dict[str, Skill], tuple[SkillLibrary, ...]]:
    """``Agent(skills=...)`` as the skills the agent holds (see
    :func:`as_skills`) and the libraries its runs find more in. ``taken`` are
    the names of the agent's tools: with any skills, none may be ``load_skill``."""
    given = [items] if isinstance(items, (str, os.PathLike, SkillLibrary)) else list(items)
    libraries = {each.name: each for each in given if isinstance(each, SkillLibrary)}
    held: list[Any] = [each for each in given if not isinstance(each, SkillLibrary)]
    if len(held) + len(libraries) != len(given):
        raise ValueError("an agent takes one skill library of each kind")
    if given and LOAD_SKILL in taken:
        raise ValueError(f"a tool is named {LOAD_SKILL!r}, the name of the skill tool")
    return as_skills(held), tuple(libraries.values())


def as_skills(items: Iterable[SkillSource]) -> dict[str, Skill]:
    """Load ``Agent(skills=...)``: skills, or paths to a skill's directory or a
    directory of skills. Keyed by name, in the order given.

    Raises:
        ValueError: Two skills share a name, or a skill has no description
            (the model could never know when to load it).
        SkillError: A path holds no skill.
    """
    if isinstance(items, (str, os.PathLike)):
        items = [items]
    loaded: dict[str, Skill] = {}
    for item in items:
        if isinstance(item, Skill):
            found = [item]
        elif isinstance(item, (str, os.PathLike)):
            found = find_skills(Path(item))
        else:
            raise TypeError(
                f"skills must be Skill objects or paths to skill directories, "
                f"not {type(item).__name__}"
            )
        for skill in found:
            if skill.name in loaded:
                raise ValueError(f"two skills are named {skill.name!r}")
            if not skill.description.strip():
                raise ValueError(
                    f"skill {skill.name!r} has no description, so the model could never "
                    "know when to load it"
                )
            loaded[skill.name] = skill
    return loaded


def skills_prompt(skills: Sequence[Skill]) -> str:
    """The skills section of the system prompt (``""`` with no skills)."""
    if not skills:
        return ""
    lines = [f"- {skill.name}: {' '.join(skill.description.split())}" for skill in skills]
    return SKILLS_PROMPT + "\n\n" + "\n".join(lines)


def skill_tool(skills: Sequence[Skill]) -> Tool:
    """The ``load_skill`` tool for ``skills``.

    It returns a skill's instructions (``SKILL.md`` without its frontmatter)
    followed by a list of the skill's other files, or, with ``path``, one of
    those files. The schema lists the skill names, so a call naming any other
    skill fails validation and never runs.
    """
    by_name = {skill.name: skill for skill in skills}

    def load_skill(name: str, path: str | None = None) -> str:
        skill = by_name[name]
        if path is None or path == SKILL_FILE:
            others = [f for f in skill.files if f != SKILL_FILE]
            body = skill.body
            if others:
                body += f"\n\n[Files in skill {name!r}: {', '.join(others)}]"
            return body
        if path not in skill.files:
            # Not raised: a tool's error reaches the model as its type alone, without the list.
            return f"Skill {name!r} has no file {path!r}. Its files are: {', '.join(skill.files)}"
        return skill.read(path)

    schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "name": {
                "type": "string",
                "enum": list(by_name),
                "description": "The skill to read.",
            },
            "path": {
                "type": "string",
                "description": (
                    "One of the skill's files, as listed after its instructions. "
                    "Leave out to read the instructions."
                ),
            },
        },
        "required": ["name"],
        "additionalProperties": False,
    }
    return Tool(
        load_skill,
        LOAD_SKILL,
        "Read a skill's instructions, or one of its files. Read a skill before starting a task "
        "that matches its description in the system prompt.",
        schema,
        parallel_safe=True,
        read_only=True,
    )


__all__ = [
    "LOAD_SKILL",
    "SKILLS_PROMPT",
    "SkillLibrary",
    "SkillSource",
    "as_skills",
    "skill_tool",
    "skills_prompt",
    "split_skills",
]
