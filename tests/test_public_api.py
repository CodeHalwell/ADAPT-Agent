"""The public surface, recorded, so a breaking change is something a reviewer sees.

``tests/api_surface.json`` lists what users can import and type: the names each
public module exports, the parameters of every exported callable, and the CLI's
commands, flags and exit codes. This test compares that file with the code.

A difference is not necessarily a defect. It means the surface changed, and the
change has to be made on purpose:

* something **removed or renamed** is a breaking change. Follow the deprecation
  policy in CONTRIBUTING.md (keep the old name working, with a
  ``DeprecationWarning``, for at least one minor release) or record the break in
  the changelog;
* something **added** only needs the record brought up to date.

Either way, regenerate the file and commit it with the change::

    python tests/test_public_api.py --update

so the diff of ``api_surface.json`` shows exactly what moved.

In the held-out check (``scripts/heldout_check.py``) the file is the base
branch's, which cannot have what a change adds. There only what breaks a caller
fails.
"""

from __future__ import annotations

import argparse
import enum
import importlib
import inspect
import json
import os
import sys
import typing
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

SNAPSHOT = Path(__file__).with_name("api_surface.json")

#: Modules whose ``__all__`` is a promise to users.
PUBLIC_MODULES = (
    "adapt_agent",
    "adapt_agent.optimization",
    "adapt_agent.evaluation",
    "adapt_agent.exceptions",
)


class Name(str):
    """A name in the public API, with what the record does not say about it."""

    #: A call has to give one of these, if there are any.
    needed: Sequence[str]
    #: Whether a call can give it by its position.
    by_position: bool

    def __new__(cls, name: str, needed: Sequence[str] = (), by_position: bool = True) -> Name:
        self = super().__new__(cls, name)
        self.needed, self.by_position = needed, by_position
        return self


def parameters(obj: Any) -> list[Name] | None:
    """Parameter names of a callable, in order; ``None`` when it has no signature."""
    target = obj.__init__ if inspect.isclass(obj) else obj
    try:
        signature = inspect.signature(target)
    except (TypeError, ValueError):
        return None
    names = []
    for name, parameter in signature.parameters.items():
        if name == "self":
            continue
        needed = [name] if parameter.default is inspect.Parameter.empty else []
        if parameter.kind is inspect.Parameter.VAR_POSITIONAL:
            name, needed = f"*{name}", []
        elif parameter.kind is inspect.Parameter.VAR_KEYWORD:
            name, needed = f"**{name}", []
        by_name = parameter.kind in (parameter.KEYWORD_ONLY, parameter.VAR_KEYWORD)
        names.append(Name(name, needed, by_position=not by_name))
    return names


def exports(module_name: str) -> dict[str, Any]:
    module = importlib.import_module(module_name)
    names = getattr(module, "__all__", None)
    if names is None:
        names = [
            name
            for name, value in vars(module).items()
            if not name.startswith("_") and getattr(value, "__module__", None) == module_name
        ]
    out: dict[str, Any] = {}
    for name in sorted(names):
        value = getattr(module, name)
        if typing.get_origin(value) is not None:
            # A typing alias is a class on some Python versions and a callable on others.
            out[name] = {"kind": "value"}
        elif inspect.isclass(value) and issubclass(value, enum.Enum):
            # An enum's constructor signature is the interpreter's, spelt differently by version.
            out[name] = {"kind": "class", "parameters": None}
        elif inspect.isclass(value):
            out[name] = {"kind": "class", "parameters": parameters(value)}
        elif callable(value):
            out[name] = {"kind": "function", "parameters": parameters(value)}
        else:
            out[name] = {"kind": "value"}
    return out


def needed_in(parser: argparse.ArgumentParser) -> dict[str, list[str]]:
    """What a call cannot leave out, each with the names of which it has to give one."""

    def names(*actions: argparse.Action) -> list[str]:
        return [name for action in actions for name in action.option_strings or [action.dest]]

    choices = [
        names(action)
        for action in parser._actions
        # Older Pythons count a positional as required even if it may be empty.
        if action.required and (action.option_strings or action.nargs not in ("*", "..."))
    ]
    choices += [names(*g._group_actions) for g in parser._mutually_exclusive_groups if g.required]
    return {name: choice for choice in choices for name in choice}


def command(parser: argparse.ArgumentParser) -> dict[str, list[Name]]:
    needed = needed_in(parser)
    flags: list[Name] = []
    positionals: list[Name] = []
    for action in parser._actions:
        if isinstance(action, argparse._HelpAction):
            continue
        for flag in action.option_strings:
            flags.append(Name(flag, needed.get(flag, ()), by_position=False))
        if not action.option_strings:
            positionals.append(Name(action.dest, needed.get(action.dest, ())))
    return {"positionals": positionals, "flags": sorted(flags)}


def cli() -> dict[str, Any]:
    from adapt_agent import cli

    parser = cli.build_parser()
    commands = {name: command(sub) for name, sub in sorted(cli.subcommands(parser).items())}
    exit_codes = {
        name: value
        for name, value in sorted(vars(cli).items())
        if name.startswith("EXIT_") and isinstance(value, int)
    }
    return {"commands": commands, "exit_codes": exit_codes}


def current_surface() -> dict[str, Any]:
    return {
        "modules": {name: exports(name) for name in PUBLIC_MODULES},
        "cli": cli(),
    }


def flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    """``{"modules.adapt_agent.Firewall.parameters": [...]}``: one line per fact."""
    if isinstance(value, dict) and value:
        flat: dict[str, Any] = {}
        for key, inner in value.items():
            flat.update(flatten(inner, f"{prefix}.{key}" if prefix else str(key)))
        return flat
    return {prefix: value}


def describe_changes(recorded: dict[str, Any], current: dict[str, Any]) -> list[str]:
    """Human-readable differences, breaking ones first."""
    old, new = flatten(recorded), flatten(current)
    removed = [f"REMOVED  {key}" for key in sorted(set(old) - set(new))]
    changed = [
        describe_change(key, old[key], new[key])
        for key in sorted(set(old) & set(new))
        if old[key] != new[key]
    ]
    added = [f"ADDED    {key}" for key in sorted(set(new) - set(old))]
    breaking = removed + [line for line in changed if line.startswith("CHANGED")]
    additive = [line for line in changed if line.startswith("EXTENDED")] + added
    return breaking + additive


def describe_change(key: str, before: Any, after: Any) -> str:
    """One fact that changed. A list that only gained items is an extension, if
    calls from before still work. The rest are changes."""
    if not (isinstance(before, list) and isinstance(after, list)):
        return f"CHANGED  {key}: {before!r} -> {after!r}"
    after = [item if isinstance(item, Name) else Name(item) for item in after]
    gone = [item for item in before if item not in after]
    came = [item for item in after if item not in before]
    needed = [item for item in came if item.needed and not set(item.needed) & set(before)]
    moved = not gone and not in_place(before, after)
    label = "CHANGED " if gone or needed or moved else "EXTENDED"
    parts = (
        f"removed {gone}" if gone else "",
        f"added {came}" if came else "",
        f"{needed} cannot be left out" if needed else "",
        "older ones moved" if moved else "",
    )
    return f"{label} {key}: {', '.join(part for part in parts if part)}"


def in_place(before: list[str], after: list[Name]) -> bool:
    """Whether what a call gives by its position is still what it was.

    The record does not say which of the older ones a call can give like that, so
    all have to come first, but for a ``**name``, which is always last.
    """
    old = [name for name in before if not name.startswith("**")]
    new = [name for name in after if name in old or name.by_position]
    return new[: len(old)] == old


def test_the_public_surface_matches_the_recorded_one() -> None:
    assert SNAPSHOT.is_file(), f"{SNAPSHOT.name} is missing; run this file with --update"
    recorded = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    changes = describe_changes(recorded, current_surface())
    if "ADAPT_HELD_OUT" in os.environ:
        changes = [line for line in changes if line.startswith(("REMOVED", "CHANGED"))]
    assert not changes, (
        "The public API differs from tests/api_surface.json:\n  "
        + "\n  ".join(changes)
        + "\n\nREMOVED / CHANGED lines break callers: see the deprecation policy in "
        "CONTRIBUTING.md. If the change is intended, run "
        "`python tests/test_public_api.py --update` and commit the file."
    )


def test_the_recorded_surface_covers_what_the_readme_tells_people_to_use() -> None:
    """Guards the record itself: an empty or truncated file would pass the comparison."""
    recorded = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    optimization = recorded["modules"]["adapt_agent.optimization"]
    for name in ("GoldenDataset", "OptimizableAgent", "EvaluationHarness", "load_tuned_config"):
        assert name in optimization, name
    assert "Firewall" in recorded["modules"]["adapt_agent"]
    commands = recorded["cli"]["commands"]
    assert {"evaluate", "optimize", "train", "validate", "install"} <= set(commands)
    assert "--save-config" in commands["optimize"]["flags"]
    assert recorded["cli"]["exit_codes"]["EXIT_OK"] == 0


def test_a_removed_name_and_a_removed_parameter_are_both_reported_as_breaking() -> None:
    recorded = {
        "modules": {
            "m": {"f": {"kind": "function", "parameters": ["a", "b"]}, "g": {"kind": "value"}}
        }
    }
    current = {
        "modules": {
            "m": {"f": {"kind": "function", "parameters": ["a", "c"]}, "h": {"kind": "value"}}
        }
    }
    changes = describe_changes(recorded, current)
    assert changes[0] == "REMOVED  modules.m.g.kind"
    assert changes[1].startswith("CHANGED  modules.m.f.parameters: removed ['b']")
    assert changes[-1] == "ADDED    modules.m.h.kind"
    assert describe_changes(recorded, recorded) == []


def test_a_new_optional_parameter_is_reported_as_an_extension_not_a_break() -> None:
    recorded = {"modules": {"m": {"f": {"kind": "function", "parameters": ["a"]}}}}
    current = {"modules": {"m": {"f": {"kind": "function", "parameters": ["a", "b"]}}}}
    assert describe_changes(recorded, current) == ["EXTENDED modules.m.f.parameters: added ['b']"]


def if_new(names: list[Name] | None, *new: str) -> str:
    """What is said about ``names`` if the record has all but these."""
    return describe_change("x", [str(name) for name in names or [] if name not in new], names)


def test_a_new_parameter_is_a_break_unless_calls_from_before_still_work() -> None:
    def f(a: int, b: int = 1, *rest: int, c: int, d: int = 2, e: int = 3, **more: int) -> None: ...
    def g(a: int, b: int = 1, **more: int) -> None: ...

    names = parameters(f) or []
    assert names == ["a", "b", "*rest", "c", "d", "e", "**more"]
    assert [name for name in names if name.needed] == ["a", "c"]
    assert [name for name in names if name.by_position] == ["a", "b", "*rest"]

    for name in ("d", "e", "**more"):
        assert if_new(names, name) == f"EXTENDED x: added ['{name}']"
    assert if_new(parameters(g), "b") == "EXTENDED x: added ['b']"
    assert if_new(names, "b") == "CHANGED  x: added ['b'], older ones moved"
    assert if_new(names, "c") == "CHANGED  x: added ['c'], ['c'] cannot be left out"
    assert describe_change("x", ["a", "b"], ["b", "a"]) == "CHANGED  x: older ones moved"


def test_a_new_option_is_a_break_unless_calls_from_before_still_work() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("what")
    parser.add_argument("name", nargs="?")
    parser.add_argument("rest", nargs="*")
    parser.add_mutually_exclusive_group().add_argument("--json")
    parser.add_argument("--data", "-d", required=True)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--all")
    choice.add_argument("--one")
    found = command(parser)
    positionals, flags = found["positionals"], found["flags"]
    assert positionals == ["what", "name", "rest"]
    assert flags == ["--all", "--data", "--json", "--one", "-d"]

    assert if_new(positionals, "rest") == "EXTENDED x: added ['rest']"
    assert if_new(positionals, "name") == "CHANGED  x: added ['name'], older ones moved"
    assert "['what'] cannot be left out" in if_new(positionals, "what")
    # Another name for an option, and one more to choose from, can be left out.
    for flag in ("--json", "--data", "-d", "--all", "--one"):
        assert if_new(flags, flag) == f"EXTENDED x: added ['{flag}']"
    for new in (["--data", "-d"], ["--all", "--one"]):
        assert if_new(flags, *new) == f"CHANGED  x: added {new}, {new} cannot be left out"


def test_the_held_out_check_accepts_what_a_change_adds_and_nothing_else(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    current = {"m": {"kept": 1, "new": 1, "old": 1}}
    (tmp_path / "recorded.json").write_text('{"m": {"kept": 1, "old": 1}}')
    monkeypatch.setitem(globals(), "SNAPSHOT", tmp_path / "recorded.json")
    monkeypatch.setitem(globals(), "current_surface", lambda: current)
    monkeypatch.delenv("ADAPT_HELD_OUT", raising=False)
    with pytest.raises(AssertionError, match="ADDED    m.new\n"):
        test_the_public_surface_matches_the_recorded_one()

    monkeypatch.setenv("ADAPT_HELD_OUT", "1")
    test_the_public_surface_matches_the_recorded_one()
    current = {"m": {"kept": 2, "new": 1}}
    with pytest.raises(AssertionError) as raised:
        test_the_public_surface_matches_the_recorded_one()
    listed = [line.strip() for line in str(raised.value).splitlines()][1:4]
    assert listed == ["REMOVED  m.old", "CHANGED  m.kept: 1 -> 2", ""]


if __name__ == "__main__":
    # Run from a checkout: `python tests/test_public_api.py --update`.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    if "--update" in sys.argv[1:]:
        SNAPSHOT.write_text(
            json.dumps(current_surface(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(f"wrote {SNAPSHOT}")
    else:
        recorded = json.loads(SNAPSHOT.read_text(encoding="utf-8")) if SNAPSHOT.is_file() else {}
        for line in describe_changes(recorded, current_surface()) or ["no changes"]:
            print(line)
