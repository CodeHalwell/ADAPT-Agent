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


class Needed(str):
    """The name of a parameter or an option that no caller can leave out."""


def parameters(obj: Any) -> list[str] | None:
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
        if parameter.kind is inspect.Parameter.VAR_POSITIONAL:
            name = f"*{name}"
        elif parameter.kind is inspect.Parameter.VAR_KEYWORD:
            name = f"**{name}"
        elif parameter.default is inspect.Parameter.empty:
            name = Needed(name)
        names.append(name)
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


def cli() -> dict[str, Any]:
    from adapt_agent import cli

    parser = cli.build_parser()
    commands: dict[str, Any] = {}
    for name, sub in sorted(cli.subcommands(parser).items()):
        flags: list[str] = []
        positionals: list[str] = []
        for action in sub._actions:
            if isinstance(action, argparse._HelpAction):
                continue
            kind = Needed if action.required else str
            if action.option_strings:
                flags.extend(map(kind, action.option_strings))
            else:
                positionals.append(kind(action.dest))
        commands[name] = {"positionals": positionals, "flags": sorted(flags)}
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
    callers can leave those out and the older ones have not moved, as a call may
    give a parameter by its position. The rest are changes."""
    if not (isinstance(before, list) and isinstance(after, list)):
        return f"CHANGED  {key}: {before!r} -> {after!r}"
    gone = [item for item in before if item not in after]
    came = [item for item in after if item not in before]
    needed = [item for item in came if isinstance(item, Needed)]
    moved = not gone and not key.endswith(".flags") and not in_place(before, after)
    label = "CHANGED " if gone or needed or moved else "EXTENDED"
    parts = (
        f"removed {gone}" if gone else "",
        f"added {came}" if came else "",
        f"{needed} cannot be left out" if needed else "",
        "older ones moved" if moved else "",
    )
    return f"{label} {key}: {', '.join(part for part in parts if part)}"


def in_place(before: list[str], after: list[str]) -> bool:
    """Whether ``after`` starts with ``before``, but for a ``**name``, which is always last."""
    old, new = ([item for item in items if not item.startswith("**")] for items in (before, after))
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


@pytest.mark.parametrize(
    ("key", "before", "after", "change"),
    [
        ("f.parameters", ["a"], ["a", Needed("b")], "added ['b'], ['b'] cannot be left out"),
        ("f.parameters", ["a", "b"], ["b", "a"], "older ones moved"),
        ("f.parameters", ["a", "b"], ["a", "c", "b"], "added ['c'], older ones moved"),
        ("f.parameters", ["a", "*b"], ["a", "c", "*b"], "added ['c'], older ones moved"),
        ("run.flags", ["--b"], [Needed("--a"), "--b"], "added ['--a'], ['--a'] cannot be left out"),
        ("run.positionals", ["a"], ["b", "a"], "added ['b'], older ones moved"),
    ],
)
def test_an_addition_that_breaks_a_caller_is_reported_as_one(
    key: str, before: list[str], after: list[str], change: str
) -> None:
    assert describe_change(key, before, after) == f"CHANGED  {key}: {change}"


def test_a_new_option_may_come_anywhere_and_a_new_parameter_before_two_stars() -> None:
    for key, before, after in (
        ("f.parameters", ["a", "**b"], ["a", "c", "**b"]),
        ("run.flags", ["--b"], ["--a", "--b"]),
    ):
        assert describe_change(key, before, after).startswith("EXTENDED")


def test_what_callers_cannot_leave_out_is_known_from_the_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def f(a: int, b: int = 1, *rest: int, c: int, d: int = 2, **options: int) -> None: ...

    names = parameters(f) or []
    assert names == ["a", "b", "*rest", "c", "d", "**options"]
    assert [name for name in names if isinstance(name, Needed)] == ["a", "c"]

    parser = argparse.ArgumentParser()
    run = parser.add_subparsers().add_parser("run")
    run.add_argument("what")
    run.add_argument("name", nargs="?")
    run.add_argument("--data", required=True)
    run.add_argument("--json")
    monkeypatch.setattr("adapt_agent.cli.build_parser", lambda: parser)
    command = cli()["commands"]["run"]
    assert command == {"positionals": ["what", "name"], "flags": ["--data", "--json"]}
    names = [*command["positionals"], *command["flags"]]
    assert [name for name in names if isinstance(name, Needed)] == ["what", "--data"]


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
