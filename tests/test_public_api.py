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
"""

from __future__ import annotations

import enum
import importlib
import inspect
import json
import sys
import typing
from pathlib import Path
from typing import Any

SNAPSHOT = Path(__file__).with_name("api_surface.json")

#: Modules whose ``__all__`` is a promise to users.
PUBLIC_MODULES = (
    "adapt_agent",
    "adapt_agent.optimization",
    "adapt_agent.evaluation",
    "adapt_agent.exceptions",
)


def _parameters(obj: Any) -> list[str] | None:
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
        names.append(name)
    return names


def _exports(module_name: str) -> dict[str, Any]:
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
            # A typing alias (``Callable[..., str]``): a class on some Python
            # versions and a plain callable on others, so record it as a value.
            out[name] = {"kind": "value"}
        elif inspect.isclass(value) and issubclass(value, enum.Enum):
            # An enum's constructor signature is the interpreter's, and its
            # spelling changes between Python versions.
            out[name] = {"kind": "class", "parameters": None}
        elif inspect.isclass(value):
            out[name] = {"kind": "class", "parameters": _parameters(value)}
        elif callable(value):
            out[name] = {"kind": "function", "parameters": _parameters(value)}
        else:
            out[name] = {"kind": "value"}
    return out


def _cli() -> dict[str, Any]:
    import argparse

    from adapt_agent import cli

    parser = cli.build_parser()
    commands: dict[str, Any] = {}
    for name, sub in sorted(cli._subcommands(parser).items()):
        flags: list[str] = []
        positionals: list[str] = []
        for action in sub._actions:
            if isinstance(action, argparse._HelpAction):
                continue
            if action.option_strings:
                flags.extend(action.option_strings)
            else:
                positionals.append(action.dest)
        commands[name] = {"positionals": positionals, "flags": sorted(flags)}
    exit_codes = {
        name: value
        for name, value in sorted(vars(cli).items())
        if name.startswith("EXIT_") and isinstance(value, int)
    }
    return {"commands": commands, "exit_codes": exit_codes}


def current_surface() -> dict[str, Any]:
    return {
        "modules": {name: _exports(name) for name in PUBLIC_MODULES},
        "cli": _cli(),
    }


def _flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    """``{"modules.adapt_agent.Firewall.parameters": [...]}``: one line per fact."""
    if isinstance(value, dict) and value:
        flat: dict[str, Any] = {}
        for key, inner in value.items():
            flat.update(_flatten(inner, f"{prefix}.{key}" if prefix else str(key)))
        return flat
    return {prefix: value}


def describe_changes(recorded: dict[str, Any], current: dict[str, Any]) -> list[str]:
    """Human-readable differences, breaking ones first."""
    old, new = _flatten(recorded), _flatten(current)
    removed = [f"REMOVED  {key}" for key in sorted(set(old) - set(new))]
    changed = []
    for key in sorted(set(old) & set(new)):
        if old[key] == new[key]:
            continue
        if isinstance(old[key], list) and isinstance(new[key], list):
            gone = [item for item in old[key] if item not in new[key]]
            came = [item for item in new[key] if item not in old[key]]
            label = "CHANGED " if gone else "EXTENDED"
            detail = ", ".join(
                part
                for part in (
                    f"removed {gone}" if gone else "",
                    f"added {came}" if came else "",
                    "reordered" if not gone and not came else "",
                )
                if part
            )
            changed.append(f"{label} {key}: {detail}")
        else:
            changed.append(f"CHANGED  {key}: {old[key]!r} -> {new[key]!r}")
    added = [f"ADDED    {key}" for key in sorted(set(new) - set(old))]
    breaking = removed + [line for line in changed if line.startswith("CHANGED")]
    additive = [line for line in changed if line.startswith("EXTENDED")] + added
    return breaking + additive


def test_the_public_surface_matches_the_recorded_one() -> None:
    assert SNAPSHOT.is_file(), f"{SNAPSHOT.name} is missing; run this file with --update"
    recorded = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    changes = describe_changes(recorded, current_surface())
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
