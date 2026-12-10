"""Tests for scripts/check_action_refs.py.

The script is a CI gate, so the failure mode that matters most is not "it
reports a bad ref wrongly" but "it silently stops seeing any refs at all" --
a gate that always passes is worse than no gate. The first test pins it
against the real workflow files for exactly that reason.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "scripts" / "check_action_refs.py"
WORKFLOWS = REPO_ROOT / ".github" / "workflows"


def _load_script():
    spec = importlib.util.spec_from_file_location("check_action_refs", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def script():
    return _load_script()


def _refs_in_workflows(module) -> set[str]:
    found = set()
    for workflow in WORKFLOWS.glob("*.y*ml"):
        text = workflow.read_text(encoding="utf-8")
        found |= {f"{repo}@{ref}" for repo, ref in module.USES.findall(text)}
    return found


def test_parser_still_sees_the_real_workflow_refs(script):
    """Guards against the gate quietly becoming a no-op."""
    found = _refs_in_workflows(script)
    assert found, "no action refs parsed -- the check would pass vacuously"
    # Both `- uses:` (list item) and `uses:` (mapping key) forms must match.
    assert any(ref.startswith("actions/checkout@") for ref in found)
    assert any(ref.startswith("astral-sh/setup-uv@") for ref in found)


def _labelled_uses(module) -> list[tuple[str, str, str]]:
    found = []
    for workflow in WORKFLOWS.glob("*.y*ml"):
        found += module.USES_LABELLED.findall(workflow.read_text(encoding="utf-8"))
    return found


def _honest_remote(module):
    """A fake remote in which every labelled pin is exactly what its label says."""
    table: dict[str, dict[str, set[str]]] = {}
    for repo, ref, label in _labelled_uses(module):
        table.setdefault(repo, {}).setdefault(label or ref, set()).add(ref)
    return lambda repo: table.get(repo)


def test_every_action_is_pinned_to_a_commit_with_its_release_named(script):
    """A tag can be moved after review; a commit cannot. The comment says which release."""
    uses = _labelled_uses(script)
    assert uses
    for repo, ref, label in uses:
        assert script.SHA.match(ref), f"{repo}@{ref} is pinned by tag, not by commit SHA"
        assert label.startswith("v") and label.count(".") == 2, (
            f"{repo}@{ref} needs a trailing '# vX.Y.Z' comment naming the release it is "
            f"(got {label!r})"
        )


def test_setup_uv_is_pinned_to_a_full_version(script):
    """setup-uv publishes no floating major tags after v7.

    `@v8`/`@v9`/`@v10` look plausible but do not resolve, and the run dies at
    'Prepare all required actions' before any step executes. With commit pins
    the release lives in the trailing comment, which must still be a full one.
    """
    labels = {label for repo, _, label in _labelled_uses(script) if repo == "astral-sh/setup-uv"}
    assert labels, "release.yml no longer references setup-uv"
    for label in labels:
        assert label.count(".") == 2, (
            f"setup-uv is labelled '{label}'; it must be a full vX.Y.Z tag, "
            "because floating major tags are not published past v7"
        )


def _one_workflow(monkeypatch, script, tmp_path, line: str) -> None:
    workflows = tmp_path / "workflows"
    workflows.mkdir()
    (workflows / "w.yml").write_text(
        f"jobs:\n  a:\n    steps:\n      - uses: {line}\n", encoding="utf-8"
    )
    monkeypatch.setattr(script, "WORKFLOWS", workflows)


def test_missing_ref_fails_and_names_the_newest_version(script, monkeypatch, tmp_path, capsys):
    _one_workflow(monkeypatch, script, tmp_path, "astral-sh/setup-uv@v10")
    monkeypatch.setattr(
        script, "remote_refs", lambda repo: {"v7": {"a"}, "v10.0.1": {"b"}, "main": {"c"}}
    )
    assert script.main() == 1
    out = capsys.readouterr().out
    assert "MISSING" in out
    assert "v10.0.1" in out, "should point at the newest published full version"


def test_all_resolvable_refs_pass(script, monkeypatch, capsys):
    monkeypatch.setattr(script, "remote_refs", _honest_remote(script))
    assert script.main() == 0
    out = capsys.readouterr().out
    assert "MISSING" not in out
    assert "commit pin, = v" in out


def test_a_commit_pin_that_is_not_the_labelled_release_fails(script, monkeypatch, tmp_path, capsys):
    """The comment is verified, not trusted: a wrong label is a wrong pin."""
    sha = "a" * 40
    _one_workflow(monkeypatch, script, tmp_path, f"actions/checkout@{sha} # v7.0.1")
    monkeypatch.setattr(script, "remote_refs", lambda repo: {"v7.0.1": {"b" * 40}})
    assert script.main() == 1
    out = capsys.readouterr().out
    assert "MISSING" in out
    assert "is labelled v7.0.1 but that tag points at " + "b" * 40 in out


def test_a_commit_pin_labelled_with_a_tag_that_does_not_exist_fails(
    script, monkeypatch, tmp_path, capsys
):
    _one_workflow(monkeypatch, script, tmp_path, "actions/checkout@" + "a" * 40 + " # v99.0.0")
    monkeypatch.setattr(script, "remote_refs", lambda repo: {"v7.0.1": {"a" * 40}})
    assert script.main() == 1
    assert "does not exist" in capsys.readouterr().out


def test_a_commit_pin_matches_the_peeled_commit_of_an_annotated_tag(
    script, monkeypatch, tmp_path, capsys
):
    sha = "c" * 40
    _one_workflow(monkeypatch, script, tmp_path, f"actions/checkout@{sha} # v7.0.1")
    monkeypatch.setattr(script, "remote_refs", lambda repo: {"v7.0.1": {"d" * 40, sha}})
    assert script.main() == 0


def test_ls_remote_output_is_parsed_into_names_and_both_shas(script, monkeypatch):
    listing = (
        "1111111111111111111111111111111111111111\trefs/heads/main\n"
        "2222222222222222222222222222222222222222\trefs/tags/v1.2.3\n"
        "3333333333333333333333333333333333333333\trefs/tags/v1.2.3^{}\n"
    )

    class Proc:
        returncode = 0
        stdout = listing

    monkeypatch.setattr(script.subprocess, "run", lambda *a, **k: Proc())
    assert script.remote_refs("x/y") == {
        "main": {"1" * 40},
        "v1.2.3": {"2" * 40, "3" * 40},
    }


def test_unreachable_remote_is_skipped_not_failed(script, monkeypatch, capsys):
    """A network blip must not turn the gate flaky."""
    monkeypatch.setattr(script, "remote_refs", lambda repo: None)
    assert script.main() == 0
    assert "skipped" in capsys.readouterr().out


def test_unlabelled_commit_pins_need_no_network(script, monkeypatch, tmp_path, capsys):
    def explode(repo):  # pragma: no cover - must never be called
        raise AssertionError("an unlabelled commit pin has nothing to check remotely")

    monkeypatch.setattr(script, "remote_refs", explode)
    _one_workflow(monkeypatch, script, tmp_path, "actions/checkout@" + "a" * 40)
    assert script.main() == 0
    assert "commit pin" in capsys.readouterr().out


def test_an_action_in_a_subdirectory_of_its_repository_is_checked(
    script, monkeypatch, tmp_path, capsys
):
    """`github/codeql-action/init@...` was invisible to the parser, so it was never verified."""
    sha = "1" * 40
    _one_workflow(monkeypatch, script, tmp_path, f"github/codeql-action/init@{sha} # v4.0.0")
    asked = []

    def remote(repo):
        asked.append(repo)
        return {"v4.0.0": {"2" * 40}}

    monkeypatch.setattr(script, "remote_refs", remote)
    assert script.main() == 1
    assert asked == ["github/codeql-action"], "the repository is the first two path segments"
    assert "is labelled v4.0.0 but that tag points at" in capsys.readouterr().out


def test_every_uses_line_in_the_workflows_is_one_the_checker_understands(script):
    """A `uses:` the pattern cannot parse is a ref nobody checks."""
    for workflow in WORKFLOWS.glob("*.y*ml"):
        text = workflow.read_text(encoding="utf-8")
        for line in text.splitlines():
            stripped = line.strip().removeprefix("- ")
            if not stripped.startswith("uses:"):
                continue
            target = stripped.split(":", 1)[1].split("#", 1)[0].strip()
            if target.startswith(("./", "docker://")):
                continue  # local workflow or image: no remote ref to verify
            assert script.USES.search(line), f"{workflow.name}: unparsed action ref {target!r}"
