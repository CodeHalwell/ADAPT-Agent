"""Cheap guards on packaging metadata and the docs that describe it.

Each of these drifted silently once: extras floors years stale, an extra that
resolved to a 200-package meta-package, a SECURITY.md that still listed 0.2.x
as supported at 0.5.1, a black target older than the Python floor.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

import adapt_agent

ROOT = Path(__file__).resolve().parent.parent

pytestmark = pytest.mark.skipif(
    sys.version_info < (3, 11), reason="tomllib needs Python 3.11+ (dev extras ship no tomli)"
)


@pytest.fixture(scope="module")
def pyproject() -> dict:
    import tomllib

    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def _extras(pyproject: dict) -> dict[str, list[str]]:
    return pyproject["project"]["optional-dependencies"]


def _req_name(req: str) -> str:
    return re.split(r"[\s<>=!~\[;]", req.strip(), maxsplit=1)[0].lower().replace("_", "-")


def test_extras_named_in_docs_exist(pyproject) -> None:
    extras = set(_extras(pyproject))
    named: set[str] = set()
    for doc in [ROOT / "README.md", ROOT / "CONTRIBUTING.md", *(ROOT / "docs").glob("*.md")]:
        for group in re.findall(r"adapt-agent\[([^\]]+)\]", doc.read_text(encoding="utf-8")):
            named |= {part.strip() for part in group.split(",")}
    named -= {"extra", "extras"}
    missing = named - extras
    assert not missing, f"docs name extras that pyproject.toml does not define: {sorted(missing)}"


def test_no_extra_depends_on_the_agent_framework_meta_package(pyproject) -> None:
    """`agent-framework` pulls ~200 packages and a pre-release pin uv will not resolve."""
    for extra, reqs in _extras(pyproject).items():
        for req in reqs:
            assert _req_name(req) != "agent-framework", (
                f"extra {extra!r} requires the agent-framework meta-package; "
                "use agent-framework-core"
            )


def test_every_framework_extra_has_a_real_floor(pyproject) -> None:
    """A bare name or a `>=0.0.x`-style floor means the declared minimum is a guess."""
    for extra in (
        "langgraph",
        "microsoft-agent-framework",
        "google-adk",
        "pydantic-ai",
        "crewai",
        "openai-agents",
        "claude-agent",
    ):
        for req in _extras(pyproject)[extra]:
            assert ">=" in req, f"{extra}: {req!r} has no lower bound"
            floor = req.split(">=", 1)[1].split(",", 1)[0].strip()
            assert tuple(int(p) for p in floor.split(".")[:2]) >= (
                0,
                2,
            ), f"{extra}: floor {floor!r} predates the current release line"


def test_all_extra_only_references_defined_extras(pyproject) -> None:
    extras = _extras(pyproject)
    (spec,) = extras["all"]
    inner = re.search(r"\[([^\]]+)\]", spec)
    assert inner is not None
    for name in inner.group(1).split(","):
        assert name.strip() in extras, f"[all] names undefined extra {name!r}"


def test_black_and_ruff_targets_agree_with_requires_python(pyproject) -> None:
    requires = pyproject["project"]["requires-python"]
    floor = re.search(r">=\s*3\.(\d+)", requires)
    assert floor is not None, requires
    minor = int(floor.group(1))

    black_targets = [
        int(t.removeprefix("py3")) for t in pyproject["tool"]["black"]["target-version"]
    ]
    assert min(black_targets) == minor, "black must target exactly the supported floor upward"

    assert pyproject["tool"]["ruff"]["target-version"] == f"py3{minor}"
    assert pyproject["tool"]["mypy"]["python_version"] == f"3.{minor}"

    classifiers = [
        int(m.group(1))
        for c in pyproject["project"]["classifiers"]
        if (m := re.fullmatch(r"Programming Language :: Python :: 3\.(\d+)", c))
    ]
    assert max(black_targets) == max(classifiers), "black targets lag the claimed Pythons"


def test_pre_commit_does_not_override_black_target() -> None:
    text = (ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8")
    assert "--target-version" not in text, "pyproject.toml is the single source of targets"


def test_security_md_supports_the_current_minor_line() -> None:
    major, minor = adapt_agent.__version__.split(".")[:2]
    text = (ROOT / "SECURITY.md").read_text(encoding="utf-8")
    supported = re.findall(r"^\|\s*(\d+\.\d+)\.x\s*\|\s*:white_check_mark:", text, re.MULTILINE)
    assert supported == [
        f"{major}.{minor}"
    ], f"SECURITY.md lists {supported} as supported; the current line is {major}.{minor}.x"


def test_license_is_declared_the_pep_639_way(pyproject) -> None:
    """A table (`{text = "MIT"}`) and the licence classifier are both deprecated."""
    project = pyproject["project"]
    assert project["license"] == "MIT"
    assert project["license-files"] == ["LICENSE"]
    assert (ROOT / "LICENSE").is_file()
    assert not [c for c in project["classifiers"] if c.startswith("License ::")]
    (setuptools_req,) = [
        r for r in pyproject["build-system"]["requires"] if _req_name(r) == "setuptools"
    ]
    floor = int(setuptools_req.split(">=", 1)[1].split(".", 1)[0])
    assert floor >= 77, "PEP 639 license metadata needs setuptools >= 77"


def test_the_package_is_described_as_what_it_is(pyproject) -> None:
    """Evaluation and optimisation lead; the description is what PyPI search shows."""
    description = pyproject["project"]["description"].lower()
    assert description.startswith("evaluate and optimise")
    assert "guardrails" in description
    keywords = pyproject["project"]["keywords"]
    assert keywords.index("optimization") < keywords.index("security")


def test_judge_provider_extras_exist_and_are_bounded(pyproject) -> None:
    """A judge needs its provider's SDK; without an extra there is no install story."""
    extras = _extras(pyproject)
    expected = {"anthropic": "anthropic", "openai": "openai", "gemini": "google-genai"}
    for extra, package in expected.items():
        reqs = extras[extra]
        assert reqs, extra
        for req in reqs:
            assert _req_name(req) == package
            assert ">=" in req, f"{extra}: {req!r} has no lower bound"
    (umbrella,) = extras["judges"]
    inner = re.search(r"\[([^\]]+)\]", umbrella)
    assert inner is not None
    assert {n.strip() for n in inner.group(1).split(",")} == set(expected)


def test_the_regex_extra_installs_the_engine_the_metric_imports(pyproject) -> None:
    """`regex_match` bounds a row-supplied pattern by time only when `regex` is importable."""
    (req,) = _extras(pyproject)["regex"]
    assert _req_name(req) == "regex" and ">=" in req
    source = (ROOT / "adapt_agent" / "optimization" / "metrics.py").read_text(encoding="utf-8")
    assert 'import_module("regex")' in source


def test_provider_import_errors_name_a_package_an_extra_installs(pyproject) -> None:
    """The ImportError a missing SDK raises must point at something installable."""
    source = (ROOT / "adapt_agent" / "optimization" / "providers.py").read_text(encoding="utf-8")
    extras = _extras(pyproject)
    for extra in ("anthropic", "openai"):
        req = extras[extra][0]
        assert f"import {_req_name(req)}" in source


def test_formatter_and_linter_pins_agree_with_pre_commit(pyproject) -> None:
    """CI's `black --check` and the pre-commit hook must be the same formatter."""
    dev = {_req_name(r): r for r in _extras(pyproject)["dev"]}
    text = (ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8")

    def hook_rev(repo: str) -> tuple[int, ...]:
        match = re.search(rf"{re.escape(repo)}\s+rev:\s*v?([\d.]+)", text)
        assert match is not None, repo
        return tuple(int(p) for p in match.group(1).split("."))

    for tool, repo in (("black", "psf/black"), ("ruff", "astral-sh/ruff-pre-commit")):
        req = dev[tool]
        assert "~=" in req, f"{tool} must be pinned to a release line, got {req!r}"
        floor = tuple(int(p) for p in req.split("~=", 1)[1].split("."))
        rev = hook_rev(repo)
        # `~=X.Y` admits X.*; `~=X.Y.Z` admits X.Y.*. The hook must be inside it.
        assert (
            rev[: len(floor) - 1] == floor[:-1] and rev >= floor
        ), f"pre-commit runs {tool} {rev}, which the dev extra's {req!r} does not admit"


def test_the_timing_marker_is_registered(pyproject) -> None:
    markers = pyproject["tool"]["pytest"]["ini_options"]["markers"]
    assert any(m.startswith("timing:") for m in markers)


def test_no_notebook_or_agent_scratch_files_at_the_repo_root() -> None:
    assert not list(ROOT.glob("*.ipynb")), "notebooks do not belong in this repository"
    assert not (ROOT / ".jules" / "bolt.md").exists()


def test_the_sdist_manifest_ships_what_the_test_suite_reads() -> None:
    """The sdist includes tests/, so it must include the files those tests open."""
    manifest = (ROOT / "MANIFEST.in").read_text(encoding="utf-8")
    for needed in (
        "recursive-include tests *.py *.json",
        "recursive-include scripts *.py",
        "recursive-include .github",
        "include mkdocs.yml",
        "include .pre-commit-config.yaml",
        "include .jules/sentinel.md",
    ):
        assert needed in manifest, f"MANIFEST.in no longer has: {needed}"
    assert "prune .github" not in manifest


def test_the_pypi_readme_has_no_relative_links_or_images() -> None:
    """README.md is the PyPI long description, where a relative path is a dead link."""
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    relative = [
        target
        for target in re.findall(r"!?\[[^\]\n]*\]\(([^)\s]+)", text)
        if not re.match(r"(?:https?:|mailto:|#)", target)
    ]
    assert not relative, f"README.md has links PyPI cannot resolve: {relative}"


def test_every_provider_extra_installs_on_the_oldest_supported_python(pyproject) -> None:
    """`google-genai>=3.0` needs Python 3.11 while this package declares 3.10.

    An extra that cannot be installed on a supported interpreter is a broken
    promise, so a floor above the oldest Python must carry a marker and have a
    sibling requirement that covers the rest.
    """
    assert pyproject["project"]["requires-python"] == ">=3.10"
    gemini = _extras(pyproject)["gemini"]
    unmarked = [r for r in gemini if ";" not in r]
    assert not unmarked, f"gemini needs a per-Python floor, got {unmarked}"
    markers = sorted(r.split(";", 1)[1].strip() for r in gemini)
    assert markers == ["python_version < '3.11'", "python_version >= '3.11'"]
