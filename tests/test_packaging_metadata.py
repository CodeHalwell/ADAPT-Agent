"""Cheap guards on packaging metadata and the docs that describe it.

Each of these drifted silently once: extras floors years stale, an extra that
resolved to a 200-package meta-package, a SECURITY.md that still listed 0.2.x
as supported at 0.5.1, a black target older than the Python floor.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest

import adapt_agent

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def pyproject() -> dict:
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def read_extras(pyproject: dict) -> dict[str, list[str]]:
    return pyproject["project"]["optional-dependencies"]


def req_name(req: str) -> str:
    return re.split(r"[\s<>=!~\[;]", req.strip(), maxsplit=1)[0].lower().replace("_", "-")


def test_extras_named_in_docs_exist(pyproject) -> None:
    extras = set(read_extras(pyproject))
    named: set[str] = set()
    for doc in [ROOT / "README.md", ROOT / "CONTRIBUTING.md", *(ROOT / "docs").glob("*.md")]:
        for group in re.findall(r"adapt-agent\[([^\]]+)\]", doc.read_text(encoding="utf-8")):
            named |= {part.strip() for part in group.split(",")}
    named -= {"extra", "extras"}
    missing = named - extras
    assert not missing, f"docs name extras that pyproject.toml does not define: {sorted(missing)}"


def test_no_extra_depends_on_the_agent_framework_meta_package(pyproject) -> None:
    """`agent-framework` pulls ~200 packages and a pre-release pin uv will not resolve."""
    for extra, reqs in read_extras(pyproject).items():
        for req in reqs:
            assert req_name(req) != "agent-framework", (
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
        for req in read_extras(pyproject)[extra]:
            assert ">=" in req, f"{extra}: {req!r} has no lower bound"
            floor = req.split(">=", 1)[1].split(",", 1)[0].strip()
            assert tuple(int(p) for p in floor.split(".")[:2]) >= (
                0,
                2,
            ), f"{extra}: floor {floor!r} predates the current release line"


def test_all_extra_only_references_defined_extras(pyproject) -> None:
    extras = read_extras(pyproject)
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
        r for r in pyproject["build-system"]["requires"] if req_name(r) == "setuptools"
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
    extras = read_extras(pyproject)
    expected = {"anthropic": "anthropic", "openai": "openai", "gemini": "google-genai"}
    for extra, package in expected.items():
        reqs = extras[extra]
        assert reqs, extra
        for req in reqs:
            assert req_name(req) == package
            assert ">=" in req, f"{extra}: {req!r} has no lower bound"
    (umbrella,) = extras["judges"]
    inner = re.search(r"\[([^\]]+)\]", umbrella)
    assert inner is not None
    assert {n.strip() for n in inner.group(1).split(",")} == set(expected)


def test_the_regex_extra_installs_the_engine_the_metric_imports(pyproject) -> None:
    """`regex_match` bounds a row-supplied pattern by time only when `regex` is importable."""
    (req,) = read_extras(pyproject)["regex"]
    assert req_name(req) == "regex" and ">=" in req
    source = (ROOT / "adapt_agent" / "optimization" / "metrics.py").read_text(encoding="utf-8")
    assert 'import_module("regex")' in source


def test_provider_import_errors_name_a_package_an_extra_installs(pyproject) -> None:
    """The ImportError a missing SDK raises must point at something installable."""
    source = (ROOT / "adapt_agent" / "optimization" / "providers.py").read_text(encoding="utf-8")
    extras = read_extras(pyproject)
    for extra in ("anthropic", "openai"):
        req = extras[extra][0]
        assert f"import {req_name(req)}" in source


def test_formatter_and_linter_pins_agree_with_pre_commit(pyproject) -> None:
    """CI's `black --check` and the pre-commit hook must be the same formatter."""
    dev = {req_name(r): r for r in read_extras(pyproject)["dev"]}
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


def test_gemini_extra_uses_one_sdk_floor(pyproject) -> None:
    assert read_extras(pyproject)["gemini"] == ["google-genai>=3.0"]


# --- test configuration and workflow structure --------------------------------


def read_workflow(name: str) -> dict:
    import yaml

    return yaml.safe_load((ROOT / ".github" / "workflows" / name).read_text(encoding="utf-8"))


def triggers(workflow: dict) -> dict:
    # YAML 1.1 reads the bare key `on` as the boolean True.
    return workflow.get("on") or workflow[True]


def test_warnings_are_errors_and_unknown_markers_are_refused(pyproject: dict) -> None:
    options = pyproject["tool"]["pytest"]["ini_options"]
    assert "--strict-markers" in options["addopts"]
    assert "--strict-config" in options["addopts"]
    filters = options["filterwarnings"]
    assert filters[0] == "error", "the first filter must turn every warning into an error"
    # A deprecation raised from this package must never be downgraded.
    assert "error::DeprecationWarning:adapt_agent" in filters
    # Every exception to "error" names a category or a message: no blanket ignore.
    for entry in filters[1:]:
        assert entry not in ("ignore", "default", "always"), entry


def test_the_minimum_framework_versions_job_gates_the_build() -> None:
    jobs = read_workflow("ci.yml")["jobs"]
    assert "continue-on-error" not in jobs["frameworks-floor"]
    assert "continue-on-error" not in jobs["frameworks"]


def test_ci_audits_dependencies_and_runs_on_other_operating_systems() -> None:
    jobs = read_workflow("ci.yml")["jobs"]
    audit = " ".join(step.get("run", "") for step in jobs["audit"]["steps"])
    assert "pip-audit" in audit and "--strict" in audit
    systems = jobs["test-os"]["strategy"]["matrix"]["os"]
    assert any("windows" in s for s in systems) and any("macos" in s for s in systems)


def test_a_label_starts_the_held_out_check_again_and_not_all_of_ci() -> None:
    """To skip one job, the label used to start thirty again."""
    started = []
    for path in sorted((ROOT / ".github" / "workflows").glob("*.yml")):
        on_pull_request = triggers(read_workflow(path.name)).get("pull_request") or {}
        if {"labeled", "unlabeled"} & set(on_pull_request.get("types", ())):
            started.append(path.name)
    assert started == ["held-out.yml"]


def test_every_pull_request_is_held_out_unless_the_label_says_otherwise() -> None:
    workflow = read_workflow("held-out.yml")
    types = ["opened", "synchronize", "reopened", "labeled", "unlabeled"]
    assert triggers(workflow) == {"pull_request": {"types": types}}
    assert workflow["permissions"] == {"contents": "read"}
    (job,) = workflow["jobs"].values()
    label = "contains(github.event.pull_request.labels.*.name, 'spec-amendment')"
    assert job["if"] == f"${{{{ !{label} }}}}" and "continue-on-error" not in job
    # With the base branch's copy of the script, as a change could rewrite its own.
    commands = "\n".join(step.get("run", "") for step in job["steps"])
    assert " python .base/scripts/heldout_check.py --base .base --head .\n" in commands


def test_the_docs_workflow_never_deploys_from_a_pull_request() -> None:
    workflow = read_workflow("docs.yml")
    assert {"pull_request", "workflow_call", "workflow_dispatch"} <= set(triggers(workflow))
    assert workflow["permissions"] == {"contents": "read"}
    deploy = workflow["jobs"]["deploy"]
    assert "pull_request" in deploy["if"] and "needs.build.outputs.pages" in deploy["if"]
    assert deploy["permissions"] == {"pages": "write", "id-token": "write"}
    # Only the build job may hold the upload step, and only once Pages is known to be on.
    uploads = [
        step
        for step in workflow["jobs"]["build"]["steps"]
        if "upload-pages-artifact" in step.get("uses", "")
    ]
    assert len(uploads) == 1 and "steps.pages.outputs.enabled" in uploads[0]["if"]


def test_a_release_publishes_the_docs_only_after_pypi() -> None:
    docs = read_workflow("release.yml")["jobs"]["docs"]
    assert docs["uses"] == "./.github/workflows/docs.yml"
    assert "publish-pypi" in docs["needs"]
    assert "prerelease" in docs["if"]
    # Nothing that publishes the package may wait for the docs.
    for name, job in read_workflow("release.yml")["jobs"].items():
        needs = job.get("needs", [])
        needs = [needs] if isinstance(needs, str) else needs
        assert "docs" not in needs, f"{name} must not depend on the docs job"


@pytest.mark.parametrize("job", ["publish-testpypi", "publish-pypi"])
def test_a_release_is_signed_before_it_is_published(job: str) -> None:
    """`uv publish` uploads attestations but does not make them."""
    steps = read_workflow("release.yml")["jobs"][job]["steps"]
    signs = next(i for i, step in enumerate(steps) if "attest-action" in step.get("uses", ""))
    publishes = next(i for i, step in enumerate(steps) if "uv publish" in step.get("run", ""))
    assert signs < publishes


def test_code_scanning_has_only_the_permissions_it_needs() -> None:
    workflow = read_workflow("codeql.yml")
    assert workflow["permissions"] == {"contents": "read"}
    (job,) = workflow["jobs"].values()
    assert job["permissions"]["security-events"] == "write"


def test_the_slow_marker_is_registered_and_nothing_in_ci_deselects_it(pyproject: dict) -> None:
    """Under --strict-markers an unregistered marker is a collection error."""
    markers = pyproject["tool"]["pytest"]["ini_options"]["markers"]
    assert any(m.startswith("slow:") for m in markers)
    assert any(m.startswith("timing:") for m in markers)
    assert "not slow" not in pyproject["tool"]["pytest"]["ini_options"]["addopts"]
    for workflow in (ROOT / ".github" / "workflows").glob("*.yml"):
        assert "not slow" not in workflow.read_text(encoding="utf-8"), workflow.name
