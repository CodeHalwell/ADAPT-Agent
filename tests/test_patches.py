"""Tests for the PatchManager."""

from adapt_agent.patches import PatchManager


def test_register_and_apply_patch_calls_func_and_sets_applied():
    manager = PatchManager()
    calls = []

    def patch_func(target):
        calls.append(target)

    manager.register_patch(
        patch_id="p1",
        framework="langchain",
        description="A test patch",
        patch_func=patch_func,
    )

    target = object()
    assert manager.is_applied("p1") is False

    result = manager.apply_patch("p1", target)

    assert result is True
    assert calls == [target]
    assert manager.is_applied("p1") is True


def test_apply_patch_unknown_id_returns_false():
    manager = PatchManager()

    assert manager.apply_patch("does-not-exist", object()) is False
    assert manager.is_applied("does-not-exist") is False


def test_apply_patch_second_time_does_not_rerun_func():
    manager = PatchManager()
    calls = []

    manager.register_patch(
        patch_id="p1",
        framework="langchain",
        description="A test patch",
        patch_func=lambda target: calls.append(target),
    )

    target = object()
    assert manager.apply_patch("p1", target) is True
    assert manager.apply_patch("p1", target) is True

    # The patch function ran only once.
    assert len(calls) == 1
    assert manager.is_applied("p1") is True


def test_apply_patch_returns_false_when_func_raises():
    manager = PatchManager()

    def boom(target):
        raise RuntimeError("patch failure")

    manager.register_patch(
        patch_id="bad",
        framework="autogen",
        description="A failing patch",
        patch_func=boom,
    )

    result = manager.apply_patch("bad", object())

    assert result is False
    assert manager.is_applied("bad") is False


def test_list_patches_metadata_applied_flag_and_framework_filter():
    manager = PatchManager()

    manager.register_patch(
        patch_id="p1",
        framework="langchain",
        description="First patch",
        patch_func=lambda target: None,
    )
    manager.register_patch(
        patch_id="p2",
        framework="autogen",
        description="Second patch",
        patch_func=lambda target: None,
    )

    # All patches, none applied yet.
    all_patches = manager.list_patches()
    assert len(all_patches) == 2
    by_id = {p["patch_id"]: p for p in all_patches}
    assert by_id["p1"]["framework"] == "langchain"
    assert by_id["p1"]["description"] == "First patch"
    assert by_id["p1"]["applied"] is False
    assert by_id["p2"]["applied"] is False

    # Apply one and confirm the flag updates.
    assert manager.apply_patch("p1", object()) is True
    by_id = {p["patch_id"]: p for p in manager.list_patches()}
    assert by_id["p1"]["applied"] is True
    assert by_id["p2"]["applied"] is False

    # Filter by framework.
    langchain_patches = manager.list_patches(framework="langchain")
    assert len(langchain_patches) == 1
    assert langchain_patches[0]["patch_id"] == "p1"

    autogen_patches = manager.list_patches(framework="autogen")
    assert len(autogen_patches) == 1
    assert autogen_patches[0]["patch_id"] == "p2"

    assert manager.list_patches(framework="nonexistent") == []


# --- PEP 440 ordering -------------------------------------------------------
#
# The version a patch is checked against is whatever the installed framework
# reports, and frameworks ship pre-releases, post-releases and (rarely) epochs.

import pytest  # noqa: E402

from adapt_agent.patches import _parse_requirement, _release, _satisfies  # noqa: E402


def _applies(requirement: str, version: str) -> bool:
    manager = PatchManager()
    manager.register_patch("p", "fw", "d", lambda target: None, version_requirement=requirement)
    return manager.apply_patch("p", object(), version=version)


@pytest.mark.parametrize(
    ("requirement", "version", "expected"),
    [
        # A release candidate is before the release it is a candidate for.
        (">=2.0", "2.0.0rc1", False),
        (">=2.0", "2.0.0", True),
        ("<2", "2.0rc1", False),
        ("<2", "1.9rc1", True),
        (">=1.0", "2.0a1", True),
        ("==2.0", "2.0b2", False),
        ("==2.0.*", "2.0b2", True),
        (">=2.0", "2.0.dev3", False),
        # A post-release is after it, and is not the same version.
        ("==1.4", "1.4.post1", False),
        ("<=1.4", "1.4.post1", False),
        (">=1.4", "1.4.post1", True),
        (">1.4", "1.4.post1", False),
        (">1.4", "1.4.1", True),
        ("==1.4", "1.4-1", False),
        # An epoch outranks every version without one.
        ("<2", "1!0.5", False),
        (">=2", "1!0.5", True),
        ("==0.5", "1!0.5", False),
        ("~=0.5", "1!0.5", False),
        # Spellings PEP 440 normalises.
        (">=2.0", "v2.0", True),
        (">=2.0", "2.0.0+cu121", True),
        ("==2.0", "2.0.0+local.1", True),
        (">=2.0", "2.0.0.RC1", False),
        (">=2.0", "2.0-preview2", False),
        ("~=1.4", "1.9", True),
        ("~=1.4", "2.0", False),
        ("~=1.4.2", "1.4.9", True),
        ("~=1.4.2", "1.5.0", False),
    ],
)
def test_versions_are_ordered_as_pep_440_orders_them(requirement, version, expected):
    assert _applies(requirement, version) is expected


@pytest.mark.parametrize("version", ["", "latest", "1.x", "1..2", "2.0rc", "1.0+", "abc1.0"])
def test_a_version_that_is_not_pep_440_does_not_satisfy_a_requirement(version, caplog):
    assert _release(version) is None or version == "2.0rc"
    if _release(version) is None:
        with caplog.at_level("WARNING"):
            assert _applies(">=0", version) is False
        assert "not a PEP 440 version" in caplog.text


def test_the_ordering_agrees_with_packaging_where_it_is_installed():
    packaging_version = pytest.importorskip("packaging.version")
    specifiers = pytest.importorskip("packaging.specifiers")
    versions = [
        "1.3", "1.4", "1.4.0", "1.4rc1", "1.4a2", "1.4.dev1", "1.4.post1", "1.4.post1.dev2",
        "1.4.1", "1.5b1", "2.0", "2.0rc1", "2", "0.9", "1!0.5", "1!2.0", "1.4+local", "2.0.0.post3",
    ]  # fmt: skip
    requirements = [
        ">=1.4", ">1.4", "<=1.4", "<1.4", "==1.4", "!=1.4", "~=1.4", "==1.4.*", "!=1.4.*",
        ">=1.4,<2", "<2", ">=2.0", "==2", "~=1.4.0", ">1.4.0", "<2.0.0",
    ]  # fmt: skip
    for requirement in requirements:
        spec = specifiers.SpecifierSet(requirement)
        clauses = _parse_requirement(requirement)
        for version in versions:
            parsed = _release(version)
            assert parsed is not None, version
            expected = spec.contains(packaging_version.Version(version), prereleases=True)
            assert _satisfies(parsed, clauses) is expected, (requirement, version)
