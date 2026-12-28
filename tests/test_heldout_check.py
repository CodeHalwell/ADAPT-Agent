"""Tests for ``scripts/heldout_check.py`` on two tiny throwaway repositories."""

import importlib.util
import sys
import textwrap
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent


def load():
    name = "heldout_check"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / "heldout_check.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def repo(root: Path, *, limit: int, test_limit: int, mutants: list[str] | None = None) -> Path:
    """A one-function project: ``allowed(n)`` is ``n <= limit``, with one test."""
    (root / "tests").mkdir(parents=True)
    (root / "guard.py").write_text(f"def allowed(n):\n    return n <= {limit}\n")
    (root / "tests" / "__init__.py").write_text("")
    (root / "tests" / "test_guard.py").write_text(textwrap.dedent(f"""
            from guard import allowed

            def test_limit_is_enforced():
                assert allowed({test_limit}) and not allowed({test_limit + 1})
            """))
    if mutants is not None:
        (root / "scripts").mkdir()
        body = "".join(f"    Mutant({m!r}),\n" for m in mutants)
        (root / "scripts" / "mutation_check.py").write_text(
            "from dataclasses import dataclass\n\n\n@dataclass\nclass Mutant:\n    id: str\n\n\n"
            f"MUTANTS = (\n{body})\n"
        )
    return root


def test_a_change_that_keeps_existing_behaviour_passes(tmp_path):
    base = repo(tmp_path / "base", limit=10, test_limit=10)
    head = repo(tmp_path / "head", limit=10, test_limit=10)
    passed, failing, _ = load().run_base_tests(base, head, timeout=120)
    assert passed and failing == []


def test_a_weakened_test_does_not_hide_a_weakened_guard(tmp_path):
    """The case this script exists for.

    The change loosens the limit from 10 to 1000 *and* edits the test to match,
    so its own test suite is green. The base branch's test still says 10.
    """
    base = repo(tmp_path / "base", limit=10, test_limit=10)
    head = repo(tmp_path / "head", limit=1000, test_limit=1000)
    module = load()

    passed, failing, _ = module.run_base_tests(base, head, timeout=120)
    assert not passed
    assert failing == ["tests/test_guard.py::test_limit_is_enforced"]
    assert module.main(["--base", str(base), "--head", str(head)]) == 1


def test_a_deleted_test_is_still_run(tmp_path):
    base = repo(tmp_path / "base", limit=10, test_limit=10)
    head = repo(tmp_path / "head", limit=1000, test_limit=1000)
    (head / "tests" / "test_guard.py").unlink()

    passed, failing, _ = load().run_base_tests(base, head, timeout=120)
    assert not passed
    assert failing == ["tests/test_guard.py::test_limit_is_enforced"]


def test_a_base_checkout_inside_the_head_tree_is_not_copied_into_it(tmp_path):
    """CI checks the base branch out into a subdirectory of the workspace."""
    head = repo(tmp_path / "head", limit=10, test_limit=10)
    base = repo(head / ".base", limit=10, test_limit=10)
    passed, failing, summary = load().run_base_tests(base, head, timeout=120)
    assert passed, summary
    assert "1 passed" in summary  # the nested copy's test was not collected twice


def test_a_removed_mutant_is_reported(tmp_path):
    base = repo(tmp_path / "base", limit=10, test_limit=10, mutants=["keep", "drop"])
    head = repo(tmp_path / "head", limit=10, test_limit=10, mutants=["keep", "new"])
    module = load()
    assert module.removed_mutants(base, head) == ["drop"]
    assert module.main(["--base", str(base), "--head", str(head)]) == 1


def test_deleting_or_breaking_the_mutant_list_removes_every_mutant(tmp_path):
    base = repo(tmp_path / "base", limit=10, test_limit=10, mutants=["a", "b"])
    deleted = repo(tmp_path / "deleted", limit=10, test_limit=10)
    broken = repo(tmp_path / "broken", limit=10, test_limit=10, mutants=["a", "b"])
    (broken / "scripts" / "mutation_check.py").write_text("raise RuntimeError('nope')\n")
    module = load()
    assert module.removed_mutants(base, deleted) == ["a", "b"]
    assert module.removed_mutants(base, broken) == ["a", "b"]


def test_a_base_branch_without_a_mutant_list_holds_nothing_out(tmp_path):
    base = repo(tmp_path / "base", limit=10, test_limit=10)
    head = repo(tmp_path / "head", limit=10, test_limit=10, mutants=["a"])
    assert load().removed_mutants(base, head) == []


def test_the_real_mutant_list_can_be_read_including_generated_ids():
    ids = load().mutant_ids(REPO_ROOT / "scripts" / "mutation_check.py")
    assert "fw-length-cap" in ids
    assert "hook-langgraph-input" in ids  # built by a helper, not a literal


def test_the_change_cannot_deselect_a_held_out_test_through_pytest_config(tmp_path):
    """Which tests run is held out too, not only what they say.

    The change loosens the guard, leaves the base test file untouched, and
    instead tells pytest to skip it -- once through ``addopts`` and once
    through a root ``conftest.py``. A second, passing test keeps the run from
    being empty.
    """
    module = load()
    passing = "def test_unrelated():\n    assert True\n"
    base = repo(tmp_path / "base", limit=10, test_limit=10)
    (base / "tests" / "test_other.py").write_text(passing)
    (base / "pyproject.toml").write_text("[tool.pytest.ini_options]\ntestpaths = ['tests']\n")

    via_addopts = repo(tmp_path / "addopts", limit=1000, test_limit=10)
    (via_addopts / "tests" / "test_other.py").write_text(passing)
    (via_addopts / "pyproject.toml").write_text(
        "[tool.pytest.ini_options]\n"
        "addopts = '--deselect=tests/test_guard.py::test_limit_is_enforced'\n"
    )

    via_conftest = repo(tmp_path / "conftest", limit=1000, test_limit=10)
    (via_conftest / "tests" / "test_other.py").write_text(passing)
    (via_conftest / "conftest.py").write_text(
        "def pytest_collection_modifyitems(items):\n"
        "    items[:] = [i for i in items if 'test_limit' not in i.name]\n"
    )

    for head in (via_addopts, via_conftest):
        passed, failing, summary = module.run_base_tests(base, head, timeout=120)
        assert not passed, summary
        assert failing == ["tests/test_guard.py::test_limit_is_enforced"]


SETTINGS = {
    "pytest.ini": "[pytest]\n",
    "tox.ini": "[pytest]\n",
    "setup.cfg": "[tool:pytest]\n",
    "pyproject.toml": "[tool.pytest.ini_options]\n",
}


@pytest.mark.parametrize("on_base", SETTINGS)
@pytest.mark.parametrize("on_head", SETTINGS)
def test_pytest_reads_the_settings_of_the_base_branch_wherever_either_keeps_them(
    tmp_path, on_base, on_head
):
    """The base's say what its test files are called, and the head's skip the test."""
    base = repo(tmp_path / "base", limit=10, test_limit=10)
    head = repo(tmp_path / "head", limit=1000, test_limit=1000)
    (base / "tests" / "test_guard.py").rename(base / "tests" / "check_guard.py")
    limit = "tests/check_guard.py::test_limit_is_enforced"
    # Two files that do not count: one loses to a pytest.ini, and the other has no settings.
    other = SETTINGS["pyproject.toml"] if on_base == "pytest.ini" else "[project]\n"
    (base / "pyproject.toml").write_text(other)
    for root, on, option, value in (
        (base, on_base, "python_files", "check_*.py"),
        (head, on_head, "addopts", f"--deselect={limit}"),
    ):
        value = repr(value) if on == "pyproject.toml" else value
        (root / on).write_text(f"{SETTINGS[on]}{option} = {value}\n")

    _, failing, summary = load().run_base_tests(base, head, timeout=120)
    assert failing == [limit], summary


def test_a_new_extra_that_the_docs_name_does_not_look_wrong(tmp_path):
    """The base branch's tests read the ``pyproject.toml`` of the change, which has it."""
    base = repo(tmp_path / "base", limit=10, test_limit=10)
    head = repo(tmp_path / "head", limit=10, test_limit=10)
    for root, extra in ((base, "old"), (head, "new")):
        (root / "README.md").write_text(f"pip install it[{extra}]")
        (root / "pyproject.toml").write_text(
            f"[project.optional-dependencies]\n{extra} = []\n\n[tool.pytest.ini_options]\n"
        )
    (base / "tests" / "test_docs.py").write_text(textwrap.dedent("""
            from pathlib import Path

            def test_the_extra_exists():
                extra = Path("README.md").read_text().split("[")[1].strip("]")
                assert f"{extra} = []" in Path("pyproject.toml").read_text()
            """))
    passed, _, summary = load().run_base_tests(base, head, timeout=120)
    assert passed and "2 passed" in summary


def test_a_new_mutant_may_name_a_test_file_of_the_change(tmp_path):
    """The file is there, for the base branch's test of the list, and is not run."""
    base = repo(tmp_path / "base", limit=10, test_limit=10)
    head = repo(tmp_path / "head", limit=10, test_limit=10)
    named = ("tests/test_new.py", "tests/more/test_new.py")
    (head / "tests" / "more").mkdir()
    for name in named:
        (head / name).write_text("def test_that_would_fail():\n    assert False\n")
    (base / "tests" / "test_mutants.py").write_text(
        "from pathlib import Path\n\n\ndef test_the_files_that_mutants_name_exist():\n"
        f"    assert all(Path(name).is_file() for name in {named})\n"
    )
    passed, _, summary = load().run_base_tests(base, head, timeout=120)
    assert passed and "2 passed" in summary


def test_the_base_branchs_own_hooks_are_used(tmp_path):
    base = repo(tmp_path / "base", limit=10, test_limit=10)
    head = repo(tmp_path / "head", limit=10, test_limit=10)
    hook = "import pytest\n\n\n@pytest.fixture\ndef who():\n    return {!r}\n"
    for root in (base, head):
        (root / "conftest.py").write_text(hook.format(root.name))
    (base / "tests" / "test_who.py").write_text("def test_who(who):\n    assert who == 'base'\n")
    passed, _, summary = load().run_base_tests(base, head, timeout=120)
    assert passed, summary


def test_the_base_branchs_tests_can_tell_that_they_are_held_out(tmp_path):
    """The one that records the public API accepts additions then."""
    base = repo(tmp_path / "base", limit=10, test_limit=10)
    head = repo(tmp_path / "head", limit=10, test_limit=10)
    (base / "tests" / "test_told.py").write_text(
        "import os\n\n\ndef test_told():\n    assert os.environ['ADAPT_HELD_OUT']\n"
    )
    passed, _, summary = load().run_base_tests(base, head, timeout=120)
    assert passed, summary
