"""Keep ``scripts/mutation_check.py`` honest between full runs.

The full check re-runs the suite once per mutant and belongs in its own CI job.
These tests are the cheap part: they make sure the mutant list still *applies*
to the code and still covers the vulnerability journal, so the expensive job
can never quietly degrade into checking nothing.
"""

import importlib.util
import re
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent


def load():
    name = "mutation_check"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / "mutation_check.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses resolve annotations via sys.modules
    spec.loader.exec_module(module)
    return module


#: Journal entries with no mutant, each with its reason; adding one is a reviewed decision.
_NO_MUTANT = {
    # Only the cost of escaping changed; the observable length bound is fw-truncate-overflow.
    "2024-05-26 - [DoS and Logging Corruption via Naive Escaping]",
}


def journal_headings() -> set[str]:
    text = (REPO_ROOT / ".jules" / "sentinel.md").read_text(encoding="utf-8")
    return {m.group(1).strip() for m in re.finditer(r"^## (.+)$", text, flags=re.MULTILINE)}


def test_every_mutant_still_applies_to_the_code():
    assert load().stale_mutants() == []


def test_every_history_reference_names_a_real_journal_entry():
    headings = journal_headings()
    unknown = {h for m in load().MUTANTS for h in m.reopens} - headings
    assert unknown == set()


def test_every_journal_entry_has_a_mutant_or_a_stated_reason():
    """A vulnerability fixed without a way to detect its return is half fixed.

    An entry missing from both ``_NO_MUTANT`` and the mutant list fails. The
    naive-escaping fix is exempt because it bounded the *cost* of escaping
    (truncate before replace): undoing it changes run time on huge inputs, not
    any output a test can assert on. Its observable half -- the length bound --
    is ``fw-truncate-overflow``.
    """
    covered = {h for m in load().MUTANTS for h in m.reopens}
    headings = journal_headings()
    assert headings - covered - _NO_MUTANT == set()
    # ...and the exemption list cannot outlive the entries it exempts.
    assert _NO_MUTANT <= headings
    assert not (_NO_MUTANT & covered)


def test_stale_mutants_detects_a_refactored_guard(tmp_path):
    """The staleness check itself must fire -- otherwise it proves nothing."""
    module = load()
    for mutant in module.MUTANTS:
        target = tmp_path / mutant.path
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            target.write_text(
                (REPO_ROOT / mutant.path).read_text(encoding="utf-8"), encoding="utf-8"
            )
    victim = module.MUTANTS[0]
    path = tmp_path / victim.path
    path.write_text(
        path.read_text(encoding="utf-8").replace(victim.old, "refactored away"),
        encoding="utf-8",
    )

    problems = module.stale_mutants(tmp_path)
    assert any(p.startswith(f"{victim.id}:") for p in problems)


def test_this_file_is_excluded_from_mutant_runs():
    """Otherwise the staleness test above would kill every mutant by itself.

    Each mutant removes its own anchor, so ``test_every_mutant_still_applies``
    fails in every mutated copy. Left in, the mutation check would report a
    perfect score no matter how weak the real tests were.
    """
    module = load()
    assert Path(__file__).resolve() == (REPO_ROOT / module._SELF_TEST).resolve()
    source = (REPO_ROOT / "scripts" / "mutation_check.py").read_text(encoding="utf-8")
    assert 'f"--ignore={_SELF_TEST}"' in source


def test_a_kill_is_only_credited_when_the_failing_test_fails_again(monkeypatch, tmp_path):
    """A timing flake that happens to fail first must not count as a kill.

    Simulated: the first full run "fails" on a flaky test that then passes when
    run alone; with it deselected the suite passes -- so the mutant survived.
    """
    module = load()
    calls = []

    def fake_run(workdir, timeout, *, only=None, deselect=()):
        calls.append((only, deselect))
        if only is not None:
            return True, "1 passed"  # the "failing" test passes on its own
        if deselect:
            return True, "all passed"
        return False, "FAILED tests/test_perf.py::test_is_fast[big input] - AssertionError: slow"

    monkeypatch.setattr(module, "run_suite", fake_run)
    status, _ = module.confirmed_run(tmp_path, 60)

    assert status == module.SURVIVED, "an unreproducible failure was credited as a kill"
    flaky = "tests/test_perf.py::test_is_fast[big input]"
    assert calls == [(None, ()), (flaky, ()), (None, (flaky,))]


def test_a_reproducible_failure_is_a_kill(monkeypatch, tmp_path):
    module = load()
    line = "FAILED tests/test_guard.py::test_limit - assert False"
    monkeypatch.setattr(module, "run_suite", lambda *a, **k: (False, line))
    assert module.confirmed_run(tmp_path, 60) == (module.KILLED, line)


def test_a_timeout_or_collection_error_is_a_kill_without_confirmation(monkeypatch, tmp_path):
    module = load()
    calls = []

    def fake_run(workdir, timeout, *, only=None, deselect=()):
        calls.append(only)
        return False, "timed out after 60s"

    monkeypatch.setattr(module, "run_suite", fake_run)
    assert module.confirmed_run(tmp_path, 60) == (module.KILLED, "timed out after 60s")
    assert calls == [None]


def test_running_out_of_attempts_is_not_rounded_up_to_a_kill(monkeypatch, tmp_path):
    """Every suite run fails on a *different* test that then passes alone.

    Nothing reproducible caught the mutant. Reporting that as a kill would let
    the mutation job pass on flakes alone; it must be its own failing outcome.
    """
    module = load()
    suite_runs = []

    def fake_run(workdir, timeout, *, only=None, deselect=()):
        if only is not None:
            return True, "1 passed"  # each "failure" passes in isolation
        suite_runs.append(deselect)
        return False, f"FAILED tests/test_perf.py::test_flaky_{len(suite_runs)} - slow"

    monkeypatch.setattr(module, "run_suite", fake_run)
    status, detail = module.confirmed_run(tmp_path, 60, attempts=3)

    assert status == module.UNCONFIRMED
    assert len(suite_runs) == 3, "the final failure must be confirmed, not trusted"
    assert "test_flaky_3" in detail

    # ...and an UNCONFIRMED mutant fails the whole check.
    monkeypatch.setattr(module, "stale_mutants", lambda: [])
    monkeypatch.setattr(module, "confirmed_run", lambda *a, **k: (module.UNCONFIRMED, detail))
    monkeypatch.setattr(module, "run_suite", lambda *a, **k: (True, "baseline passed"))
    monkeypatch.setattr(module.shutil, "copytree", lambda src, dst, **k: copy_one(dst, module))
    assert module.main(["--only", module.MUTANTS[0].id, "-j", "1"]) == 1


def test_a_targeted_mutant_runs_only_its_tests(monkeypatch, tmp_path):
    """Every suite run of a targeted mutant -- retries included -- uses its files."""
    module = load()
    calls = []

    def fake_run(workdir, timeout, *, only=None, deselect=(), tests=()):
        calls.append((only, deselect, tests))
        if only is not None:
            return True, "1 passed"
        if deselect:
            return True, "all passed"
        return False, "FAILED tests/test_guard.py::test_flaky - slow"

    monkeypatch.setattr(module, "run_suite", fake_run)
    selection = ("tests/test_guard.py",)
    status, _ = module.confirmed_run(tmp_path, 60, tests=selection)

    assert status == module.SURVIVED
    flaky = "tests/test_guard.py::test_flaky"
    assert calls == [(None, (), selection), (flaky, (), ()), (None, (flaky,), selection)]


def test_a_run_that_collects_nothing_is_not_a_kill(tmp_path):
    """pytest exits non-zero when it collects no tests; that is not a failure."""
    module = load()
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_empty.py").write_text("X = 1\n", encoding="utf-8")
    passed, detail = module.run_suite(tmp_path, 120, tests=("tests/test_empty.py",))
    assert not passed and detail.startswith(module._SELECTION_ERROR)


def test_an_empty_selection_is_reported_not_credited(monkeypatch, tmp_path):
    module = load()
    detail = f"{module._SELECTION_ERROR}: no tests ran"
    monkeypatch.setattr(module, "run_suite", lambda *a, **k: (False, detail))
    assert module.confirmed_run(tmp_path, 60, tests=("tests/x.py",)) == (module.STALE, detail)


def test_stale_mutants_flags_a_missing_or_self_test_selection(monkeypatch):
    module = load()
    real = module.MUTANTS[0]
    ghost = module.Mutant(
        "ghost", real.path, real.old, real.new, real.why, tests=("tests/test_no_such_file.py",)
    )
    selfish = module.Mutant(
        "selfish", real.path, real.old, real.new, real.why, tests=(module._SELF_TEST,)
    )
    monkeypatch.setattr(module, "MUTANTS", (real, ghost, selfish))
    problems = module.stale_mutants()
    assert any(p.startswith("ghost:") and "does not exist" in p for p in problems)
    assert any(p.startswith("selfish:") for p in problems)


def test_every_targeted_mutant_names_test_files():
    """A selection is a list of test *files*: a node id would skip its siblings."""
    for mutant in load().MUTANTS:
        for test in mutant.tests:
            assert test.startswith("tests/test_") and test.endswith(".py"), (mutant.id, test)
        assert len(set(mutant.tests)) == len(mutant.tests), mutant.id


@pytest.mark.parametrize("total", [1, 2, 3, 7])
def test_the_shards_hold_every_mutant_once(total):
    module = load()
    shards = [module.selected_mutants(None, (number, total)) for number in range(1, total + 1)]
    assert sorted(m.id for s in shards for m in s) == sorted(m.id for m in module.MUTANTS)
    assert max(map(len, shards)) - min(map(len, shards)) <= 1


@pytest.mark.parametrize("text", ["0/2", "3/2", "2", "1/0", "-1/2", "a/b", "1/2/3", ""])
def test_a_shard_that_is_not_one_of_n_is_refused(text, capsys):
    with pytest.raises(SystemExit) as stopped:
        load().main(["--list", f"--shard={text}"])
    assert stopped.value.code == 2
    assert "is not K/N" in capsys.readouterr().err


def test_an_empty_shard_does_not_pass(capsys):
    """A green job that checked nothing would look like one that checked its half."""
    module = load()
    assert module.main(["--only", module.MUTANTS[0].id, "--shard", "2/2"]) == 2
    assert "shard 2/2" in capsys.readouterr().err


def test_ci_runs_every_shard():
    """A gap in the numbers, or a second axis in the matrix, would leave mutants unchecked.

    The jobs take the number of shards from ``strategy.job-total``, which counts every
    combination of a matrix.
    """
    workflow = REPO_ROOT / ".github" / "workflows" / "ci.yml"
    job = yaml.safe_load(workflow.read_text(encoding="utf-8"))["jobs"]["mutation"]
    assert list(job["strategy"]["matrix"]) == ["shard"]
    numbers = job["strategy"]["matrix"]["shard"]
    assert numbers == list(range(1, len(numbers) + 1))
    commands = [step["run"] for step in job["steps"] if "mutation_check" in step.get("run", "")]
    shard = "${{ matrix.shard }}/${{ strategy.job-total }}"
    assert commands == [f"python scripts/mutation_check.py --shard {shard}"]


def copy_one(dst, module):
    """Stand-in for copying the repo: just the one file the first mutant edits."""
    mutant = module.MUTANTS[0]
    target = Path(dst) / mutant.path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text((REPO_ROOT / mutant.path).read_text(encoding="utf-8"), encoding="utf-8")
