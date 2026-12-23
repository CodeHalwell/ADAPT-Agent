"""``scripts/verdict_error_rates.py`` runs, and tells the better candidate from a lucky one."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "verdict_error_rates.py"


@pytest.fixture(scope="module")
def script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("verdict_error_rates", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve annotations via sys.modules
    spec.loader.exec_module(module)
    return module


def test_every_scenario_runs(script: ModuleType, capsys: pytest.CaptureFixture[str]) -> None:
    assert script.main(["--runs", "1"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert [line.split()[0] for line in lines] == list(script.SCENARIOS)
    for line in lines:
        name, kind, rate = line.split()[:3]
        assert kind == ("power" if script.SCENARIOS[name].better else "error")
        assert rate in ("0/1", "1/1")


def test_only_the_better_candidate_counts_as_power(
    script: ModuleType, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    found = iter([25, 25, 7, 0])
    monkeypatch.setattr(script.Scenario, "winner", lambda self, run: next(found))
    script.main(["gain-60x50-cv", "--runs", "4"])
    line = capsys.readouterr().out
    assert "power 2/4 = 50.0%" in line and line.rstrip().endswith("another one: 1")


def test_a_wrong_name_is_refused(script: ModuleType) -> None:
    with pytest.raises(SystemExit):
        script.main(["no-such-scenario"])
