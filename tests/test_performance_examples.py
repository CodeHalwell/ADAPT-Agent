"""Exercise the performance examples offline, including the final decision."""

import json
import os
import subprocess
import sys
from io import BytesIO
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "examples" / "16_measure_performance.py"
CASES = SCRIPT.parent / "performance" / "suppliers.jsonl"


def measure(folder, *args):
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--output", "run", "--require-gain", *args],
        cwd=folder,
        env=dict(os.environ, PYTHONPATH=str(ROOT)),
        capture_output=True,
        text=True,
        timeout=15,
    )


def read(folder, stem):
    return json.loads((folder / "run" / f"{stem}.json").read_text(encoding="utf-8"))


def test_reloaded_supplier_matcher_improves_on_unseen_suppliers(tmp_path):
    run = measure(tmp_path)
    assert run.returncode == 0, run.stderr
    assert read(tmp_path, "candidate")["supplier"] == {"cutoff": 0.85}
    assert read(tmp_path, "search")["verified"]
    before = read(tmp_path, "baseline")
    after = read(tmp_path, "replay")
    assert before["summary"]["score"] == 8 / 16
    assert after["summary"]["score"] == 14 / 16
    rows = [json.loads(line) for line in CASES.read_text(encoding="utf-8").splitlines()]
    held_out = [row["input"] for row in rows if row["split"] == "test"]
    for report in (before, after):
        assert [row["inputs"] for row in report["rows"]] == held_out
    comparison = read(tmp_path, "comparison")
    assert (comparison["n_better"], comparison["n_worse"], comparison["p_value"]) == (6, 0, 1 / 64)


@pytest.mark.parametrize("split", ["validation", "test"])
def test_a_gain_too_small_to_confirm_fails_the_gate(tmp_path, split):
    rows = [json.loads(line) for line in CASES.read_text(encoding="utf-8").splitlines()]
    kept = [r for r in rows if r["split"] != split or r["expected"] != "review"]
    kept.append(next(r for r in rows if r["split"] == split and r["expected"] == "review"))
    data = tmp_path / "short.jsonl"
    data.write_text("\n".join(map(json.dumps, kept)), encoding="utf-8")
    run = measure(tmp_path, "--data", str(data))
    assert run.returncode == 1, run.stderr
    assert "No confirmed final improvement" in run.stdout
    assert read(tmp_path, "search")["verified"] == (split == "test")
    if split == "validation":
        assert not (tmp_path / "run" / "candidate.json").exists()
    else:
        assert read(tmp_path, "comparison")["p_value"] == 0.5


def test_overlap_is_refused_before_search(tmp_path):
    data = tmp_path / "leak.jsonl"
    duplicate = {"input": "  beacon OFFICE   SUPLIES ", "expected": "review", "split": "test"}
    data.write_text(
        CASES.read_text(encoding="utf-8") + "\n" + json.dumps(duplicate), encoding="utf-8"
    )
    run = measure(tmp_path, "--data", str(data))
    assert run.returncode == 2
    assert "repeated case" in run.stderr
    assert not (tmp_path / "run" / "search.json").exists()


def test_replay_only_scores_new_cases(tmp_path):
    assert measure(tmp_path).returncode == 0
    replay = tmp_path / "replay"
    replay.mkdir()
    data = replay / "one.jsonl"
    data.write_text(
        json.dumps({"split": "test", "input": "Grey Oak Painting", "expected": "review"}),
        encoding="utf-8",
    )
    run = measure(replay, "--replay", str(tmp_path / "run" / "candidate.json"), "--data", str(data))
    assert run.returncode == 1, run.stderr
    assert read(replay, "comparison")["n_rows"] == 1
    assert read(replay, "replay")["rows"][0]["output"] == "review"
    assert not (replay / "run" / "search.json").exists()


def test_failed_calls_cannot_be_counted_as_an_improvement(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    from performance.experiment import CompleteRuns, GoldenDataset, exact_match

    def unavailable(ticket):
        raise RuntimeError("Model unavailable")

    cases = GoldenDataset.from_list([{"input": "The till is down", "expected": "page"}])
    with pytest.raises(ValueError, match="Model unavailable"):
        CompleteRuns(exact_match()).evaluate(unavailable, cases)


def test_local_agent_changes_prompt_and_skips_irrelevant_calls(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    from performance import on_call

    calls = []

    def post(request, timeout):
        calls.append(json.loads(request.data))
        reply = {"message": {"content": "Page\n"}, "prompt_eval_count": 20, "eval_count": 1}
        return BytesIO(json.dumps(reply).encode())

    monkeypatch.setattr(on_call, "urlopen", post)
    agent = on_call.OnCall().agent()
    assert agent.run("Warehouse printer offline")["text"] == "page"
    agent.apply({"desk.prompt": on_call.PROMPTS[1], "desk.payments_only": True})
    assert agent.run("Warehouse printer offline") == "queue"
    assert agent.run("No tills can take payments")["usage"]["input_tokens"] == 20
    assert [call["messages"][0]["content"] for call in calls] == on_call.PROMPTS[:2]
