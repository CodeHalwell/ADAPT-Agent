import json
import subprocess
import sys
from shutil import copytree

import pytest

from examples.live_benchmark.compare import compare


def sample(arm, split):
    calls = [
        {
            "role": role,
            "system": arm,
            "user": split,
            "output": "gbp",
            "input_tokens": 2,
            "output_tokens": 1,
            "latency_ms": 2,
        }
        for role in ("currency", "terms")
    ]
    correct = split != "challenge"
    return {
        "split": split,
        "arm": arm,
        "input": f"{split} | invoice",
        "expected": "gbp",
        "output": "gbp" if correct else "usd",
        "critical": True,
        "correct": correct,
        "latency_ms": 4 if split == "test" else 10,
        "calls": calls,
        "tools": [],
    }


def save(folder, rows):
    path = folder / "fan_out" / "rows.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def update_manifest(folder, **change):
    path = folder / "manifest.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | change))


def clone(folder, name):
    copy = copytree(folder, folder.parent / name)
    update_manifest(copy, framework=name)
    return copy


@pytest.fixture
def reports(tmp_path):
    left, right = tmp_path / "first", tmp_path / "second"
    rows = [
        sample(arm, split)
        for arm in ("baseline", "challenger")
        for split in ("train", "validation", "test", "challenge")
    ]
    for folder, name in ((left, "langgraph"), (right, "microsoft")):
        manifest = {
            "framework": name,
            "model": "local",
            "digest": "hash",
            "options": {"seed": 7},
            "mode": "full",
            "datasets": {"fan_out": "cases"},
            "complete": True,
        }
        (folder / "fan_out").mkdir(parents=True)
        (folder / "manifest.json").write_text(json.dumps(manifest))
        decision = "promote" if folder == left else "keep"
        (folder / "fan_out" / "summary.json").write_text(json.dumps({"decision": decision}))
        save(folder, rows)
    return left, right, rows


def test_metrics_use_held_out_rows_and_parallel_call_order_does_not_matter(reports):
    left, right, rows = reports
    for row in rows:
        row["calls"].reverse()
    save(right, reversed(rows))
    report = compare(left, right)
    assert "| langgraph | verified winner | 1/1 | 0/1 | 1/1 | 12 | 7.0 | promote |" in report
    assert "| microsoft | challenger | 1/1 | 0/1 | 1/1 | 12 | 7.0 | keep |" in report
    assert "| fan_out | keep | microsoft chose keep |" in report
    assert "differences (0)" in report


def test_each_difference_identifies_its_case_and_arm(reports):
    left, right, rows = reports
    rows[2].update(output="eur", correct=False)
    rows[-1]["calls"][1]["system"] = "changed"
    save(right, rows)
    report = compare(left, right)
    assert "differences (2)" in report
    assert "baseline | test | test &#124; invoice | yes | no" in report
    assert "challenger | challenge | challenge &#124; invoice | no | yes" in report


def test_cli_compares_all_frameworks_and_accepts_any_reference(reports):
    left, right, _ = reports
    names = ("openai-agents", "pydantic-ai", "google-adk", "crewai", "claude-agent")
    others = [clone(left, name) for name in names]
    folders = [*others, left, right]
    cmd = [sys.executable, "-m", "examples.live_benchmark.compare", *folders]
    text = subprocess.check_output(cmd, text=True)
    assert text == compare(*folders)
    assert "compared with openai-agents" in text
    assert "| fan_out | keep | microsoft chose keep |" in text
    assert "| fan_out | promote |" in compare(*others)
    for name in names:
        assert f"| fan_out | {name} | verified winner |" in text


@pytest.mark.parametrize("index", [6, 7])
def test_challenger_answer_disagreement_blocks_only_that_shape(reports, index):
    left, _, rows = reports
    second = clone(left, "crewai")
    third = clone(left, "google-adk")
    for folder in (left, second, third):
        copytree(folder / "fan_out", folder / "sequence")
        update_manifest(folder, datasets={"fan_out": "cases", "sequence": "other"})
    rows[index].update(output="eur", correct=False)
    save(third, rows)
    report = compare(left, second, third)
    assert "differences (1)" in report
    assert f"| fan_out | google-adk | challenger | {rows[index]['split']} |" in report
    assert f"| {'gbp' if index == 6 else 'usd'} | eur |" in report
    assert "| fan_out | keep | challenger answers or tool calls differed |" in report
    assert "| sequence | promote |" in report


def test_challenger_tool_disagreement_blocks_even_when_answers_match(reports):
    left, _, rows = reports
    rows[7]["tools"] = [{"name": "orders", "output": "paid"}]
    save(left, rows)
    second = clone(left, "openai-agents")
    third = clone(left, "claude-agent")
    rows[7]["tools"][0]["name"] = "accounts"
    save(third, rows)
    report = compare(third, second, left)
    assert "differences (2)" in report
    assert "compared with claude-agent" in report
    assert "| openai-agents | challenger | challenge |" in report
    assert "| langgraph | challenger | challenge |" in report
    assert "accounts (paid) | orders (paid)" in report
    assert "| fan_out | keep |" in report


def test_baseline_or_prompt_differences_and_non_holdout_answers_do_not_veto(reports):
    left, _, rows = reports
    right = clone(left, "pydantic-ai")
    rows[2].update(output="eur", correct=False)
    rows[5].update(output="eur", correct=False)
    rows[7]["calls"][1]["system"] = "changed"
    save(right, rows)
    report = compare(left, right)
    assert "differences (2)" in report
    assert "| fan_out | promote |" in report


@pytest.mark.parametrize(
    "change", [{"framework": "microsoft"}, {"framework": "unknown"}, {"study": "routing"}]
)
def test_validates_every_additional_run(reports, change):
    left, right, _ = reports
    third = clone(left, "pydantic-ai")
    update_manifest(third, **change)
    with pytest.raises(ValueError):
        compare(left, right, third)


def test_rejects_mismatched_questions_in_additional_runs(reports):
    left, right, rows = reports
    third = clone(left, "google-adk")
    rows[-1]["input"] = "other"
    save(third, rows)
    with pytest.raises(ValueError, match="Mismatched questions"):
        compare(left, right, third)


@pytest.mark.parametrize(
    "change",
    [
        {"framework": "langgraph"},
        {"complete": False},
        {"mode": "pilot"},
        {"digest": "different"},
        {"options": {"seed": 8}},
        {"model": "other"},
        {"ollama": "different"},
        {"check_previous_router": True},
        {"datasets": {"fan_out": "changed"}},
        {"datasets": {"graph": "cases"}},
    ],
)
def test_rejects_incompatible_runs(reports, change):
    left, right, _ = reports
    update_manifest(right, **change)
    with pytest.raises(ValueError):
        compare(left, right)


@pytest.mark.parametrize(
    "change",
    [
        {"study": "prompts"},
        {"case_counts": {"fan_out": 6}},
        {"limits": {"max_calls": 150}},
        {"gbp_per_million": {"input": 2, "output": 4}},
    ],
)
def test_rejects_different_studies_counts_and_budgets(reports, change):
    left, right, _ = reports
    for folder in (left, right):
        update_manifest(
            folder,
            study="routing",
            case_counts={"fan_out": 4},
            limits={"max_calls": 100},
            gbp_per_million={"input": 1, "output": 4},
        )
    assert "· routing" in compare(left, right)
    update_manifest(right, **change)
    with pytest.raises(ValueError, match=next(iter(change))):
        compare(left, right)


def test_missing_count_on_one_side_and_truncated_pairs_are_rejected(reports):
    left, right, _ = reports
    update_manifest(left, case_counts={"fan_out": 5})
    with pytest.raises(ValueError, match="case_counts"):
        compare(left, right)
    update_manifest(right, case_counts={"fan_out": 5})
    with pytest.raises(ValueError, match="Expected 5 cases"):
        compare(left, right)


@pytest.mark.parametrize(
    "change",
    [
        {"study": "unknown"},
        {"case_counts": {}},
        {"case_counts": {"fan_out": 4.0}},
        {"case_counts": {"single": 4}},
    ],
)
def test_rejects_invalid_shared_metadata(reports, change):
    left, right, _ = reports
    for folder in (left, right):
        update_manifest(folder, **change)
    with pytest.raises(ValueError):
        compare(left, right)


def test_call_format_is_compared_independent_of_key_and_fan_out_order(reports):
    left, right, rows = reports
    rows[-1]["calls"][0]["format"] = {"type": "string", "enum": ["eur", "gbp"]}
    save(left, rows)
    assert "challenger | challenge | challenge &#124; invoice | no | yes" in compare(left, right)
    rows[-1]["calls"].reverse()
    rows[-1]["calls"][1]["format"] = {"enum": ["eur", "gbp"], "type": "string"}
    save(right, rows)
    assert "differences (0)" in compare(left, right)
    rows[-1]["calls"][1]["format"]["enum"].append("usd")
    save(right, rows)
    assert "differences (1)" in compare(left, right)


@pytest.mark.parametrize(
    "change",
    [
        {"input": "new"},
        {"input": " TEST  | invoice "},
        {"split": "validation"},
        {"critical": False},
        {"correct": True},
        {"calls": []},
    ],
)
def test_rejects_damaged_measurements(reports, change):
    left, right, rows = reports
    rows[-1].update(change)
    save(right, rows)
    with pytest.raises(ValueError):
        compare(left, right)


def test_rejects_repeated_and_incomplete_arms(reports):
    left, right, rows = reports
    for incomplete in (rows[:-1], rows[:4], [*rows, rows[0]]):
        save(right, incomplete)
        with pytest.raises(ValueError):
            compare(left, right)


def test_cli_flags_pilot_and_never_overwrites_a_report(reports, tmp_path):
    left, right, _ = reports
    for folder in (left, right):
        update_manifest(folder, mode="pilot")
    cmd = [sys.executable, "-X", "utf8", "-m", "examples.live_benchmark.compare", left, right]
    text = subprocess.check_output(cmd, encoding="utf-8")
    assert "small pilot" in text
    output = tmp_path / "report.md"
    cmd.extend(["--output", output])
    subprocess.run(cmd, check=True)
    assert output.read_text(encoding="utf-8") == text
    assert subprocess.run(cmd, capture_output=True).returncode != 0
    assert output.read_text(encoding="utf-8") == text


def test_comparison_includes_both_controls_and_the_selected_policy(reports):
    left, right, _ = reports
    for folder in (left, right):
        update_manifest(folder, study="joint")
        summary = {
            "decision": "keep",
            "verified": folder == right,
            "single_changes_arm": "challenger" if folder == right else "baseline",
        }
        for key, correct in (("single_changes", 4), ("previous_router", 8), ("splits", 6)):
            arm = "challenger" if key == "splits" else "baseline"
            summary[key] = {
                split: {arm: {"correct": correct, "n": 8, "critical_misses": 0}}
                for split in ("validation", "test", "challenge")
            }
        (folder / "fan_out" / "summary.json").write_text(json.dumps(summary))
    report = compare(left, right)
    assert "| langgraph | Original settings | 4/8 | 4/8 | 4/8 | 0 |" in report
    assert "| langgraph | diagnostic replay | 1/1 |" in report
    assert "| langgraph | Diagnostic replay | 6/8 | 6/8 | 6/8 | 0 |" in report
    assert "| microsoft | Single changes | 4/8 | 4/8 | 4/8 | 0 |" in report
    assert "| microsoft | Previous router | 8/8 | 8/8 | 8/8 | 0 |" in report
    assert "| microsoft | Challenger | 6/8 | 6/8 | 6/8 | 0 |" in report


def test_cannot_promote_a_diagnostic_replay(reports):
    left, right, _ = reports
    path = left / "fan_out" / "summary.json"
    path.write_text(json.dumps({"decision": "promote", "verified": False}))
    with pytest.raises(ValueError, match="unverified challenger"):
        compare(left, right)
