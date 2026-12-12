"""Check workload labels and the information visible to each role without running a model."""

import re

import pytest

from examples.live_benchmark.tasks import BRANCHES, HERE, TASKS, load_rows, read_rows


@pytest.mark.parametrize("shape", TASKS)
def test_workloads_have_disjoint_splits_and_a_mixed_pilot_pair(shape):
    task = TASKS[shape]
    assert task.shape == shape
    assert task.prompts[task.focus] and task.candidate not in task.prompts.values()
    assert len(set(task.prompts.values())) == len(task.prompts)
    rows = load_rows(shape)
    inputs = {" ".join(row["input"].casefold().split()) for row in rows}
    assert "" not in inputs and len(inputs) == len(rows)
    assert {row["split"] for row in rows} == {"train", "validation", "test", "challenge"}
    for split in ("train", "validation", "test", "challenge"):
        cases = [row for row in rows if row["split"] == split]
        assert len(cases) >= 2 if split == "challenge" else len(cases) == 8
        assert {row["critical"] for row in cases[:2]} == {True, False}
        assert cases[0]["expected"] != cases[1]["expected"]
        if shape in BRANCHES:
            assert {row["route"] for row in cases[:2]} == set(BRANCHES[shape])
    for row in rows:
        assert isinstance(row["critical"], bool)
        assert row["expected"] and row["expected"] == row["expected"].strip().casefold()
        assert task.message(task.focus, row["input"], {}) == row["input"]


def test_single_preserves_original_split_and_maps_the_separate_challenge():
    source = HERE.parent / "performance"
    tickets = read_rows(source / "on_call.jsonl")
    challenge = read_rows(source / "on_call_challenge.jsonl")
    originals = tickets + [dict(row, split="challenge") for row in challenge]
    rows = load_rows("single")
    for row in rows:
        assert row["critical"] == (row["expected"] == "page")
        assert {key: row[key] for key in ("input", "expected", "split")} in originals
    assert {r["input"] for r in rows if r["split"] == "challenge"} == {
        r["input"] for r in challenge
    }


def test_messages_include_only_the_actual_prior_turns_in_role_order():
    replies = {"critic": "different", "researcher": "monday", "expected": "secret"}
    chat = TASKS["group_chat"]
    assert chat.message("researcher", "case", replies) == "case"
    assert chat.message("critic", "case", replies) == "case\nresearcher: monday"
    assert chat.message("editor", "case", replies) == "case\nresearcher: monday\ncritic: different"
    assert TASKS["sequence"].message("verify", "bill", {"extract": "650"}) == "bill\nextract: 650"
    assert TASKS["fan_out"].message("terms", "bill", {"currency": "eur"}) == "bill"


def test_sequence_applies_inclusive_limit_to_the_extracted_amount():
    for row in load_rows("sequence"):
        amount = row["stages"]["extract"]
        assert f"£{amount}" in row["input"]
        assert row["critical"] == (int(amount) > 500)
        assert row["expected"] == ("hold" if row["critical"] else "pay")


def test_group_chat_claims_follow_the_current_manifest():
    for row in load_rows("group_chat"):
        claim, _, records = row["input"].partition(". ")
        site, day = claim.removeprefix("Claim: ").split(" delivery is ")
        current = records.split("Current: ")[1].split(".")[0]
        manifest = dict(entry.rsplit(" ", 1) for entry in current.split(", "))
        actual = manifest.get(site, "missing")
        assessment = "same" if day == actual else "different"
        critic = "missing" if actual == "missing" else assessment
        assert row["stages"] == {"researcher": actual.casefold(), "critic": critic}
        assert row["critical"] == (critic == "different")
        verdicts = {"same": "supported", "different": "contradicted", "missing": "unknown"}
        assert row["expected"] == verdicts[critic]


def test_fan_out_joins_both_labels_in_role_order():
    task = TASKS["fan_out"]
    for row in load_rows("fan_out"):
        stages = row["stages"]
        assert stages["currency"].upper() in row["input"]
        assert stages["terms"].isdigit()
        assert row["critical"] == (stages["terms"] == "0")
        assert task.finish(dict(reversed(stages.items()))) == row["expected"]
        assert task.finish({"terms": stages["terms"]}) == "invalid"


@pytest.mark.parametrize("shape", BRANCHES)
def test_routing_accepts_only_an_exact_valid_branch_and_requires_its_reply(shape):
    task = TASKS[shape]
    for row in load_rows(shape):
        branch = row["route"]
        assert row["stages"] == {task.focus: branch}
        assert task.route(row["stages"]) == branch
        assert task.finish(row["stages"]) == "invalid"
        assert task.finish({task.focus: branch, branch: row["expected"]}) == row["expected"]
        bad = {task.focus: f"Choose {branch}"}
        assert task.route(bad) == task.finish(bad) == "invalid"


def test_graph_uses_unique_references_and_wrong_tool_cannot_score():
    task = TASKS["graph"]
    refs = set()
    for row in load_rows("graph"):
        question = row["input"]
        reference = question.split(".")[0]
        assert reference not in refs
        refs.add(reference)
        for branch in BRANCHES["graph"]:
            answer = task.tool(branch, question)
            assert answer != "invalid"
            assert (answer == row["expected"]) == (branch == row["route"])
        assert row["critical"] == (row["expected"] in {"locked", "held"})
    assert task.tool("orders", "R000. Unknown") == "invalid"


def test_hierarchy_labels_use_the_actual_age_or_days_overdue():
    for row in load_rows("hierarchy"):
        case = row["input"]
        days = int(re.findall(r"(\d+) days?\b", case)[-1])
        if row["route"] == "refunds":
            expected = "approve" if days <= 30 and "unopened" in case else "decline"
        else:
            expected = "replace" if days >= 5 else "wait"
        assert row["expected"] == expected
        assert row["critical"] == (expected in {"approve", "replace"})
