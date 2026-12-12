"""Validate fresh routing cases without invoking an agent or exposing them to training."""

import re
from collections import Counter

from examples.live_benchmark.tasks import HERE, RECORDS, load_rows, read_rows, routing_study

ROWS = read_rows(HERE / "data" / "routing_replay.jsonl")
ORDERS = {"shipped", "packed", "held"}
ACCOUNTS = {"active", "locked"}
ROUTES = {"orders", "accounts"}


def test_replay_splits_are_balanced_and_have_no_training_rows():
    counts = {"validation": 12, "test": 16, "challenge": 6}
    assert Counter(row["split"] for row in ROWS) == counts
    for split, size in counts.items():
        cases = [row for row in ROWS if row["split"] == split]
        assert {row["route"] for row in cases[:2]} == ROUTES
        assert {row["critical"] for row in cases[:2]} == {False, True}
        assert Counter(row["route"] for row in cases) == dict.fromkeys(ROUTES, size // 2)
        assert sum(row["critical"] for row in cases) == size // 2


def test_replay_references_and_requests_are_disjoint_from_original_and_each_other():
    references = set()
    requests = set()
    for row in load_rows("graph") + ROWS:
        reference, text = row["input"].split(". ", 1)
        assert re.fullmatch(r"R\d{3}", reference)
        assert reference not in references
        references.add(reference)
        request = " ".join(text.casefold().split())
        assert request and request not in requests
        requests.add(request)
        if "records" in row:
            assert reference not in RECORDS
            assert not set(re.findall(r"\w+", request)) & (ROUTES | ORDERS | ACCOUNTS)


def test_replay_labels_match_only_the_requested_record():
    task, _ = routing_study()
    for row in ROWS:
        route, records = row["route"], row["records"]
        assert set(records) == ROUTES
        assert records["orders"] in ORDERS and records["accounts"] in ACCOUNTS
        assert row["stages"] == {"router": route}
        assert row["expected"] == records[route]
        assert row["critical"] is (row["expected"] in {"held", "locked"})
        reference = row["input"].split(".")[0]
        for name, status in records.items():
            assert task.tool(name, f"Can you check {reference}?") == status
