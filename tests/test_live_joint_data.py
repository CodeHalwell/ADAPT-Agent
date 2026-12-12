"""Check the independent mixed-intent holdout used for joint optimisation."""

import re
from collections import Counter

from examples.live_benchmark.tasks import HERE, read_rows

DATA = HERE / "data"
PATH = DATA / "routing_joint.jsonl"
ROWS = read_rows(PATH)
STATUSES = {"orders": {"held", "packed", "shipped"}, "accounts": {"locked", "active"}}


def test_joint_holdout_is_balanced_with_no_training_cases():
    sizes = {"validation": 12, "test": 16, "challenge": 8}
    assert Counter(row["split"] for row in ROWS) == sizes
    for split, size in sizes.items():
        cases = [row for row in ROWS if row["split"] == split]
        assert {row["route"] for row in cases[:2]} == STATUSES.keys()
        assert {row["critical"] for row in cases[:2]} == {True, False}
        assert Counter((row["route"], row["critical"]) for row in cases) == {
            (route, flag): size // 4 for route in STATUSES for flag in (False, True)
        }


def normalise(text):
    return " ".join(re.findall(r"\w+", re.sub(r"\bR\d{3}\b", "", text).casefold()))


def test_unique_references_and_requests_including_earlier_studies():
    sources = set(DATA.glob("*.jsonl")) - {PATH}
    sources.update((HERE.parent / "performance").glob("on_call*.jsonl"))
    previous = [row["input"] for path in sources for row in read_rows(path)]
    seen = {normalise(question) for question in previous}
    references = set(re.findall(r"\bR\d{3}\b", " ".join(previous)))
    for row in ROWS:
        question = row["input"]
        (reference,) = re.findall(r"\bR\d{3}\b", question)
        assert question.startswith(reference + ". ") and reference not in references
        references.add(reference)
        request = normalise(question)
        assert request and request not in seen
        seen.add(request)


def test_mixed_intent_without_literal_lookup_or_answer_names():
    forbidden = set(STATUSES).union(*STATUSES.values())
    for row in ROWS:
        words = set(normalise(row["input"]).split())
        assert words & {
            "delivery",
            "parcel",
            "courier",
            "dispatch",
            "carrier",
            "shipment",
            "tracking",
        }
        assert words & {"account", "login", "sign", "profile", "password", "access"}
        assert words.isdisjoint(forbidden)


def test_only_the_selected_record_matches_the_expected_answer():
    for row in ROWS:
        route = row["route"]
        records = row["records"]
        assert records.keys() == STATUSES.keys()
        assert row["stages"] == {"router": route}
        assert records[route] == row["expected"]
        assert row["critical"] is (row["expected"] in {"held", "locked"})
        for service, status in records.items():
            assert status in STATUSES[service]
            assert (status == row["expected"]) == (service == route)
