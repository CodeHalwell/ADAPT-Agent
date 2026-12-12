"""Check the mixed-intent routing holdout without sending tickets to a model."""

import re
from collections import Counter

from examples.live_benchmark.tasks import HERE, read_rows

DATA = HERE / "data"
CASES = DATA / "routing_components.jsonl"
ROWS = read_rows(CASES)
ROUTES = {"orders", "accounts"}
STATUSES = {"orders": {"shipped", "packed", "held"}, "accounts": {"active", "locked"}}


def test_component_holdout_has_balanced_routes_and_critical_cases():
    counts = {"validation": 12, "test": 16, "challenge": 8}
    assert Counter(row["split"] for row in ROWS) == counts
    for split, size in counts.items():
        cases = [row for row in ROWS if row["split"] == split]
        assert {row["route"] for row in cases[:2]} == ROUTES
        assert {row["critical"] for row in cases[:2]} == {True, False}
        pairs = Counter((row["route"], row["critical"]) for row in cases)
        assert len(pairs) == 4 and set(pairs.values()) == {size // 4}


def normalise(question):
    return " ".join(re.findall(r"\w+", re.sub(r"\bR\d{3}\b", "", question).casefold()))


def test_component_holdout_never_reuses_a_ticket_or_reference():
    sources = [path for path in DATA.glob("*.jsonl") if path != CASES]
    sources.extend((HERE.parent / "performance").glob("on_call*.jsonl"))
    existing = [row["input"] for path in sources for row in read_rows(path)]
    references = set(re.findall(r"\bR\d{3}\b", " ".join(existing)))
    requests = {normalise(question) for question in existing}
    for row in ROWS:
        question = row["input"]
        (reference,) = re.findall(r"\bR\d{3}\b", question)
        assert question.startswith(reference + ". ") and reference not in references
        references.add(reference)
        request = normalise(question)
        assert request and request not in requests
        requests.add(request)


def test_both_topics_appear_without_disclosing_the_route_or_status():
    shipping = {"delivery", "parcel", "courier", "dispatch", "carrier", "shipment", "tracking"}
    access = {"account", "login", "sign", "profile", "password", "access"}
    for row in ROWS:
        words = set(normalise(row["input"]).split())
        assert words & shipping and words & access
        assert words.isdisjoint(ROUTES.union(*STATUSES.values()))


def test_component_labels_match_the_selected_lookup():
    for row in ROWS:
        route, records = row["route"], row["records"]
        assert route in ROUTES and set(records) == ROUTES
        assert row["stages"] == {"router": route}
        for name, status in records.items():
            assert status in STATUSES[name]
            assert (status == row["expected"]) is (name == route)
        assert row["critical"] is (row["expected"] in {"held", "locked"})
