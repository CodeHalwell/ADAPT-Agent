"""Six synthetic workloads. Only case text and previous replies go to the models."""

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from examples.performance.on_call import PROMPTS

HERE = Path(__file__).resolve().parent
BRANCHES = {"graph": ("orders", "accounts"), "hierarchy": ("refunds", "shipping")}

# Each support reference has both an order and an account, even on the wrong route.
RECORDS = {
    "R482": ("held", "active"),
    "R715": ("packed", "active"),
    "R208": ("shipped", "locked"),
    "R359": ("packed", "locked"),
    "R697": ("held", "locked"),
    "R542": ("shipped", "active"),
    "R830": ("packed", "active"),
    "R126": ("held", "locked"),
    "R417": ("shipped", "locked"),
    "R694": ("packed", "active"),
    "R902": ("held", "active"),
    "R257": ("held", "active"),
    "R361": ("packed", "locked"),
    "R120": ("shipped", "locked"),
    "R753": ("held", "locked"),
    "R891": ("packed", "active"),
    "R319": ("held", "locked"),
    "R274": ("shipped", "active"),
    "R833": ("packed", "active"),
    "R501": ("held", "locked"),
    "R786": ("held", "active"),
    "R628": ("packed", "active"),
    "R962": ("shipped", "locked"),
    "R400": ("shipped", "locked"),
    "R583": ("packed", "locked"),
    "R150": ("shipped", "active"),
    "R924": ("held", "active"),
    "R667": ("held", "active"),
}


@dataclass(frozen=True)
class Task:
    shape: str
    prompts: dict[str, str]
    focus: str
    candidate: str
    choices: tuple[str, ...] = ()
    records: dict[str, tuple[str, ...]] = field(default_factory=lambda: RECORDS)

    def message(self, role: str, question: str, answers: dict[str, str]) -> str:
        lines = [question]
        for speaker in self.prompts:
            if speaker == role or self.shape == "fan_out":
                break
            if speaker in answers:
                lines.append(f"{speaker}: {answers[speaker]}")
        return "\n".join(lines)

    def route(self, answers: dict[str, str]) -> str:
        selected = answers.get(next(iter(self.prompts)), "")
        return selected if selected in BRANCHES.get(self.shape, ()) else "invalid"

    def tool(self, name: str, question: str) -> str:
        reference = re.search(r"\bR\d{3}\b", question)
        if self.shape != "graph" or name not in BRANCHES["graph"] or not reference:
            return "invalid"
        record = self.records.get(reference[0])
        return record[BRANCHES["graph"].index(name)] if record else "invalid"

    def finish(self, answers: dict[str, str]) -> str:
        if self.shape == "fan_out":
            if not all(answers.get(role) for role in self.prompts):
                return "invalid"
            return "|".join(answers[role] for role in self.prompts)
        if self.shape in BRANCHES:
            selected = self.route(answers)
            return answers.get(selected, "invalid") if selected != "invalid" else "invalid"
        return answers.get(next(reversed(self.prompts)), "invalid")


TASKS = {
    "single": Task("single", {"triage": PROMPTS[0]}, "triage", PROMPTS[2]),
    "sequence": Task(
        "sequence",
        {
            "extract": "Extract the invoice amount in pounds. Reply with one integer only.",
            "verify": "Apply our payment limit to the integer from extract. Above 500 reply "
            "hold. At or below 500 reply pay. If missing or malformed reply invalid. "
            "Use only the extracted value. One word.",
        },
        "extract",
        "Extract the outstanding balance in pounds. Prefer the explicit amount still due "
        "after deposits, credits or discounts. Otherwise use the final total including tax. "
        "Ignore prior bills and subtotals. Reply with one integer only.",
    ),
    "group_chat": Task(
        "group_chat",
        {
            "researcher": "Find the delivery weekday for the site in the claim. Reply with "
            "a weekday or missing. One word.",
            "critic": "Compare the researcher's answer with the claimed weekday. Reply same "
            "if they match, different if the days differ, or missing if the researcher "
            "said missing. One word.",
            "editor": "Return the verdict based on the critic's review. same means supported, "
            "different means contradicted, missing means unknown. Reply with the verdict only.",
        },
        "researcher",
        "Check the site named in the claim against the CURRENT delivery manifest only. "
        "Ignore the claim's day, older records and other sites. Reply with that site's "
        "current weekday, or missing if absent. One word.",
    ),
    "fan_out": Task(
        "fan_out",
        {
            "currency": "Identify the currency payable on this invoice. Reply with the "
            "lowercase ISO code only, gbp, eur or usd.",
            "terms": "Extract the payment term in days. Reply with one integer only.",
        },
        "terms",
        "Extract the final payment deadline in days. Use the net term, ignoring early "
        "discounts, quotes, delivery windows and late fees. Immediate or due on receipt "
        "means 0. Reply with one integer only.",
    ),
    "graph": Task(
        "graph",
        {"router": "Choose a lookup tool for the customer request. Reply orders or accounts only."},
        "router",
        "Choose the tool for the requested status, ignoring background issues. "
        "Delivery, parcel, dispatch or purchase progress means orders. Login access, "
        "user profile or sign-in status means accounts. Reply orders or accounts only.",
    ),
    "hierarchy": Task(
        "hierarchy",
        {
            "manager": "Assign this ticket to a specialist. Reply refunds or shipping only.",
            "refunds": "For a returned item reply approve if unopened and received at most "
            "30 days ago. Otherwise reply decline. One word.",
            "shipping": "For a missing parcel reply replace if at least 5 days overdue and "
            "still undelivered. Otherwise reply wait. One word.",
        },
        "manager",
        "Route by the requested action. A return or money back on goods received goes to "
        "refunds. A missing delivery or resend request goes to shipping. Ignore old "
        "tickets and hypothetical alternatives. Reply refunds or shipping only.",
    ),
}


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def load_rows(shape: str) -> list[dict]:
    """Take four cases per label from each existing triage split in source order."""
    if shape not in TASKS:
        raise ValueError(f"Unknown benchmark shape {shape!r}")
    if shape != "single":
        return read_rows(HERE / "data" / f"{shape}.jsonl")
    source = HERE.parent / "performance"
    tickets = read_rows(source / "on_call.jsonl")
    challenge = read_rows(source / "on_call_challenge.jsonl")
    rows = []
    for split in ("train", "validation", "test", "challenge"):
        cases = challenge if split == "challenge" else [r for r in tickets if r["split"] == split]
        pages = [r for r in cases if r["expected"] == "page"][:4]
        queues = [r for r in cases if r["expected"] == "queue"][:4]
        for page, queue in zip(pages, queues, strict=True):
            rows.append(dict(page, split=split, critical=True))
            rows.append(dict(queue, split=split, critical=False))
    return rows


def routing_study():
    train = [r for r in load_rows("graph") if r["split"] == "train"]
    fresh = read_rows(HERE / "data" / "routing_replay.jsonl")
    records = {
        row["input"].partition(".")[0]: tuple(row["records"][name] for name in BRANCHES["graph"])
        for row in fresh
    }
    task = Task(
        "graph",
        {"router": TASKS["graph"].candidate},
        "router",
        "Classify the question inside <request> as orders (delivery or purchase) or accounts (sign-in or access).\n"
        "<request>{q}</request>\nDo not answer the customer. Return only the tool name.",
        BRANCHES["graph"],
        RECORDS | records,
    )
    return task, train + fresh
