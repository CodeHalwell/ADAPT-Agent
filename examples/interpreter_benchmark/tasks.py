"""The tasks: questions about a shop, each with one right answer.

Every task has a shop of its own, made from its split, kind and number, so the
same command always asks the same questions and no answer carries over.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass

from .shop import CITIES, STATUSES, TIERS, Shop, open_shop

#: ``dev`` is for trying things out, ``test`` for the verdict and ``retest`` for the one after tuning.
SPLITS = ("dev", "test", "retest")
#: The kinds that read many records. ``lookup`` is the control: one call, and nothing to work out.
MANY = ("total", "find", "join")
PER_KIND = 24

ID = re.compile(r"ORD-\d+")
NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
ANSWER = re.compile(r"answer\W*:[\s*`]*(.*)", re.IGNORECASE)

Answer = float | str | tuple[str, ...]


@dataclass(frozen=True)
class Task:
    id: str
    kind: str
    question: str
    answer: Answer
    shop: Shop


def spent(shop: Shop, status: str) -> float:
    return sum(order.total for order in shop.orders if order.status == status)


def total(shop: Shop, rng: random.Random) -> tuple[str, Answer]:
    """One call reads everything; the rest is arithmetic."""
    if rng.random() < 0.5:
        status = rng.choice(STATUSES)
        question = f"What do the orders from {shop.month} that are {status} come to, in pounds?"
        return question, round(spent(shop, status), 2)
    question = (
        f"In {shop.month}, how much more did delivered orders come to than cancelled ones, "
        "in pounds?"
    )
    return question, round(spent(shop, "delivered") - spent(shop, "cancelled"), 2)


def find(shop: Shop, rng: random.Random) -> tuple[str, Answer]:
    """Each delivered order has to be looked up, and a few of them match."""
    field, words = rng.choice(
        (("days", "took more than {} days to arrive"), ("weight_kg", "weighed more than {} kg"))
    )
    sent = [shop.shipments[order.id] for order in shop.orders if order.status == "delivered"]
    ranked = sorted({getattr(each, field) for each in sent}, reverse=True)
    limit = ranked[min(rng.randint(1, 3), len(ranked) - 1)]
    matches = tuple(sorted(each.order_id for each in sent if getattr(each, field) > limit))
    question = f"Which delivered orders from {shop.month} {words.format(limit)}? Give their ids."
    return question, matches


def join(shop: Shop, rng: random.Random) -> tuple[str, Answer]:
    """Orders say who placed them; only the customer's record says the rest."""
    field, values, words = rng.choice(
        (("tier", TIERS, "{} customers"), ("city", CITIES, "customers in {}"))
    )
    held = {getattr(shop.customers[order.customer_id], field) for order in shop.orders}
    value = rng.choice([each for each in values if each in held])
    question = (
        f"What do all the orders from {shop.month} placed by {words.format(value)} come to, "
        "in pounds, whatever their status?"
    )
    wanted = [o for o in shop.orders if getattr(shop.customers[o.customer_id], field) == value]
    return question, round(sum(order.total for order in wanted), 2)


def lookup(shop: Shop, rng: random.Random) -> tuple[str, Answer]:
    if rng.random() < 0.5:
        shipment = rng.choice(list(shop.shipments.values()))
        return f"Which courier carried order {shipment.order_id}?", shipment.courier
    customer = rng.choice(list(shop.customers.values()))
    return f"What tier is customer {customer.id}?", customer.tier


KINDS: dict[str, Callable[[Shop, random.Random], tuple[str, Answer]]] = {
    "total": total,
    "find": find,
    "join": join,
    "lookup": lookup,
}


def make_tasks(split: str, per_kind: int = PER_KIND) -> list[Task]:
    """The split's tasks, a kind at a time in turn, so that a run cut short has some of each."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, not {split!r}")
    return [make_task(split, kind, number) for number in range(per_kind) for kind in KINDS]


def make_task(split: str, kind: str, number: int) -> Task:
    name = f"{split}-{kind}-{number}"
    rng = random.Random(name)
    shop = open_shop(rng)
    question, answer = KINDS[kind](shop, rng)
    return Task(name, kind, question, answer, shop)


def fingerprint(tasks: Iterable[Task]) -> str:
    text = json.dumps([asdict(task) for task in tasks], sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()


def given_answer(output: str) -> str | None:
    """What follows the reply's last ``Answer:``, or ``None`` if it has none."""
    found = ANSWER.findall(output)
    return found[-1].strip(" *`.\t") if found else None


def is_right(answer: Answer, given: str | None) -> bool:
    """Whether ``given`` is the answer: to the penny, the same ids, or the same word."""
    if given is None:
        return False
    if isinstance(answer, tuple):
        return set(ID.findall(given)) == set(answer)
    if isinstance(answer, str):
        return given.casefold() == answer.casefold()
    numbers = NUMBER.findall(given.replace("£", ""))
    return len(numbers) == 1 and abs(float(numbers[0].replace(",", "")) - answer) < 0.005
