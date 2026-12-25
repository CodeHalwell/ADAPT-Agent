"""The made-up shop that the tasks ask about, and the tools that read it."""

from __future__ import annotations

import random
from dataclasses import dataclass

from adapt_agent.harness import RunContext, Tool, tool

STATUSES = ("delivered", "in transit", "cancelled")
TIERS = ("gold", "silver", "standard")
CITIES = ("Leeds", "York", "Hull", "Derby")
COURIERS = ("Swift", "Heron", "Osprey", "Kestrel")
MONTHS = tuple(f"2026-{month:02d}" for month in range(1, 13))


@dataclass(frozen=True)
class Order:
    id: str
    customer_id: str
    status: str
    total: float


@dataclass(frozen=True)
class Shipment:
    order_id: str
    courier: str
    days: int
    weight_kg: float


@dataclass(frozen=True)
class Customer:
    id: str
    tier: str
    city: str


@dataclass(frozen=True)
class Shop:
    """One task's shop. Only ``month`` has orders."""

    month: str
    orders: tuple[Order, ...]
    shipments: dict[str, Shipment]
    customers: dict[str, Customer]


def open_shop(rng: random.Random) -> Shop:
    """A shop with 20 to 40 orders in one month, from 8 to 12 customers."""
    customers = {
        name: Customer(name, rng.choice(TIERS), rng.choice(CITIES))
        for name in (f"C-{number}" for number in rng.sample(range(100, 1000), rng.randint(8, 12)))
    }
    orders = tuple(
        Order(
            f"ORD-{number}",
            rng.choice(list(customers)),
            rng.choice((*STATUSES, "delivered", "delivered")),
            rng.randint(300, 25_000) / 100,
        )
        for number in rng.sample(range(1000, 10_000), rng.randint(20, 40))
    )
    shipments = {
        order.id: Shipment(
            order.id, rng.choice(COURIERS), rng.randint(1, 14), rng.randint(2, 300) / 10
        )
        for order in orders
    }
    return Shop(rng.choice(MONTHS), orders, shipments, customers)


@tool(read_only=True)
def list_orders(ctx: RunContext, month: str) -> list[Order]:
    """Every order placed in a month.

    Args:
        month: The month, as YYYY-MM.
    """
    return list(ctx.deps.orders) if month == ctx.deps.month else []


@tool(read_only=True)
def get_shipment(ctx: RunContext, order_id: str) -> Shipment:
    """How one order was sent: its courier, its days in the post and its weight."""
    return found(ctx.deps.shipments, order_id)


@tool(read_only=True)
def get_customer(ctx: RunContext, customer_id: str) -> Customer:
    """One customer's tier and city."""
    return found(ctx.deps.customers, customer_id)


def found(records: dict, key: str):
    if key not in records:
        raise ValueError(f"there is no {key!r}")
    return records[key]


TOOLS: tuple[Tool, ...] = (list_orders, get_shipment, get_customer)
