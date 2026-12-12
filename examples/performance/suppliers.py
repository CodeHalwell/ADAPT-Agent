"""Resolve a supplier from an invoice or refer it for manual review."""

from difflib import get_close_matches

from adapt_agent.optimization import OptimizableAgent, Parameter, ParameterKind

CATALOGUE = (
    "Beacon Office Supplies",
    "Copper Lane Coffee",
    "Eastmere Transport",
    "Fennel Street Foods",
    "Grey Oak Joinery",
    "Hilltop Packaging",
    "Ivory Coast Print",
    "Juniper Design",
    "Kingfisher Signs",
    "Larchfield Lighting",
    "Maple Grove Bakery",
    "Northport Couriers",
    "Orchard Hill Events",
    "Pinewood Plastics",
    "Quayside Imports",
    "Riverbend Books",
    "Silver Birch Textiles",
    "Tidemill Engineering",
    "Union Square Florists",
    "Vale Road Motors",
    "Westgate Stationery",
    "Yellow Finch Media",
    "Amber Mill Carpets",
    "Bridge End Cycles",
)


class SupplierMatcher:
    cutoff = 0.6

    def match(self, name: str) -> str:
        matches = get_close_matches(name.title(), CATALOGUE, n=1, cutoff=self.cutoff)
        return matches[0] if matches else "review"

    def agent(self) -> OptimizableAgent:
        cutoff = Parameter(
            "supplier.cutoff",
            ParameterKind.ROUTING,
            candidates=[0.6, 0.75, 0.85, 0.9, 1.0],
            getter=lambda: self.cutoff,
            setter=lambda value: setattr(self, "cutoff", value),
        )
        return OptimizableAgent.from_callable(self.match, parameters=[cutoff], name="suppliers")
