"""The agent that ``examples/train.example.yaml`` tunes (offline, no network).

A deliberately small stand-in for "your application": a support-ticket router
with two knobs a training config can reach -- an instruction (a prompt) and a
routing threshold. It makes no model calls, so::

    cd examples
    adapt train train.example.yaml --check                 # validate only
    adapt train train.example.yaml --save-config tuned.yaml

runs anywhere, in a second, with no API key. In a real project ``run`` would
call your agent and ``router`` would be the live framework object the agent is
built from (a Pydantic AI ``Agent``, a CrewAI ``Crew``, ...), in which case most
knobs are discovered automatically and ``parameters:`` only lists the extras.
"""

from __future__ import annotations

_KEYWORDS = {
    "billing": ("invoice", "refund", "charge", "payment", "card"),
    "technical": ("error", "crash", "bug", "install", "login"),
    "account": ("password", "email", "profile", "username", "delete"),
}


class Router:
    """Holds the live knobs the optimizer rewrites in place."""

    #: The instruction the router follows. Only a precise one gets a bare lane.
    instruction = "Route the ticket."
    #: How many keyword hits a lane needs before the router commits to it.
    min_hits = 3


router = Router()


def run(ticket: str) -> str:
    """The system entrypoint: ticket text in, lane out."""
    words = ticket.lower().replace("?", " ").replace(".", " ").replace(",", " ").split()
    hits = {lane: sum(word in keywords for word in words) for lane, keywords in _KEYWORDS.items()}
    lane, count = max(hits.items(), key=lambda item: item[1])
    if count < router.min_hits:
        lane = "general"
    if "one word" not in router.instruction.lower():
        return f"I think this is probably a {lane} question."
    return lane
