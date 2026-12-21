"""Budgets: a cap on what one run may spend, in tokens or in money.

::

    from adapt_agent.harness import Agent, Budget

    agent = Agent(model="anthropic:claude-opus-5-5", budget=Budget(tokens=200_000, cost=0.50))

The run's spend is counted after every model call, summary calls included.
Once it reaches either limit, the run stops with ``stop_reason="budget"``
instead of carrying on: the tool calls in the reply that reached it are
answered as not run, so the history stays valid, and no further model call is
made. A reply that ends the run anyway (a final answer, a refusal) ends it
with its own stop reason. A call is never cut off part-way, so a run can go
past a limit by what its last call spent.

The cost is priced with :mod:`adapt_agent.optimization.pricing`, for the model
the run asks for. ADAPT ships no prices, so a cost budget needs a price
registered for that model, or a ``"*"`` default. Without one the agent refuses
to be built, and refuses to start a run if its model has changed since (a
tuned config can change ``<name>.model``). If a call's cost is unknown all the
same (its price was removed part-way through a run), the run stops as if the
budget were spent: an unknown cost is never taken for a cost of zero. So does
a model call whose provider reported no usage, as some inference servers
don't: its tokens and cost are unknown, so the run stops at the next check
whatever its budget limits. A response an ``around_model`` or
``before_model`` hook gives without calling the model (a cached answer)
costs nothing.

A sub-agent's calls (see :mod:`adapt_agent.harness.subagents`) count against
the budget of every run above it, as they are made, and a cost budget needs a
price for every model that can answer below it too.
"""

from __future__ import annotations

import dataclasses
import math
import threading

from adapt_agent.optimization.pricing import model_price
from adapt_agent.optimization.providers import TokenUsage


@dataclasses.dataclass(frozen=True)
class Budget:
    """The most one run may spend: ``Agent(budget=Budget(tokens=..., cost=...))``.

    The name is not ``max_tokens``, which is a provider setting for one reply.

    Args:
        tokens: Most tokens, input plus output, summed over the run's model
            calls as they are billed (each call's input includes the
            conversation so far). ``None``: no token limit.
        cost: Most money, in USD, priced with
            :func:`~adapt_agent.optimization.pricing.usage_cost` for the model
            the run asks for. ``None``: no cost limit.

    A budget is a limit, not a setting to tune, so it is not among the agent's
    :meth:`~adapt_agent.harness.Agent.parameters`.
    """

    tokens: int | None = None
    cost: float | None = None

    def __post_init__(self) -> None:
        tokens, cost = self.tokens, self.cost
        if tokens is not None and (
            isinstance(tokens, bool) or not isinstance(tokens, int) or tokens < 1
        ):
            raise ValueError(f"Budget tokens must be a positive integer, not {tokens!r}")
        if cost is not None and (
            isinstance(cost, bool)
            or not isinstance(cost, (int, float))
            or not math.isfinite(cost)
            or cost <= 0
        ):
            raise ValueError(f"Budget cost must be a positive number of USD, not {cost!r}")
        if tokens is None and cost is None:
            raise ValueError("a Budget needs tokens, cost or both")


def require_price(budget: Budget | None, model: str, *, agent: str) -> None:
    """Refuse a cost budget when no price is known for ``model``.

    Called when the agent is built and again when each run starts, with the
    model the run will ask for: the budget fails closed.
    """
    if budget is None or budget.cost is None or model_price(model) is not None:
        return
    raise ValueError(
        f"agent {agent!r} has a cost budget, but no price is known for model {model!r}, so the "
        "budget could not be kept; register its price with "
        "adapt_agent.optimization.pricing.set_model_prices"
    )


class Spend:
    """What one run has spent so far: its tokens and their cost.

    Internal. This is the one place a run keeps its spend: the loop adds every
    model call to it, and checks the budget against it before each model call
    and before running the tools a reply asked for. A sub-agent's run (see
    :mod:`adapt_agent.harness.subagents`) keeps a spend whose ``parent`` is the
    spend of the run that called it: whatever is added to the child's is added
    to the parent's as it happens, so the parent's budget, its
    :class:`~adapt_agent.harness.result.RunResult` and the budgets of the runs
    above it count the child's calls too, whether the child finishes, stops
    early or fails. Adding is thread-safe, as tools that run concurrently may
    add at once.

    Args:
        parent: The spend of the run that called this one as a sub-agent, or
            ``None`` for a top-level run.
    """

    def __init__(self, parent: Spend | None = None) -> None:
        self._lock = threading.Lock()
        #: Where everything added here is added too (see the class docstring).
        self.parent = parent
        #: Everything added, summed; ``cost_usd`` is that of the calls with a known price.
        self.usage = TokenUsage()
        #: Whether anything was added whose cost is unknown.
        self.unpriced = False
        #: Whether a provider reported no usage for a call, so its tokens and cost are unknown.
        self.unmetered = False
        # The provider calls of model calls in progress, here and below (see :meth:`hold`).
        self._held: list[list[tuple[str, TokenUsage | None]]] = []

    def add(self, usage: TokenUsage, cost: float | None) -> None:
        """Add ``usage`` (one call's, or a child run's total) and what it cost,
        ``None`` when that is unknown, here and to the :attr:`parent` spend."""
        with self._lock:
            self.usage = self.usage.plus(dataclasses.replace(usage, cost_usd=cost))
            if cost is None:
                self.unpriced = True
        if self.parent is not None:  # outside the lock: each spend takes only its own
            self.parent.add(usage, cost)

    def add_unmetered(self) -> None:
        """Note a model call whose provider reported no usage, here and in
        the :attr:`parent` spend: what it spent is unknown, so any budget
        counts as reached from now on."""
        with self._lock:
            self.unmetered = True
        if self.parent is not None:
            self.parent.add_unmetered()

    def hold(self, made: list[tuple[str, TokenUsage | None]]) -> None:
        """Note ``made``, the provider calls of a model call in progress, here
        and in the :attr:`parent` spend, until :meth:`release`.

        Each call is ``(model, usage)``, appended as it returns. A model call's
        calls are added only once it ends, after its hooks, but they were spent
        as they returned: :meth:`held` lets a budget check count them already,
        so a sub-agent running beside another sees what the other has spent.
        """
        with self._lock:
            self._held.append(made)
        if self.parent is not None:
            self.parent.hold(made)

    def release(self, made: list[tuple[str, TokenUsage | None]]) -> None:
        """Stop holding ``made`` (see :meth:`hold`), here and in the :attr:`parent` spend."""
        with self._lock:
            self._held = [each for each in self._held if each is not made]
        if self.parent is not None:
            self.parent.release(made)

    def held(self) -> list[tuple[str, TokenUsage | None]]:
        """Every provider call held here (see :meth:`hold`), not yet added."""
        with self._lock:
            return [call for made in self._held for call in made]

    def copy(self) -> Spend:
        """A detached copy (no parent), to work out what a call would bring it to."""
        out = Spend()
        with self._lock:
            out.usage, out.unpriced, out.unmetered = self.usage, self.unpriced, self.unmetered
        return out

    @property
    def tokens(self) -> int:
        """Input plus output tokens spent."""
        return self.usage.total_tokens

    @property
    def cost(self) -> float | None:
        """USD spent, or ``None`` unless the cost of every call is known: the
        sum of the known ones would pass for less than was spent."""
        return None if self.unpriced or self.unmetered else self.usage.cost_usd

    @property
    def reported(self) -> TokenUsage:
        """:attr:`usage`, with :attr:`cost` as its cost."""
        return dataclasses.replace(self.usage, cost_usd=self.cost)

    def reached(self, budget: Budget | None) -> str | None:
        """Which of ``budget``'s limits this spend has reached, in words, or
        ``None`` if neither."""
        if budget is None:
            return None
        if self.unmetered:
            return "a model call did not report its usage"
        if budget.tokens is not None and self.tokens >= budget.tokens:
            return f"{self.tokens} tokens spent of a budget of {budget.tokens}"
        if budget.cost is not None:
            if self.unpriced:
                return "the cost of a model call is unknown"
            spent = self.usage.cost_usd or 0.0
            if spent >= budget.cost:
                return f"${spent:.6f} spent of a budget of ${budget.cost:g}"
        return None


__all__ = ["Budget", "Spend", "require_price"]
