"""Turn token counts into money, using prices *you* supply.

ADAPT ships no price list: prices change, differ by contract and region, and a
stale table would make every budget quietly wrong. Register the prices you
pay once and every place that reports token usage also reports ``cost_usd``:

* judge calls (so ``judge_cost_usd`` appears in a report's usage and counts
  toward an optimizer's ``max_cost`` budget), and
* agents whose framework reports tokens but no cost.

Example::

    from adapt_agent.optimization.pricing import set_model_prices, usage_cost

    set_model_prices({
        "my-judge-model": (3.00, 15.00),                    # USD per million tokens
        "my-agent-model": {"input": 0.25, "output": 1.25},
        "*": (1.00, 4.00),                                  # anything not listed
    })
    usage_cost("my-judge-model", {"input_tokens": 1200, "output_tokens": 300})
    # 0.0081
"""

from __future__ import annotations

import math
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

#: The key that prices any model with no entry of its own.
DEFAULT_PRICE_KEY = "*"

_INPUT_NAMES = ("input_tokens", "prompt_tokens", "input_token_count", "prompt_token_count")
_OUTPUT_NAMES = (
    "output_tokens",
    "completion_tokens",
    "output_token_count",
    "candidates_token_count",
)


@dataclass(frozen=True)
class ModelPrice:
    """USD per **million** tokens, input and output."""

    input_per_mtok: float
    output_per_mtok: float

    def cost(self, input_tokens: float, output_tokens: float) -> float:
        return (
            input_tokens * self.input_per_mtok + output_tokens * self.output_per_mtok
        ) / 1_000_000


_PRICES: dict[str, ModelPrice] = {}
_LOCK = threading.Lock()


def price_pair(model: str, raw: Any) -> tuple[Any, Any]:
    """The ``(input, output)`` values of any accepted price form, not yet checked."""
    if isinstance(raw, ModelPrice):
        return raw.input_per_mtok, raw.output_per_mtok
    if isinstance(raw, Mapping):
        unknown = sorted(set(raw) - {"input", "output"})
        if unknown or "input" not in raw or "output" not in raw:
            raise ValueError(
                f"price for {model!r} must be {{'input': ..., 'output': ...}} in USD per "
                f"million tokens, got {dict(raw)!r}"
            )
        return raw["input"], raw["output"]
    if isinstance(raw, (tuple, list)) and len(raw) == 2:
        return raw[0], raw[1]
    raise ValueError(
        f"price for {model!r} must be (input, output) in USD per million tokens, got {raw!r}"
    )


def coerce_price(model: str, raw: Any) -> ModelPrice:
    pair = price_pair(model, raw)
    for value in pair:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"price for {model!r} must be numbers, got {raw!r}")
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"price for {model!r} must be finite and >= 0, got {raw!r}")
    return ModelPrice(float(pair[0]), float(pair[1]))


def coerce_table(prices: Mapping[str, Any]) -> dict[str, ModelPrice]:
    table: dict[str, ModelPrice] = {}
    for model, raw in prices.items():
        if not isinstance(model, str) or not model.strip():
            raise ValueError(f"a price needs a model name, got {model!r}")
        table[model.strip().lower()] = coerce_price(model, raw)
    return table


def set_model_prices(prices: Mapping[str, Any], *, replace: bool = False) -> None:
    """Register what each model costs, in USD per million tokens.

    Args:
        prices: ``{model: (input, output)}``; a value may also be
            ``{"input": ..., "output": ...}`` or a :class:`ModelPrice`. The key
            ``"*"`` prices every model without an entry of its own. Model names
            are matched exactly, ignoring case.
        replace: Drop every price registered before; by default the new
            entries are added to (and override) the existing ones.
    """
    table = coerce_table(prices)
    with _LOCK:
        if replace:
            _PRICES.clear()
        _PRICES.update(table)


def clear_model_prices() -> None:
    """Forget every registered price."""
    with _LOCK:
        _PRICES.clear()


def model_price(model: str | None, prices: Mapping[str, Any] | None = None) -> ModelPrice | None:
    """The price registered for ``model`` (or the ``"*"`` default), else ``None``."""
    if prices is not None:
        table = coerce_table(prices)
    else:
        with _LOCK:
            table = dict(_PRICES)
    if isinstance(model, str) and model.strip().lower() in table:
        return table[model.strip().lower()]
    return table.get(DEFAULT_PRICE_KEY)


def count(usage: Any, names: tuple[str, ...]) -> float:
    for name in names:
        raw = usage.get(name) if isinstance(usage, Mapping) else getattr(usage, name, None)
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            continue
        if math.isfinite(raw) and raw >= 0:
            return float(raw)
    return 0.0


def usage_cost(
    model: str | None, usage: Any, prices: Mapping[str, Any] | None = None
) -> float | None:
    """What ``usage`` cost on ``model``, in USD, or ``None`` without a price.

    Args:
        model: The model the tokens were spent on.
        usage: Anything carrying token counts: a provider ``TokenUsage``, an
            ``extract_usage`` dict, or a vendor usage object
            (``input_tokens`` / ``prompt_tokens`` and ``output_tokens`` /
            ``completion_tokens``).
        prices: A one-off price table in the :func:`set_model_prices` format,
            used instead of the registered one.

    ``None`` -- never ``0.0`` -- when no price applies: an unknown cost must
    not look free to a budget.
    """
    price = model_price(model, prices)
    if price is None or usage is None:
        return None
    return price.cost(count(usage, _INPUT_NAMES), count(usage, _OUTPUT_NAMES))


__all__ = [
    "DEFAULT_PRICE_KEY",
    "ModelPrice",
    "clear_model_prices",
    "model_price",
    "set_model_prices",
    "usage_cost",
]
