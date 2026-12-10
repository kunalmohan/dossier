"""Token prices and cost arithmetic.

Prices are USD per million tokens and mirror Anthropic's published first-party rates.
They are kept in one table so a price change is a one-line edit. Unknown models cost
nothing in the table rather than guessing, and the tracer marks such runs as unpriced.
"""

from __future__ import annotations

from dataclasses import dataclass

from dossier.types import Usage


@dataclass(frozen=True)
class Price:
    input: float
    output: float
    cache_read: float
    cache_write: float


def _price(input_: float, output: float, cache_read: float) -> Price:
    # A cache write costs 1.25x the base input price (5-minute TTL).
    return Price(input_, output, cache_read, round(input_ * 1.25, 4))


PRICES: dict[str, Price] = {
    "claude-fable-5-2": _price(8.00, 40.00, 0.20),
    "claude-opus-5-5": _price(4.00, 20.00, 0.20),
    "claude-sonnet-5-5": _price(2.00, 10.00, 0.10),
    "claude-haiku-5-5": _price(0.10, 0.50, 0.01),
}


def is_priced(model: str) -> bool:
    return model in PRICES


def cost_usd(model: str, usage: Usage) -> float:
    price = PRICES.get(model)
    if price is None:
        return 0.0
    return (
        usage.input_tokens * price.input
        + usage.output_tokens * price.output
        + usage.cache_read_tokens * price.cache_read
        + usage.cache_write_tokens * price.cache_write
    ) / 1_000_000
