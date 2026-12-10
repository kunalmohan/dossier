import pytest

from dossier.pricing import cost_usd, is_priced
from dossier.types import Usage


def test_cost_uses_per_million_rates():
    usage = Usage(input_tokens=1_000_000, output_tokens=100_000)
    # 1M * $4 + 0.1M * $20
    assert cost_usd("claude-opus-5-5", usage) == pytest.approx(6.0)


def test_cache_tokens_are_priced_separately():
    usage = Usage(cache_read_tokens=1_000_000, cache_write_tokens=1_000_000)
    # read $0.20 + write $5.00 (1.25x of $4)
    assert cost_usd("claude-opus-5-5", usage) == pytest.approx(5.2)


def test_unknown_model_costs_nothing_and_is_flagged():
    assert cost_usd("mystery-model", Usage(input_tokens=10**6)) == 0.0
    assert not is_priced("mystery-model")


def test_usage_addition_and_total():
    a = Usage(1, 2, 3, 4)
    b = Usage(10, 20, 30, 40)
    assert a + b == Usage(11, 22, 33, 44)
    assert (a + b).total_tokens == 110
