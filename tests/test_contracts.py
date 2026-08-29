from datetime import UTC, datetime, timedelta

import pytest

from mstrbtc.schemas import MarketBar, OptionQuote


def test_market_bar_requires_timezone() -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        MarketBar(
            symbol="MSTR",
            venue="NASDAQ",
            frequency="1d",
            bar_start=datetime(2026, 1, 1),
            bar_end=datetime(2026, 1, 2),
            open=100,
            high=110,
            low=95,
            close=105,
            volume=1_000,
            source="fixture",
        )


def test_option_exercise_style_guard() -> None:
    now = datetime(2026, 1, 1, tzinfo=UTC)
    with pytest.raises(ValueError, match="exercise_style"):
        OptionQuote(
            observation_time=now,
            underlying="MSTR",
            expiry=now + timedelta(days=30),
            strike=100,
            option_type="call",
            exercise_style="bermudan",
            settlement_type="physical",
            bid=1,
            ask=2,
            implied_volatility=0.8,
            delta=0.5,
            source="fixture",
        )


def test_option_mid_is_derived() -> None:
    now = datetime(2026, 1, 1, tzinfo=UTC)
    quote = OptionQuote(
        observation_time=now,
        underlying="BTC",
        expiry=now + timedelta(days=30),
        strike=50_000,
        option_type="call",
        exercise_style="european",
        settlement_type="cash",
        bid=10,
        ask=14,
        implied_volatility=0.6,
        delta=0.5,
        source="fixture",
    )
    assert quote.mid == 12
