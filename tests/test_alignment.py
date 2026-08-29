import pandas as pd

from mstrbtc.alignment.market_clock import classify_equity_interval, point_in_time_join


def test_dst_aware_weekend_classification() -> None:
    previous = pd.Timestamp("2026-03-06 16:00", tz="America/New_York")
    current = pd.Timestamp("2026-03-09 09:30", tz="America/New_York")
    assert classify_equity_interval(previous, current) == "weekend"


def test_point_in_time_join_never_looks_ahead() -> None:
    obs = pd.DataFrame({"timestamp": pd.to_datetime(["2026-01-02", "2026-01-04"], utc=True)})
    facts = pd.DataFrame(
        {
            "available_at": pd.to_datetime(["2026-01-03"], utc=True),
            "btc_holdings": [200_000],
        }
    )
    result = point_in_time_join(obs, facts)
    assert pd.isna(result.loc[0, "btc_holdings"])
    assert result.loc[1, "btc_holdings"] == 200_000
