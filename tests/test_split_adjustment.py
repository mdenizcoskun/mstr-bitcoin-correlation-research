import pandas as pd


def test_split_adjusted_return_is_continuous() -> None:
    raw = pd.Series([1000.0, 100.0, 105.0], index=pd.date_range("2024-08-07", periods=3, freq="B"))
    split_factor = pd.Series([10.0, 1.0, 1.0], index=raw.index)
    adjusted = raw / split_factor
    assert abs(adjusted.pct_change().iloc[1]) < 1e-12
