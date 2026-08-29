from __future__ import annotations

import pandas as pd

NEW_YORK = "America/New_York"


def ensure_utc_index(obj: pd.Series | pd.DataFrame) -> pd.Series | pd.DataFrame:
    result = obj.copy()
    idx = pd.DatetimeIndex(result.index)
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    else:
        idx = idx.tz_convert("UTC")
    result.index = idx
    return result.sort_index()


def align_daily_to_mstr_close(equity_close: pd.Series, btc_intraday: pd.Series) -> pd.DataFrame:
    """Sample BTC at or before each equity close without looking ahead."""
    equity = ensure_utc_index(equity_close.rename("mstr_close")).dropna()
    btc = ensure_utc_index(btc_intraday.rename("btc_close")).dropna()
    left = equity.reset_index().rename(columns={equity.index.name or "index": "timestamp"})
    right = btc.reset_index().rename(columns={btc.index.name or "index": "btc_timestamp"})
    aligned = pd.merge_asof(
        left.sort_values("timestamp"),
        right.sort_values("btc_timestamp"),
        left_on="timestamp",
        right_on="btc_timestamp",
        direction="backward",
        tolerance=pd.Timedelta("24h"),
    )
    return aligned.set_index("timestamp")


def classify_equity_interval(previous_close: pd.Timestamp, current_open: pd.Timestamp) -> str:
    prev = pd.Timestamp(previous_close)
    curr = pd.Timestamp(current_open)
    if prev.tzinfo is None or curr.tzinfo is None:
        raise ValueError("timestamps must be timezone-aware")
    days = (curr.tz_convert(NEW_YORK).date() - prev.tz_convert(NEW_YORK).date()).days
    return "weekend" if days >= 3 else "overnight"


def point_in_time_join(
    observations: pd.DataFrame,
    facts: pd.DataFrame,
    observation_time: str = "timestamp",
    available_time: str = "available_at",
) -> pd.DataFrame:
    """Attach the latest publicly available fact to each observation."""
    obs = observations.copy()
    fac = facts.copy()
    obs[observation_time] = pd.to_datetime(obs[observation_time], utc=True)
    fac[available_time] = pd.to_datetime(fac[available_time], utc=True)
    result = pd.merge_asof(
        obs.sort_values(observation_time),
        fac.sort_values(available_time),
        left_on=observation_time,
        right_on=available_time,
        direction="backward",
    )
    if result[available_time].notna().any():
        valid = result[available_time].isna() | (result[available_time] <= result[observation_time])
        if not valid.all():
            raise AssertionError("point-in-time join introduced look-ahead")
    return result
