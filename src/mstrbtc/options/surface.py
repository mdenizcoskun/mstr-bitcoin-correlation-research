from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d

TARGET_TENORS = (7, 14, 30, 60, 90, 180)


def clean_option_quotes(quotes: pd.DataFrame, max_relative_spread: float = 0.5) -> pd.DataFrame:
    required = {
        "observation_time",
        "expiry",
        "option_type",
        "exercise_style",
        "bid",
        "ask",
        "implied_volatility",
        "delta",
    }
    missing = required - set(quotes.columns)
    if missing:
        raise ValueError(f"missing option columns: {sorted(missing)}")
    out = quotes.copy()
    out["observation_time"] = pd.to_datetime(out["observation_time"], utc=True)
    out["expiry"] = pd.to_datetime(out["expiry"], utc=True)
    out["mid"] = (out["bid"] + out["ask"]) / 2
    out["relative_spread"] = (out["ask"] - out["bid"]) / out["mid"].replace(0, np.nan)
    out["tenor_days"] = (out["expiry"] - out["observation_time"]).dt.total_seconds() / 86400
    mask = (
        (out["ask"] >= out["bid"])
        & (out["bid"] > 0)
        & out["implied_volatility"].gt(0)
        & out["relative_spread"].le(max_relative_spread)
        & out["tenor_days"].gt(0)
    )
    return out.loc[mask].copy()


def interpolate_total_variance(
    tenors_days: pd.Series | np.ndarray,
    implied_vols: pd.Series | np.ndarray,
    target_tenors: tuple[int, ...] = TARGET_TENORS,
) -> pd.Series:
    tenors = np.asarray(tenors_days, dtype=float)
    vols = np.asarray(implied_vols, dtype=float)
    order = np.argsort(tenors)
    tenors = tenors[order]
    total_variance = vols[order] ** 2 * tenors / 365.0
    unique, idx = np.unique(tenors, return_index=True)
    if len(unique) < 2:
        raise ValueError("at least two unique tenors are required")
    fn = interp1d(unique, total_variance[idx], bounds_error=False, fill_value=np.nan)
    targets = np.asarray(target_tenors, dtype=float)
    interpolated = fn(targets)
    iv = np.sqrt(interpolated / (targets / 365.0))
    return pd.Series(iv, index=pd.Index(target_tenors, name="tenor_days"), name="atm_iv")


def _nearest_delta(group: pd.DataFrame, target: float, option_type: str) -> float:
    candidates = group[group["option_type"] == option_type]
    if candidates.empty:
        return float("nan")
    target_delta = target if option_type == "call" else -target
    row = candidates.iloc[(candidates["delta"] - target_delta).abs().argmin()]
    return float(row["implied_volatility"])


def option_surface_features(quotes: pd.DataFrame) -> pd.DataFrame:
    clean = clean_option_quotes(quotes)
    rows = []
    for (time, underlying, expiry), group in clean.groupby(
        ["observation_time", "underlying", "expiry"], observed=True
    ):
        atm_row = group.iloc[group["delta"].abs().sub(0.5).abs().argmin()]
        call25 = _nearest_delta(group, 0.25, "call")
        put25 = _nearest_delta(group, 0.25, "put")
        atm = float(atm_row["implied_volatility"])
        forward = (
            float(group["forward_price"].dropna().median())
            if group["forward_price"].notna().any()
            else np.nan
        )
        rows.append(
            {
                "observation_time": time,
                "underlying": underlying,
                "expiry": expiry,
                "tenor_days": group["tenor_days"].median(),
                "exercise_style": group["exercise_style"].iloc[0],
                "atm_iv": atm,
                "rr25": call25 - put25,
                "bf25": (call25 + put25) / 2 - atm,
                "forward_price": forward,
            }
        )
    return pd.DataFrame(rows)


def carry_implied_forward_mnav(
    mstr_spot: float,
    btc_spot: float,
    net_btc_per_share: float,
    rate: float,
    tenor_years: float,
    mstr_forward: float | None = None,
    btc_forward: float | None = None,
    exercise_adjusted: bool = False,
) -> tuple[str, float]:
    if mstr_forward is not None and btc_forward is not None and exercise_adjusted:
        return "option_implied_forward_mnav", mstr_forward / (net_btc_per_share * btc_forward)
    mstr_carry = mstr_spot * np.exp(rate * tenor_years)
    btc_carry = btc_spot * np.exp(rate * tenor_years)
    return "carry_implied_forward_mnav", mstr_carry / (net_btc_per_share * btc_carry)
