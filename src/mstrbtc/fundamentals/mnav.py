from __future__ import annotations

import numpy as np
import pandas as pd

MNAV_CHANGE_DATE = pd.Timestamp("2026-07-23", tz="UTC")


def strategy_methodology_version(timestamp: pd.Timestamp) -> str:
    ts = pd.Timestamp(timestamp)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    else:
        ts = ts.tz_convert("UTC")
    return "strategy_legacy_pre_2026_07_23" if ts < MNAV_CHANGE_DATE else "strategy_net_bps_v2"


def compute_mnav_family(
    frame: pd.DataFrame, software_value: float | pd.Series = 0.0
) -> pd.DataFrame:
    """Compute internally consistent synthetic MSTR and research mNAV definitions."""
    required = {
        "mstr_price",
        "btc_price",
        "btc_holdings",
        "diluted_shares",
        "fully_diluted_shares",
        "debt_like_claims",
        "preferred_claims",
        "usd_reserve",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    out = frame.copy()
    out["btc_reserve_value"] = out["btc_holdings"] * out["btc_price"]
    out["gross_bps_usd"] = out["btc_reserve_value"] / out["diluted_shares"]
    out["net_btc_value"] = (
        out["btc_reserve_value"]
        + out["usd_reserve"]
        - out["debt_like_claims"]
        - out["preferred_claims"]
    )
    out["net_bps_usd"] = out["net_btc_value"] / out["fully_diluted_shares"]
    out["research_gross_mnav"] = out["mstr_price"] / out["gross_bps_usd"]
    out["research_net_mnav"] = out["mstr_price"] / out["net_bps_usd"]
    out["research_fully_diluted_mnav"] = (
        out["mstr_price"] * out["fully_diluted_shares"] / out["net_btc_value"]
    )
    market_cap = out["mstr_price"] * out["fully_diluted_shares"]
    out["research_software_adjusted_mnav"] = (market_cap - software_value) / out["net_btc_value"]
    # This is an accounting-implied price elasticity, not a return-regression beta.
    out["balance_sheet_btc_elasticity"] = out["btc_reserve_value"] / market_cap
    # Backward-compatible alias retained for existing notebooks.
    out["balance_sheet_sensitivity"] = out["balance_sheet_btc_elasticity"]
    out["strategy_methodology_version"] = [strategy_methodology_version(x) for x in out.index]
    return out.replace([np.inf, -np.inf], np.nan)


def decompose_mstr_returns(frame: pd.DataFrame) -> pd.DataFrame:
    required = {"mstr_price", "net_bps_usd", "research_net_mnav"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    result = pd.DataFrame(index=frame.index)
    result["mstr_return"] = np.log(frame["mstr_price"]).diff()
    result["net_bps_return"] = np.log(frame["net_bps_usd"]).diff()
    result["mnav_change"] = np.log(frame["research_net_mnav"]).diff()
    result["identity_error"] = (
        result["mstr_return"] - result["net_bps_return"] - result["mnav_change"]
    )
    result["mstr_residual"] = result["mstr_return"] - result["net_bps_return"]
    return result
