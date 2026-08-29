from __future__ import annotations

import numpy as np
import pandas as pd


def perpetual_features(frame: pd.DataFrame, window: int = 30) -> pd.DataFrame:
    required = {"perp_price", "index_price", "funding", "open_interest"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    out = frame.copy()
    out["perp_basis"] = np.log(out["perp_price"] / out["index_price"])
    mean = out["funding"].rolling(window, min_periods=max(5, window // 3)).mean()
    std = out["funding"].rolling(window, min_periods=max(5, window // 3)).std()
    out["funding_z"] = (out["funding"] - mean) / std.replace(0, np.nan)
    out["oi_change"] = np.log(out["open_interest"]).diff()
    out["price_change"] = np.log(out["perp_price"]).diff()
    conditions = [
        (out["price_change"] >= 0) & (out["oi_change"] >= 0),
        (out["price_change"] >= 0) & (out["oi_change"] < 0),
        (out["price_change"] < 0) & (out["oi_change"] >= 0),
        (out["price_change"] < 0) & (out["oi_change"] < 0),
    ]
    labels = ["position_build_up", "short_covering", "short_build_up", "long_deleveraging"]
    out["price_oi_regime"] = np.select(conditions, labels, default="unknown")
    return out
