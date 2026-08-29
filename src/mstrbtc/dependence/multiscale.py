from __future__ import annotations

import numpy as np
import pandas as pd
import pywt


def wavelet_band_correlations(
    x: pd.Series, y: pd.Series, wavelet: str = "db4", level: int = 4
) -> pd.Series:
    """Compact multiscale dependence summary using MODWT-like stationary coefficients."""
    pair = pd.concat([x.rename("x"), y.rename("y")], axis=1).dropna()
    max_level = min(level, pywt.swt_max_level(len(pair)))
    if max_level < 1:
        raise ValueError("sample is too short for wavelet decomposition")
    usable = len(pair) - (len(pair) % (2**max_level))
    values = pair.iloc[-usable:]
    wx = pywt.swt(values["x"].to_numpy(), wavelet, level=max_level)
    wy = pywt.swt(values["y"].to_numpy(), wavelet, level=max_level)
    result = {}
    for i, ((_, dx), (_, dy)) in enumerate(zip(wx, wy, strict=True), start=1):
        result[f"detail_level_{i}"] = np.corrcoef(dx, dy)[0, 1]
    result["smooth"] = np.corrcoef(wx[-1][0], wy[-1][0])[0, 1]
    return pd.Series(result, name="wavelet_correlation")
