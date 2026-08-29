from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_selection import mutual_info_regression

COMPATIBLE_TYPES = {
    "return": {"return"},
    "volatility": {"volatility"},
    "volatility_change": {"volatility_change"},
    "yield_change": {"yield_change"},
    "ratio_change": {"ratio_change", "spread_change"},
    "spread_change": {"spread_change", "ratio_change"},
    "level": {"level"},
}


def validate_comparison(
    left_type: str, right_type: str, stationarity_checked: bool = False
) -> None:
    if right_type not in COMPATIBLE_TYPES.get(left_type, set()):
        raise ValueError(f"incompatible series types: {left_type} vs {right_type}")
    if left_type == "level" and not stationarity_checked:
        raise ValueError("level comparisons require a stationarity or cointegration check")


def _paired(x: pd.Series, y: pd.Series) -> pd.DataFrame:
    return (
        pd.concat([x.rename("x"), y.rename("y")], axis=1)
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
    )


def distance_correlation(x: pd.Series, y: pd.Series) -> float:
    pair = _paired(x, y)
    if len(pair) < 3:
        return float("nan")
    a = np.abs(pair["x"].to_numpy()[:, None] - pair["x"].to_numpy()[None, :])
    b = np.abs(pair["y"].to_numpy()[:, None] - pair["y"].to_numpy()[None, :])
    a -= a.mean(axis=0)[None, :] + a.mean(axis=1)[:, None] - a.mean()
    b -= b.mean(axis=0)[None, :] + b.mean(axis=1)[:, None] - b.mean()
    dcov2 = np.mean(a * b)
    dvar_x = np.mean(a * a)
    dvar_y = np.mean(b * b)
    return float(np.sqrt(max(dcov2, 0) / np.sqrt(dvar_x * dvar_y)))


def correlation_atlas(
    x: pd.Series,
    y: pd.Series,
    left_type: str = "return",
    right_type: str = "return",
    stationarity_checked: bool = False,
) -> pd.Series:
    validate_comparison(left_type, right_type, stationarity_checked)
    pair = _paired(x, y)
    if len(pair) < 5:
        raise ValueError("at least five paired observations are required")
    mi = mutual_info_regression(pair[["x"]].to_numpy(), pair["y"].to_numpy(), random_state=42)[0]
    return pd.Series(
        {
            "n": len(pair),
            "pearson": pair.corr(method="pearson").iloc[0, 1],
            "spearman": pair.corr(method="spearman").iloc[0, 1],
            "kendall": pair.corr(method="kendall").iloc[0, 1],
            "distance_correlation": distance_correlation(pair["x"], pair["y"]),
            "mutual_information": float(mi),
        }
    )


def partial_correlation(x: pd.Series, y: pd.Series, controls: pd.DataFrame) -> float:
    data = pd.concat([x.rename("x"), y.rename("y"), controls], axis=1).dropna()
    if len(data) <= controls.shape[1] + 3:
        raise ValueError("insufficient observations for partial correlation")
    design = np.column_stack([np.ones(len(data)), data[controls.columns].to_numpy()])
    rx = data["x"].to_numpy() - design @ np.linalg.lstsq(design, data["x"], rcond=None)[0]
    ry = data["y"].to_numpy() - design @ np.linalg.lstsq(design, data["y"], rcond=None)[0]
    return float(np.corrcoef(rx, ry)[0, 1])


def block_bootstrap_correlation(
    x: pd.Series,
    y: pd.Series,
    block_size: int = 10,
    n_boot: int = 500,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    pair = _paired(x, y)
    n = len(pair)
    if n < 2 * block_size:
        raise ValueError("sample must contain at least two blocks")
    rng = np.random.default_rng(seed)
    estimates: list[float] = []
    values = pair.to_numpy()
    for _ in range(n_boot):
        chunks: list[np.ndarray] = []
        while sum(len(c) for c in chunks) < n:
            start = rng.integers(0, n - block_size + 1)
            chunks.append(values[start : start + block_size])
        sample = np.concatenate(chunks)[:n]
        estimates.append(float(np.corrcoef(sample[:, 0], sample[:, 1])[0, 1]))
    alpha = (1 - confidence) / 2
    return (
        float(np.corrcoef(pair["x"].to_numpy(), pair["y"].to_numpy())[0, 1]),
        float(np.quantile(estimates, alpha)),
        float(np.quantile(estimates, 1 - alpha)),
    )


def benjamini_hochberg(pvalues: pd.Series) -> pd.Series:
    p = pvalues.dropna().sort_values()
    n = len(p)
    adjusted = pd.Series(index=p.index, dtype=float)
    running = 1.0
    for rank in range(n, 0, -1):
        idx = p.index[rank - 1]
        running = min(running, p.iloc[rank - 1] * n / rank)
        adjusted.loc[idx] = running
    return adjusted.reindex(pvalues.index)


def fisher_correlation_difference(r1: float, n1: int, r2: float, n2: int) -> tuple[float, float]:
    z = (np.arctanh(r1) - np.arctanh(r2)) / np.sqrt(1 / (n1 - 3) + 1 / (n2 - 3))
    return float(z), float(2 * stats.norm.sf(abs(z)))
