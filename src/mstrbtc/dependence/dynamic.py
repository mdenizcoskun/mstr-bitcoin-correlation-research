from __future__ import annotations

import numpy as np
import pandas as pd
from arch import arch_model


def rolling_dependence(x: pd.Series, y: pd.Series, window: int = 60) -> pd.DataFrame:
    pair = pd.concat([x.rename("x"), y.rename("y")], axis=1).dropna()
    out = pd.DataFrame(index=pair.index)
    out["correlation"] = pair["x"].rolling(window).corr(pair["y"])
    out["beta"] = pair["x"].rolling(window).cov(pair["y"]) / pair["y"].rolling(window).var()
    return out


def ewma_correlation(x: pd.Series, y: pd.Series, half_life: float = 20) -> pd.Series:
    pair = pd.concat([x.rename("x"), y.rename("y")], axis=1).dropna()
    cov = pair["x"].ewm(halflife=half_life, adjust=False).cov(pair["y"])
    vx = pair["x"].ewm(halflife=half_life, adjust=False).var()
    vy = pair["y"].ewm(halflife=half_life, adjust=False).var()
    return (cov / np.sqrt(vx * vy)).rename("ewma_correlation")


def kalman_beta(x: pd.Series, y: pd.Series, process_variance: float = 1e-5) -> pd.DataFrame:
    """Random-walk alpha/beta state estimated by a compact Kalman filter."""
    pair = pd.concat([x.rename("x"), y.rename("y")], axis=1).dropna()
    state = np.array([0.0, 1.0])
    cov = np.eye(2)
    measurement_var = max(float(np.var(pair["x"].to_numpy(), ddof=1)) * 0.05, 1e-8)
    q = np.eye(2) * process_variance
    rows = []
    for _, row in pair.iterrows():
        cov = cov + q
        h = np.array([[1.0, row["y"]]])
        innovation = row["x"] - float(h @ state)
        s = float(h @ cov @ h.T + measurement_var)
        gain = cov @ h.T / s
        state = state + gain[:, 0] * innovation
        cov = (np.eye(2) - gain @ h) @ cov
        rows.append((state[0], state[1], innovation, np.sqrt(max(cov[1, 1], 0.0))))
    return pd.DataFrame(
        rows, index=pair.index, columns=["alpha", "beta", "innovation", "beta_std_error"]
    )


def dcc_correlation(x: pd.Series, y: pd.Series, a: float = 0.02, b: float = 0.96) -> pd.Series:
    """Two-asset DCC recursion after univariate GARCH standardization."""
    if a < 0 or b < 0 or a + b >= 1:
        raise ValueError("DCC parameters require a >= 0, b >= 0, and a+b < 1")
    pair = pd.concat([x.rename("x"), y.rename("y")], axis=1).dropna()
    if len(pair) < 80:
        raise ValueError("DCC requires at least 80 observations")
    z = []
    for col in pair:
        fit = arch_model(pair[col] * 100, mean="Constant", vol="GARCH", p=1, q=1).fit(disp="off")
        z.append(np.asarray(fit.std_resid, dtype=float))
    standardized = np.column_stack(z)
    qbar = np.cov(standardized.T)
    q = qbar.copy()
    rho = []
    for t in range(len(standardized)):
        if t > 0:
            prev = standardized[t - 1][:, None]
            q = (1 - a - b) * qbar + a * (prev @ prev.T) + b * q
        denom = np.sqrt(np.outer(np.diag(q), np.diag(q)))
        r = q / denom
        rho.append(r[0, 1])
    return pd.Series(rho, index=pair.index, name="dcc_correlation")


def lead_lag_correlations(x: pd.Series, y: pd.Series, max_lag: int = 10) -> pd.Series:
    return pd.Series(
        {lag: x.corr(y.shift(lag)) for lag in range(-max_lag, max_lag + 1)}, name="correlation"
    )
