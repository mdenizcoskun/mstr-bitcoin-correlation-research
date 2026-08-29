from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm


def asymmetric_correlation(x: pd.Series, y: pd.Series) -> pd.Series:
    pair = pd.concat([x.rename("x"), y.rename("y")], axis=1).dropna()
    return pd.Series(
        {
            "btc_up": pair.loc[pair["y"] >= 0, "x"].corr(pair.loc[pair["y"] >= 0, "y"]),
            "btc_down": pair.loc[pair["y"] < 0, "x"].corr(pair.loc[pair["y"] < 0, "y"]),
        }
    )


def empirical_tail_dependence(x: pd.Series, y: pd.Series, q: float = 0.05) -> pd.Series:
    pair = pd.concat([x.rename("x"), y.rename("y")], axis=1).dropna().rank(pct=True)
    lower = ((pair["x"] <= q) & (pair["y"] <= q)).mean() / q
    upper = ((pair["x"] >= 1 - q) & (pair["y"] >= 1 - q)).mean() / q
    return pd.Series({"lower_tail": lower, "upper_tail": upper})


def quantile_betas(
    x: pd.Series, y: pd.Series, quantiles: tuple[float, ...] = (0.05, 0.25, 0.5, 0.75, 0.95)
) -> pd.DataFrame:
    pair = pd.concat([x.rename("x"), y.rename("y")], axis=1).dropna()
    design = sm.add_constant(pair["y"])
    rows = []
    for q in quantiles:
        fit = sm.QuantReg(pair["x"], design).fit(q=q, max_iter=5000)
        interval = fit.conf_int(alpha=0.05).loc["y"]
        rows.append(
            {
                "quantile": q,
                "alpha": fit.params["const"],
                "beta": fit.params["y"],
                "beta_ci_low": interval.iloc[0],
                "beta_ci_high": interval.iloc[1],
                "n": len(pair),
            }
        )
    return pd.DataFrame(rows).set_index("quantile")


def regime_dependence(x: pd.Series, y: pd.Series, regime: pd.Series) -> pd.DataFrame:
    frame = pd.concat([x.rename("x"), y.rename("y"), regime.rename("regime")], axis=1).dropna()
    rows = []
    for label, group in frame.groupby("regime", observed=True):
        x_values = group["x"].to_numpy(dtype=float)
        y_values = group["y"].to_numpy(dtype=float)
        rows.append(
            {
                "regime": label,
                "n": len(group),
                "correlation": float(np.corrcoef(x_values, y_values)[0, 1]),
                "beta": float(np.cov(x_values, y_values, ddof=1)[0, 1])
                / float(np.var(y_values, ddof=1)),
            }
        )
    return pd.DataFrame(rows).set_index("regime")
