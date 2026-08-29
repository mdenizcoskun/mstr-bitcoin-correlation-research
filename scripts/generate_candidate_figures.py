from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from mstrbtc.dependence.core import block_bootstrap_correlation, correlation_atlas
from mstrbtc.dependence.dynamic import kalman_beta, rolling_dependence
from mstrbtc.dependence.tail import quantile_betas, regime_dependence
from mstrbtc.fundamentals.mnav import compute_mnav_family, decompose_mstr_returns
from mstrbtc.options.surface import option_surface_features

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "figures" / "candidates"
NAVY = "#14213D"
ORANGE = "#F7931A"
BLUE = "#3A86FF"
TEAL = "#2A9D8F"
RED = "#D1495B"
GRAY = "#6B7280"
PUBLISH = ROOT / "docs" / "assets"
PUBLISHED_FIGURES = {
    "02_return_dependence_scatter.png",
    "03_rolling_correlation_horizons.png",
    "04_dynamic_beta_and_betagap.png",
    "08_realized_volatility_amplification.png",
    "10_quantile_beta_profile.png",
}


def setup() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    PUBLISH.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="talk")
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 180,
            "axes.titleweight": "bold",
            "axes.titlesize": 15,
            "axes.labelsize": 11,
            "legend.fontsize": 9,
            "font.family": "DejaVu Sans",
        }
    )


def finish(fig: plt.Figure, filename: str) -> None:
    fig.text(
        0.01,
        0.005,
        "Synthetic fixture • descriptive research only • not an investment signal",
        fontsize=7,
        color=GRAY,
    )
    fig.tight_layout(rect=(0, 0.025, 1, 1))
    fig.savefig(OUT / filename, bbox_inches="tight", facecolor="white")
    if filename in PUBLISHED_FIGURES:
        fig.savefig(PUBLISH / filename, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def rolling_fisher_interval(
    correlation: pd.Series, window: int, confidence: float = 0.95
) -> tuple[pd.Series, pd.Series]:
    """Pointwise Fisher-z interval; descriptive, not simultaneous."""
    critical = 1.96 if confidence == 0.95 else 1.645
    clipped = correlation.clip(-0.999999, 0.999999)
    z = np.arctanh(clipped)
    error = critical / np.sqrt(window - 3)
    return np.tanh(z - error), np.tanh(z + error)


def rolling_beta_interval(x: pd.Series, y: pd.Series, window: int) -> pd.DataFrame:
    pair = pd.concat([x.rename("x"), y.rename("y")], axis=1).dropna()
    beta = pair["x"].rolling(window).cov(pair["y"]) / pair["y"].rolling(window).var()
    alpha = pair["x"].rolling(window).mean() - beta * pair["y"].rolling(window).mean()
    residual = pair["x"] - alpha - beta * pair["y"]
    residual_variance = residual.rolling(window).var()
    y_ss = pair["y"].rolling(window).var() * (window - 1)
    standard_error = np.sqrt(residual_variance / y_ss)
    return pd.DataFrame(
        {"beta": beta, "low": beta - 1.96 * standard_error, "high": beta + 1.96 * standard_error}
    )


def main() -> None:
    setup()
    daily = pd.read_parquet(ROOT / "data" / "sample" / "daily_sample.parquet")
    options = pd.read_parquet(ROOT / "data" / "sample" / "option_sample.parquet")
    nav = compute_mnav_family(daily, software_value=1.5e9)
    dates = daily.index.tz_convert(None)

    # 01 — normalized paths
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(
        dates,
        daily["btc_price"] / daily["btc_price"].iloc[0] * 100,
        label="BTC",
        color=ORANGE,
        lw=2,
    )
    ax.plot(
        dates,
        daily["mstr_price"] / daily["mstr_price"].iloc[0] * 100,
        label="MSTR",
        color=NAVY,
        lw=2,
    )
    ax.plot(
        dates,
        daily["qqq_price"] / daily["qqq_price"].iloc[0] * 100,
        label="QQQ",
        color=GRAY,
        lw=1.3,
    )
    ax.set(title="Normalized Price Paths", ylabel="Index (start = 100)")
    ax.legend(ncol=3, frameon=False)
    finish(fig, "01_normalized_price_paths.png")

    # 02 — return dependence with robust summary statistics
    fig, ax = plt.subplots(figsize=(8, 7))
    up = daily["btc_spot_return"] >= 0
    ax.scatter(
        daily.loc[up, "btc_spot_return"],
        daily.loc[up, "mstr_return"],
        s=18,
        alpha=0.32,
        color=TEAL,
        label="BTC up day",
    )
    ax.scatter(
        daily.loc[~up, "btc_spot_return"],
        daily.loc[~up, "mstr_return"],
        s=18,
        alpha=0.32,
        color=RED,
        label="BTC down day",
    )
    sns.regplot(
        data=daily,
        x="btc_spot_return",
        y="mstr_return",
        scatter=False,
        line_kws={"color": NAVY, "lw": 2},
        ci=95,
        ax=ax,
    )
    atlas = correlation_atlas(daily["mstr_return"], daily["btc_spot_return"])
    rho, rho_low, rho_high = block_bootstrap_correlation(
        daily["mstr_return"], daily["btc_spot_return"], n_boot=500
    )
    beta = np.cov(daily["mstr_return"], daily["btc_spot_return"], ddof=1)[0, 1] / np.var(
        daily["btc_spot_return"], ddof=1
    )
    ax.text(
        0.04,
        0.93,
        f"Pearson {rho:.2f} [{rho_low:.2f}, {rho_high:.2f}]\n"
        f"Spearman {atlas['spearman']:.2f}  |  OLS beta {beta:.2f}  |  n={int(atlas['n'])}",
        transform=ax.transAxes,
        color=NAVY,
        weight="bold",
        va="top",
    )
    ax.set(title="MSTR–BTC Daily Return Dependence", xlabel="BTC return", ylabel="MSTR return")
    ax.legend(frameon=False, loc="lower right")
    finish(fig, "02_return_dependence_scatter.png")

    # 03 — rolling correlation term structure
    fig, ax = plt.subplots(figsize=(12, 6))
    rolling_correlations: dict[int, pd.Series] = {}
    for window, color in zip((20, 60, 120, 252), (ORANGE, BLUE, TEAL, NAVY), strict=True):
        corr = rolling_dependence(daily["mstr_return"], daily["btc_spot_return"], window)[
            "correlation"
        ]
        rolling_correlations[window] = corr
        ax.plot(dates, corr, label=f"{window}d", color=color, lw=1.7)
        if window == 60:
            low, high = rolling_fisher_interval(corr, window)
            ax.fill_between(dates, low, high, color=BLUE, alpha=0.12, label="60d pointwise 95% CI")
    ax.axhline(0, color="black", lw=0.7)
    ax.set(title="Rolling Correlation Across Horizons", ylabel="Correlation", ylim=(-0.1, 1.02))
    regime_changes = daily["true_beta"].diff().abs() > 0.20
    for event_date in dates[regime_changes.to_numpy()]:
        ax.axvline(event_date, color=GRAY, lw=0.7, ls=":", alpha=0.55)
    ax.legend(ncol=3, frameon=False)
    ax.text(
        0.01,
        0.03,
        f"n={len(daily)}; blank starts require a full window",
        transform=ax.transAxes,
        fontsize=9,
    )
    finish(fig, "03_rolling_correlation_horizons.png")

    # 04 — observed beta versus balance-sheet sensitivity
    rolling = rolling_dependence(daily["mstr_return"], daily["btc_spot_return"], 60)
    rolling_ci = rolling_beta_interval(daily["mstr_return"], daily["btc_spot_return"], 60)
    kalman = kalman_beta(daily["mstr_return"], daily["btc_spot_return"])
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    ax1.plot(dates, rolling["beta"], label="60d return beta", color=BLUE, lw=1.6)
    ax1.fill_between(dates, rolling_ci["low"], rolling_ci["high"], color=BLUE, alpha=0.12)
    ax1.plot(dates, kalman["beta"], label="Kalman return beta", color=ORANGE, lw=1.5)
    ax1.fill_between(
        dates,
        kalman["beta"] - 1.96 * kalman["beta_std_error"],
        kalman["beta"] + 1.96 * kalman["beta_std_error"],
        color=ORANGE,
        alpha=0.10,
    )
    balance = nav["balance_sheet_btc_elasticity"].where(nav["net_btc_value"] > 0)
    ax1.plot(dates, balance, label="Balance-sheet-implied BTC elasticity", color=NAVY, lw=1.5)
    ax1.axvline(pd.Timestamp("2026-07-23"), color=GRAY, ls=":", lw=1, label="mNAV method change")
    ax1.set(
        title="Return Beta versus Accounting-Implied BTC Elasticity", ylabel="Exposure estimate"
    )
    ax1.legend(ncol=3, frameon=False)
    gap = rolling["beta"] - balance
    ax2.fill_between(dates, 0, gap, where=gap >= 0, color=TEAL, alpha=0.6, label="Positive gap")
    ax2.fill_between(dates, 0, gap, where=gap < 0, color=RED, alpha=0.6, label="Negative gap")
    ax2.axhline(0, color="black", lw=0.7)
    ax2.set(title="ExposureGap: Return Beta − Balance-Sheet Elasticity", ylabel="ExposureGap")
    ax2.legend(frameon=False)
    finish(fig, "04_dynamic_beta_and_betagap.png")

    # 05 — mNAV family
    fig, ax = plt.subplots(figsize=(12, 6))
    series = {
        "Gross mNAV": ("research_gross_mnav", ORANGE),
        "Net mNAV": ("research_net_mnav", BLUE),
        "Fully diluted mNAV": ("research_fully_diluted_mnav", NAVY),
        "Software-adjusted mNAV": ("research_software_adjusted_mnav", TEAL),
    }
    denominator_floor = nav["net_btc_value"].abs().median() * 0.05
    valid_nav = nav.where(nav["net_btc_value"] > denominator_floor)
    positive_values = valid_nav[[column for column, _ in series.values()]].where(lambda x: x > 0)
    for label, (column, color) in series.items():
        ax.plot(dates, positive_values[column], label=label, color=color, lw=1.6)
    ax.axhline(1, color="black", ls="--", lw=0.8)
    ax.set_yscale("log")
    ax.set(
        title="Research mNAV Family (Valid Positive Denominator Domain)",
        ylabel="mNAV multiple (log scale)",
    )
    ax.legend(ncol=2, frameon=False)
    finish(fig, "05_mnav_family.png")

    # 06 — return decomposition
    valid_for_decomposition = nav.where((nav["net_bps_usd"] > 0) & (nav["research_net_mnav"] > 0))
    decomposition = decompose_mstr_returns(valid_for_decomposition)
    monthly = decomposition.resample("ME").sum(min_count=10)
    tail = monthly.iloc[-18:]
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(
        tail.index.tz_convert(None),
        tail["net_bps_return"],
        width=18.0,
        color=ORANGE,
        alpha=0.8,
        label="Net BTC/share contribution",
    )
    ax.bar(
        tail.index.tz_convert(None),
        tail["mnav_change"],
        bottom=tail["net_bps_return"],
        width=18.0,
        color=BLUE,
        alpha=0.75,
        label="mNAV contribution",
    )
    ax.plot(
        tail.index.tz_convert(None),
        tail["mstr_return"],
        color=NAVY,
        lw=1.4,
        label="Observed MSTR return",
    )
    ax.axhline(0, color="black", lw=0.7)
    max_error = decomposition["identity_error"].abs().max()
    ax.set(
        title=(
            "Non-Overlapping Monthly MSTR Return Decomposition | "
            f"max identity error={max_error:.1e}"
        ),
        ylabel="Log return",
    )
    ax.legend(ncol=3, frameon=False)
    finish(fig, "06_mstr_return_decomposition.png")

    # 07 — funding regimes
    funding_z = (daily["funding"] - daily["funding"].rolling(60).mean()) / daily["funding"].rolling(
        60
    ).std()
    regimes = pd.cut(
        funding_z, [-np.inf, -0.75, 0.75, np.inf], labels=["Low funding", "Neutral", "High funding"]
    )
    regime = regime_dependence(
        daily["mstr_return"], daily["btc_spot_return"], regimes
    ).reset_index()
    long = regime.melt(
        id_vars=["regime", "n"],
        value_vars=["correlation", "beta"],
        var_name="metric",
        value_name="estimate",
    )
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.barplot(data=long, x="regime", y="estimate", hue="metric", palette=[ORANGE, NAVY], ax=ax)
    for container in ax.containers:
        labels = [f"{bar.get_height():.2f}" for bar in container]
        ax.bar_label(container, labels=labels, padding=2, fontsize=8)
    counts = regime.set_index("regime")["n"]
    tick_labels = [f"{label}\n(n={int(counts.loc[label])})" for label in regime["regime"]]
    ax.set_xticks(range(len(tick_labels)), tick_labels)
    ax.set(title="Dependence Conditional on BTC Funding Regime", xlabel="", ylabel="Estimate")
    ax.legend(title="", frameon=False)
    finish(fig, "07_funding_regime_dependence.png")

    # 08 — realized-volatility amplification (not option-implied volatility)
    rv_amp = daily["mstr_rv_30d"] / daily["btc_rv_30d"]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    ax1.plot(dates, daily["btc_rv_30d"], label="BTC 30d RV", color=ORANGE, lw=1.5)
    ax1.plot(dates, daily["mstr_rv_30d"], label="MSTR 30d RV", color=NAVY, lw=1.5)
    ax1.set(
        title="30-Day Close-to-Close Realized Volatility",
        ylabel="Annualized volatility (252-day convention)",
    )
    ax1.legend(frameon=False, ncol=2)
    ax2.plot(dates, rv_amp, color=BLUE, lw=1.7)
    rolling_beta_abs = rolling["beta"].abs()
    ax2.plot(dates, rolling_beta_abs, color=ORANGE, lw=1.1, alpha=0.8, label="|60d return beta|")
    ax2.axhline(
        rv_amp.median(), color=GRAY, ls="--", lw=1, label=f"Median RVA {rv_amp.median():.2f}×"
    )
    ax2.set(
        title="Realized Volatility Amplification versus Return Beta", ylabel="Ratio / absolute beta"
    )
    ax2.legend(frameon=False)
    finish(fig, "08_realized_volatility_amplification.png")

    # 09 — option smile comparison at latest observation and 30d tenor
    features = option_surface_features(options)
    latest = pd.to_datetime(options["observation_time"], utc=True).max()
    selected = options[(pd.to_datetime(options["observation_time"], utc=True) == latest)].copy()
    selected["tenor_days"] = (pd.to_datetime(selected["expiry"], utc=True) - latest).dt.days
    selected = selected[selected["tenor_days"] == 30]
    fig, ax = plt.subplots(figsize=(9, 6))
    for underlying, color in (("BTC", ORANGE), ("MSTR", NAVY)):
        group = selected[selected["underlying"] == underlying].sort_values("delta")
        ax.plot(
            group["delta"],
            group["implied_volatility"],
            marker="o",
            label=underlying,
            color=color,
            lw=2,
        )
    rr = features[(features["observation_time"] == latest) & (features["tenor_days"] == 30)]
    subtitle = " | ".join(f"{row.underlying} RR25={row.rr25:.3f}" for row in rr.itertuples())
    styles = ", ".join(
        f"{name}: {group['exercise_style'].iloc[0]}"
        for name, group in selected.groupby("underlying")
    )
    ax.set(
        title=f"30-Day Volatility Smile Comparison\n{subtitle} | {styles}",
        xlabel="Signed option delta (style-preserving comparison)",
        ylabel="Implied volatility",
    )
    ax.legend(frameon=False)
    finish(fig, "09_option_smile_comparison.png")

    # 10 — quantile beta profile
    quantiles = tuple(np.round(np.arange(0.05, 1.0, 0.05), 2))
    qb = quantile_betas(daily["mstr_return"], daily["btc_spot_return"], quantiles)
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(qb.index, qb["beta"], color=NAVY, marker="o", lw=2)
    ax.fill_between(
        qb.index.to_numpy(dtype=float),
        qb["beta_ci_low"].to_numpy(dtype=float),
        qb["beta_ci_high"].to_numpy(dtype=float),
        color=BLUE,
        alpha=0.16,
        label="Pointwise 95% CI",
    )
    ax.axhline(
        rolling["beta"].dropna().mean(), color=ORANGE, ls="--", lw=1.5, label="Mean 60d beta"
    )
    ax.axvspan(0.05, 0.20, color=RED, alpha=0.08)
    ax.axvspan(0.80, 0.95, color=TEAL, alpha=0.08)
    ax.set(
        title="MSTR Conditional Quantile Beta to BTC",
        xlabel="Conditional quantile",
        ylabel="Quantile beta",
    )
    ax.text(
        0.02,
        0.04,
        f"QuantReg: Qτ(MSTR return | BTC return); n={int(qb['n'].iloc[0])}",
        transform=ax.transAxes,
        fontsize=9,
    )
    ax.legend(frameon=False)
    finish(fig, "10_quantile_beta_profile.png")

    figure_files = sorted(OUT.glob("[0-9][0-9]_*.png"))
    gallery, axes = plt.subplots(5, 2, figsize=(18, 26))
    for axis, path in zip(axes.flat, figure_files, strict=True):
        axis.imshow(plt.imread(path))
        axis.set_title(path.stem.replace("_", " ").title(), fontsize=12)
        axis.axis("off")
    gallery.tight_layout()
    gallery.savefig(OUT / "candidate_gallery.png", bbox_inches="tight", facecolor="white", dpi=120)
    plt.close(gallery)

    print(f"Wrote 10 candidate figures to {OUT}")


if __name__ == "__main__":
    main()
