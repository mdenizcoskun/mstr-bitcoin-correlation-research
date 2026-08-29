from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def make_daily_sample(n: int = 700, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    index = pd.date_range("2024-01-02 21:00", periods=n, freq="B", tz="UTC", name="timestamp")
    btc_volatility_regime = np.where((np.arange(n) // 110) % 2 == 0, 0.021, 0.034)
    btc_return = 0.0005 + rng.standard_t(7, n) * btc_volatility_regime / np.sqrt(7 / 5)
    qqq_return = 0.0003 + rng.standard_t(9, n) * 0.010 / np.sqrt(9 / 7)
    beta_regime = np.select(
        [np.arange(n) < 180, np.arange(n) < 390, np.arange(n) < 560],
        [1.20, 1.65, 1.05],
        default=1.50,
    )
    dynamic_beta = beta_regime + 0.18 * np.sin(np.linspace(0, 7 * np.pi, n))
    downside = np.where(btc_return < -0.02, 0.15 * btc_return, 0)
    mstr_return = (
        dynamic_beta * btc_return
        + 0.35 * qqq_return
        + downside
        + rng.standard_t(6, n) * 0.020 / np.sqrt(6 / 4)
    )
    btc_price = 45_000 * np.exp(np.cumsum(btc_return))
    mstr_price = 50 * np.exp(np.cumsum(mstr_return))
    qqq_price = 400 * np.exp(np.cumsum(qqq_return))
    funding = (
        0.0001
        + 0.0015 * pd.Series(btc_return).rolling(5, min_periods=1).mean().to_numpy()
        + rng.normal(0, 0.00004, n)
    )
    oi_return = 0.15 * btc_return + rng.normal(0.0002, 0.018, n)
    open_interest = 10e9 * np.exp(np.cumsum(oi_return))
    perp_basis = funding * 2 + rng.normal(0, 0.0003, n)
    perp_price = btc_price * np.exp(perp_basis)
    btc_holdings = np.full(n, 190_000.0)
    diluted = np.full(n, 240_000_000.0)
    fully_diluted = np.full(n, 260_000_000.0)
    for loc, btc_add, shares_add in [
        (140, 30_000, 15_000_000),
        (300, 90_000, 28_000_000),
        (480, 140_000, 35_000_000),
        (620, 70_000, 18_000_000),
    ]:
        btc_holdings[loc:] += btc_add
        diluted[loc:] += shares_add
        fully_diluted[loc:] += shares_add * 1.15
    debt = np.linspace(2.5e9, 3.5e9, n)
    preferred = np.where(np.arange(n) > 280, np.linspace(0, 2.5e9, n), 0)
    reserve = np.where(np.arange(n) > 500, 1.5e9, 0.25e9)
    btc_iv = pd.Series(btc_return).rolling(30, min_periods=10).std().to_numpy() * np.sqrt(252)
    mstr_iv = pd.Series(mstr_return).rolling(30, min_periods=10).std().to_numpy() * np.sqrt(252)
    btc_iv[:10] = np.nanmedian(btc_iv)
    mstr_iv[:10] = np.nanmedian(mstr_iv)
    return pd.DataFrame(
        {
            "btc_price": btc_price,
            "btc_spot_return": btc_return,
            "perp_price": perp_price,
            "index_price": btc_price,
            "funding": funding,
            "open_interest": open_interest,
            "mstr_price": mstr_price,
            "mstr_return": mstr_return,
            "qqq_price": qqq_price,
            "qqq_return": qqq_return,
            "btc_holdings": btc_holdings,
            "diluted_shares": diluted,
            "fully_diluted_shares": fully_diluted,
            "debt_like_claims": debt,
            "preferred_claims": preferred,
            "usd_reserve": reserve,
            "btc_rv_30d": btc_iv,
            "mstr_rv_30d": mstr_iv,
            # Compatibility aliases; these are realized-volatility proxies, not option IV.
            "btc_atm_iv": btc_iv,
            "mstr_atm_iv": mstr_iv,
            "strk_return": 0.28 * btc_return + rng.normal(0, 0.008, n),
            "strf_return": 0.12 * btc_return + rng.normal(0, 0.005, n),
            "strc_return": 0.08 * btc_return + rng.normal(0, 0.003, n),
            "true_beta": dynamic_beta,
        },
        index=index,
    )


def make_option_sample(daily: pd.DataFrame, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = daily.index[::35]
    rows = []
    for timestamp in dates:
        daily_row = daily.loc[timestamp]
        for underlying, spot, base_iv, style in [
            ("BTC", daily_row["btc_price"], daily_row["btc_atm_iv"], "european"),
            ("MSTR", daily_row["mstr_price"], daily_row["mstr_atm_iv"], "american"),
        ]:
            for tenor in (7, 14, 30, 60, 90, 180):
                expiry = timestamp + pd.Timedelta(days=tenor)
                for option_type, delta in [
                    ("put", -0.25),
                    ("put", -0.5),
                    ("call", 0.5),
                    ("call", 0.25),
                ]:
                    skew = 0.13 if underlying == "MSTR" else 0.07
                    wing = abs(abs(delta) - 0.5)
                    iv = max(0.15, base_iv + skew * wing + rng.normal(0, 0.006))
                    strike_shift = (0.5 - abs(delta)) * (1 if option_type == "call" else -1)
                    strike = spot * np.exp(strike_shift * base_iv * np.sqrt(tenor / 365))
                    mid = spot * iv * np.sqrt(tenor / 365) * 0.06
                    spread = max(mid * 0.08, 0.01)
                    rows.append(
                        {
                            "observation_time": timestamp,
                            "underlying": underlying,
                            "expiry": expiry,
                            "strike": strike,
                            "option_type": option_type,
                            "exercise_style": style,
                            "settlement_type": "cash" if underlying == "BTC" else "physical",
                            "bid": max(mid - spread / 2, 0.001),
                            "ask": mid + spread / 2,
                            "implied_volatility": iv,
                            "delta": delta,
                            "volume": int(rng.integers(10, 500)),
                            "open_interest": int(rng.integers(100, 5000)),
                            "forward_price": spot * np.exp(0.04 * tenor / 365)
                            if underlying == "BTC"
                            else np.nan,
                            "source": "synthetic_fixture",
                            "quality_flag": "valid",
                        }
                    )
    return pd.DataFrame(rows)


def write_sample_bundle(root: str | Path) -> tuple[Path, Path]:
    root_path = Path(root)
    sample_dir = root_path / "data" / "sample"
    sample_dir.mkdir(parents=True, exist_ok=True)
    daily = make_daily_sample()
    options = make_option_sample(daily)
    daily_path = sample_dir / "daily_sample.parquet"
    options_path = sample_dir / "option_sample.parquet"
    daily.to_parquet(daily_path)
    options.to_parquet(options_path, index=False)
    return daily_path, options_path
