import numpy as np
import pandas as pd

from mstrbtc.fundamentals.mnav import (
    compute_mnav_family,
    decompose_mstr_returns,
    strategy_methodology_version,
)
from mstrbtc.sample_data import make_daily_sample


def test_mnav_methodology_versions_are_not_spliced() -> None:
    assert strategy_methodology_version(pd.Timestamp("2026-07-22", tz="UTC")).startswith(
        "strategy_legacy"
    )
    assert (
        strategy_methodology_version(pd.Timestamp("2026-07-23", tz="UTC")) == "strategy_net_bps_v2"
    )


def test_synthetic_mstr_identity() -> None:
    daily = make_daily_sample(100)
    mnav = compute_mnav_family(daily)
    decomposition = decompose_mstr_returns(mnav).dropna()
    assert np.allclose(decomposition["identity_error"], 0, atol=1e-10)
    assert np.allclose(
        mnav["gross_bps_usd"],
        mnav["btc_holdings"] * mnav["btc_price"] / mnav["diluted_shares"],
    )


def test_balance_sheet_measure_is_exposed_as_elasticity() -> None:
    frame = compute_mnav_family(make_daily_sample(20))
    pd.testing.assert_series_equal(
        frame["balance_sheet_btc_elasticity"],
        frame["balance_sheet_sensitivity"],
        check_names=False,
    )
