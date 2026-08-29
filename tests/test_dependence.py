import numpy as np
import pytest

from mstrbtc.dependence.core import correlation_atlas, validate_comparison
from mstrbtc.dependence.dynamic import dcc_correlation, kalman_beta
from mstrbtc.dependence.tail import quantile_betas
from mstrbtc.sample_data import make_daily_sample


def test_incompatible_series_are_rejected() -> None:
    with pytest.raises(ValueError, match="incompatible"):
        validate_comparison("return", "volatility_change")
    with pytest.raises(ValueError, match="stationarity"):
        validate_comparison("level", "level")


def test_core_and_dynamic_dependence() -> None:
    daily = make_daily_sample(180)
    atlas = correlation_atlas(daily["mstr_return"], daily["btc_spot_return"])
    assert atlas["pearson"] > 0.5
    kalman = kalman_beta(daily["mstr_return"], daily["btc_spot_return"])
    assert kalman["beta"].notna().all()
    assert (kalman["beta_std_error"] >= 0).all()
    quantiles = quantile_betas(
        daily["mstr_return"], daily["btc_spot_return"], quantiles=(0.25, 0.5, 0.75)
    )
    assert {"beta_ci_low", "beta_ci_high", "n"}.issubset(quantiles.columns)
    assert (quantiles["beta_ci_low"] <= quantiles["beta_ci_high"]).all()
    dcc = dcc_correlation(daily["mstr_return"], daily["btc_spot_return"])
    assert len(dcc) == len(daily)
    assert np.isfinite(dcc).all()
