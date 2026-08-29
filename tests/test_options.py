import numpy as np
import pandas as pd

from mstrbtc.options.surface import carry_implied_forward_mnav, interpolate_total_variance
from mstrbtc.sample_data import make_daily_sample


def test_total_variance_interpolation() -> None:
    result = interpolate_total_variance(
        pd.Series([7, 30, 90, 180]), pd.Series([0.6, 0.62, 0.65, 0.7])
    )
    assert np.isfinite(result.loc[30])
    assert abs(result.loc[30] - 0.62) < 1e-12


def test_forward_mnav_label_protects_assumptions() -> None:
    label, value = carry_implied_forward_mnav(100, 50_000, 0.002, 0.04, 30 / 365)
    assert label == "carry_implied_forward_mnav"
    assert value > 0
    label, _ = carry_implied_forward_mnav(
        100,
        50_000,
        0.002,
        0.04,
        30 / 365,
        mstr_forward=102,
        btc_forward=51_000,
        exercise_adjusted=True,
    )
    assert label == "option_implied_forward_mnav"


def test_realized_volatility_is_not_stored_only_as_implied_volatility() -> None:
    daily = make_daily_sample(50)
    assert {"btc_rv_30d", "mstr_rv_30d"}.issubset(daily.columns)
