from __future__ import annotations

import pandas as pd

from mstrbtc.dependence import correlation_atlas, empirical_tail_dependence
from mstrbtc.fundamentals import compute_mnav_family, decompose_mstr_returns


def build_summary_tables(daily: pd.DataFrame) -> dict[str, pd.DataFrame | pd.Series]:
    mnav = compute_mnav_family(daily)
    decomposition = decompose_mstr_returns(mnav)
    return {
        "core_dependence": correlation_atlas(daily["mstr_return"], daily["btc_spot_return"]),
        "tail_dependence": empirical_tail_dependence(
            daily["mstr_return"], daily["btc_spot_return"]
        ),
        "mnav_summary": mnav[
            ["research_gross_mnav", "research_net_mnav", "balance_sheet_sensitivity"]
        ].describe(),
        "decomposition": decomposition.describe(),
    }
