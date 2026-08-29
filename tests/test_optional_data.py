from pathlib import Path

from mstrbtc.reporting import build_summary_tables
from mstrbtc.sample_data import make_daily_sample


def test_daily_core_runs_without_optional_data(tmp_path: Path) -> None:
    daily = make_daily_sample(200)
    summaries = build_summary_tables(daily)
    assert {
        "core_dependence",
        "tail_dependence",
        "mnav_summary",
        "decomposition",
    } <= summaries.keys()
    assert not (tmp_path / "intraday.parquet").exists()
