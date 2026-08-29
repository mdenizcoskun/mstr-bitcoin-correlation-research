from pathlib import Path

import pandas as pd

from mstrbtc.storage import ResearchStore


def test_store_writes_manifest_and_catalog(tmp_path: Path) -> None:
    frame = pd.DataFrame({"x": [1, 2]}, index=pd.date_range("2026-01-01", periods=2, tz="UTC"))
    store = ResearchStore(tmp_path)
    path = store.write_frame("fixture", frame, {"source": "synthetic", "schema_version": "v1"})
    assert path.exists()
    assert path.with_suffix(".manifest.json").exists()
    assert store.database.exists()
