from __future__ import annotations

from pathlib import Path

import pandas as pd


class CSVProvider:
    def __init__(self, path: str | Path):
        self.path = Path(path)

    def read(self) -> pd.DataFrame:
        if self.path.suffix.lower() == ".parquet":
            return pd.read_parquet(self.path)
        if self.path.suffix.lower() == ".csv":
            return pd.read_csv(self.path)
        raise ValueError("CSVProvider accepts .csv or .parquet")
