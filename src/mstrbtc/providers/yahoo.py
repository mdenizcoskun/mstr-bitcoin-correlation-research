from __future__ import annotations

from datetime import datetime

import pandas as pd
import yfinance as yf


class YahooProvider:
    """Convenience-only Yahoo Finance adapter; not an authoritative data source."""

    def fetch(
        self, symbols: list[str], start: datetime, end: datetime, frequency: str = "1d"
    ) -> pd.DataFrame:
        raw = yf.download(
            symbols, start=start, end=end, interval=frequency, auto_adjust=True, progress=False
        )
        if raw.empty:
            raise RuntimeError("Yahoo returned no data")
        if len(symbols) == 1:
            raw.columns = pd.MultiIndex.from_product([raw.columns, symbols])
        frames = []
        for symbol in symbols:
            frame = raw.xs(symbol, axis=1, level=1).reset_index()
            frame.columns = [str(c).lower().replace(" ", "_") for c in frame.columns]
            frame["symbol"] = symbol
            frame["source"] = "yfinance_convenience"
            frames.append(frame)
        return pd.concat(frames, ignore_index=True)
