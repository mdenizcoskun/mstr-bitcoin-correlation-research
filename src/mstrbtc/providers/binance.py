from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd
import requests


class BinanceProvider:
    BASE = "https://fapi.binance.com"

    def _get(self, path: str, params: dict[str, str | int | float]) -> Any:
        response = requests.get(f"{self.BASE}{path}", params=params, timeout=30)
        response.raise_for_status()
        return response.json()

    def funding(
        self, symbol: str, start: datetime, end: datetime, limit: int = 1000
    ) -> pd.DataFrame:
        data = self._get(
            "/fapi/v1/fundingRate",
            {
                "symbol": symbol,
                "startTime": int(start.timestamp() * 1000),
                "endTime": int(end.timestamp() * 1000),
                "limit": limit,
            },
        )
        frame = pd.DataFrame(data)
        if not frame.empty:
            frame["fundingTime"] = pd.to_datetime(frame["fundingTime"], unit="ms", utc=True)
            frame["fundingRate"] = pd.to_numeric(frame["fundingRate"])
        return frame

    def klines(
        self, symbol: str, interval: str, start: datetime, end: datetime, limit: int = 1500
    ) -> pd.DataFrame:
        data = self._get(
            "/fapi/v1/klines",
            {
                "symbol": symbol,
                "interval": interval,
                "startTime": int(start.timestamp() * 1000),
                "endTime": int(end.timestamp() * 1000),
                "limit": limit,
            },
        )
        cols = [
            "open_time",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "close_time",
            "quote_volume",
            "trades",
            "taker_base",
            "taker_quote",
            "ignore",
        ]
        frame = pd.DataFrame(data, columns=cols)
        if not frame.empty:
            frame["open_time"] = pd.to_datetime(frame["open_time"], unit="ms", utc=True)
            for col in ["open", "high", "low", "close", "volume"]:
                frame[col] = pd.to_numeric(frame[col])
        return frame
