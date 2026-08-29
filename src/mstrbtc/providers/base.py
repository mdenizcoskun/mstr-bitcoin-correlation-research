from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime

import pandas as pd


class MarketDataProvider(ABC):
    @abstractmethod
    def fetch(
        self, symbols: list[str], start: datetime, end: datetime, frequency: str
    ) -> pd.DataFrame:
        """Return normalized long-form market data."""


class OptionDataProvider(ABC):
    @abstractmethod
    def fetch_options(self, underlying: str, observation_time: datetime) -> pd.DataFrame:
        """Return normalized OptionQuote-like rows."""
