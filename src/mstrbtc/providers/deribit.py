from __future__ import annotations

import pandas as pd
import requests


class DeribitProvider:
    BASE = "https://www.deribit.com/api/v2"

    def book_summaries(self, currency: str = "BTC", kind: str = "option") -> pd.DataFrame:
        response = requests.get(
            f"{self.BASE}/public/get_book_summary_by_currency",
            params={"currency": currency, "kind": kind},
            timeout=30,
        )
        response.raise_for_status()
        return pd.DataFrame(response.json()["result"])
