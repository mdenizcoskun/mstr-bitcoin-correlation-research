from __future__ import annotations

import time

import requests


class SECProvider:
    BASE = "https://data.sec.gov"

    def __init__(self, user_agent: str, requests_per_second: float = 5.0):
        if "@" not in user_agent:
            raise ValueError("SEC user_agent must identify a contact email")
        if requests_per_second > 10:
            raise ValueError("SEC fair-access guideline is at most 10 requests per second")
        self.headers = {"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"}
        self.delay = 1 / requests_per_second

    def _get(self, path: str) -> dict:
        response = requests.get(f"{self.BASE}{path}", headers=self.headers, timeout=30)
        response.raise_for_status()
        time.sleep(self.delay)
        return response.json()

    def submissions(self, cik: str = "0001050446") -> dict:
        return self._get(f"/submissions/CIK{cik.zfill(10)}.json")

    def company_facts(self, cik: str = "0001050446") -> dict:
        return self._get(f"/api/xbrl/companyfacts/CIK{cik.zfill(10)}.json")
