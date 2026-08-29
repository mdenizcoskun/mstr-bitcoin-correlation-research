from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator


class SeriesType(StrEnum):
    RETURN = "return"
    VOLATILITY = "volatility"
    VOLATILITY_CHANGE = "volatility_change"
    YIELD_CHANGE = "yield_change"
    RATIO_CHANGE = "ratio_change"
    SPREAD_CHANGE = "spread_change"
    LEVEL = "level"


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class MarketBar(StrictModel):
    symbol: str
    venue: str
    price_type: str = "trade"
    frequency: str
    bar_start: datetime
    bar_end: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float = Field(ge=0)
    timezone: str = "UTC"
    source: str

    @model_validator(mode="after")
    def validate_bar(self) -> MarketBar:
        if self.bar_start.tzinfo is None or self.bar_end.tzinfo is None:
            raise ValueError("MarketBar timestamps must be timezone-aware")
        if self.bar_end <= self.bar_start:
            raise ValueError("bar_end must be later than bar_start")
        if self.low > min(self.open, self.close, self.high):
            raise ValueError("low is inconsistent with OHLC")
        if self.high < max(self.open, self.close, self.low):
            raise ValueError("high is inconsistent with OHLC")
        return self


class CorporateFact(StrictModel):
    metric: str
    value: float
    unit: str
    effective_at: datetime
    available_at: datetime
    filing_accepted_at: datetime | None = None
    accession_number: str | None = None
    source_url: str
    revision_id: str = "initial"
    methodology_version: str

    @model_validator(mode="after")
    def validate_times(self) -> CorporateFact:
        if self.effective_at.tzinfo is None or self.available_at.tzinfo is None:
            raise ValueError("CorporateFact timestamps must be timezone-aware")
        if self.filing_accepted_at and self.filing_accepted_at.tzinfo is None:
            raise ValueError("filing_accepted_at must be timezone-aware")
        return self


class OptionQuote(StrictModel):
    observation_time: datetime
    underlying: str
    expiry: datetime
    strike: float = Field(gt=0)
    option_type: str
    exercise_style: str
    settlement_type: str
    bid: float = Field(ge=0)
    ask: float = Field(ge=0)
    mid: float | None = None
    implied_volatility: float | None = Field(default=None, gt=0)
    delta: float | None = Field(default=None, ge=-1, le=1)
    volume: float = Field(default=0, ge=0)
    open_interest: float = Field(default=0, ge=0)
    forward_price: float | None = Field(default=None, gt=0)
    source: str
    quality_flag: str = "valid"

    @model_validator(mode="after")
    def validate_quote(self) -> OptionQuote:
        if self.observation_time.tzinfo is None or self.expiry.tzinfo is None:
            raise ValueError("Option timestamps must be timezone-aware")
        if self.expiry <= self.observation_time:
            raise ValueError("expiry must follow observation_time")
        if self.ask < self.bid:
            raise ValueError("ask must be at least bid")
        if self.option_type not in {"call", "put"}:
            raise ValueError("option_type must be call or put")
        if self.exercise_style not in {"american", "european"}:
            raise ValueError("exercise_style must be american or european")
        if self.mid is None:
            self.mid = (self.bid + self.ask) / 2
        return self


class DerivedSeries(StrictModel):
    timestamp: datetime
    name: str
    value: float
    series_type: SeriesType
    recommended_transform: str
    methodology_version: str
    source_lineage: list[str]
