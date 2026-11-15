"""Pydantic request/response schemas for the prediction API."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import List, Optional

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .features import MIN_HISTORY_CANDLES
from .validation import INTERVAL_TO_TIMEDELTA, interval_to_timedelta


class Candle(BaseModel):
    """A single OHLCV candle supplied to the prediction endpoint."""

    model_config = ConfigDict(extra="forbid")

    open_time: datetime
    open: float = Field(gt=0)
    high: float = Field(gt=0)
    low: float = Field(gt=0)
    close: float = Field(gt=0)
    volume: float = Field(ge=0)
    quote_asset_volume: float = Field(ge=0)
    number_of_trades: float = Field(ge=0)
    taker_buy_base_asset_volume: float = Field(ge=0)
    taker_buy_quote_asset_volume: float = Field(ge=0)

    @field_validator("open_time")
    @classmethod
    def normalize_timestamp(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)

    @model_validator(mode="after")
    def validate_ohlc(self) -> "Candle":
        if self.high < self.low:
            raise ValueError("high must be greater than or equal to low")
        if self.high < max(self.open, self.close):
            raise ValueError("high must be greater than or equal to open and close")
        if self.low > min(self.open, self.close):
            raise ValueError("low must be less than or equal to open and close")
        return self


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    symbol: str = Field(default="BTCUSDT", min_length=3, max_length=32)
    interval: str = Field(default="1h")
    candles: List[Candle] = Field(..., min_length=MIN_HISTORY_CANDLES)

    @field_validator("symbol")
    @classmethod
    def normalize_symbol(cls, value: str) -> str:
        cleaned = value.strip().upper()
        if not cleaned.isalnum():
            raise ValueError("symbol must contain only letters and digits")
        return cleaned

    @field_validator("interval")
    @classmethod
    def validate_interval(cls, value: str) -> str:
        if value not in INTERVAL_TO_TIMEDELTA:
            supported = ", ".join(INTERVAL_TO_TIMEDELTA)
            raise ValueError(f"unsupported interval '{value}'; supported: {supported}")
        return value

    @model_validator(mode="after")
    def validate_sequence(self) -> "PredictionRequest":
        expected = interval_to_timedelta(self.interval)
        timestamps = [candle.open_time for candle in self.candles]

        if len(timestamps) < MIN_HISTORY_CANDLES:
            raise ValueError(f"at least {MIN_HISTORY_CANDLES} candles are required")
        if len(set(timestamps)) != len(timestamps):
            raise ValueError("candles contain duplicate open_time values")
        if any(later <= earlier for earlier, later in zip(timestamps, timestamps[1:])):
            raise ValueError("candles must be strictly ordered by open_time")

        for earlier, later in zip(timestamps, timestamps[1:]):
            if later - earlier != expected:
                raise ValueError(
                    f"candles must be consecutive {self.interval} intervals; "
                    f"found a gap between {earlier.isoformat()} and {later.isoformat()}"
                )
        return self


class PredictionResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    symbol: str
    interval: str
    prediction: str
    probability_up: float = Field(ge=0.0, le=1.0)
    model_version: str
    prediction_horizon: str
    threshold: float
    as_of: datetime


class HealthResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    status: str
    model_loaded: bool
    model_version: Optional[str] = None


class ServiceInfo(BaseModel):
    name: str
    version: str
    docs: str
    endpoints: List[str]


def candles_to_frame(candles: List[Candle]) -> pd.DataFrame:
    """Convert validated Pydantic candles into a feature-engineering frame."""

    records = [candle.model_dump() for candle in candles]
    frame = pd.DataFrame.from_records(records)
    frame["open_time"] = pd.to_datetime(frame["open_time"], utc=True)
    return frame
