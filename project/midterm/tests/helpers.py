"""Synthetic data helpers shared by tests."""

from __future__ import annotations

import numpy as np
import pandas as pd


def make_candles(
    n: int = 80,
    start: str = "2025-01-01T00:00:00Z",
    freq: str = "1h",
    seed: int = 7,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    open_time = pd.date_range(start=start, periods=n, freq=freq, tz="UTC")
    close = 90000.0 + np.cumsum(rng.normal(0, 120, n))
    open_price = close + rng.normal(0, 60, n)
    high = np.maximum(open_price, close) + rng.uniform(10, 250, n)
    low = np.minimum(open_price, close) - rng.uniform(10, 250, n)
    volume = rng.uniform(50, 600, n)
    quote_volume = volume * close
    taker_base = volume * rng.uniform(0.25, 0.75, n)
    taker_quote = taker_base * close
    number_of_trades = rng.integers(1000, 50000, n)
    return pd.DataFrame(
        {
            "open_time": open_time,
            "open": open_price,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
            "quote_asset_volume": quote_volume,
            "number_of_trades": number_of_trades,
            "taker_buy_base_asset_volume": taker_base,
            "taker_buy_quote_asset_volume": taker_quote,
        }
    )


def candles_to_payload(frame: pd.DataFrame) -> list:
    payload = []
    for row in frame.to_dict(orient="records"):
        record = {
            "open_time": pd.Timestamp(row["open_time"]).isoformat().replace("+00:00", "Z"),
            "open": float(row["open"]),
            "high": float(row["high"]),
            "low": float(row["low"]),
            "close": float(row["close"]),
            "volume": float(row["volume"]),
            "quote_asset_volume": float(row["quote_asset_volume"]),
            "number_of_trades": float(row["number_of_trades"]),
            "taker_buy_base_asset_volume": float(row["taker_buy_base_asset_volume"]),
            "taker_buy_quote_asset_volume": float(row["taker_buy_quote_asset_volume"]),
        }
        payload.append(record)
    return payload
