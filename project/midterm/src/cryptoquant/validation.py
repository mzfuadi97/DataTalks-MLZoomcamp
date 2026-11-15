"""Validation and conservative cleaning for Binance OHLCV data."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

INTERVAL_TO_TIMEDELTA = {
    "1m": "1min",
    "3m": "3min",
    "5m": "5min",
    "15m": "15min",
    "30m": "30min",
    "1h": "1h",
    "2h": "2h",
    "4h": "4h",
    "6h": "6h",
    "8h": "8h",
    "12h": "12h",
    "1d": "1D",
    "3d": "3D",
    "1w": "7D",
}

REQUIRED_COLUMNS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "quote_asset_volume",
    "number_of_trades",
    "taker_buy_base_asset_volume",
    "taker_buy_quote_asset_volume",
]

PRICE_COLUMNS = ["open", "high", "low", "close"]


def interval_to_timedelta(interval: str) -> pd.Timedelta:
    try:
        return pd.Timedelta(INTERVAL_TO_TIMEDELTA[interval])
    except KeyError as exc:
        raise ValueError(f"Unsupported candle interval: {interval}") from exc


def validate_required_columns(frame: pd.DataFrame) -> None:
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")


def duplicate_timestamp_count(frame: pd.DataFrame) -> int:
    if frame.empty:
        return 0
    return int(frame["open_time"].duplicated().sum())


def invalid_ohlc_mask(frame: pd.DataFrame) -> pd.Series:
    """Return True for rows that violate basic OHLCV invariants."""

    prices = frame[PRICE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    volume = pd.to_numeric(frame["volume"], errors="coerce")
    mask = prices.isna().any(axis=1)
    mask |= (prices <= 0).any(axis=1)
    mask |= (prices["high"] < prices["low"])
    mask |= (prices["high"] < prices[["open", "close"]].max(axis=1))
    mask |= (prices["low"] > prices[["open", "close"]].min(axis=1))
    mask |= volume.isna() | (volume < 0)
    return mask


def find_missing_intervals(frame: pd.DataFrame, interval: str = "1h") -> pd.DataFrame:
    """Return rows describing every gap between consecutive candles."""

    expected = interval_to_timedelta(interval)
    if frame.empty or len(frame) < 2:
        return pd.DataFrame(columns=["previous_open_time", "next_open_time", "gap", "missing_candles"])

    ordered = frame.sort_values("open_time")
    differences = ordered["open_time"].diff()
    gap_mask = differences.notna() & (differences != expected)
    gaps = ordered.loc[gap_mask, ["open_time"]].copy()
    gaps["previous_open_time"] = ordered["open_time"].shift(1).loc[gap_mask].to_numpy()
    gaps["gap"] = differences.loc[gap_mask].to_numpy()
    gaps["missing_candles"] = (gaps["gap"] / expected - 1).round().astype("int64")
    gaps = gaps.rename(columns={"open_time": "next_open_time"})
    return gaps[["previous_open_time", "next_open_time", "gap", "missing_candles"]].reset_index(drop=True)


def _serialize_gaps(gaps: pd.DataFrame, limit: int = 20) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for row in gaps.head(limit).to_dict(orient="records"):
        records.append(
            {
                "previous_open_time": pd.Timestamp(row["previous_open_time"]).isoformat(),
                "next_open_time": pd.Timestamp(row["next_open_time"]).isoformat(),
                "gap_seconds": float(pd.Timedelta(row["gap"]).total_seconds()),
                "missing_candles": int(row["missing_candles"]),
            }
        )
    return records


def validate_klines(frame: pd.DataFrame, interval: str = "1h") -> Dict[str, Any]:
    """Run a full validation suite and return a serializable report."""

    validate_required_columns(frame)
    issues: List[str] = []

    if frame.empty:
        issues.append("dataset is empty")
        return {"rows": 0, "valid": False, "issues": issues}

    open_time = pd.to_datetime(frame["open_time"], utc=True)
    duplicates = duplicate_timestamp_count(frame)
    if duplicates:
        issues.append(f"{duplicates} duplicate opening timestamps")

    if not open_time.is_monotonic_increasing:
        issues.append("rows are not sorted chronologically")

    invalid_mask = invalid_ohlc_mask(frame)
    invalid_count = int(invalid_mask.sum())
    if invalid_count:
        issues.append(f"{invalid_count} rows violate OHLCV invariants")

    numeric = frame[
        [column for column in REQUIRED_COLUMNS if column != "open_time"]
    ].apply(pd.to_numeric, errors="coerce")
    missing_values = int(numeric.isna().sum().sum())
    if missing_values:
        issues.append(f"{missing_values} missing/non-numeric required values")

    finite = np.isfinite(numeric.to_numpy(dtype=float))
    infinite_values = int((~finite).sum())
    if infinite_values:
        issues.append(f"{infinite_values} infinite numeric values")

    gaps = find_missing_intervals(frame, interval)
    if len(gaps):
        total_missing = int(gaps["missing_candles"].sum())
        issues.append(
            f"{len(gaps)} interval gap(s) covering {total_missing} missing candle(s)"
        )

    return {
        "rows": int(len(frame)),
        "columns": int(frame.shape[1]),
        "start": pd.Timestamp(open_time.min()).isoformat(),
        "end": pd.Timestamp(open_time.max()).isoformat(),
        "duplicate_timestamps": duplicates,
        "invalid_ohlc_rows": invalid_count,
        "missing_values": missing_values,
        "infinite_values": infinite_values,
        "gap_count": int(len(gaps)),
        "missing_candles": int(gaps["missing_candles"].sum()) if len(gaps) else 0,
        "gaps_sample": _serialize_gaps(gaps),
        "valid": not issues,
        "issues": issues,
        "expected_interval": interval,
    }


def clean_klines(
    frame: pd.DataFrame,
    interval: str = "1h",
    report: Optional[Dict[str, Any]] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Clean a raw kline frame and return (clean_frame, quality_report).

    Cleaning is deliberately conservative: duplicate timestamps and rows that
    violate OHLCV invariants are removed, but genuine extreme price movements
    are preserved and missing candles are never synthesized.
    """

    validate_required_columns(frame)
    quality: Dict[str, Any] = dict(report or {})
    quality["input_rows"] = int(len(frame))
    steps: Dict[str, int] = {}

    cleaned = frame.copy()
    cleaned["open_time"] = pd.to_datetime(cleaned["open_time"], utc=True)

    for column in REQUIRED_COLUMNS:
        if column != "open_time":
            cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")

    value_columns = [column for column in REQUIRED_COLUMNS if column != "open_time"]
    cleaned[value_columns] = cleaned[value_columns].replace([np.inf, -np.inf], np.nan)
    non_finite = int(cleaned[value_columns].isna().any(axis=1).sum())
    steps["rows_with_missing_or_infinite_values"] = non_finite

    cleaned = cleaned.dropna(subset=value_columns)

    cleaned = cleaned.sort_values("open_time")

    duplicated = int(cleaned["open_time"].duplicated().sum())
    steps["duplicate_timestamps_removed"] = duplicated
    if duplicated:
        cleaned = cleaned.drop_duplicates(subset="open_time", keep="first")

    invalid_mask = invalid_ohlc_mask(cleaned)
    steps["invalid_ohlc_rows_removed"] = int(invalid_mask.sum())
    cleaned = cleaned.loc[~invalid_mask]

    cleaned = cleaned.sort_values("open_time").reset_index(drop=True)

    gaps = find_missing_intervals(cleaned, interval)
    quality["output_rows"] = int(len(cleaned))
    quality["dropped_rows"] = int(len(frame) - len(cleaned))
    quality["cleaning_steps"] = steps
    quality["start"] = pd.Timestamp(cleaned["open_time"].min()).isoformat() if len(cleaned) else None
    quality["end"] = pd.Timestamp(cleaned["open_time"].max()).isoformat() if len(cleaned) else None
    quality["duplicate_timestamps_removed"] = duplicated
    quality["invalid_ohlc_rows_removed"] = steps["invalid_ohlc_rows_removed"]
    quality["gap_count"] = int(len(gaps))
    quality["missing_candles"] = int(gaps["missing_candles"].sum()) if len(gaps) else 0
    quality["gaps_sample"] = _serialize_gaps(gaps)
    quality["interval"] = interval
    quality["chronological_order"] = bool(cleaned["open_time"].is_monotonic_increasing)
    return cleaned, quality
