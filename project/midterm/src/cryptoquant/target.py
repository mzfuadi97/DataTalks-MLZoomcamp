"""Target definition and chronological train/validation/test splitting."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd

from .validation import interval_to_timedelta, validate_required_columns


def add_target(
    frame: pd.DataFrame,
    horizon: int = 1,
    threshold: float = 0.0,
    interval: str = "1h",
) -> pd.DataFrame:
    """Add the next-horizon return and binary UP/NOT_UP target.

    A row is labelled only when the future candle is exactly ``horizon``
    intervals ahead. Rows next to a data gap are therefore left unlabeled
    instead of being assigned a target from a non-consecutive candle.
    """

    if horizon < 1:
        raise ValueError("horizon must be at least 1")

    validate_required_columns(frame)
    result = frame.copy()
    result["open_time"] = pd.to_datetime(result["open_time"], utc=True)
    result = result.sort_values("open_time").reset_index(drop=True)

    future_open_time = result["open_time"].shift(-horizon)
    future_close = pd.to_numeric(result["close"], errors="coerce").shift(-horizon)
    current_close = pd.to_numeric(result["close"], errors="coerce")

    expected_delta = interval_to_timedelta(interval) * horizon
    valid = (future_open_time - result["open_time"]) == expected_delta
    valid &= future_close.notna() & current_close.notna() & (current_close > 0)

    future_return = future_close / current_close - 1.0
    result["future_return"] = future_return.where(valid)
    result["target_open_time"] = future_open_time.where(valid)
    result["target_valid"] = valid
    result["target"] = np.where(
        valid & (future_return > threshold), 1.0, np.where(valid, 0.0, np.nan)
    )
    return result


def drop_unlabeled(frame: pd.DataFrame) -> pd.DataFrame:
    if "target" not in frame.columns:
        raise ValueError("add_target must be called before drop_unlabeled")
    return frame.loc[frame["target"].notna()].reset_index(drop=True)


def drop_missing_features(
    frame: pd.DataFrame,
    feature_columns,
) -> pd.DataFrame:
    required = list(feature_columns)
    if "target" not in frame.columns:
        raise ValueError("Target column is missing")
    return frame.dropna(subset=required + ["target"]).reset_index(drop=True)


def _as_utc_timestamp(value: Any) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        return timestamp.tz_localize("UTC")
    return timestamp.tz_convert("UTC")


def chronological_split(
    frame: pd.DataFrame,
    train_end: str,
    validation_end: str,
    test_end: str,
) -> Dict[str, pd.DataFrame]:
    """Split by opening time. Boundaries are inclusive upper bounds."""

    train_end_ts = _as_utc_timestamp(train_end)
    validation_end_ts = _as_utc_timestamp(validation_end)
    test_end_ts = _as_utc_timestamp(test_end)
    if not (train_end_ts < validation_end_ts < test_end_ts):
        raise ValueError("split boundaries must be strictly increasing")

    open_time = pd.to_datetime(frame["open_time"], utc=True)
    frame = frame.loc[open_time <= test_end_ts].copy()
    open_time = pd.to_datetime(frame["open_time"], utc=True)

    train = frame.loc[open_time <= train_end_ts].reset_index(drop=True)
    validation = frame.loc[
        (open_time > train_end_ts) & (open_time <= validation_end_ts)
    ].reset_index(drop=True)
    test = frame.loc[
        (open_time > validation_end_ts) & (open_time <= test_end_ts)
    ].reset_index(drop=True)

    train = _purge_boundary_rows(train, train_end_ts)
    validation = _purge_boundary_rows(validation, validation_end_ts)
    test = _purge_boundary_rows(test, test_end_ts)
    return {"train": train, "validation": validation, "test": test}


def _purge_boundary_rows(frame: pd.DataFrame, boundary: pd.Timestamp) -> pd.DataFrame:
    """Drop rows whose label candle belongs to the next partition."""

    if "target_open_time" not in frame.columns:
        return frame
    target_open_time = pd.to_datetime(frame["target_open_time"], utc=True)
    keep = target_open_time.isna() | (target_open_time <= boundary)
    return frame.loc[keep].reset_index(drop=True)


def split_summary(splits: Dict[str, pd.DataFrame], target_column: str = "target") -> Dict[str, Any]:
    """Summarize row counts, date ranges and class balance per split."""

    summary: Dict[str, Any] = {}
    for name, split in splits.items():
        entry: Dict[str, Any] = {"rows": int(len(split))}
        if len(split):
            open_time = pd.to_datetime(split["open_time"], utc=True)
            entry["start"] = pd.Timestamp(open_time.min()).isoformat()
            entry["end"] = pd.Timestamp(open_time.max()).isoformat()
        if target_column in split.columns and split[target_column].notna().any():
            labels = split[target_column].dropna()
            up_ratio = float((labels == 1).mean())
            entry["up_count"] = int((labels == 1).sum())
            entry["not_up_count"] = int((labels == 0).sum())
            entry["up_ratio"] = up_ratio
        summary[name] = entry
    return summary


def select_split(
    splits: Dict[str, pd.DataFrame],
    name: str,
    feature_columns,
) -> pd.DataFrame:
    if name not in splits:
        raise KeyError(f"Unknown split: {name}")
    return drop_missing_features(splits[name], feature_columns)
