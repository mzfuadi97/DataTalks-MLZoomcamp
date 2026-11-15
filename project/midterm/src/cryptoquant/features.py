"""Leakage-safe technical and statistical feature engineering."""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .validation import interval_to_timedelta, validate_required_columns

FEATURE_COLUMNS: List[str] = [
    "return_1",
    "return_3",
    "return_6",
    "return_12",
    "return_24",
    "price_range",
    "body_return",
    "upper_shadow",
    "lower_shadow",
    "close_position",
    "ema_10",
    "ema_20",
    "ema_50",
    "sma_10",
    "sma_20",
    "close_over_ema_10",
    "close_over_ema_20",
    "close_over_ema_50",
    "close_over_sma_10",
    "close_over_sma_20",
    "sma_10_over_sma_20",
    "rsi_14",
    "macd",
    "macd_signal",
    "macd_hist",
    "roc_12",
    "atr_14",
    "volatility_6",
    "volatility_12",
    "volatility_24",
    "hl_range_12",
    "bb_width_20",
    "volume_change",
    "log_volume",
    "quote_asset_volume",
    "number_of_trades",
    "taker_buy_base_ratio",
    "taker_buy_quote_ratio",
    "hour",
    "weekday",
    "is_weekend",
    "hour_sin",
    "hour_cos",
    "weekday_sin",
    "weekday_cos",
]

MIN_HISTORY_CANDLES = 60


def _safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    denominator = denominator.replace(0, np.nan)
    return numerator / denominator


def _rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    average_gain = gain.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()
    average_loss = loss.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()
    relative_strength = _safe_divide(average_gain, average_loss)
    rsi = 100.0 - (100.0 / (1.0 + relative_strength))
    rsi = rsi.where(average_loss != 0, 100.0)
    rsi = rsi.where(~((average_gain == 0) & (average_loss == 0)), 50.0)
    return rsi


def _atr(high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14) -> pd.Series:
    previous_close = close.shift(1)
    true_range = pd.concat(
        [
            high - low,
            (high - previous_close).abs(),
            (low - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return true_range.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()


def _compute_segment_features(segment: pd.DataFrame) -> pd.DataFrame:
    result = segment.copy()
    open_price = result["open"].astype(float)
    high = result["high"].astype(float)
    low = result["low"].astype(float)
    close = result["close"].astype(float)
    volume = result["volume"].astype(float)
    quote_volume = result["quote_asset_volume"].astype(float)

    for periods in (1, 3, 6, 12, 24):
        result[f"return_{periods}"] = close.pct_change(periods=periods, fill_method=None)

    result["price_range"] = _safe_divide(high - low, close)
    result["body_return"] = _safe_divide(close - open_price, open_price)
    result["upper_shadow"] = _safe_divide(high - np.maximum(open_price, close), close)
    result["lower_shadow"] = _safe_divide(np.minimum(open_price, close) - low, close)
    result["close_position"] = _safe_divide(close - low, high - low)

    for window in (10, 20, 50):
        result[f"ema_{window}"] = close.ewm(span=window, adjust=False, min_periods=window).mean()
    for window in (10, 20):
        result[f"sma_{window}"] = close.rolling(window=window, min_periods=window).mean()

    result["close_over_ema_10"] = _safe_divide(close, result["ema_10"]) - 1.0
    result["close_over_ema_20"] = _safe_divide(close, result["ema_20"]) - 1.0
    result["close_over_ema_50"] = _safe_divide(close, result["ema_50"]) - 1.0
    result["close_over_sma_10"] = _safe_divide(close, result["sma_10"]) - 1.0
    result["close_over_sma_20"] = _safe_divide(close, result["sma_20"]) - 1.0
    result["sma_10_over_sma_20"] = _safe_divide(result["sma_10"], result["sma_20"]) - 1.0

    result["rsi_14"] = _rsi(close, window=14)

    ema_12 = close.ewm(span=12, adjust=False, min_periods=12).mean()
    ema_26 = close.ewm(span=26, adjust=False, min_periods=26).mean()
    result["macd"] = ema_12 - ema_26
    result["macd_signal"] = result["macd"].ewm(span=9, adjust=False, min_periods=9).mean()
    result["macd_hist"] = result["macd"] - result["macd_signal"]
    result["roc_12"] = close.pct_change(periods=12, fill_method=None)

    result["atr_14"] = _atr(high, low, close, window=14)
    for window in (6, 12, 24):
        result[f"volatility_{window}"] = (
            result["return_1"].rolling(window=window, min_periods=window).std()
        )
    result["hl_range_12"] = result["price_range"].rolling(window=12, min_periods=12).mean()

    middle_band = result["sma_20"]
    band_std = close.rolling(window=20, min_periods=20).std(ddof=0)
    result["bb_width_20"] = _safe_divide(4.0 * band_std, middle_band)

    result["volume_change"] = volume.pct_change(fill_method=None)
    result["log_volume"] = np.log1p(volume.clip(lower=0.0))
    result["quote_asset_volume"] = quote_volume
    result["number_of_trades"] = result["number_of_trades"].astype(float)
    result["taker_buy_base_ratio"] = _safe_divide(
        result["taker_buy_base_asset_volume"].astype(float), volume
    )
    result["taker_buy_quote_ratio"] = _safe_divide(
        result["taker_buy_quote_asset_volume"].astype(float), quote_volume
    )

    open_time = pd.to_datetime(result["open_time"], utc=True)
    hour = open_time.dt.hour.astype(float)
    weekday = open_time.dt.dayofweek.astype(float)
    result["hour"] = hour
    result["weekday"] = weekday
    result["is_weekend"] = (weekday >= 5).astype(float)
    result["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    result["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    result["weekday_sin"] = np.sin(2.0 * np.pi * weekday / 7.0)
    result["weekday_cos"] = np.cos(2.0 * np.pi * weekday / 7.0)

    result[FEATURE_COLUMNS] = result[FEATURE_COLUMNS].replace([np.inf, -np.inf], np.nan)
    return result


def build_features(frame: pd.DataFrame, interval: str = "1h") -> pd.DataFrame:
    """Build features without using future information.

    The data is split into contiguous segments wherever a timestamp gap exists.
    Every indicator is calculated separately inside a segment, so rolling and
    recursive indicators can never bridge a missing period. The first rows of
    each segment remain NaN until the indicator warm-up is complete.
    """

    validate_required_columns(frame)
    prepared = frame.copy()
    prepared["open_time"] = pd.to_datetime(prepared["open_time"], utc=True)
    prepared = prepared.sort_values("open_time").reset_index(drop=True)

    expected_interval = interval_to_timedelta(interval)
    segment_ids = (prepared["open_time"].diff() != expected_interval).cumsum()
    segment_ids = segment_ids.rename("segment_id")

    feature_frames = [
        _compute_segment_features(segment)
        for _, segment in prepared.groupby(segment_ids, sort=False)
    ]
    features = pd.concat(feature_frames).sort_index()
    return features.reset_index(drop=True)


def feature_matrix(frame: pd.DataFrame, feature_columns: Optional[List[str]] = None) -> pd.DataFrame:
    columns = list(feature_columns or FEATURE_COLUMNS)
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"Feature frame is missing columns: {missing}")
    return frame[columns].astype(float)


def feature_ranges(frame: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    """Return descriptive ranges for documented model metadata."""

    ranges: Dict[str, Dict[str, float]] = {}
    for column in FEATURE_COLUMNS:
        if column not in frame.columns:
            continue
        series = pd.to_numeric(frame[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
        ranges[column] = {
            "min": float(series.min()) if series.notna().any() else None,
            "max": float(series.max()) if series.notna().any() else None,
            "mean": float(series.mean()) if series.notna().any() else None,
        }
    return ranges
