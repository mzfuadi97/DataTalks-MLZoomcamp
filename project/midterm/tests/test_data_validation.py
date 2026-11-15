"""Tests for Binance ingestion, timestamp handling and validation."""

from __future__ import annotations

import pandas as pd

from cryptoquant.data_loader import (
    KLINE_COLUMNS,
    load_kline_csv,
    parse_binance_timestamps,
)
from cryptoquant.validation import (
    clean_klines,
    find_missing_intervals,
    invalid_ohlc_mask,
    validate_klines,
)

from helpers import make_candles


def test_parse_binance_timestamps_handles_milliseconds_and_microseconds():
    values = [
        1609459200000,  # 2021-01-01 00:00:00 UTC in milliseconds
        1735689600000000,  # 2025-01-01 00:00:00 UTC in microseconds
    ]
    parsed = parse_binance_timestamps(values)
    assert str(parsed.iloc[0].tzinfo) == "UTC"
    assert parsed.iloc[0] == pd.Timestamp("2021-01-01", tz="UTC")
    assert parsed.iloc[1] == pd.Timestamp("2025-01-01", tz="UTC")


def test_load_kline_csv_assigns_columns_and_parses_mixed_units(tmp_path):
    rows = [
        [
            1609459200000,
            29000.0,
            29500.0,
            28900.0,
            29400.0,
            100.0,
            1609462799999,
            2940000.0,
            1000,
            50.0,
            1470000.0,
            0,
        ],
        [
            1735689600000000,
            90000.0,
            90500.0,
            89800.0,
            90300.0,
            120.5,
            1735693199999999,
            10890000.0,
            25000,
            65.2,
            5890000.0,
            0,
        ],
    ]
    csv_path = tmp_path / "sample.csv"
    pd.DataFrame(rows).to_csv(csv_path, header=False, index=False)

    frame = load_kline_csv(csv_path)

    assert list(frame.columns) == [
        column for column in KLINE_COLUMNS if column != "ignore"
    ]
    assert frame.loc[0, "open_time"] == pd.Timestamp("2021-01-01", tz="UTC")
    assert frame.loc[1, "open_time"] == pd.Timestamp("2025-01-01", tz="UTC")
    assert frame.loc[0, "close"] == 29400.0
    assert frame.loc[1, "number_of_trades"] == 25000.0


def test_load_kline_csv_drops_embedded_header(tmp_path):
    rows = [
        list(KLINE_COLUMNS),
        [
            1609459200000,
            29000.0,
            29500.0,
            28900.0,
            29400.0,
            100.0,
            1609462799999,
            2940000.0,
            1000,
            50.0,
            1470000.0,
            0,
        ],
    ]
    csv_path = tmp_path / "with_header.csv"
    pd.DataFrame(rows).to_csv(csv_path, header=False, index=False)

    frame = load_kline_csv(csv_path)

    assert len(frame) == 1
    assert frame.loc[0, "open_time"] == pd.Timestamp("2021-01-01", tz="UTC")


def test_validation_detects_duplicates_and_invalid_ohlc():
    frame = make_candles(20)
    frame.loc[1, "open_time"] = frame.loc[0, "open_time"]
    frame.loc[5, "high"] = frame.loc[5, "low"] - 10.0

    report = validate_klines(frame, interval="1h")

    assert report["duplicate_timestamps"] == 1
    assert report["invalid_ohlc_rows"] >= 1
    assert report["valid"] is False
    assert invalid_ohlc_mask(frame).sum() >= 1


def test_clean_klines_removes_only_invalid_and_duplicate_rows():
    frame = make_candles(30)
    original_rows = len(frame)
    frame.loc[1, "open_time"] = frame.loc[0, "open_time"]
    frame.loc[10, "high"] = frame.loc[10, "close"] - 1.0
    frame.loc[20, "volume"] = -5.0

    clean, report = clean_klines(frame, interval="1h")

    assert len(clean) < original_rows
    assert clean["open_time"].is_unique
    assert clean["open_time"].is_monotonic_increasing
    assert report["duplicate_timestamps_removed"] == 1
    assert report["invalid_ohlc_rows_removed"] >= 2
    assert not invalid_ohlc_mask(clean).any()


def test_clean_klines_preserves_valid_large_price_move():
    frame = make_candles(30)
    frame.loc[15, ["open", "high", "low", "close"]] = [90000.0, 120000.0, 89000.0, 119000.0]

    clean, _ = clean_klines(frame, interval="1h")

    assert len(clean) == len(frame)


def test_missing_intervals_are_reported_not_filled():
    frame = make_candles(12)
    frame = frame.drop(index=[6]).reset_index(drop=True)

    gaps = find_missing_intervals(frame, interval="1h")

    assert len(gaps) == 1
    assert int(gaps.loc[0, "missing_candles"]) == 1

    clean, report = clean_klines(frame, interval="1h")
    assert len(clean) == len(frame)
    assert report["gap_count"] == 1
    assert report["missing_candles"] == 1


def test_validation_reports_unsorted_rows():
    frame = make_candles(10).iloc[::-1].reset_index(drop=True)

    report = validate_klines(frame, interval="1h")

    assert any("sorted" in issue for issue in report["issues"])

