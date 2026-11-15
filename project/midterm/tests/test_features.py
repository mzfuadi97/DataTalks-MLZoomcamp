"""Tests for feature engineering, target alignment and leakage protection."""

from __future__ import annotations

import numpy as np
import pandas as pd

from cryptoquant.features import FEATURE_COLUMNS, build_features, feature_matrix
from cryptoquant.target import add_target, chronological_split, drop_missing_features

from helpers import make_candles


def test_build_features_has_all_columns_and_no_infinite_values():
    frame = make_candles(200)
    features = build_features(frame, interval="1h")

    assert set(FEATURE_COLUMNS).issubset(features.columns)
    assert feature_matrix(features).columns.tolist() == FEATURE_COLUMNS
    last_row = features[FEATURE_COLUMNS].iloc[-1].astype(float)
    assert last_row.notna().all()
    assert np.isfinite(last_row.to_numpy()).all()


def test_feature_order_matches_saved_contract():
    frame = make_candles(100)
    features = build_features(frame, interval="1h")
    matrix = feature_matrix(features)
    assert list(matrix.columns) == FEATURE_COLUMNS


def test_features_do_not_use_future_information():
    frame = make_candles(220)
    cutoff = 120
    modified = frame.copy()
    for column in ("open", "high", "low", "close"):
        modified.loc[cutoff:, column] = modified.loc[cutoff:, column] * 1.5
    modified.loc[cutoff:, "volume"] = modified.loc[cutoff:, "volume"] * 3.0
    modified.loc[cutoff:, "quote_asset_volume"] = (
        modified.loc[cutoff:, "quote_asset_volume"] * 3.0
    )
    modified.loc[cutoff:, "taker_buy_base_asset_volume"] = (
        modified.loc[cutoff:, "taker_buy_base_asset_volume"] * 3.0
    )
    modified.loc[cutoff:, "taker_buy_quote_asset_volume"] = (
        modified.loc[cutoff:, "taker_buy_quote_asset_volume"] * 3.0
    )

    original_features = build_features(frame, interval="1h")[FEATURE_COLUMNS]
    modified_features = build_features(modified, interval="1h")[FEATURE_COLUMNS]

    pd.testing.assert_frame_equal(
        original_features.iloc[:cutoff],
        modified_features.iloc[:cutoff],
        check_exact=False,
        rtol=1e-10,
        atol=1e-10,
    )


def test_features_do_not_bridge_a_data_gap():
    frame = make_candles(150)
    gapped = pd.concat([frame.iloc[:60], frame.iloc[61:]], ignore_index=True)

    features = build_features(gapped, interval="1h")

    assert features.loc[59, "return_1"] == features.loc[59, "return_1"]
    assert pd.isna(features.loc[60, "return_1"])
    assert features.iloc[-1]["return_1"] == features.iloc[-1]["return_1"]


def test_target_is_aligned_to_the_next_candle():
    frame = make_candles(30)
    frame["close"] = np.arange(1000.0, 1000.0 + len(frame))

    labelled = add_target(frame, horizon=1, threshold=0.0, interval="1h")

    assert (labelled["target"].iloc[:-1] == 1).all()
    assert pd.isna(labelled["target"].iloc[-1])
    assert labelled["future_return"].iloc[0] > 0


def test_cost_aware_threshold_changes_the_label():
    frame = make_candles(30)
    frame["close"] = np.arange(1000.0, 1030.0)  # roughly +0.1% per candle

    labelled = add_target(frame, horizon=1, threshold=0.05, interval="1h")

    assert (labelled["target"].iloc[:-1] == 0).all()


def test_target_is_missing_next_to_a_gap():
    frame = make_candles(12).drop(index=[5]).reset_index(drop=True)
    labelled = add_target(frame, horizon=1, threshold=0.0, interval="1h")

    assert pd.isna(labelled.loc[4, "target"])
    assert bool(labelled.loc[4, "target_valid"]) is False
    assert pd.notna(labelled.loc[5, "target"])


def test_chronological_split_purges_label_boundary_rows():
    frame = make_candles(100, start="2023-12-30T00:00:00Z")
    labelled = add_target(frame, horizon=1, threshold=0.0, interval="1h")

    splits = chronological_split(
        labelled,
        train_end="2023-12-31 23:59:59",
        validation_end="2024-01-01 23:59:59",
        test_end="2024-01-03 05:00:00",
    )

    train = splits["train"]
    validation = splits["validation"]
    assert len(train) > 0
    assert pd.to_datetime(train["target_open_time"], utc=True).max() <= pd.Timestamp(
        "2023-12-31 23:59:59", tz="UTC"
    )
    assert (
        pd.to_datetime(validation["target_open_time"], utc=True).max()
        <= pd.Timestamp("2024-01-01 23:59:59", tz="UTC")
    )
    assert train["open_time"].max() < validation["open_time"].min()


def test_drop_missing_features_removes_warmup_rows():
    frame = make_candles(120)
    features = build_features(frame, interval="1h")
    labelled = add_target(features, horizon=1, threshold=0.0, interval="1h")

    processed = drop_missing_features(labelled, FEATURE_COLUMNS)

    assert len(processed) > 0
    assert processed[FEATURE_COLUMNS].notna().all().all()
    assert processed["target"].notna().all()
    assert processed["open_time"].is_monotonic_increasing
