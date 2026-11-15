"""Tests for model threshold selection and cost-aware trading thresholds."""

from __future__ import annotations

import numpy as np
import pandas as pd

from cryptoquant.evaluation import choose_trading_threshold
from cryptoquant.modeling import choose_threshold


def test_choose_threshold_respects_predicted_rate_band():
    labels = np.array([1] * 10 + [0] * 90, dtype=int)
    probabilities = np.array([0.6] * 10 + [0.4] * 90, dtype=float)
    thresholds = [0.35, 0.4, 0.45, 0.5, 0.55, 0.6]

    result = choose_threshold(labels, probabilities, thresholds=thresholds)

    assert result["constraint_satisfied"] is True
    assert result["positive_rate"] <= 0.15 + 1e-12
    assert result["positive_rate"] >= 0.05 - 1e-12
    assert result["f1"] > 0.9


def test_choose_trading_threshold_falls_back_when_min_trades_is_not_reached():
    frame = pd.DataFrame(
        {
            "open_time": pd.date_range("2025-01-01", periods=10, freq="1h", tz="UTC"),
            "open": np.full(10, 100.0),
            "close": np.full(10, 101.0),
            "target_valid": [True] * 9 + [False],
        }
    )
    probabilities = np.full(10, 0.2, dtype=float)

    result = choose_trading_threshold(
        frame,
        probabilities,
        fallback_threshold=0.5,
        min_trades=50,
    )

    assert result["selection"] == "fallback_classification_threshold"
    assert result["threshold"] == 0.5
