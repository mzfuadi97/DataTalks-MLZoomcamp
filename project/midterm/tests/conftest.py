"""Shared pytest fixtures and import path setup."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "tests"))

from cryptoquant.features import FEATURE_COLUMNS  # noqa: E402
from cryptoquant.modeling import build_pipeline, save_artifact  # noqa: E402
from helpers import make_candles  # noqa: E402


@pytest.fixture
def synthetic_candles() -> pd.DataFrame:
    return make_candles()


@pytest.fixture
def model_artifact(tmp_path: Path) -> Path:
    rng = np.random.default_rng(11)
    features = pd.DataFrame(
        rng.normal(size=(400, len(FEATURE_COLUMNS))),
        columns=FEATURE_COLUMNS,
    )
    signal = features["return_1"] + features["rsi_14"] / 100.0
    labels = (signal + rng.normal(0, 0.5, len(features)) > 0).astype(int)
    model = build_pipeline("logistic_regression", random_seed=42)
    model.fit(features, labels)

    metadata = {
        "model_name": "logistic_regression",
        "model_version": "test-1.0.0",
        "market": "spot",
        "symbol": "BTCUSDT",
        "interval": "1h",
        "feature_columns": FEATURE_COLUMNS,
        "probability_threshold": 0.5,
        "target_definition": {"horizon": 1, "threshold": 0.0},
    }
    artifact_path = tmp_path / "cryptoquant_model.joblib"
    save_artifact(artifact_path, model, metadata)
    return artifact_path
