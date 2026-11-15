"""Project configuration loading and path helpers."""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

DEFAULT_CONFIG: Dict[str, Any] = {
    "project": {
        "name": "CryptoQuant ML",
        "version": "1.0.0",
        "random_seed": 42,
    },
    "data": {
        "market": "spot",
        "symbol": "BTCUSDT",
        "interval": "1h",
        "start": "2021-01-01",
        "end": "2025-12-31",
        "raw_dir": "data/raw/binance/spot/BTCUSDT/1h",
        "clean_path": "data/interim/BTCUSDT_1h_clean.parquet",
        "processed_path": "data/processed/BTCUSDT_1h_features.parquet",
        "quality_report_path": "data/interim/data_quality_report.json",
    },
    "split": {
        "train_end": "2023-12-31 23:59:59",
        "validation_end": "2024-12-31 23:59:59",
        "test_end": "2025-12-31 23:59:59",
    },
    "target": {
        "horizon": 1,
        "threshold": 0.0,
    },
    "modeling": {
        "selection_metric": "f1_up",
        "cv_splits": 3,
        "search_iterations": 20,
        "thresholds": [0.40, 0.45, 0.50, 0.55, 0.60],
        "models": [
            "logistic_regression",
            "random_forest",
            "hist_gradient_boosting",
        ],
    },
    "artifact": {
        "model_path": "models/cryptoquant_model.joblib",
        "metadata_path": "models/model_metadata.json",
    },
    "trading": {
        "fee_rate": 0.001,
        "slippage_rate": 0.0005,
    },
}


def project_root() -> Path:
    """Return the repository root.

    ``CRYPTOQUANT_ROOT`` can be used to override the detected root. When the
    package is imported from a source checkout, the root is two levels above
    ``src/cryptoquant``. Otherwise the current working directory is used.
    """

    env_root = os.environ.get("CRYPTOQUANT_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()

    candidates = [Path(__file__).resolve().parents[2], Path.cwd().resolve()]
    for candidate in candidates:
        if (candidate / "configs" / "config.yaml").exists():
            return candidate
    return Path.cwd().resolve()


def resolve_path(path: str, root: Optional[Path] = None) -> Path:
    """Resolve a possibly-relative path against the project root."""

    candidate = Path(path).expanduser()
    if candidate.is_absolute():
        return candidate
    base = Path(root) if root is not None else project_root()
    return (base / candidate).resolve()


def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge ``override`` into a copy of ``base``."""

    merged = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_config(path: Optional[str] = None) -> Dict[str, Any]:
    """Load YAML configuration merged on top of the built-in defaults."""

    if path is None:
        path = str(project_root() / "configs" / "config.yaml")
    config_path = resolve_path(path)
    if not config_path.exists():
        return copy.deepcopy(DEFAULT_CONFIG)
    with config_path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle) or {}
    return deep_merge(DEFAULT_CONFIG, loaded)
