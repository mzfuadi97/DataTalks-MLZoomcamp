"""Repeatable dataset preparation pipeline shared by scripts and notebooks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Union

import pandas as pd

from .data_loader import load_raw_klines
from .features import FEATURE_COLUMNS, build_features
from .target import add_target, drop_missing_features, split_summary, chronological_split
from .validation import clean_klines, validate_klines

PathLike = Union[str, Path]


def write_json(path: PathLike, payload: Dict[str, Any]) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, default=str)
    return output_path


def prepare_from_raw(
    raw_paths: Iterable[PathLike],
    interval: str = "1h",
    horizon: int = 1,
    threshold: float = 0.0,
    start: Optional[str] = None,
    end: Optional[str] = None,
    clean_path: Optional[PathLike] = None,
    processed_path: Optional[PathLike] = None,
    quality_report_path: Optional[PathLike] = None,
    feature_columns=FEATURE_COLUMNS,
) -> Dict[str, Any]:
    """Load raw archives, validate, clean, engineer features and save outputs."""

    raw = load_raw_klines(raw_paths)
    if start is not None:
        raw = raw.loc[raw["open_time"] >= pd.Timestamp(start, tz="UTC")]
    if end is not None:
        raw = raw.loc[raw["open_time"] <= pd.Timestamp(end, tz="UTC")]
    raw = raw.reset_index(drop=True)
    if raw.empty:
        raise ValueError("No rows remain after applying the requested date range")

    raw_validation = validate_klines(raw, interval=interval)
    clean, quality = clean_klines(raw, interval=interval, report=raw_validation)
    quality["raw_validation"] = raw_validation

    features = build_features(clean, interval=interval)
    labelled = add_target(
        features,
        horizon=horizon,
        threshold=threshold,
        interval=interval,
    )
    processed = drop_missing_features(labelled, feature_columns)
    quality["processed_rows"] = int(len(processed))
    quality["feature_rows_dropped_for_warmup_or_target"] = int(len(features) - len(processed))

    if clean_path is not None:
        clean_output = Path(clean_path)
        clean_output.parent.mkdir(parents=True, exist_ok=True)
        clean.to_parquet(clean_output, index=False)
        quality["clean_path"] = str(clean_output)

    if processed_path is not None:
        processed_output = Path(processed_path)
        processed_output.parent.mkdir(parents=True, exist_ok=True)
        processed.to_parquet(processed_output, index=False)
        quality["processed_path"] = str(processed_output)

    if quality_report_path is not None:
        write_json(quality_report_path, quality)

    return {
        "clean": clean,
        "processed": processed,
        "quality": quality,
    }


def prepare_from_clean_frame(
    frame: pd.DataFrame,
    interval: str = "1h",
    horizon: int = 1,
    threshold: float = 0.0,
    feature_columns=FEATURE_COLUMNS,
) -> pd.DataFrame:
    """Build a model-ready frame from an already cleaned dataset."""

    features = build_features(frame, interval=interval)
    labelled = add_target(
        features,
        horizon=horizon,
        threshold=threshold,
        interval=interval,
    )
    return drop_missing_features(labelled, feature_columns)


def split_processed_frame(
    frame: pd.DataFrame,
    split_config: Dict[str, str],
) -> Dict[str, pd.DataFrame]:
    return chronological_split(
        frame,
        train_end=split_config["train_end"],
        validation_end=split_config["validation_end"],
        test_end=split_config["test_end"],
    )


def describe_splits(splits: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
    return split_summary(splits)
