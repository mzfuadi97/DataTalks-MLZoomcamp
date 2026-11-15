"""Run a prediction from a CSV file of recent candles."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cryptoquant.config import load_config, resolve_path  # noqa: E402
from cryptoquant.features import MIN_HISTORY_CANDLES, build_features  # noqa: E402
from cryptoquant.modeling import load_artifact, probability_up  # noqa: E402


def predict_from_frame(artifact: Dict[str, Any], frame: pd.DataFrame) -> Dict[str, Any]:
    metadata = artifact.get("metadata", {})
    feature_columns = artifact["feature_columns"]
    model = artifact["model"]
    threshold = float(artifact.get("probability_threshold", 0.5))
    interval = metadata.get("interval", "1h")
    symbol = metadata.get("symbol", "BTCUSDT")
    model_version = artifact.get("model_version", metadata.get("model_version", "1.0.0"))

    if len(frame) < MIN_HISTORY_CANDLES:
        raise ValueError(f"At least {MIN_HISTORY_CANDLES} candles are required")

    engineered = build_features(frame, interval=interval)
    last = engineered.iloc[-1]
    missing = [column for column in feature_columns if pd.isna(last[column])]
    if missing:
        raise ValueError(
            "Not enough consecutive history to calculate features: "
            + ", ".join(missing)
        )

    row = pd.DataFrame([last[feature_columns].astype(float)])
    probability = float(probability_up(model, row)[0])
    return {
        "symbol": symbol,
        "interval": interval,
        "prediction": "UP" if probability >= threshold else "NOT_UP",
        "probability_up": probability,
        "model_version": model_version,
        "prediction_horizon": f"next_{interval}",
        "threshold": threshold,
        "as_of": pd.Timestamp(last["open_time"]).isoformat(),
    }


def parse_args(argv: Optional[list] = None) -> argparse.Namespace:
    config = load_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=config["artifact"]["model_path"])
    parser.add_argument("--input", required=True, help="CSV with recent OHLCV candles")
    parser.add_argument("--output", default=None, help="Optional JSON output path")
    return parser.parse_args(argv)


def main(argv: Optional[list] = None) -> int:
    args = parse_args(argv)
    artifact = load_artifact(resolve_path(args.model))
    frame = pd.read_csv(Path(args.input))
    frame["open_time"] = pd.to_datetime(frame["open_time"], utc=True)
    frame = frame.sort_values("open_time").reset_index(drop=True)
    response = predict_from_frame(artifact, frame)
    text = json.dumps(response, indent=2)
    print(text)
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

