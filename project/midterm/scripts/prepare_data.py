"""Prepare cleaned and model-ready datasets from downloaded Binance archives."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cryptoquant.config import load_config, resolve_path  # noqa: E402
from cryptoquant.data_loader import discover_raw_files  # noqa: E402
from cryptoquant.preprocessing import (  # noqa: E402
    describe_splits,
    prepare_from_raw,
    split_processed_frame,
)


def parse_args(argv: Optional[list] = None) -> argparse.Namespace:
    config = load_config()
    data = config["data"]
    target = config["target"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", default=data["raw_dir"])
    parser.add_argument("--interval", default=data["interval"])
    parser.add_argument("--start", default=str(data["start"]))
    parser.add_argument("--end", default=str(data["end"]))
    parser.add_argument("--horizon", type=int, default=int(target["horizon"]))
    parser.add_argument("--threshold", type=float, default=float(target["threshold"]))
    parser.add_argument("--clean-out", default=data["clean_path"])
    parser.add_argument("--processed-out", default=data["processed_path"])
    parser.add_argument("--quality-report", default=data["quality_report_path"])
    parser.add_argument("--no-save", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[list] = None) -> int:
    args = parse_args(argv)
    raw_dir = resolve_path(args.raw_dir)
    raw_files = discover_raw_files(raw_dir)
    if not raw_files:
        print(
            f"No raw .zip/.csv files found in {raw_dir}.\n"
            "Run `python scripts/download_data.py` first.",
            file=sys.stderr,
        )
        return 2

    print(f"Loading {len(raw_files)} raw file(s) from {raw_dir}")
    result = prepare_from_raw(
        raw_files,
        interval=args.interval,
        horizon=args.horizon,
        threshold=args.threshold,
        start=args.start,
        end=args.end,
        clean_path=None if args.no_save else resolve_path(args.clean_out),
        processed_path=None if args.no_save else resolve_path(args.processed_out),
        quality_report_path=None if args.no_save else resolve_path(args.quality_report),
    )

    quality = result["quality"]
    print(
        json.dumps(
            {
                "raw_rows": quality.get("input_rows"),
                "clean_rows": quality.get("output_rows"),
                "processed_rows": quality.get("processed_rows"),
                "duplicate_timestamps_removed": quality.get("duplicate_timestamps_removed"),
                "invalid_ohlc_rows_removed": quality.get("invalid_ohlc_rows_removed"),
                "gap_count": quality.get("gap_count"),
                "missing_candles": quality.get("missing_candles"),
                "start": quality.get("start"),
                "end": quality.get("end"),
            },
            indent=2,
        )
    )

    config = load_config()
    splits = split_processed_frame(result["processed"], config["split"])
    print("Split summary:")
    print(json.dumps(describe_splits(splits), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
