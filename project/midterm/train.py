"""Train, compare, select and export the CryptoQuant ML model.

Usage:
    python train.py --input data/processed/BTCUSDT_1h_features.parquet --output models/
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cryptoquant.config import load_config, resolve_path  # noqa: E402
from cryptoquant.data_loader import discover_raw_files, read_dataset  # noqa: E402
from cryptoquant.evaluation import (  # noqa: E402
    classification_metrics,
    choose_trading_threshold,
    feature_importance_table,
    permutation_importance_table,
    simulate_long_only,
    summarize_search,
)
from cryptoquant.features import FEATURE_COLUMNS  # noqa: E402
from cryptoquant.modeling import (  # noqa: E402
    DEFAULT_PARAM_DISTRIBUTIONS,
    MODEL_NAMES,
    build_pipeline,
    choose_threshold,
    probability_up,
    save_artifact,
    save_metadata,
    to_jsonable,
    tune_with_time_series,
)
from cryptoquant.preprocessing import (  # noqa: E402
    prepare_from_clean_frame,
    prepare_from_raw,
)
from cryptoquant.target import chronological_split, drop_missing_features  # noqa: E402


def parse_args(argv: Optional[list] = None) -> argparse.Namespace:
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config", default=None)
    known, _ = pre_parser.parse_known_args(argv)
    config = load_config(known.config)
    data = config["data"]
    modeling = config["modeling"]
    project = config["project"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=known.config)
    parser.add_argument("--input", default=None, help="Processed or clean dataset path")
    parser.add_argument("--raw-dir", default=data["raw_dir"])
    parser.add_argument("--output-dir", default=None, help="Directory for model artifacts")
    parser.add_argument("--reports-dir", default="reports")
    parser.add_argument("--models", nargs="+", default=None, choices=MODEL_NAMES)
    parser.add_argument("--search-iterations", type=int, default=modeling["search_iterations"])
    parser.add_argument("--cv-splits", type=int, default=modeling["cv_splits"])
    parser.add_argument("--seed", type=int, default=project["random_seed"])
    parser.add_argument("--no-tune", action="store_true")
    parser.add_argument("--skip-backtest", action="store_true")
    parser.add_argument("--skip-permutation", action="store_true")
    args = parser.parse_args(argv)
    if args.models is None:
        args.models = list(modeling["models"])
    return args


def _load_frame(args: argparse.Namespace, config: Dict[str, Any]) -> tuple:
    data = config["data"]
    target = config["target"]
    input_path = resolve_path(args.input) if args.input else resolve_path(data["processed_path"])
    source = "processed_dataset"

    if not input_path.exists():
        raw_files = discover_raw_files(resolve_path(args.raw_dir))
        if not raw_files:
            raise SystemExit(
                f"Dataset not found at {input_path} and no raw files exist in "
                f"{resolve_path(args.raw_dir)}. Run scripts/download_data.py first."
            )
        print(f"Processed dataset not found; preparing from {len(raw_files)} raw file(s)")
        result = prepare_from_raw(
            raw_files,
            interval=data["interval"],
            horizon=int(target["horizon"]),
            threshold=float(target["threshold"]),
            start=str(data["start"]),
            end=str(data["end"]),
            clean_path=resolve_path(data["clean_path"]),
            processed_path=input_path,
            quality_report_path=resolve_path(data["quality_report_path"]),
        )
        frame = result["processed"]
        source = "rebuilt_from_raw_archives"
    else:
        frame = read_dataset(input_path)
        if not all(column in frame.columns for column in FEATURE_COLUMNS + ["target"]):
            print("Input does not contain model features; building them from the clean frame")
            frame = prepare_from_clean_frame(
                frame,
                interval=data["interval"],
                horizon=int(target["horizon"]),
                threshold=float(target["threshold"]),
            )
            source = "features_built_from_clean_dataset"

    return frame, str(input_path), source


def _train_one_model(
    name: str,
    train: pd.DataFrame,
    validation: pd.DataFrame,
    seed: int,
    tune: bool,
    search_iterations: int,
    cv_splits: int,
    thresholds: Optional[List[float]] = None,
    fee_rate: float = 0.001,
    slippage_rate: float = 0.0005,
    fallback_threshold: Optional[float] = None,
) -> Dict[str, Any]:
    x_train = train[FEATURE_COLUMNS].astype(float)
    y_train = train["target"].astype(int)
    x_validation = validation[FEATURE_COLUMNS].astype(float)
    y_validation = validation["target"].astype(int)

    search = None
    best_params: Dict[str, Any] = {}
    cv_summary = None
    if tune:
        print(f"Tuning {name} with {search_iterations} candidates and {cv_splits} folds")
        search = tune_with_time_series(
            estimator=build_pipeline(name, random_seed=seed),
            param_distributions=DEFAULT_PARAM_DISTRIBUTIONS[name],
            features=x_train,
            labels=y_train,
            cv_splits=cv_splits,
            n_iter=search_iterations,
            random_seed=seed,
        )
        model = search.best_estimator_
        best_params = {key: value for key, value in search.best_params_.items()}
        cv_summary = {
            "best_cv_f1": float(search.best_score_),
            "best_params": best_params,
            "top_results": summarize_search(search, top_n=5).to_dict(orient="records"),
        }
    else:
        print(f"Fitting {name} with default hyperparameters")
        model = build_pipeline(name, random_seed=seed)
        model.fit(x_train, y_train)

    validation_probabilities = probability_up(model, x_validation)
    threshold_result = choose_threshold(
        y_validation, validation_probabilities, thresholds=thresholds
    )
    threshold = threshold_result["threshold"]
    validation_metrics = classification_metrics(
        y_validation, validation_probabilities, threshold
    )
    metrics_at_half = classification_metrics(y_validation, validation_probabilities, 0.5)
    trading_threshold_result = choose_trading_threshold(
        validation,
        validation_probabilities,
        fee_rate=fee_rate,
        slippage_rate=slippage_rate,
        fallback_threshold=float(fallback_threshold if fallback_threshold is not None else threshold),
    )
    trading_threshold = float(trading_threshold_result["threshold"])

    return {
        "name": name,
        "model": model,
        "best_params": best_params,
        "cv_summary": cv_summary,
        "threshold": threshold,
        "validation_metrics": validation_metrics,
        "validation_metrics_at_0_5": metrics_at_half,
        "trading_threshold": trading_threshold,
        "trading_threshold_result": trading_threshold_result,
        "validation_probabilities": validation_probabilities,
    }


def _selection_key(result: Dict[str, Any]) -> tuple:
    metrics = result["validation_metrics"]
    pr_auc = metrics.get("pr_auc") if metrics.get("pr_auc") is not None else -1.0
    roc_auc = metrics.get("roc_auc") if metrics.get("roc_auc") is not None else -1.0
    return (metrics.get("f1") or -1.0, pr_auc, roc_auc)


def _library_versions() -> Dict[str, str]:
    return {
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "scipy": scipy.__version__,
        "joblib": joblib.__version__,
    }


def main(argv: Optional[list] = None) -> int:
    args = parse_args(argv)
    config = load_config(args.config)
    project = config["project"]
    data = config["data"]
    target_config = config["target"]
    trading = config["trading"]

    frame, input_path, source = _load_frame(args, config)
    missing = [column for column in FEATURE_COLUMNS if column not in frame.columns]
    if missing:
        raise SystemExit(f"Dataset is missing feature columns: {missing}")

    splits = chronological_split(
        frame,
        train_end=config["split"]["train_end"],
        validation_end=config["split"]["validation_end"],
        test_end=config["split"]["test_end"],
    )
    prepared = {
        name: drop_missing_features(split, FEATURE_COLUMNS)
        for name, split in splits.items()
    }
    for name in ("train", "validation", "test"):
        if prepared[name].empty:
            raise SystemExit(f"Split '{name}' is empty after dropping missing features/targets")
        print(
            f"{name}: {len(prepared[name])} rows "
            f"({prepared[name]['open_time'].min()} -> {prepared[name]['open_time'].max()})"
        )

    train = prepared["train"]
    validation = prepared["validation"]
    test = prepared["test"]

    print("Training candidate models; the test split is untouched until the end")
    results: List[Dict[str, Any]] = []
    for name in args.models:
        result = _train_one_model(
            name,
            train,
            validation,
            seed=args.seed,
            tune=not args.no_tune,
            search_iterations=args.search_iterations,
            cv_splits=args.cv_splits,
            thresholds=config["modeling"].get("thresholds"),
            fee_rate=float(trading["fee_rate"]),
            slippage_rate=float(trading["slippage_rate"]),
        )
        results.append(result)
        metrics = result["validation_metrics"]
        print(
            f"{name}: validation f1={metrics['f1']:.4f}, "
            f"pr_auc={metrics['pr_auc']}, roc_auc={metrics['roc_auc']}, "
            f"threshold={result['threshold']:.2f}"
        )

    best = max(results, key=_selection_key)
    print(f"Selected model: {best['name']} (validation f1={best['validation_metrics']['f1']:.4f})")

    final_train = pd.concat([train, validation], ignore_index=True)
    final_model = build_pipeline(
        best["name"], params=best["best_params"] or None, random_seed=args.seed
    )
    final_model.fit(
        final_train[FEATURE_COLUMNS].astype(float),
        final_train["target"].astype(int),
    )
    threshold = float(best["threshold"])
    trading_threshold = float(best["trading_threshold"])

    test_features = test[FEATURE_COLUMNS].astype(float)
    test_probabilities = probability_up(final_model, test_features)
    test_metrics = classification_metrics(test["target"].astype(int), test_probabilities, threshold)
    print("Final test metrics (evaluated once):")
    print(json.dumps(test_metrics, indent=2))

    native_importance = feature_importance_table(final_model, FEATURE_COLUMNS)
    permutation_importance = None
    if not args.skip_permutation:
        print("Calculating permutation importance on validation data")
        permutation_importance = permutation_importance_table(
            best["model"],
            validation[FEATURE_COLUMNS].astype(float),
            validation["target"].astype(int),
            random_state=args.seed,
        )

    backtest: Dict[str, Any] = {}
    equity_frame = None
    if not args.skip_backtest:
        simulation = simulate_long_only(
            test,
            test_probabilities,
            threshold=trading_threshold,
            fee_rate=float(trading["fee_rate"]),
            slippage_rate=float(trading["slippage_rate"]),
        )
        backtest = simulation["metrics"]
        equity_frame = simulation["equity"]
        print("Test paper-trading simulation:")
        print(json.dumps(backtest, indent=2))

    output_dir = resolve_path(args.output_dir) if args.output_dir else None
    if output_dir is not None:
        model_path = output_dir / "cryptoquant_model.joblib"
        metadata_path = output_dir / "model_metadata.json"
    else:
        model_path = resolve_path(config["artifact"]["model_path"])
        metadata_path = resolve_path(config["artifact"]["metadata_path"])

    reports_dir = resolve_path(args.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    comparison_rows = []
    for result in results:
        row = {"model": result["name"], "threshold": result["threshold"]}
        row.update(
            {
                key: value
                for key, value in result["validation_metrics"].items()
                if key not in {"confusion_matrix"}
            }
        )
        row["selected"] = result["name"] == best["name"]
        comparison_rows.append(row)
    pd.DataFrame(comparison_rows).to_csv(reports_dir / "model_comparison.csv", index=False)

    if not native_importance.empty:
        native_importance.to_csv(reports_dir / "feature_importance_native.csv", index=False)
    if permutation_importance is not None and not permutation_importance.empty:
        permutation_importance.head(30).to_csv(
            reports_dir / "feature_importance_permutation.csv", index=False
        )

    test_predictions = test[["open_time", "open", "high", "low", "close", "target", "future_return"]].copy()
    test_predictions["probability_up"] = test_probabilities
    test_predictions["prediction_at_probability_threshold"] = (test_probabilities >= threshold).astype(int)
    test_predictions["prediction_at_trading_threshold"] = (test_probabilities >= trading_threshold).astype(int)
    test_predictions.to_csv(reports_dir / "test_predictions.csv", index=False)
    if equity_frame is not None:
        equity_frame.to_csv(reports_dir / "backtest_equity_test.csv", index=False)

    metadata: Dict[str, Any] = {
        "model_name": best["name"],
        "model_version": project["version"],
        "artifact_format": "joblib dict: {model, feature_columns, probability_threshold, metadata}",
        "training_timestamp": datetime.now(timezone.utc).isoformat(),
        "random_seed": args.seed,
        "market": data["market"],
        "symbol": data["symbol"],
        "interval": data["interval"],
        "target_definition": {
            "task": "binary classification of the next candle direction",
            "horizon": int(target_config["horizon"]),
            "threshold": float(target_config["threshold"]),
            "formula": "y=1 if Close[t+1]/Close[t]-1 > threshold else 0",
            "classes": {"1": "UP", "0": "NOT_UP"},
        },
        "feature_columns": FEATURE_COLUMNS,
        "probability_threshold": threshold,
        "trading_threshold": trading_threshold,
        "trading_threshold_selection": best["trading_threshold_result"],
        "data": {
            "source": "Binance Public Data - Spot klines",
            "source_url": data.get("source_base_url", "https://data.binance.vision"),
            "input_path": input_path,
            "input_origin": source,
            "rows_loaded": int(len(frame)),
            "start": pd.Timestamp(frame["open_time"].min()).isoformat(),
            "end": pd.Timestamp(frame["open_time"].max()).isoformat(),
        },
        "split_boundaries": {
            "train_end": config["split"]["train_end"],
            "validation_end": config["split"]["validation_end"],
            "test_end": config["split"]["test_end"],
        },
        "splits": {
            name: {
                "rows": int(len(part)),
                "start": pd.Timestamp(part["open_time"].min()).isoformat(),
                "end": pd.Timestamp(part["open_time"].max()).isoformat(),
                "up_ratio": float(part["target"].mean()),
            }
            for name, part in prepared.items()
        },
        "final_training_rows": int(len(final_train)),
        "best_params": best["best_params"],
        "cv_summary": best["cv_summary"],
        "validation_metrics": best["validation_metrics"],
        "validation_metrics_at_0_5": best["validation_metrics_at_0_5"],
        "model_comparison": comparison_rows,
        "test_metrics": test_metrics,
        "backtest_test": backtest,
        "feature_importance_native_top": (
            native_importance.head(20).to_dict(orient="records")
            if not native_importance.empty
            else []
        ),
        "feature_importance_permutation_top": (
            permutation_importance.head(20).to_dict(orient="records")
            if permutation_importance is not None and not permutation_importance.empty
            else []
        ),
        "library_versions": _library_versions(),
        "notes": [
            "The test split was evaluated once after model and threshold selection.",
            "The final model was refit on the train and validation periods.",
            "The probability threshold was selected on the validation period only.",
            "The trading threshold was selected on the validation period only by net return after costs.",
            "Paper-trading results are simulations, not evidence of future profitability.",
        ],
    }
    metadata = to_jsonable(metadata)

    save_artifact(model_path, final_model, metadata)
    save_metadata(metadata_path, metadata)
    print(f"Model artifact: {model_path}")
    print(f"Metadata: {metadata_path}")
    print(f"Reports: {reports_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

