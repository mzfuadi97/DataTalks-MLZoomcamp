"""Classification metrics, feature importance and paper-trading simulation."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .modeling import probability_up


def classification_metrics(
    labels: Iterable[int],
    probabilities: Iterable[float],
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """Compute standard binary-classification metrics for the UP class."""

    y_true = np.asarray(list(labels), dtype=int)
    scores = np.asarray(list(probabilities), dtype=float)
    predictions = (scores >= threshold).astype(int)

    metrics: Dict[str, Any] = {
        "rows": int(len(y_true)),
        "threshold": float(threshold),
        "positive_rate_true": float(y_true.mean()) if len(y_true) else None,
        "positive_rate_predicted": float(predictions.mean()) if len(predictions) else None,
        "accuracy": float(accuracy_score(y_true, predictions)) if len(y_true) else None,
        "precision": float(precision_score(y_true, predictions, zero_division=0))
        if len(y_true)
        else None,
        "recall": float(recall_score(y_true, predictions, zero_division=0))
        if len(y_true)
        else None,
        "f1": float(f1_score(y_true, predictions, zero_division=0)) if len(y_true) else None,
        "roc_auc": None,
        "pr_auc": None,
        "confusion_matrix": None,
    }

    if len(np.unique(y_true)) == 2:
        metrics["roc_auc"] = float(roc_auc_score(y_true, scores))
        metrics["pr_auc"] = float(average_precision_score(y_true, scores))
        metrics["confusion_matrix"] = confusion_matrix(y_true, predictions).tolist()
    return metrics


def evaluate_model(
    model: Any,
    frame: pd.DataFrame,
    feature_columns: List[str],
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """Evaluate a fitted model on a labelled frame."""

    features = frame[feature_columns].astype(float)
    probabilities = probability_up(model, features)
    return classification_metrics(frame["target"].astype(int), probabilities, threshold)


def _final_estimator(model: Any) -> Any:
    if hasattr(model, "named_steps"):
        return model.named_steps.get("model", model)
    return model


def feature_importance_table(model: Any, feature_columns: List[str]) -> pd.DataFrame:
    """Return model-native importance where available (supporting analysis)."""

    estimator = _final_estimator(model)
    if hasattr(estimator, "coef_"):
        coefficients = np.ravel(estimator.coef_)
        return (
            pd.DataFrame(
                {
                    "feature": feature_columns,
                    "importance": coefficients,
                    "absolute_importance": np.abs(coefficients),
                }
            )
            .sort_values("absolute_importance", ascending=False)
            .reset_index(drop=True)
        )
    if hasattr(estimator, "feature_importances_"):
        importances = np.asarray(estimator.feature_importances_)
        return (
            pd.DataFrame(
                {
                    "feature": feature_columns,
                    "importance": importances,
                    "absolute_importance": np.abs(importances),
                }
            )
            .sort_values("absolute_importance", ascending=False)
            .reset_index(drop=True)
        )
    return pd.DataFrame(columns=["feature", "importance", "absolute_importance"])


def permutation_importance_table(
    model: Any,
    features: pd.DataFrame,
    labels: pd.Series,
    n_repeats: int = 5,
    random_state: int = 42,
) -> pd.DataFrame:
    """Permutation importance on validation data, not the final test set."""

    result = permutation_importance(
        model,
        features,
        labels,
        scoring="f1",
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=-1,
    )
    return (
        pd.DataFrame(
            {
                "feature": list(features.columns),
                "importance_mean": result.importances_mean,
                "importance_std": result.importances_std,
            }
        )
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )


def simulate_long_only(
    frame: pd.DataFrame,
    probabilities: Iterable[float],
    threshold: float = 0.5,
    fee_rate: float = 0.001,
    slippage_rate: float = 0.0005,
    periods_per_year: int = 24 * 365,
) -> Dict[str, Any]:
    """Simulate a long-only paper strategy with next-candle execution.

    A signal observed after candle ``t`` closes is executed at the open of
    candle ``t+1`` and exited at the close of candle ``t+1``. Costs are applied
    once on entry and once on exit: ``2 * (fee_rate + slippage_rate)``.
    """

    required = ["open", "close", "target_valid"]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"Backtest frame is missing columns: {missing}")

    data = frame.copy().reset_index(drop=True)
    scores = np.asarray(list(probabilities), dtype=float)
    if len(scores) != len(data):
        raise ValueError("probabilities must align one-to-one with frame rows")

    entry_price = data["open"].shift(-1)
    exit_price = data["close"].shift(-1)
    execution_valid = data["target_valid"].astype(bool)
    gross_return = exit_price / entry_price - 1.0

    signal = (scores >= threshold) & execution_valid & entry_price.notna()
    round_trip_cost = 2.0 * (float(fee_rate) + float(slippage_rate))
    net_return = pd.Series(0.0, index=data.index)
    net_return.loc[signal] = (gross_return.loc[signal] - round_trip_cost).astype(float)

    equity = (1.0 + net_return).cumprod()
    running_peak = equity.cummax()
    drawdown = equity / running_peak - 1.0

    trades = net_return.loc[signal]
    trade_count = int(signal.sum())
    wins = int((trades > 0).sum()) if trade_count else 0
    buy_hold_return = None
    if len(data) > 1 and float(data["close"].iloc[0]) > 0:
        buy_hold_return = float(data["close"].iloc[-1] / data["close"].iloc[0] - 1.0)

    std = float(net_return.std(ddof=0))
    sharpe = (
        float(net_return.mean() / std * np.sqrt(periods_per_year)) if std > 0 else None
    )

    result = {
        "threshold": float(threshold),
        "rows": int(len(data)),
        "trades": trade_count,
        "exposure": float(trade_count / len(data)) if len(data) else 0.0,
        "cumulative_strategy_return": float(equity.iloc[-1] - 1.0) if len(equity) else 0.0,
        "buy_and_hold_return": buy_hold_return,
        "max_drawdown": float(drawdown.min()) if len(drawdown) else 0.0,
        "sharpe_ratio": sharpe,
        "sharpe_annualization": f"sqrt({periods_per_year}) hourly periods",
        "win_rate": float(wins / trade_count) if trade_count else None,
        "average_return_per_trade": float(trades.mean()) if trade_count else None,
        "gross_return_before_costs": float(
            (signal.astype(float) * gross_return.fillna(0.0)).sum()
        ),
        "round_trip_cost": round_trip_cost,
        "fee_rate": float(fee_rate),
        "slippage_rate": float(slippage_rate),
    }
    equity_frame = data[["open_time"]].copy()
    equity_frame["probability_up"] = scores
    equity_frame["signal"] = signal.to_numpy()
    equity_frame["net_return"] = net_return
    equity_frame["equity"] = equity
    equity_frame["drawdown"] = drawdown
    return {"metrics": result, "equity": equity_frame}


def summarize_search(search: Any, top_n: int = 5) -> pd.DataFrame:
    """Extract the top CV results from a RandomizedSearchCV object."""

    results = pd.DataFrame(search.cv_results_)
    columns = [
        column
        for column in ["rank_test_f1_up", "mean_test_f1_up", "std_test_f1_up", "mean_test_roc_auc", "mean_test_average_precision", "params"]
        if column in results.columns
    ]
    if not columns:
        return results
    return results.sort_values("rank_test_f1_up").head(top_n)[columns].reset_index(drop=True)


def choose_trading_threshold(
    frame: pd.DataFrame,
    probabilities: Iterable[float],
    fee_rate: float = 0.001,
    slippage_rate: float = 0.0005,
    thresholds: Optional[Iterable[float]] = None,
    min_trades: int = 50,
    fallback_threshold: float = 0.5,
) -> Dict[str, Any]:
    """Choose a paper-trading threshold on validation net return after costs.

    This is intentionally separate from the classification threshold. A
    threshold that maximizes classification F1 can trade almost every candle
    and lose money once fees and slippage are included. The trading threshold is
    selected only on the validation period, with a minimum trade-count guard to
    avoid selecting a threshold that trades only a handful of times.
    """

    scores = np.asarray(list(probabilities), dtype=float)
    if thresholds is None:
        thresholds = np.round(np.arange(0.35, 0.81, 0.01), 2)

    candidates = []
    best = None
    for threshold in thresholds:
        simulation = simulate_long_only(
            frame,
            scores,
            threshold=float(threshold),
            fee_rate=fee_rate,
            slippage_rate=slippage_rate,
        )
        metrics = simulation["metrics"]
        candidate = {
            "threshold": float(threshold),
            "trades": int(metrics["trades"]),
            "exposure": float(metrics["exposure"]),
            "cumulative_strategy_return": float(metrics["cumulative_strategy_return"]),
            "max_drawdown": float(metrics["max_drawdown"]),
            "win_rate": float(metrics["win_rate"]) if metrics["win_rate"] is not None else None,
            "average_return_per_trade": metrics["average_return_per_trade"],
        }
        candidates.append(candidate)
        if metrics["trades"] < min_trades:
            continue
        key = (
            float(metrics["cumulative_strategy_return"]),
            float(metrics["max_drawdown"]),
        )
        if best is None or key > best[0]:
            best = (key, candidate)

    if best is None:
        return {
            "threshold": float(fallback_threshold),
            "selection": "fallback_classification_threshold",
            "min_trades": int(min_trades),
            "candidates_top": sorted(
                candidates, key=lambda item: item["cumulative_strategy_return"], reverse=True
            )[:10],
        }

    return {
        "threshold": float(best[1]["threshold"]),
        "selection": "max_validation_net_return_after_costs",
        "min_trades": int(min_trades),
        "validation_metrics": best[1],
        "candidates_top": sorted(
            [candidate for candidate in candidates if candidate["trades"] >= min_trades],
            key=lambda item: item["cumulative_strategy_return"],
            reverse=True,
        )[:10],
    }
