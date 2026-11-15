"""Model pipelines, time-aware tuning and artifact persistence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

MODEL_NAMES = [
    "logistic_regression",
    "random_forest",
    "hist_gradient_boosting",
]

DEFAULT_PARAM_DISTRIBUTIONS: Dict[str, Dict[str, Any]] = {
    "logistic_regression": {
        "model__C": loguniform(1e-3, 1e2),
        "model__penalty": ["l2"],
        "model__class_weight": [None, "balanced"],
    },
    "random_forest": {
        "model__n_estimators": randint(100, 401),
        "model__max_depth": [None, 5, 10, 20, 40],
        "model__min_samples_split": randint(2, 41),
        "model__min_samples_leaf": randint(1, 41),
        "model__max_features": ["sqrt", 0.5, None],
        "model__class_weight": [None, "balanced", "balanced_subsample"],
    },
    "hist_gradient_boosting": {
        "model__learning_rate": loguniform(1e-3, 3e-1),
        "model__max_iter": [100, 200, 300, 500],
        "model__max_leaf_nodes": [15, 31, 63, 127],
        "model__min_samples_leaf": randint(20, 201),
        "model__l2_regularization": loguniform(1e-4, 10.0),
    },
}


def build_pipeline(
    model_name: str,
    params: Optional[Dict[str, Any]] = None,
    random_seed: int = 42,
) -> Pipeline:
    """Build an unfitted scikit-learn pipeline for a supported model."""

    name = model_name.lower()
    if name == "logistic_regression":
        estimator = LogisticRegression(
            max_iter=2000,
            solver="lbfgs",
            random_state=random_seed,
        )
        steps = [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", estimator),
        ]
    elif name == "random_forest":
        estimator = RandomForestClassifier(
            random_state=random_seed,
            n_jobs=-1,
        )
        steps = [
            ("imputer", SimpleImputer(strategy="median")),
            ("model", estimator),
        ]
    elif name == "hist_gradient_boosting":
        estimator = HistGradientBoostingClassifier(random_state=random_seed)
        steps = [
            ("imputer", SimpleImputer(strategy="median")),
            ("model", estimator),
        ]
    else:
        raise ValueError(
            f"Unsupported model '{model_name}'. Choose from {MODEL_NAMES}"
        )

    pipeline = Pipeline(steps=steps)
    if params:
        pipeline.set_params(**params)
    return pipeline


def tune_with_time_series(
    estimator: Pipeline,
    param_distributions: Dict[str, Any],
    features: pd.DataFrame,
    labels: pd.Series,
    cv_splits: int = 3,
    n_iter: int = 20,
    random_seed: int = 42,
) -> RandomizedSearchCV:
    """Tune a pipeline with expanding-window time-series cross-validation."""

    if len(features) <= cv_splits + 1:
        raise ValueError("Not enough rows for the requested number of CV splits")

    splitter = TimeSeriesSplit(n_splits=cv_splits, gap=1)
    search = RandomizedSearchCV(
        estimator=estimator,
        param_distributions=param_distributions,
        n_iter=max(1, n_iter),
        scoring={
            "f1_up": "f1",
            "roc_auc": "roc_auc",
            "average_precision": "average_precision",
        },
        refit="f1_up",
        cv=splitter,
        random_state=random_seed,
        n_jobs=-1,
        error_score="raise",
        verbose=0,
    )
    search.fit(features, labels)
    return search


def probability_up(model: Any, features: pd.DataFrame) -> np.ndarray:
    """Return the predicted probability of class 1 in a robust way."""

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(features)
        classes = list(getattr(model, "classes_", [0, 1]))
        if probabilities.ndim == 1:
            return probabilities
        if 1 in classes:
            return probabilities[:, classes.index(1)]
        return probabilities[:, -1]
    predictions = model.predict(features)
    return np.asarray(predictions, dtype=float)


def choose_threshold(
    labels: Iterable[int],
    probabilities: Iterable[float],
    thresholds: Optional[Iterable[float]] = None,
    min_positive_rate: Optional[float] = None,
    max_positive_rate: Optional[float] = None,
) -> Dict[str, float]:
    """Choose an UP-probability threshold that maximizes F1 on validation.

    F1 alone can reward predicting the positive class almost everywhere when
    the signal is weak. The search therefore keeps the predicted positive rate
    inside a band around the observed base rate. If no threshold satisfies the
    band, the threshold whose predicted rate is closest to the base rate is
    used as a deterministic fallback.
    """

    y_true = np.asarray(list(labels), dtype=int)
    scores = np.asarray(list(probabilities), dtype=float)
    if thresholds is None:
        thresholds = np.round(np.arange(0.35, 0.651, 0.01), 2)
    thresholds = [float(threshold) for threshold in thresholds]

    base_rate = float(y_true.mean()) if len(y_true) else 0.5
    if min_positive_rate is None:
        min_positive_rate = max(0.05, 0.5 * base_rate)
    if max_positive_rate is None:
        max_positive_rate = min(0.95, 1.5 * base_rate)

    best_threshold = 0.5
    best_f1 = -1.0
    best_rate = None
    found = False

    fallback_threshold = 0.5
    fallback_distance = float("inf")
    fallback_f1 = -1.0

    for threshold in thresholds:
        predictions = (scores >= threshold).astype(int)
        predicted_rate = float(predictions.mean())
        f1 = float(f1_score(y_true, predictions, zero_division=0))

        distance = abs(predicted_rate - base_rate)
        if distance < fallback_distance or (
            np.isclose(distance, fallback_distance) and f1 > fallback_f1
        ):
            fallback_distance = distance
            fallback_f1 = f1
            fallback_threshold = threshold

        if not (min_positive_rate <= predicted_rate <= max_positive_rate):
            continue

        found = True
        if f1 > best_f1 or (
            np.isclose(f1, best_f1)
            and abs(threshold - 0.5) < abs(best_threshold - 0.5)
        ):
            best_f1 = f1
            best_threshold = threshold
            best_rate = predicted_rate

    if not found:
        best_threshold = fallback_threshold
        best_f1 = fallback_f1
        best_rate = None

    return {
        "threshold": float(best_threshold),
        "f1": float(best_f1),
        "positive_rate": best_rate,
        "base_rate": base_rate,
        "positive_rate_band": [float(min_positive_rate), float(max_positive_rate)],
        "constraint_satisfied": bool(found),
    }


def save_artifact(
    model_path: Path,
    model: Any,
    metadata: Dict[str, Any],
) -> Path:
    """Persist the fitted pipeline plus prediction-critical metadata."""

    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model,
        "feature_columns": metadata["feature_columns"],
        "probability_threshold": metadata.get("probability_threshold", 0.5),
        "model_version": metadata.get("model_version", "1.0.0"),
        "metadata": metadata,
    }
    joblib.dump(payload, model_path)
    return model_path


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    return str(value)


def to_jsonable(value: Any) -> Any:
    """Round-trip a value through JSON so numpy/pandas types become native."""

    return json.loads(json.dumps(value, default=_json_default))


def save_metadata(metadata_path: Path, metadata: Dict[str, Any]) -> Path:
    metadata_path = Path(metadata_path)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, ensure_ascii=False, default=_json_default)
    return metadata_path


def load_artifact(model_path: Path) -> Dict[str, Any]:
    """Load a trusted joblib artifact created by ``save_artifact``."""

    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model artifact not found: {model_path}")
    payload = joblib.load(model_path)
    if not isinstance(payload, dict) or "model" not in payload:
        raise ValueError("Model artifact does not have the expected structure")
    if "feature_columns" not in payload:
        raise ValueError("Model artifact is missing feature metadata")
    return payload
