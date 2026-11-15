"""FastAPI prediction service for the CryptoQuant ML model."""

from __future__ import annotations

import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import pandas as pd
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cryptoquant import __version__  # noqa: E402
from cryptoquant.config import load_config, resolve_path  # noqa: E402
from cryptoquant.features import build_features  # noqa: E402
from cryptoquant.modeling import load_artifact, probability_up  # noqa: E402
from cryptoquant.schemas import (  # noqa: E402
    HealthResponse,
    PredictionRequest,
    PredictionResponse,
    ServiceInfo,
    candles_to_frame,
)


def _model_path() -> Path:
    configured = os.environ.get("MODEL_PATH")
    if configured:
        return resolve_path(configured)
    return resolve_path(load_config()["artifact"]["model_path"])


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.artifact = None
    app.state.model_error = None
    try:
        artifact = load_artifact(_model_path())
        app.state.artifact = artifact
        app.state.metadata = artifact.get("metadata", {})
    except Exception as exc:  # noqa: BLE001 - service stays up and reports degraded health
        app.state.metadata = {}
        app.state.model_error = f"{type(exc).__name__}: {exc}"
    yield


app = FastAPI(
    title="CryptoQuant ML",
    description="Predict the direction of the next BTCUSDT 1h candle.",
    version=__version__,
    lifespan=lifespan,
)

_origins = [origin.strip() for origin in os.environ.get("CORS_ALLOW_ORIGINS", "*").split(",")]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _artifact_or_503(request: Request) -> Dict[str, Any]:
    artifact = getattr(request.app.state, "artifact", None)
    if artifact is None:
        detail = getattr(request.app.state, "model_error", None) or "Model is not loaded"
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Model is not available: {detail}",
        )
    return artifact


def _validate_market(artifact: Dict[str, Any], payload: PredictionRequest) -> None:
    metadata = artifact.get("metadata", {})
    expected_symbol = metadata.get("symbol")
    expected_interval = metadata.get("interval")
    if expected_symbol and payload.symbol != expected_symbol:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Model was trained for symbol {expected_symbol}; received {payload.symbol}",
        )
    if expected_interval and payload.interval != expected_interval:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Model was trained for interval {expected_interval}; "
                f"received {payload.interval}"
            ),
        )


def _build_feature_row(
    artifact: Dict[str, Any],
    payload: PredictionRequest,
) -> Tuple[pd.DataFrame, pd.Series]:
    frame = candles_to_frame(payload.candles)
    try:
        engineered = build_features(frame, interval=payload.interval)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Feature generation failed: {exc}",
        ) from exc

    last = engineered.iloc[-1]
    feature_columns = artifact["feature_columns"]
    missing = [column for column in feature_columns if pd.isna(last[column])]
    if missing:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "Not enough consecutive history to calculate features: "
                + ", ".join(missing)
            ),
        )
    row = pd.DataFrame([last[feature_columns].astype(float)])
    return row, last


@app.get("/", response_model=ServiceInfo)
def service_info() -> ServiceInfo:
    return ServiceInfo(
        name="CryptoQuant ML",
        version=__version__,
        docs="/docs",
        endpoints=["/", "/health", "/metadata", "/predict"],
    )


@app.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    artifact = getattr(request.app.state, "artifact", None)
    metadata = getattr(request.app.state, "metadata", {}) or {}
    loaded = artifact is not None
    return HealthResponse(
        status="ok" if loaded else "degraded",
        model_loaded=loaded,
        model_version=metadata.get("model_version") if loaded else None,
    )


@app.get("/metadata")
def model_metadata(request: Request) -> Dict[str, Any]:
    artifact = _artifact_or_503(request)
    return artifact.get("metadata", {})


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: PredictionRequest, request: Request) -> PredictionResponse:
    artifact = _artifact_or_503(request)
    _validate_market(artifact, payload)
    row, last = _build_feature_row(artifact, payload)

    try:
        probability = float(probability_up(artifact["model"], row)[0])
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed: {exc}",
        ) from exc

    threshold = float(artifact.get("probability_threshold", 0.5))
    metadata = artifact.get("metadata", {})
    return PredictionResponse(
        symbol=payload.symbol,
        interval=payload.interval,
        prediction="UP" if probability >= threshold else "NOT_UP",
        probability_up=probability,
        model_version=str(
            artifact.get("model_version", metadata.get("model_version", "1.0.0"))
        ),
        prediction_horizon=f"next_{payload.interval}",
        threshold=threshold,
        as_of=pd.Timestamp(last["open_time"]).to_pydatetime(),
    )


@app.get("/model/error")
def model_error(request: Request) -> Dict[str, Optional[str]]:
    return {"model_error": getattr(request.app.state, "model_error", None)}
