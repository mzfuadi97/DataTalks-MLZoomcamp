"""Tests for the FastAPI prediction service."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from helpers import candles_to_payload, make_candles


@pytest.fixture
def client(monkeypatch, model_artifact):
    monkeypatch.setenv("MODEL_PATH", str(model_artifact))
    import app.main as app_main

    with TestClient(app_main.app) as test_client:
        yield test_client


def valid_payload(n: int = 80) -> dict:
    frame = make_candles(n)
    return {
        "symbol": "BTCUSDT",
        "interval": "1h",
        "candles": candles_to_payload(frame),
    }


def test_root_endpoint(client):
    response = client.get("/")
    assert response.status_code == 200
    body = response.json()
    assert body["name"] == "CryptoQuant ML"
    assert "/predict" in body["endpoints"]


def test_health_reports_loaded_model(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_version"] == "test-1.0.0"


def test_metadata_returns_feature_contract(client):
    response = client.get("/metadata")
    assert response.status_code == 200
    metadata = response.json()
    assert metadata["symbol"] == "BTCUSDT"
    assert metadata["interval"] == "1h"
    assert len(metadata["feature_columns"]) > 0


def test_valid_prediction_returns_expected_schema(client):
    response = client.post("/predict", json=valid_payload())
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["symbol"] == "BTCUSDT"
    assert body["interval"] == "1h"
    assert body["prediction"] in {"UP", "NOT_UP"}
    assert 0.0 <= body["probability_up"] <= 1.0
    assert body["prediction_horizon"] == "next_1h"
    assert body["model_version"] == "test-1.0.0"
    assert "as_of" in body


def test_too_few_candles_are_rejected(client):
    response = client.post("/predict", json=valid_payload(n=30))
    assert response.status_code == 422


def test_duplicate_timestamps_are_rejected(client):
    payload = valid_payload()
    payload["candles"][10] = dict(payload["candles"][9])
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_out_of_order_candles_are_rejected(client):
    payload = valid_payload()
    payload["candles"] = list(reversed(payload["candles"]))
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_gapped_candles_are_rejected(client):
    payload = valid_payload()
    del payload["candles"][30]
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_invalid_ohlc_is_rejected(client):
    payload = valid_payload()
    payload["candles"][5]["high"] = payload["candles"][5]["low"] - 1.0
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_symbol_mismatch_is_rejected(client):
    payload = valid_payload()
    payload["symbol"] = "ETHUSDT"
    response = client.post("/predict", json=payload)
    assert response.status_code == 400


def test_interval_mismatch_is_rejected(client):
    frame = make_candles(80, freq="4h")
    payload = {
        "symbol": "BTCUSDT",
        "interval": "4h",
        "candles": candles_to_payload(frame),
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 400


def test_service_is_degraded_without_model(monkeypatch, tmp_path):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing_model.joblib"))
    import app.main as app_main

    with TestClient(app_main.app) as test_client:
        health = test_client.get("/health")
        assert health.status_code == 200
        assert health.json()["model_loaded"] is False
        assert health.json()["status"] == "degraded"

        prediction = test_client.post("/predict", json=valid_payload())
        assert prediction.status_code == 503

        metadata = test_client.get("/metadata")
        assert metadata.status_code == 503
