"""Phase 4 verification: FastAPI gateway, dynamic batching, ONNX engine."""

from __future__ import annotations

import asyncio
from unittest.mock import MagicMock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from fraud_pipeline.serving.app import create_app
from fraud_pipeline.serving.batcher import DynamicBatcher
from fraud_pipeline.serving.engine import ONNXInferenceEngine
from fraud_pipeline.serving.pipeline import ScoringPipeline
from fraud_pipeline.serving.schemas import PredictRequest


def _amount_based_prob(x: np.ndarray) -> np.ndarray:
    """Fake model: high fraud probability for large amounts (column 0)."""

    x = np.asarray(x, dtype=np.float32)
    return np.where(x[:, 0] > 500.0, 0.95, 0.05).astype(np.float32)


@pytest.fixture
def client() -> TestClient:
    engine = ONNXInferenceEngine(predict_fn=_amount_based_prob)
    app = create_app(engine=engine, threshold=0.5)
    with TestClient(app) as test_client:
        yield test_client


# ---------------------------------------------------------------------------
# Dynamic batcher
# ---------------------------------------------------------------------------
def test_dynamic_batcher_coalesces_and_maps_results() -> None:
    calls: list[int] = []

    def predict(x: np.ndarray) -> np.ndarray:
        calls.append(len(x))
        return np.asarray(x)[:, 0]  # echo the first feature as the "probability"

    async def run() -> tuple[list[float], int]:
        batcher = DynamicBatcher(predict, max_batch_size=32, batch_timeout_ms=20)
        await batcher.start()
        try:
            results = await asyncio.gather(
                *(batcher.submit([float(i), 0.0]) for i in range(16))
            )
        finally:
            await batcher.stop()
        return results, batcher.max_observed_batch

    results, max_batch = asyncio.run(run())

    assert results == [float(i) for i in range(16)]  # each request gets its own result
    assert len(calls) < 16  # requests were coalesced into fewer evaluations
    assert max_batch > 1


def test_dynamic_batcher_propagates_errors() -> None:
    def boom(x: np.ndarray) -> np.ndarray:
        raise RuntimeError("inference failed")

    async def run() -> None:
        batcher = DynamicBatcher(boom, batch_timeout_ms=5)
        await batcher.start()
        try:
            await batcher.submit([1.0, 2.0])
        finally:
            await batcher.stop()

    with pytest.raises(RuntimeError, match="inference failed"):
        asyncio.run(run())


# ---------------------------------------------------------------------------
# ONNX inference engine
# ---------------------------------------------------------------------------
def test_engine_injected_predict_fn_handles_1d_and_2d() -> None:
    engine = ONNXInferenceEngine(predict_fn=_amount_based_prob)
    assert engine.is_ready
    one = engine.predict_proba(np.array([1000.0, 0, 0, 0, 0, 0]))
    many = engine.predict_proba(np.zeros((3, 6)))
    assert one.shape == (1,)
    assert many.shape == (3,)
    assert one[0] == pytest.approx(0.95)


def test_engine_loads_real_onnx(tmp_path) -> None:
    from fraud_pipeline.models.dataset import generate_synthetic_dataset, split_dataset
    from fraud_pipeline.models.registry import export_tabular_to_onnx
    from fraud_pipeline.models.trainer import TabularBranch

    splits = split_dataset(generate_synthetic_dataset(n_samples=300, seed=6), seed=6)
    x_tr, _, y_tr = splits.xy("train")
    branch = TabularBranch({"n_estimators": 30}).fit(x_tr, y_tr)
    onnx_path = export_tabular_to_onnx(branch, n_features=x_tr.shape[1], path=tmp_path / "m.onnx")

    engine = ONNXInferenceEngine(model_path=onnx_path)
    assert engine.is_ready
    x_test, _, _ = splits.xy("test")
    proba = engine.predict_proba(x_test)
    assert proba.shape == (len(x_test),)
    assert np.max(np.abs(proba - branch.predict_proba(x_test))) < 1e-4


# ---------------------------------------------------------------------------
# Pipeline feature resolution & Feast fallback
# ---------------------------------------------------------------------------
def _req(**overrides) -> PredictRequest:
    base = dict(user_id="user_1", amount=120.0, merchant_category="grocery", review_text="ok")
    base.update(overrides)
    return PredictRequest(**base)


def test_pipeline_uses_request_provided_aggregates() -> None:
    pipeline = ScoringPipeline(ONNXInferenceEngine(predict_fn=_amount_based_prob))
    _, source = pipeline.build_features(_req(txn_count_30d=10, avg_amount_30d=50.0))
    assert source == "request"


def test_pipeline_reads_from_feast_when_available() -> None:
    response = MagicMock()
    response.to_dict.return_value = {
        "user_id": ["user_1"],
        "txn_count_30d": [7],
        "avg_amount_30d": [80.0],
    }
    store = MagicMock()
    store.get_online_features.return_value = response

    pipeline = ScoringPipeline(ONNXInferenceEngine(predict_fn=_amount_based_prob), store=store)
    vector, source = pipeline.build_features(_req())
    assert source == "feast"
    # avg_amount_30d (column index 2) came from Feast.
    assert vector[2] == pytest.approx(80.0)


def test_pipeline_falls_back_when_feast_unreachable() -> None:
    store = MagicMock()
    store.get_online_features.side_effect = ConnectionError("redis down")

    pipeline = ScoringPipeline(ONNXInferenceEngine(predict_fn=_amount_based_prob), store=store)
    _, source = pipeline.build_features(_req())
    assert source == "fallback"


# ---------------------------------------------------------------------------
# API endpoints
# ---------------------------------------------------------------------------
def test_health_endpoint(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["feature_store"] == "disabled"


def test_predict_flags_high_amount_as_fraud(client: TestClient) -> None:
    resp = client.post(
        "/predict",
        json={"user_id": "u1", "amount": 4000.0, "merchant_category": "money_transfer"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["is_fraud"] is True
    assert 0.0 <= body["fraud_probability"] <= 1.0
    assert body["feature_source"] == "fallback"
    assert set(body["latency"]) == {"feature_ms", "inference_ms", "total_ms"}


def test_predict_low_amount_is_not_fraud(client: TestClient) -> None:
    resp = client.post(
        "/predict",
        json={"user_id": "u1", "amount": 20.0, "merchant_category": "grocery"},
    )
    assert resp.status_code == 200
    assert resp.json()["is_fraud"] is False


def test_predict_rejects_invalid_amount(client: TestClient) -> None:
    resp = client.post(
        "/predict",
        json={"user_id": "u1", "amount": -5.0, "merchant_category": "grocery"},
    )
    assert resp.status_code == 422


def test_predict_batch(client: TestClient) -> None:
    payload = {
        "instances": [
            {"user_id": "u1", "amount": 4000.0, "merchant_category": "money_transfer"},
            {"user_id": "u2", "amount": 15.0, "merchant_category": "grocery"},
            {"user_id": "u3", "amount": 30.0, "merchant_category": "fuel"},
        ]
    }
    resp = client.post("/predict/batch", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["count"] == 3
    assert len(body["predictions"]) == 3
    assert body["predictions"][0]["is_fraud"] is True
    assert body["predictions"][1]["is_fraud"] is False


def test_cors_headers_allow_dashboard_origin(client: TestClient) -> None:
    resp = client.get("/health", headers={"Origin": "http://localhost:5173"})
    assert resp.status_code == 200
    assert resp.headers.get("access-control-allow-origin") == "*"


def test_simulate_drift_endpoint(client: TestClient) -> None:
    resp = client.post("/demo/simulate-drift", json={"intensity": 3.0, "seed": 1})
    assert resp.status_code == 200
    body = resp.json()

    assert body["drift"]["dataset_drift"] is True
    assert "amount" in body["drift"]["drifted_features"]
    assert body["decision"]["should_retrain"] is True
    assert len(body["features"]) == 6
    # 20 histogram buckets (21 bin edges) for the amount distribution.
    assert len(body["distributions"]["amount"]) == 20
