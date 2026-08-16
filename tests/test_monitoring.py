"""Phase 5 verification: drift detection, Prometheus metrics, retrain triggers."""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from fraud_pipeline.monitoring.drift import (
    MONITORED_FEATURES,
    DriftAnalyzer,
    DriftResult,
    build_reference_dataset,
)
from fraud_pipeline.monitoring.metrics import MonitoringMetrics
from fraud_pipeline.monitoring.retrain_trigger import RetrainTrigger
from fraud_pipeline.serving.app import create_app
from fraud_pipeline.serving.engine import ONNXInferenceEngine


def _amount_based_prob(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return np.where(x[:, 0] > 500.0, 0.95, 0.05).astype(np.float32)


# ---------------------------------------------------------------------------
# DriftAnalyzer
# ---------------------------------------------------------------------------
def test_build_reference_dataset_columns() -> None:
    ref = build_reference_dataset(n_samples=100, seed=0)
    assert list(ref.columns) == MONITORED_FEATURES
    assert len(ref) == 100


def test_no_drift_when_distributions_match() -> None:
    reference = build_reference_dataset(n_samples=1500, seed=11)
    current = build_reference_dataset(n_samples=1500, seed=12)

    result = DriftAnalyzer(drift_share=0.5).analyze(reference, current)

    assert result.n_features == len(MONITORED_FEATURES)
    assert result.dataset_drift is False
    assert result.dataset_drift_share < 0.5


def test_drift_detected_on_shifted_distribution() -> None:
    reference = build_reference_dataset(n_samples=1500, seed=13)
    current = build_reference_dataset(n_samples=1500, seed=14)
    # Shift the amount-related features hard to force drift.
    for col in ("amount", "avg_amount_30d", "log_amount", "amount_to_avg_ratio"):
        current[col] = current[col] * 5.0 + 1000.0

    result = DriftAnalyzer(drift_share=0.5).analyze(reference, current)

    assert result.dataset_drift is True
    assert "amount" in result.drifted_features
    assert result.drifted_features_count >= 3


def test_prediction_column_drift_flag() -> None:
    reference = build_reference_dataset(n_samples=800, seed=15)
    current = build_reference_dataset(n_samples=800, seed=16)
    reference["prediction"] = np.linspace(0.0, 0.2, len(reference))
    current["prediction"] = np.linspace(0.8, 1.0, len(current))

    analyzer = DriftAnalyzer(prediction_column="prediction")
    result = analyzer.analyze(reference, current)
    assert result.prediction_drift is True


# ---------------------------------------------------------------------------
# Prometheus metrics
# ---------------------------------------------------------------------------
def test_update_drift_sets_gauges() -> None:
    metrics = MonitoringMetrics()
    result = DriftResult(
        n_features=6,
        drifted_features_count=4,
        dataset_drift_share=0.6667,
        dataset_drift=True,
        prediction_drift=True,
    )
    metrics.update_drift(result)

    assert metrics.registry.get_sample_value("data_drift_score") == pytest.approx(0.6667)
    assert metrics.registry.get_sample_value("drifted_features_count") == 4.0
    assert metrics.registry.get_sample_value("prediction_drift_detected") == 1.0


def test_observe_prediction_counts_and_times() -> None:
    metrics = MonitoringMetrics()
    metrics.observe_prediction(0.01, is_fraud=True)
    metrics.observe_prediction(0.02, is_fraud=False)

    assert (
        metrics.registry.get_sample_value("prediction_requests_total", {"decision": "fraud"})
        == 1.0
    )
    assert (
        metrics.registry.get_sample_value("prediction_requests_total", {"decision": "legit"})
        == 1.0
    )
    assert metrics.registry.get_sample_value("prediction_latency_seconds_count") == 2.0


# ---------------------------------------------------------------------------
# RetrainTrigger
# ---------------------------------------------------------------------------
def _result(share: float, prediction_drift: bool | None = None) -> DriftResult:
    return DriftResult(
        n_features=6,
        drifted_features_count=int(round(share * 6)),
        dataset_drift_share=share,
        dataset_drift=share > 0.5,
        prediction_drift=prediction_drift,
    )


def test_no_retrain_below_threshold() -> None:
    decision = RetrainTrigger(drift_share_threshold=0.3).evaluate(_result(0.16))
    assert decision.should_retrain is False
    assert decision.reasons == []


def test_retrain_when_drift_share_exceeds_threshold() -> None:
    decision = RetrainTrigger(drift_share_threshold=0.3).evaluate(_result(0.5))
    assert decision.should_retrain is True
    assert any("drift share" in r for r in decision.reasons)


def test_retrain_on_prediction_drift() -> None:
    decision = RetrainTrigger().evaluate(_result(0.0, prediction_drift=True))
    assert decision.should_retrain is True


def test_maybe_retrain_invokes_callback_only_when_needed() -> None:
    trigger = RetrainTrigger(drift_share_threshold=0.3)
    calls: list[str] = []

    trigger.maybe_retrain(_result(0.5), retrain_fn=lambda: calls.append("retrained"))
    assert calls == ["retrained"]

    trigger.maybe_retrain(_result(0.1), retrain_fn=lambda: calls.append("again"))
    assert calls == ["retrained"]  # not called the second time


# ---------------------------------------------------------------------------
# /metrics endpoint
# ---------------------------------------------------------------------------
def test_metrics_endpoint_exposes_prometheus_data() -> None:
    engine = ONNXInferenceEngine(predict_fn=_amount_based_prob)
    app = create_app(engine=engine)
    with TestClient(app) as client:
        client.post(
            "/predict",
            json={"user_id": "u1", "amount": 4000.0, "merchant_category": "money_transfer"},
        )
        resp = client.get("/metrics")

    assert resp.status_code == 200
    assert "text/plain" in resp.headers["content-type"]
    body = resp.text
    assert "prediction_requests_total" in body
    assert "prediction_latency_seconds" in body
    assert "data_drift_score" in body
