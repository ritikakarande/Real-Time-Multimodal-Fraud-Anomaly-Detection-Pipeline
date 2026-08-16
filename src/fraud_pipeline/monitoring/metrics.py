"""Prometheus metrics for drift monitoring and inference serving."""

from __future__ import annotations

from typing import TYPE_CHECKING

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from fraud_pipeline.monitoring.drift import DriftResult

CONTENT_TYPE = CONTENT_TYPE_LATEST

_LATENCY_BUCKETS = (0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0)


class MonitoringMetrics:
    """Container of Prometheus collectors for the pipeline.

    Each instance owns its own :class:`CollectorRegistry`, so multiple app
    instances (e.g. across tests) never clash on duplicate time series.
    """

    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = registry or CollectorRegistry()

        self.data_drift_score = Gauge(
            "data_drift_score",
            "Overall dataset drift score (fraction of drifted features).",
            registry=self.registry,
        )
        self.drifted_features_count = Gauge(
            "drifted_features_count",
            "Number of features exceeding the drift threshold.",
            registry=self.registry,
        )
        self.prediction_drift_detected = Gauge(
            "prediction_drift_detected",
            "1 if the prediction column drifted, else 0.",
            registry=self.registry,
        )
        self.prediction_requests_total = Counter(
            "prediction_requests_total",
            "Total inference API requests.",
            ["decision"],
            registry=self.registry,
        )
        self.prediction_latency_seconds = Histogram(
            "prediction_latency_seconds",
            "Inference request latency in seconds.",
            buckets=_LATENCY_BUCKETS,
            registry=self.registry,
        )

    def update_drift(self, result: DriftResult) -> None:
        """Publish the latest drift analysis to the drift gauges."""

        self.data_drift_score.set(result.dataset_drift_share)
        self.drifted_features_count.set(result.drifted_features_count)
        if result.prediction_drift is not None:
            self.prediction_drift_detected.set(1 if result.prediction_drift else 0)

    def observe_prediction(self, latency_seconds: float, is_fraud: bool) -> None:
        """Record one served prediction and its latency."""

        self.prediction_requests_total.labels(decision="fraud" if is_fraud else "legit").inc()
        self.prediction_latency_seconds.observe(latency_seconds)

    def render(self) -> bytes:
        """Serialize the registry in Prometheus text exposition format."""

        return generate_latest(self.registry)


__all__ = ["MonitoringMetrics", "CONTENT_TYPE"]
