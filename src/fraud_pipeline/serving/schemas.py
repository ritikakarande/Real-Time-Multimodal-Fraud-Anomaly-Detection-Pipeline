"""Request/response schemas for the inference gateway."""

from __future__ import annotations

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    """A single transaction to score.

    Historical aggregates (``txn_count_30d`` / ``avg_amount_30d``) are optional:
    when omitted they are enriched from the Feast online store, falling back to
    safe defaults when the store is unavailable.
    """

    user_id: str = Field(..., min_length=1)
    amount: float = Field(..., gt=0)
    merchant_category: str = Field(..., min_length=1)
    review_text: str = ""
    txn_count_30d: int | None = Field(default=None, ge=0)
    avg_amount_30d: float | None = Field(default=None, gt=0)


class BatchPredictRequest(BaseModel):
    """A batch of transactions to score in one call."""

    instances: list[PredictRequest] = Field(..., min_length=1)


class LatencyBreakdown(BaseModel):
    """Per-request latency breakdown in milliseconds."""

    feature_ms: float
    inference_ms: float
    total_ms: float


class PredictResponse(BaseModel):
    """Scoring result for a single transaction."""

    user_id: str
    fraud_probability: float
    is_fraud: bool
    threshold: float
    feature_source: str  # "request" | "feast" | "fallback" | "disabled"
    latency: LatencyBreakdown


class BatchPredictResponse(BaseModel):
    """Scoring results for a batch of transactions."""

    predictions: list[PredictResponse]
    count: int


class HealthResponse(BaseModel):
    """Gateway readiness probe."""

    status: str
    model_loaded: bool
    feature_store: str  # "online" | "disabled"
    model_path: str | None


class SimulateDriftRequest(BaseModel):
    """Parameters for the demo drift simulation endpoint."""

    intensity: float = Field(default=3.0, ge=0.0, le=20.0)
    seed: int | None = None


__all__ = [
    "PredictRequest",
    "BatchPredictRequest",
    "LatencyBreakdown",
    "PredictResponse",
    "BatchPredictResponse",
    "HealthResponse",
    "SimulateDriftRequest",
]
