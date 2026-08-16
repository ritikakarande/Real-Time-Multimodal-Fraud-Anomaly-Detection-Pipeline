"""Serving pipeline: feature enrichment, model scoring, latency accounting.

For each transaction the pipeline resolves the historical user aggregates
(preferring values supplied on the request, then the Feast online store, then
safe local defaults), assembles the engineered feature vector, and scores it
through the dynamic batcher / ONNX engine.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from time import perf_counter
from typing import Any

import numpy as np

from fraud_pipeline.logging_utils import get_logger
from fraud_pipeline.models.dataset import TABULAR_FEATURE_COLUMNS
from fraud_pipeline.schemas import MERCHANT_CATEGORIES
from fraud_pipeline.serving.batcher import DynamicBatcher
from fraud_pipeline.serving.engine import ONNXInferenceEngine
from fraud_pipeline.serving.schemas import LatencyBreakdown, PredictRequest, PredictResponse

logger = get_logger(__name__)

_MERCHANT_INDEX = {name: i for i, name in enumerate(MERCHANT_CATEGORIES)}

# Default aggregate used when neither the request nor Feast provide history.
FALLBACK_TXN_COUNT = 1


class ScoringPipeline:
    """Enrich, score, and package predictions for the gateway."""

    def __init__(
        self,
        engine: ONNXInferenceEngine,
        batcher: DynamicBatcher | None = None,
        store: Any | None = None,
        threshold: float = 0.5,
    ) -> None:
        self.engine = engine
        self.batcher = batcher
        self.store = store
        self.threshold = threshold

    # -- feature resolution -----------------------------------------------------
    def _resolve_aggregates(self, req: PredictRequest) -> tuple[float, float, str]:
        """Return ``(txn_count_30d, avg_amount_30d, source)`` for a request."""

        if req.txn_count_30d is not None and req.avg_amount_30d is not None:
            return float(req.txn_count_30d), float(req.avg_amount_30d), "request"

        if self.store is not None:
            try:
                from fraud_pipeline.streaming.consumer import read_online_features

                feats = read_online_features(self.store, [req.user_id])
                count = feats.get("txn_count_30d", [None])[0]
                avg = feats.get("avg_amount_30d", [None])[0]
                if count is not None and avg is not None:
                    return float(count), float(avg), "feast"
            except Exception:  # noqa: BLE001 - graceful degradation
                logger.warning("Feast lookup failed for %s; using fallback", req.user_id)

        # Fallback: assume a first-seen user (ratio ~= 1).
        return float(FALLBACK_TXN_COUNT), float(req.amount), "fallback"

    def build_features(self, req: PredictRequest) -> tuple[np.ndarray, str]:
        """Build the engineered feature vector in ``TABULAR_FEATURE_COLUMNS`` order."""

        txn_count, avg_amount, source = self._resolve_aggregates(req)
        values = {
            "amount": req.amount,
            "txn_count_30d": txn_count,
            "avg_amount_30d": avg_amount,
            "amount_to_avg_ratio": req.amount / (avg_amount + 1e-6),
            "log_amount": math.log1p(req.amount),
            "merchant_code": float(_MERCHANT_INDEX.get(req.merchant_category, -1)),
        }
        vector = np.array([values[c] for c in TABULAR_FEATURE_COLUMNS], dtype=np.float32)
        return vector, source

    # -- scoring ----------------------------------------------------------------
    async def _infer(self, vector: np.ndarray) -> float:
        if self.batcher is not None:
            return await self.batcher.submit(vector)
        return float(self.engine.predict_proba(vector)[0])

    async def score(self, req: PredictRequest) -> PredictResponse:
        """Score a single transaction, returning the prediction + latency."""

        t0 = perf_counter()
        vector, source = self.build_features(req)
        t1 = perf_counter()
        proba = await self._infer(vector)
        t2 = perf_counter()

        return PredictResponse(
            user_id=req.user_id,
            fraud_probability=round(proba, 6),
            is_fraud=proba >= self.threshold,
            threshold=self.threshold,
            feature_source=source,
            latency=LatencyBreakdown(
                feature_ms=round((t1 - t0) * 1000, 3),
                inference_ms=round((t2 - t1) * 1000, 3),
                total_ms=round((t2 - t0) * 1000, 3),
            ),
        )

    async def score_batch(self, requests: Sequence[PredictRequest]) -> list[PredictResponse]:
        """Score many transactions concurrently (coalesced by the batcher)."""

        import asyncio

        return list(await asyncio.gather(*(self.score(req) for req in requests)))


__all__ = ["ScoringPipeline", "FALLBACK_TXN_COUNT"]
