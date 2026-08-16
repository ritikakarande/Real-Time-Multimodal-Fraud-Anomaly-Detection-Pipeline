"""FastAPI inference gateway wiring the ONNX engine, batcher, and pipeline."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Response
from fastapi.middleware.cors import CORSMiddleware

from fraud_pipeline.config import PipelineConfig, load_config
from fraud_pipeline.logging_utils import get_logger
from fraud_pipeline.monitoring.metrics import CONTENT_TYPE, MonitoringMetrics
from fraud_pipeline.serving.batcher import DynamicBatcher
from fraud_pipeline.serving.engine import ONNXInferenceEngine
from fraud_pipeline.serving.pipeline import ScoringPipeline
from fraud_pipeline.serving.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    HealthResponse,
    PredictRequest,
    PredictResponse,
    SimulateDriftRequest,
)

logger = get_logger(__name__)


def create_app(
    config: PipelineConfig | None = None,
    engine: ONNXInferenceEngine | None = None,
    batcher: DynamicBatcher | None = None,
    store: Any | None = None,
    threshold: float = 0.5,
    metrics: MonitoringMetrics | None = None,
    cors_origins: list[str] | None = None,
) -> FastAPI:
    """Build the FastAPI gateway.

    All collaborators can be injected (used by tests); otherwise they are built
    from ``config`` (defaults to :func:`load_config`).
    """

    config = config or load_config()
    engine = engine or ONNXInferenceEngine(config.serving.model_path)
    batcher = batcher or DynamicBatcher(
        engine.predict_proba,
        max_batch_size=config.serving.max_batch_size,
        batch_timeout_ms=config.serving.batch_timeout_ms,
    )
    pipeline = ScoringPipeline(engine, batcher=batcher, store=store, threshold=threshold)
    metrics = metrics or MonitoringMetrics()

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        await batcher.start()
        logger.info("Inference gateway started (model=%s)", engine.model_path)
        try:
            yield
        finally:
            await batcher.stop()

    app = FastAPI(
        title="Fraud Detection Inference Gateway",
        version="0.1.0",
        lifespan=lifespan,
    )

    # Allow the web dashboard (a separate origin) to call the API.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins or ["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Expose collaborators for introspection/testing.
    app.state.engine = engine
    app.state.batcher = batcher
    app.state.pipeline = pipeline
    app.state.metrics = metrics

    @app.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            model_loaded=engine.is_ready,
            feature_store="online" if store is not None else "disabled",
            model_path=str(engine.model_path) if engine.model_path else None,
        )

    @app.post("/predict", response_model=PredictResponse)
    async def predict(req: PredictRequest) -> PredictResponse:
        response = await pipeline.score(req)
        metrics.observe_prediction(response.latency.total_ms / 1000.0, response.is_fraud)
        return response

    @app.post("/predict/batch", response_model=BatchPredictResponse)
    async def predict_batch(req: BatchPredictRequest) -> BatchPredictResponse:
        predictions = await pipeline.score_batch(req.instances)
        for prediction in predictions:
            metrics.observe_prediction(
                prediction.latency.total_ms / 1000.0, prediction.is_fraud
            )
        return BatchPredictResponse(predictions=predictions, count=len(predictions))

    @app.get("/metrics")
    async def prometheus_metrics() -> Response:
        return Response(content=metrics.render(), media_type=CONTENT_TYPE)

    @app.post("/demo/simulate-drift")
    async def simulate_drift(req: SimulateDriftRequest) -> dict[str, Any]:
        """Simulate a drifted feature batch, publish gauges, and decide retrain."""

        from fraud_pipeline.monitoring.drift import DriftResult
        from fraud_pipeline.monitoring.retrain_trigger import RetrainTrigger
        from fraud_pipeline.serving.demo import simulate_drift as _simulate

        sim = _simulate(intensity=req.intensity, seed=req.seed)
        result = DriftResult(
            n_features=sim["n_features"],
            drifted_features_count=sim["drifted_features_count"],
            dataset_drift_share=sim["dataset_drift_share"],
            dataset_drift=sim["dataset_drift"],
            feature_p_values=sim["feature_p_values"],
            drifted_features=sim["drifted_features"],
            prediction_drift=sim["prediction_drift"],
        )
        metrics.update_drift(result)
        decision = RetrainTrigger().evaluate(result)
        return {
            "drift": result.as_dict(),
            "decision": {
                "should_retrain": decision.should_retrain,
                "reasons": decision.reasons,
            },
            "features": sim["features"],
            "distributions": sim["distributions"],
        }

    return app


# Module-level ASGI app for `uvicorn fraud_pipeline.serving.app:app`.
app = create_app()

__all__ = ["create_app", "app"]
