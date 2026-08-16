# Real-Time Multimodal Fraud & Anomaly Detection Pipeline

An end-to-end MLOps pipeline for detecting fraudulent and anomalous
transactions in real time. It streams transactions through Kafka, materializes
features with Feast, trains gradient-boosted and neural models tracked in
MLflow, serves low-latency predictions through a batched ONNX inference
gateway, and continuously monitors for data drift to trigger retraining.

## Architecture

```
                 ┌─────────────┐      ┌──────────────┐      ┌──────────────┐
 transactions ─▶ │   Kafka     │ ───▶ │ Feature Store│ ───▶ │   Training   │
                 │ (ingestion) │      │   (Feast)    │      │ (LGBM/Torch) │
                 └─────────────┘      └──────────────┘      └──────┬───────┘
                                                                   │ MLflow + ONNX
                                                                   ▼
                 ┌─────────────┐      ┌──────────────┐      ┌──────────────┐
   dashboards ◀─ │ Monitoring  │ ◀─── │  Inference   │ ◀─── │    Model     │
                 │ (Evidently) │      │  Gateway     │      │   Registry   │
                 └─────────────┘      │  (FastAPI)   │      └──────────────┘
                                      └──────────────┘
```

## Project layout

```
├── configs/            # YAML configuration (validated by fraud_pipeline.config)
├── docker/             # Dockerfile and local docker-compose stack
├── src/fraud_pipeline/ # Python package (config, logging, paths + phase modules)
├── tests/              # Pytest suite
└── pyproject.toml      # Packaging metadata and dependency extras
```

## Implementation phases

| Phase | Scope                                             | Status         |
|-------|---------------------------------------------------|----------------|
| 1     | Architecture & project scaffold                   | ✅ Complete    |
| 2     | Streaming ingestion & feature store (Kafka, Feast)| ✅ Complete    |
| 3     | Model pipelines & MLflow tracking (LGBM/Torch/ONNX)| ✅ Complete   |
| 4     | Low-latency inference gateway (FastAPI + ONNX)    | ✅ Complete    |
| 5     | Drift monitoring & retraining (Evidently/Prometheus)| ✅ Complete  |

## Getting started

Requires Python 3.10+.

```bash
# Install the core package plus dev tooling
python -m pip install -e ".[dev]"

# Run the test suite
pytest
```

Dependencies for later phases are grouped as optional extras so you only
install what a given stage needs:

```bash
pip install -e ".[streaming]"    # Phase 2 — Kafka, Feast
pip install -e ".[training]"     # Phase 3 — Torch, LightGBM, MLflow, ONNX
pip install -e ".[serving]"      # Phase 4 — FastAPI, ONNX Runtime
pip install -e ".[monitoring]"   # Phase 5 — Evidently, Prometheus
```

## Configuration

All runtime settings live in [`configs/pipeline.yaml`](configs/pipeline.yaml)
and are validated against the typed schema in `fraud_pipeline.config`. Load them
in code with:

```python
from fraud_pipeline import load_config

config = load_config()          # reads configs/pipeline.yaml
print(config.serving.port)      # 8080
```

Override the config path with the `FRAUD_PIPELINE_CONFIG` environment variable,
and the log level with `FRAUD_PIPELINE_LOG_LEVEL`.

## Streaming ingestion (Phase 2)

Bring up Kafka and Redis, then run the synthetic producer and the feature
ingestion consumer:

```bash
# 1. Start local infra (Kafka + Redis)
docker compose -f docker/docker-compose.yml up -d

# 2. Register the Feast feature views (entity, batch + stream views)
feast -c feature_store apply
```

```python
from feast import FeatureStore
from fraud_pipeline.streaming import (
    TransactionGenerator, TransactionProducer, FeatureIngestionConsumer,
)

# Producer: publish synthetic transactions at 50 events/sec
producer = TransactionProducer("localhost:9092", topic="transactions")
producer.run(TransactionGenerator(seed=42), rate_per_sec=50, max_events=1000)

# Consumer: ingest events and push online features into Feast/Redis
consumer = FeatureIngestionConsumer(
    "localhost:9092", topic="transactions", store=FeatureStore("feature_store"),
)
consumer.run()
```

The Feast repository lives in [`feature_store/`](feature_store/feature_store.yaml)
(Redis online store, Parquet offline store); feature definitions are declared in
[`src/fraud_pipeline/feature_store/definitions.py`](src/fraud_pipeline/feature_store/definitions.py).

## Model training (Phase 3)

A dual-branch multimodal model scores fraud risk:

- **Tabular branch** — a LightGBM classifier over numeric transaction features.
- **Text branch** — an embedder over `review_text` (a dependency-light hashing
  embedder by default; an optional lazy HuggingFace Transformer backend for
  `all-MiniLM-L6-v2` / `distilbert-base-uncased`) feeding a logistic head.
- **Hybrid ensemble** — a logistic meta-learner stacks the two branch scores.

Runs are tracked in MLflow (loss curve, ROC-AUC, PR-AUC, F1, feature
importance); the tabular model is exported to ONNX for the Phase 4 gateway.

```python
from fraud_pipeline.models import generate_synthetic_dataset, split_dataset, train_hybrid
from fraud_pipeline.models.registry import export_tabular_to_onnx, log_training_run

splits = split_dataset(generate_synthetic_dataset(n_samples=5000, seed=42))
result = train_hybrid(splits)                       # trains both branches + ensemble
print(result.metrics)                               # val/test ROC-AUC, PR-AUC, F1

onnx_path = export_tabular_to_onnx(result.model.tabular, n_features=6, path="models/onnx/tabular.onnx")
log_training_run(result, params={"model_type": "hybrid_lgbm_text"},
                 tracking_uri="file:./mlruns", onnx_path=onnx_path)
```

MLflow runs (`mlruns/`) and `*.onnx` artifacts are gitignored.

## Inference gateway (Phase 4)

A FastAPI service scores transactions in real time. It enriches each request
with Feast online features (falling back to safe defaults when Redis is
unreachable) and runs the ONNX tabular model through an async **dynamic
batcher** that coalesces concurrent requests into single tensor evaluations
(max batch 32 / 5ms window).

Run it locally:

```bash
uvicorn fraud_pipeline.serving.app:app --host 0.0.0.0 --port 8080
```

Or with the full stack (Kafka + Redis + gateway):

```bash
docker compose -f docker/docker-compose.yml up --build
```

### Endpoints

| Method | Path                   | Description                                     |
|--------|------------------------|-------------------------------------------------|
| GET    | `/health`              | Readiness: ONNX session + feature-store status  |
| POST   | `/predict`             | Score a single transaction                      |
| POST   | `/predict/batch`       | Score a batch of transactions                   |
| GET    | `/metrics`             | Prometheus metrics                              |
| POST   | `/demo/simulate-drift` | Simulate drift & publish alerts (dashboard demo)|

```bash
curl -s localhost:8080/predict -H 'content-type: application/json' -d '{
  "user_id": "user_00001", "amount": 4200.0,
  "merchant_category": "money_transfer", "review_text": "unauthorized charge"
}'
```

```json
{
  "user_id": "user_00001",
  "fraud_probability": 0.94,
  "is_fraud": true,
  "threshold": 0.5,
  "feature_source": "fallback",
  "latency": {"feature_ms": 0.1, "inference_ms": 1.2, "total_ms": 1.3}
}
```

Missing historical aggregates are looked up from Feast (`feature_source: "feast"`),
taken from the request when supplied (`"request"`), or defaulted (`"fallback"`).

## Drift monitoring & retraining (Phase 5)

`DriftAnalyzer` (Evidently AI) compares a current inference batch against a
reference baseline and reports the dataset drift share, drifted-feature count,
and per-feature K-S p-values. The gateway exposes Prometheus metrics at
`/metrics`, and `RetrainTrigger` fires a retrain when drift breaches thresholds.

```python
from fraud_pipeline.monitoring import DriftAnalyzer, RetrainTrigger, build_reference_dataset

reference = build_reference_dataset(n_samples=5000, seed=42)
result = DriftAnalyzer(prediction_column="prediction").analyze(reference, current_batch)

decision = RetrainTrigger(drift_share_threshold=0.30).evaluate(result)
if decision.should_retrain:
    print("Retraining:", decision.reasons)
```

Prometheus metrics exposed by the gateway:

| Metric | Type | Meaning |
|--------|------|---------|
| `data_drift_score` | Gauge | Overall dataset drift share |
| `drifted_features_count` | Gauge | Features exceeding the drift threshold |
| `prediction_drift_detected` | Gauge | 1 if the prediction column drifted |
| `prediction_requests_total` | Counter | Inference requests (by `decision`) |
| `prediction_latency_seconds` | Histogram | Inference latency distribution |

Retraining is automated via [`.github/workflows/retrain.yml`](.github/workflows/retrain.yml)
— triggered on drift (`repository_dispatch`), weekly, or manually — which runs
the test suite, retrains, exports a fresh ONNX model, and logs to MLflow. Run it
locally with:

```bash
python -m fraud_pipeline.monitoring.retrain_trigger --n-samples 5000
```

## Web dashboard

An interactive management dashboard (Vite + React + TypeScript + TailwindCSS +
Recharts) lives in [`frontend/`](frontend/). It has four views:

1. **Live Tester** — score a transaction and see a risk gauge + latency breakdown.
2. **Stream Simulator** — play/pause a 500ms synthetic transaction stream with a
   live risk feed.
3. **Drift & Monitoring** — trigger `POST /demo/simulate-drift` and visualize K-S
   p-values, distribution shift, and retraining alerts.
4. **Model Lifecycle** — MLflow-style registry, metrics, feature importance, and
   a retrain trigger.

Run the API and the dashboard together:

```bash
# Terminal 1 — API (CORS enabled for the dashboard origin)
uvicorn fraud_pipeline.serving.app:app --port 8080
```

```bash
# Terminal 2 — dashboard dev server (http://localhost:5173)
cd frontend && npm install && npm run dev
```

The dashboard talks to `http://localhost:8080` by default; override with a
`VITE_API_BASE` environment variable. Build for production with
`cd frontend && npm run build` (outputs `frontend/dist/`, gitignored).

## License

Released under the MIT License. See [LICENSE](LICENSE).
