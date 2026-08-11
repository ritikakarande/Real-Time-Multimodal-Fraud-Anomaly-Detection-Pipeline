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
| 2     | Streaming ingestion & feature store (Kafka, Feast)| ⬜ Planned     |
| 3     | Model pipelines & MLflow tracking (LGBM/Torch/ONNX)| ⬜ Planned    |
| 4     | Low-latency inference gateway (FastAPI + ONNX)    | ⬜ Planned     |
| 5     | Drift monitoring & retraining (Evidently/Prometheus)| ⬜ Planned   |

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

## License

Released under the MIT License. See [LICENSE](LICENSE).
