"""Typed configuration for the fraud detection pipeline.

The configuration is defined with Pydantic models so that every phase of the
pipeline (ingestion, training, serving, monitoring) validates its settings at
load time and fails fast on typos or malformed YAML. Values can be sourced from
a YAML file and selectively overridden via environment variables.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, PositiveInt

from fraud_pipeline.paths import DEFAULT_CONFIG_PATH


class KafkaConfig(BaseModel):
    """Streaming transport settings (Phase 2)."""

    bootstrap_servers: str = "localhost:9092"
    transactions_topic: str = "transactions"
    consumer_group: str = "fraud-pipeline"
    auto_offset_reset: str = "latest"


class FeatureStoreConfig(BaseModel):
    """Feast feature store settings (Phase 2)."""

    repo_path: str = "feature_repo"
    project: str = "fraud_detection"
    online_store: str = "redis"
    offline_store: str = "file"


class ModelConfig(BaseModel):
    """Model training & registry settings (Phase 3)."""

    name: str = "fraud_classifier"
    framework: str = "lightgbm"
    mlflow_tracking_uri: str = "file:./mlruns"
    mlflow_experiment: str = "fraud-detection"
    onnx_opset: PositiveInt = 17
    random_seed: int = 42


class ServingConfig(BaseModel):
    """Inference gateway settings (Phase 4)."""

    host: str = "0.0.0.0"
    port: PositiveInt = 8080
    max_batch_size: PositiveInt = 32
    batch_timeout_ms: PositiveInt = 5
    model_path: str = "models/fraud_classifier.onnx"


class MonitoringConfig(BaseModel):
    """Drift monitoring & retraining settings (Phase 5)."""

    drift_threshold: float = Field(default=0.3, ge=0.0, le=1.0)
    reference_window: PositiveInt = 5000
    metrics_port: PositiveInt = 9000
    retrain_on_drift: bool = True


class PipelineConfig(BaseModel):
    """Root configuration aggregating every pipeline stage."""

    environment: str = "local"
    kafka: KafkaConfig = Field(default_factory=KafkaConfig)
    feature_store: FeatureStoreConfig = Field(default_factory=FeatureStoreConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    serving: ServingConfig = Field(default_factory=ServingConfig)
    monitoring: MonitoringConfig = Field(default_factory=MonitoringConfig)


def _read_yaml(path: Path) -> dict[str, Any]:
    """Load a YAML mapping, returning an empty dict for an empty file."""

    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config file {path} must contain a mapping at the top level.")
    return data


def load_config(path: str | os.PathLike[str] | None = None) -> PipelineConfig:
    """Load and validate the pipeline configuration.

    Args:
        path: Optional path to a YAML config file. When omitted, the value of
            the ``FRAUD_PIPELINE_CONFIG`` environment variable is used, falling
            back to :data:`fraud_pipeline.paths.DEFAULT_CONFIG_PATH`. A missing
            file yields the fully-defaulted configuration.

    Returns:
        A validated :class:`PipelineConfig` instance.
    """

    resolved = Path(path or os.environ.get("FRAUD_PIPELINE_CONFIG", DEFAULT_CONFIG_PATH))
    raw: dict[str, Any] = _read_yaml(resolved) if resolved.is_file() else {}
    return PipelineConfig.model_validate(raw)


__all__ = [
    "KafkaConfig",
    "FeatureStoreConfig",
    "ModelConfig",
    "ServingConfig",
    "MonitoringConfig",
    "PipelineConfig",
    "load_config",
]
