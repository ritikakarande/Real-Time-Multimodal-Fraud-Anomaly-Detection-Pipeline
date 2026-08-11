"""Real-Time Multimodal Fraud & Anomaly Detection Pipeline.

This package hosts the end-to-end MLOps stack:

* Streaming ingestion & feature store (Phase 2)
* Model training & experiment tracking (Phase 3)
* Low-latency inference gateway (Phase 4)
* Drift monitoring & retraining triggers (Phase 5)

The top-level package intentionally keeps only lightweight, dependency-free
helpers (configuration, logging, paths) so it can be imported in any
environment without pulling heavy ML frameworks.
"""

from __future__ import annotations

from fraud_pipeline.config import PipelineConfig, load_config
from fraud_pipeline.logging_utils import get_logger

__all__ = [
    "PipelineConfig",
    "load_config",
    "get_logger",
    "__version__",
]

__version__ = "0.1.0"
