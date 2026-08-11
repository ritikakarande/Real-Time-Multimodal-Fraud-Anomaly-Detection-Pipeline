"""Model pipelines: multimodal dataset, dual-branch trainer, and registry."""

from __future__ import annotations

from fraud_pipeline.models.dataset import (
    DatasetSplits,
    engineer_features,
    generate_synthetic_dataset,
    split_dataset,
)
from fraud_pipeline.models.trainer import (
    HybridFraudModel,
    TabularBranch,
    TextBranch,
    train_hybrid,
)

__all__ = [
    "DatasetSplits",
    "generate_synthetic_dataset",
    "engineer_features",
    "split_dataset",
    "HybridFraudModel",
    "TabularBranch",
    "TextBranch",
    "train_hybrid",
]
