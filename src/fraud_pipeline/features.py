"""Lightweight feature contract shared across training, serving, and monitoring.

This module deliberately has **no heavy dependencies** (no pandas / sklearn /
lightgbm). The serving gateway and monitoring code import the tabular feature
schema from here so the low-latency inference image stays slim and does not pull
in the training stack.
"""

from __future__ import annotations

LABEL_COLUMN = "is_fraud"
TEXT_COLUMN = "review_text"

# Base tabular columns present in the raw dataset.
BASE_TABULAR_COLUMNS = ["amount", "txn_count_30d", "avg_amount_30d"]

# Full tabular feature vector after feature engineering. This ordering is the
# contract between the trainer (which fits on it), the ONNX export (input
# dimension), the serving pipeline (which assembles it), and drift monitoring.
TABULAR_FEATURE_COLUMNS = [
    "amount",
    "txn_count_30d",
    "avg_amount_30d",
    "amount_to_avg_ratio",
    "log_amount",
    "merchant_code",
]

__all__ = [
    "LABEL_COLUMN",
    "TEXT_COLUMN",
    "BASE_TABULAR_COLUMNS",
    "TABULAR_FEATURE_COLUMNS",
]
