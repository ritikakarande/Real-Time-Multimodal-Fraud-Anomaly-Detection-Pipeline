"""Multimodal dataset construction, feature engineering, and splitting.

The dataset mirrors what the pipeline would materialize from the Feast offline
store at inference-time point-in-time joins: per-event tabular aggregates
(amount, 30-day count, average amount) paired with the free-text ``review_text``
signal. Fraud is injected as anomalously high amounts combined with
suspicious review language so the dual-branch model has multimodal signal.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from fraud_pipeline.schemas import MERCHANT_CATEGORIES

LABEL_COLUMN = "is_fraud"
TEXT_COLUMN = "review_text"

# Base tabular columns present in the raw dataset.
BASE_TABULAR_COLUMNS = ["amount", "txn_count_30d", "avg_amount_30d"]
# Full tabular feature vector after :func:`engineer_features`.
TABULAR_FEATURE_COLUMNS = [
    "amount",
    "txn_count_30d",
    "avg_amount_30d",
    "amount_to_avg_ratio",
    "log_amount",
    "merchant_code",
]

_LEGIT_REVIEWS = (
    "great service, fast delivery",
    "would buy again",
    "smooth checkout experience",
    "excellent quality",
    "arrived on time and well packaged",
)
_FRAUD_REVIEWS = (
    "unauthorized charge, disputing",
    "suspicious activity on my card",
    "never received the product",
    "item not as described, requesting refund",
    "i did not make this purchase",
)

_MERCHANT_INDEX = {name: i for i, name in enumerate(MERCHANT_CATEGORIES)}


def generate_synthetic_dataset(
    n_samples: int = 2000,
    fraud_rate: float = 0.15,
    seed: int | None = None,
) -> pd.DataFrame:
    """Generate a labelled multimodal fraud dataset.

    Args:
        n_samples: Number of rows to generate.
        fraud_rate: Target fraction of fraudulent rows.
        seed: RNG seed for reproducibility.

    Returns:
        A DataFrame with tabular columns, ``review_text`` and ``is_fraud``.
    """

    if n_samples < 1:
        raise ValueError("n_samples must be >= 1")
    if not 0.0 < fraud_rate < 1.0:
        raise ValueError("fraud_rate must be in (0, 1)")

    rng = np.random.default_rng(seed)
    labels = (rng.random(n_samples) < fraud_rate).astype(int)

    avg_amount = rng.uniform(20.0, 300.0, size=n_samples)
    txn_count = rng.poisson(20, size=n_samples) + 1

    # Fraud rows are anomalously large relative to the user's average.
    fraud_mult = rng.uniform(5.0, 20.0, size=n_samples)
    legit_mult = rng.uniform(0.2, 2.0, size=n_samples)
    multiplier = np.where(labels == 1, fraud_mult, legit_mult)
    amount = np.round(avg_amount * multiplier, 2)

    reviews = [
        rng.choice(_FRAUD_REVIEWS) if lbl == 1 else rng.choice(_LEGIT_REVIEWS)
        for lbl in labels
    ]
    merchants = [
        MERCHANT_CATEGORIES[i] for i in rng.integers(0, len(MERCHANT_CATEGORIES), n_samples)
    ]

    return pd.DataFrame(
        {
            "user_id": [f"user_{i:05d}" for i in rng.integers(0, 5000, n_samples)],
            "amount": amount,
            "txn_count_30d": txn_count,
            "avg_amount_30d": np.round(avg_amount, 2),
            "merchant_category": merchants,
            TEXT_COLUMN: reviews,
            LABEL_COLUMN: labels,
        }
    )


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived tabular features; returns a new DataFrame (non-mutating)."""

    out = df.copy()
    out["amount_to_avg_ratio"] = out["amount"] / (out["avg_amount_30d"] + 1e-6)
    out["log_amount"] = np.log1p(out["amount"])
    out["merchant_code"] = (
        out["merchant_category"].map(_MERCHANT_INDEX).fillna(-1).astype(int)
    )
    return out


@dataclass
class DatasetSplits:
    """Train/validation/test partitions of the engineered dataset."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame

    def features(self, df: pd.DataFrame) -> np.ndarray:
        return df[TABULAR_FEATURE_COLUMNS].to_numpy(dtype=np.float32)

    def texts(self, df: pd.DataFrame) -> list[str]:
        return df[TEXT_COLUMN].astype(str).tolist()

    def labels(self, df: pd.DataFrame) -> np.ndarray:
        return df[LABEL_COLUMN].to_numpy(dtype=np.int64)

    def xy(self, which: str) -> tuple[np.ndarray, list[str], np.ndarray]:
        """Return ``(X_tabular, texts, y)`` for ``'train'|'val'|'test'``."""

        df = getattr(self, which)
        return self.features(df), self.texts(df), self.labels(df)


def split_dataset(
    df: pd.DataFrame,
    test_size: float = 0.2,
    val_size: float = 0.2,
    seed: int = 42,
    engineer: bool = True,
) -> DatasetSplits:
    """Stratified train/val/test split preserving the fraud label ratio.

    Args:
        df: Raw (or engineered) dataset.
        test_size: Fraction held out for test.
        val_size: Fraction of the remaining data held out for validation.
        seed: Reproducibility seed.
        engineer: Whether to apply :func:`engineer_features` first.
    """

    data = engineer_features(df) if engineer else df
    labels = data[LABEL_COLUMN]

    train_val, test = train_test_split(
        data, test_size=test_size, random_state=seed, stratify=labels
    )
    train, val = train_test_split(
        train_val,
        test_size=val_size,
        random_state=seed,
        stratify=train_val[LABEL_COLUMN],
    )
    return DatasetSplits(
        train=train.reset_index(drop=True),
        val=val.reset_index(drop=True),
        test=test.reset_index(drop=True),
    )


__all__ = [
    "LABEL_COLUMN",
    "TEXT_COLUMN",
    "BASE_TABULAR_COLUMNS",
    "TABULAR_FEATURE_COLUMNS",
    "DatasetSplits",
    "generate_synthetic_dataset",
    "engineer_features",
    "split_dataset",
]
