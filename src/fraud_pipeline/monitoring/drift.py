"""Data drift monitoring with Evidently AI.

``DriftAnalyzer`` compares a current production/inference feature batch against a
reference baseline using Evidently's :class:`DataDriftPreset`, and distils the
result into dataset-level drift share, drifted-feature counts, and per-feature
p-values (K-S test). Evidently is imported lazily so importing this module (and
the serving app that depends on the monitoring package) never pulls it in.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from fraud_pipeline.features import TABULAR_FEATURE_COLUMNS
from fraud_pipeline.logging_utils import get_logger

if TYPE_CHECKING:  # pragma: no cover - typing only
    import pandas as pd

logger = get_logger(__name__)

# The tabular feature space the model is trained on is what we monitor.
MONITORED_FEATURES = list(TABULAR_FEATURE_COLUMNS)


@dataclass
class DriftResult:
    """Distilled outcome of a drift analysis."""

    n_features: int
    drifted_features_count: int
    dataset_drift_share: float
    dataset_drift: bool
    feature_p_values: dict[str, float] = field(default_factory=dict)
    drifted_features: list[str] = field(default_factory=list)
    prediction_drift: bool | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "n_features": self.n_features,
            "drifted_features_count": self.drifted_features_count,
            "dataset_drift_share": self.dataset_drift_share,
            "dataset_drift": self.dataset_drift,
            "feature_p_values": self.feature_p_values,
            "drifted_features": self.drifted_features,
            "prediction_drift": self.prediction_drift,
        }


class DriftAnalyzer:
    """Evaluate feature drift of a current batch against a reference baseline.

    Args:
        numerical_columns: Columns to monitor as numeric. Inferred from the
            reference frame when omitted.
        categorical_columns: Columns to monitor as categorical.
        drift_share: Fraction of drifted features above which the *dataset* is
            considered drifted.
        p_value_threshold: Per-feature K-S p-value below which a feature is
            considered drifted.
        prediction_column: Optional prediction/score column to track separately.
    """

    def __init__(
        self,
        numerical_columns: list[str] | None = None,
        categorical_columns: list[str] | None = None,
        drift_share: float = 0.5,
        p_value_threshold: float = 0.05,
        prediction_column: str | None = None,
    ) -> None:
        self.numerical_columns = numerical_columns
        self.categorical_columns = categorical_columns or []
        self.drift_share = drift_share
        self.p_value_threshold = p_value_threshold
        self.prediction_column = prediction_column

    def _resolve_numeric(self, reference: pd.DataFrame) -> list[str]:
        cols = self.numerical_columns
        if cols is None:
            cols = list(reference.select_dtypes(include=[np.number]).columns)
        if self.prediction_column and self.prediction_column not in cols:
            cols = [*cols, self.prediction_column]
        return [c for c in cols if c not in self.categorical_columns]

    def analyze(self, reference: pd.DataFrame, current: pd.DataFrame) -> DriftResult:
        """Run drift analysis and return a :class:`DriftResult`."""

        from evidently import DataDefinition, Dataset, Report
        from evidently.presets import DataDriftPreset

        numeric = self._resolve_numeric(reference)
        definition = DataDefinition(
            numerical_columns=numeric,
            categorical_columns=self.categorical_columns or None,
        )
        ref_ds = Dataset.from_pandas(reference, data_definition=definition)
        cur_ds = Dataset.from_pandas(current, data_definition=definition)

        # Pin the numeric method to the K-S test so ``value`` is always a
        # p-value (Evidently otherwise auto-switches to a distance metric for
        # large samples, inverting the drift decision).
        report = Report(
            [
                DataDriftPreset(
                    drift_share=self.drift_share,
                    num_method="ks",
                    threshold=self.p_value_threshold,
                )
            ]
        )
        snapshot = report.run(cur_ds, ref_ds)
        return self._parse(snapshot.dict())

    def _parse(self, payload: dict[str, Any]) -> DriftResult:
        feature_p_values: dict[str, float] = {}
        for metric in payload.get("metrics", []):
            config = metric.get("config", {})
            ctype = str(config.get("type", ""))
            if ctype.endswith("ValueDrift"):
                column = config.get("column")
                feature_p_values[column] = float(metric.get("value"))

        drifted = [c for c, p in feature_p_values.items() if p < self.p_value_threshold]
        n_features = len(feature_p_values)
        drift_share = (len(drifted) / n_features) if n_features else 0.0

        prediction_drift: bool | None = None
        if self.prediction_column and self.prediction_column in feature_p_values:
            prediction_drift = feature_p_values[self.prediction_column] < self.p_value_threshold

        return DriftResult(
            n_features=n_features,
            drifted_features_count=len(drifted),
            dataset_drift_share=round(drift_share, 6),
            dataset_drift=drift_share > self.drift_share,
            feature_p_values=feature_p_values,
            drifted_features=drifted,
            prediction_drift=prediction_drift,
        )


def build_reference_dataset(n_samples: int = 2000, seed: int | None = None) -> pd.DataFrame:
    """Build a reference baseline of engineered model features."""

    from fraud_pipeline.models.dataset import engineer_features, generate_synthetic_dataset

    df = engineer_features(generate_synthetic_dataset(n_samples=n_samples, seed=seed))
    return df[MONITORED_FEATURES].astype(float).reset_index(drop=True)


__all__ = ["DriftAnalyzer", "DriftResult", "build_reference_dataset", "MONITORED_FEATURES"]
