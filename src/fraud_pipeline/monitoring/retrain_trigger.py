"""Automated retraining triggers driven by drift analysis.

``RetrainTrigger`` turns a :class:`~fraud_pipeline.monitoring.drift.DriftResult`
into a go/no-go retraining decision, and ``run_retraining`` performs a full local
retrain (train -> ONNX export -> MLflow logging). The GitHub Actions workflow in
``.github/workflows/retrain.yml`` invokes this module.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from fraud_pipeline.logging_utils import get_logger

if TYPE_CHECKING:  # pragma: no cover - typing only
    from fraud_pipeline.monitoring.drift import DriftResult

logger = get_logger(__name__)


@dataclass
class RetrainDecision:
    """Result of evaluating drift against retraining thresholds."""

    should_retrain: bool
    reasons: list[str] = field(default_factory=list)
    dataset_drift_share: float = 0.0
    drifted_features_count: int = 0
    prediction_drift: bool | None = None


class RetrainTrigger:
    """Decide whether drift warrants a model retrain.

    Args:
        drift_share_threshold: Retrain when the drifted-feature share exceeds
            this (default 0.30 -> "more than 30% of features drifted").
        retrain_on_prediction_drift: Also retrain when the prediction column
            drifts (statistical significance p < the analyzer's threshold).
    """

    def __init__(
        self,
        drift_share_threshold: float = 0.30,
        retrain_on_prediction_drift: bool = True,
    ) -> None:
        self.drift_share_threshold = drift_share_threshold
        self.retrain_on_prediction_drift = retrain_on_prediction_drift

    def evaluate(self, result: DriftResult) -> RetrainDecision:
        reasons: list[str] = []
        if result.dataset_drift_share > self.drift_share_threshold:
            reasons.append(
                f"drift share {result.dataset_drift_share:.0%} exceeds "
                f"{self.drift_share_threshold:.0%} threshold"
            )
        if self.retrain_on_prediction_drift and result.prediction_drift:
            reasons.append("prediction drift detected (p < threshold)")

        return RetrainDecision(
            should_retrain=bool(reasons),
            reasons=reasons,
            dataset_drift_share=result.dataset_drift_share,
            drifted_features_count=result.drifted_features_count,
            prediction_drift=result.prediction_drift,
        )

    def maybe_retrain(
        self,
        result: DriftResult,
        retrain_fn: Callable[[], Any] | None = None,
    ) -> RetrainDecision:
        """Evaluate drift and invoke ``retrain_fn`` when a retrain is warranted."""

        decision = self.evaluate(result)
        if decision.should_retrain:
            logger.warning("Retraining triggered: %s", "; ".join(decision.reasons))
            if retrain_fn is not None:
                retrain_fn()
        else:
            logger.info("Drift within thresholds; no retraining needed")
        return decision


def run_retraining(
    output_dir: str | Path = "models/onnx",
    tracking_uri: str = "file:./mlruns",
    n_samples: int = 5000,
    seed: int | None = None,
) -> dict[str, Any]:
    """Run a full local retrain: train, export ONNX, and log to MLflow."""

    from fraud_pipeline.models.dataset import (
        TABULAR_FEATURE_COLUMNS,
        generate_synthetic_dataset,
        split_dataset,
    )
    from fraud_pipeline.models.registry import (
        export_tabular_to_onnx,
        log_training_run,
        save_versioned_model,
    )
    from fraud_pipeline.models.trainer import train_hybrid

    splits = split_dataset(generate_synthetic_dataset(n_samples=n_samples, seed=seed))
    result = train_hybrid(splits)

    onnx_path = export_tabular_to_onnx(
        result.model.tabular,
        n_features=len(TABULAR_FEATURE_COLUMNS),
        path=Path(output_dir) / "tabular.onnx",
    )
    versioned = save_versioned_model(onnx_path, output_dir)
    run_id = log_training_run(
        result,
        params={"trigger": "drift_retrain", "model_type": "hybrid_lgbm_text"},
        tracking_uri=tracking_uri,
        run_name="retrain",
        onnx_path=str(onnx_path),
    )
    logger.info("Retraining complete: run=%s model=%s", run_id, versioned)
    return {"run_id": run_id, "onnx_path": str(versioned), "metrics": result.metrics}


def _main() -> None:  # pragma: no cover - CLI entrypoint used by CI
    import argparse

    parser = argparse.ArgumentParser(description="Run the drift-triggered retraining pipeline")
    parser.add_argument("--output-dir", default="models/onnx")
    parser.add_argument("--tracking-uri", default="file:./mlruns")
    parser.add_argument("--n-samples", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    outcome = run_retraining(
        output_dir=args.output_dir,
        tracking_uri=args.tracking_uri,
        n_samples=args.n_samples,
        seed=args.seed,
    )
    print(outcome)


if __name__ == "__main__":  # pragma: no cover
    _main()


__all__ = ["RetrainTrigger", "RetrainDecision", "run_retraining"]
