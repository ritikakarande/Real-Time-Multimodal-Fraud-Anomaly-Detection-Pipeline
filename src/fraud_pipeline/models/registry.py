"""Evaluation metrics, MLflow experiment tracking, and ONNX export.

The tabular branch (the latency-critical numeric scorer) is exported to ONNX so
the Phase 4 inference gateway can serve it with ONNX Runtime. Training runs are
tracked in MLflow: hyperparameters, the loss curve, ROC-AUC / PR-AUC / F1, and
feature importance.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from fraud_pipeline.logging_utils import get_logger

if TYPE_CHECKING:  # pragma: no cover - typing only
    from fraud_pipeline.models.trainer import TabularBranch, TrainingResult

logger = get_logger(__name__)


def evaluate(y_true: np.ndarray, proba: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    """Compute ROC-AUC, PR-AUC (average precision), and F1 at ``threshold``."""

    y_true = np.asarray(y_true)
    proba = np.asarray(proba)
    preds = (proba >= threshold).astype(int)

    metrics = {
        "f1": float(f1_score(y_true, preds, zero_division=0)),
    }
    # AUC metrics are undefined with a single class present.
    if len(np.unique(y_true)) > 1:
        metrics["roc_auc"] = float(roc_auc_score(y_true, proba))
        metrics["pr_auc"] = float(average_precision_score(y_true, proba))
    else:  # pragma: no cover - defensive
        metrics["roc_auc"] = float("nan")
        metrics["pr_auc"] = float("nan")
    return metrics


def export_tabular_to_onnx(
    tabular: TabularBranch,
    n_features: int,
    path: str | Path,
) -> Path:
    """Convert the tabular LightGBM model to ONNX and save it.

    Args:
        tabular: A fitted :class:`~fraud_pipeline.models.trainer.TabularBranch`.
        n_features: Number of input features (ONNX input dimension).
        path: Destination ``.onnx`` file path.

    Returns:
        The path the model was written to.
    """

    import onnxmltools
    from onnxmltools.convert.common.data_types import FloatTensorType

    onnx_model = onnxmltools.convert_lightgbm(
        tabular.model,
        initial_types=[("input", FloatTensorType([None, n_features]))],
        zipmap=False,
    )
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as handle:
        handle.write(onnx_model.SerializeToString())
    logger.info("Exported tabular model to ONNX at %s", out_path)
    return out_path


def predict_onnx(onnx_path: str | Path, x: np.ndarray) -> np.ndarray:
    """Run the exported ONNX tabular model, returning P(fraud)."""

    import onnxruntime as ort

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    outputs = session.run(None, {input_name: np.asarray(x, dtype=np.float32)})
    # Output 0 is the label; output 1 is the [P(neg), P(pos)] probability matrix.
    return np.asarray(outputs[1])[:, 1]


def log_training_run(
    result: TrainingResult,
    params: dict[str, Any],
    tracking_uri: str,
    experiment: str = "fraud-detection",
    run_name: str | None = None,
    onnx_path: str | Path | None = None,
) -> str:
    """Log a training run to MLflow and return its run id."""

    # The pipeline uses the local ``mlruns/`` file store (gitignored). MLflow 3
    # gates the file backend behind this opt-in; enable it for our workflow.
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

    import mlflow

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment)

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(params)
        for name, value in result.metrics.items():
            mlflow.log_metric(name, value)
        # Loss curve logged step-by-step so MLflow renders it as a curve.
        for step, loss in enumerate(result.loss_curve):
            mlflow.log_metric("val_binary_logloss", loss, step=step)
        if result.feature_importance:
            mlflow.log_dict(result.feature_importance, "feature_importance.json")
        if onnx_path is not None and Path(onnx_path).exists():
            mlflow.log_artifact(str(onnx_path), artifact_path="onnx")
        run_id = run.info.run_id

    logger.info("Logged MLflow run %s to experiment '%s'", run_id, experiment)
    return run_id


def save_versioned_model(onnx_path: str | Path, models_dir: str | Path = "models/onnx") -> Path:
    """Copy an exported ONNX model into a monotonically versioned registry dir.

    Returns the path of the newly created ``vN`` copy.
    """

    src = Path(onnx_path)
    registry = Path(models_dir)
    registry.mkdir(parents=True, exist_ok=True)
    existing = [p for p in registry.glob("v*") if p.is_dir()]
    version = len(existing) + 1
    dest_dir = registry / f"v{version}"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / src.name
    shutil.copy2(src, dest)
    logger.info("Registered model version v%d at %s", version, dest)
    return dest


__all__ = [
    "evaluate",
    "export_tabular_to_onnx",
    "predict_onnx",
    "log_training_run",
    "save_versioned_model",
]
