"""Dual-branch multimodal fraud model and training routine.

Architecture
------------
* **Tabular branch** — a LightGBM gradient-boosted classifier over numeric
  transactional features.
* **Text branch** — a text embedder (hashing by default, Transformer optional)
  feeding a logistic-regression head over ``review_text``.
* **Hybrid ensemble** — a logistic-regression meta-learner stacks the two
  branch probabilities into a final fraud risk score.
"""

from __future__ import annotations

import inspect
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from lightgbm import LGBMClassifier, record_evaluation
from sklearn.linear_model import LogisticRegression

from fraud_pipeline.logging_utils import get_logger
from fraud_pipeline.models.dataset import DatasetSplits
from fraud_pipeline.models.text import HashingTextEmbedder

logger = get_logger(__name__)

DEFAULT_TABULAR_PARAMS: dict[str, Any] = {
    "n_estimators": 200,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 20,
    "subsample": 0.9,
    "colsample_bytree": 0.9,
    "random_state": 42,
    "verbose": -1,
}


class TabularBranch:
    """LightGBM classifier over numeric features, tracking its loss curve."""

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        self.params = {**DEFAULT_TABULAR_PARAMS, **(params or {})}
        self.model = LGBMClassifier(**self.params)
        self.evals_result_: dict[str, dict[str, list[float]]] = {}

    def fit(
        self,
        x: np.ndarray,
        y: np.ndarray,
        eval_set: list[tuple[np.ndarray, np.ndarray]] | None = None,
    ) -> TabularBranch:
        callbacks = []
        fit_kwargs: dict[str, Any] = {}
        if eval_set is not None:
            self.evals_result_ = {}
            callbacks.append(record_evaluation(self.evals_result_))
            x_val, y_val = eval_set[0]
            fit_kwargs["eval_metric"] = "binary_logloss"
            # LightGBM >= 4.7 prefers eval_X/eval_y; older versions use eval_set.
            if "eval_X" in inspect.signature(self.model.fit).parameters:
                fit_kwargs.update(eval_X=x_val, eval_y=y_val)
            else:  # pragma: no cover - depends on installed lightgbm version
                fit_kwargs["eval_set"] = [(x_val, y_val)]
        if callbacks:
            fit_kwargs["callbacks"] = callbacks
        self.model.fit(x, y, **fit_kwargs)
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(x)[:, 1]

    @property
    def loss_curve(self) -> list[float]:
        """Per-iteration validation ``binary_logloss`` (empty if no eval set)."""

        for metrics in self.evals_result_.values():
            if "binary_logloss" in metrics:
                return list(metrics["binary_logloss"])
        return []

    def feature_importance(self, feature_names: Sequence[str]) -> dict[str, float]:
        importances = self.model.feature_importances_
        return {name: float(v) for name, v in zip(feature_names, importances, strict=True)}


class TextBranch:
    """Text embedder + logistic-regression head over ``review_text``."""

    def __init__(self, embedder: Any | None = None) -> None:
        self.embedder = embedder or HashingTextEmbedder()
        self.head = LogisticRegression(max_iter=1000)

    def fit(self, texts: Sequence[str], y: np.ndarray) -> TextBranch:
        self.head.fit(self.embedder.encode(texts), y)
        return self

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        return self.head.predict_proba(self.embedder.encode(texts))[:, 1]


class HybridFraudModel:
    """Stacked ensemble combining the tabular and text branches."""

    def __init__(
        self,
        tabular: TabularBranch | None = None,
        text: TextBranch | None = None,
        tabular_params: dict[str, Any] | None = None,
        embedder: Any | None = None,
    ) -> None:
        self.tabular = tabular or TabularBranch(tabular_params)
        self.text = text or TextBranch(embedder)
        self.meta = LogisticRegression(max_iter=1000)

    def fit(
        self,
        x_tab: np.ndarray,
        texts: Sequence[str],
        y: np.ndarray,
        eval_set: list[tuple[np.ndarray, np.ndarray]] | None = None,
    ) -> HybridFraudModel:
        self.tabular.fit(x_tab, y, eval_set=eval_set)
        self.text.fit(texts, y)
        meta_features = self._stack(x_tab, texts)
        self.meta.fit(meta_features, y)
        return self

    def _stack(self, x_tab: np.ndarray, texts: Sequence[str]) -> np.ndarray:
        return np.column_stack(
            [self.tabular.predict_proba(x_tab), self.text.predict_proba(texts)]
        )

    def predict_proba(self, x_tab: np.ndarray, texts: Sequence[str]) -> np.ndarray:
        return self.meta.predict_proba(self._stack(x_tab, texts))[:, 1]

    def predict(
        self, x_tab: np.ndarray, texts: Sequence[str], threshold: float = 0.5
    ) -> np.ndarray:
        return (self.predict_proba(x_tab, texts) >= threshold).astype(int)


@dataclass
class TrainingResult:
    """Outcome of a hybrid training run."""

    model: HybridFraudModel
    metrics: dict[str, float] = field(default_factory=dict)
    loss_curve: list[float] = field(default_factory=list)
    feature_importance: dict[str, float] = field(default_factory=dict)


def train_hybrid(
    splits: DatasetSplits,
    tabular_params: dict[str, Any] | None = None,
    embedder: Any | None = None,
) -> TrainingResult:
    """Train the hybrid model and evaluate on validation and test splits."""

    from fraud_pipeline.models.dataset import TABULAR_FEATURE_COLUMNS
    from fraud_pipeline.models.registry import evaluate

    x_train, texts_train, y_train = splits.xy("train")
    x_val, texts_val, y_val = splits.xy("val")
    x_test, texts_test, y_test = splits.xy("test")

    model = HybridFraudModel(tabular_params=tabular_params, embedder=embedder)
    model.fit(x_train, texts_train, y_train, eval_set=[(x_val, y_val)])

    metrics: dict[str, float] = {}
    for name, (x, txt, y) in {
        "val": (x_val, texts_val, y_val),
        "test": (x_test, texts_test, y_test),
    }.items():
        proba = model.predict_proba(x, txt)
        for metric, value in evaluate(y, proba).items():
            metrics[f"{name}_{metric}"] = value

    result = TrainingResult(
        model=model,
        metrics=metrics,
        loss_curve=model.tabular.loss_curve,
        feature_importance=model.tabular.feature_importance(TABULAR_FEATURE_COLUMNS),
    )
    logger.info("Trained hybrid model: %s", metrics)
    return result


__all__ = [
    "DEFAULT_TABULAR_PARAMS",
    "TabularBranch",
    "TextBranch",
    "HybridFraudModel",
    "TrainingResult",
    "train_hybrid",
]
