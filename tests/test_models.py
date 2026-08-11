"""Phase 3 verification: dataset, dual-branch trainer, MLflow, and ONNX export."""

from __future__ import annotations

import numpy as np
import pytest

from fraud_pipeline.models.dataset import (
    LABEL_COLUMN,
    TABULAR_FEATURE_COLUMNS,
    engineer_features,
    generate_synthetic_dataset,
    split_dataset,
)
from fraud_pipeline.models.registry import (
    evaluate,
    export_tabular_to_onnx,
    log_training_run,
    predict_onnx,
    save_versioned_model,
)
from fraud_pipeline.models.text import HashingTextEmbedder, TransformerTextEmbedder
from fraud_pipeline.models.trainer import TabularBranch, train_hybrid


# ---------------------------------------------------------------------------
# Dataset & feature engineering
# ---------------------------------------------------------------------------
def test_generate_dataset_shape_and_label_rate() -> None:
    df = generate_synthetic_dataset(n_samples=1000, fraud_rate=0.2, seed=0)
    assert len(df) == 1000
    assert set(df[LABEL_COLUMN].unique()) <= {0, 1}
    # Label rate is close to the requested rate.
    assert abs(df[LABEL_COLUMN].mean() - 0.2) < 0.05
    assert {"amount", "review_text", "merchant_category"}.issubset(df.columns)


def test_engineer_features_is_non_mutating_and_adds_columns() -> None:
    df = generate_synthetic_dataset(n_samples=50, seed=1)
    original_cols = set(df.columns)
    out = engineer_features(df)
    assert set(df.columns) == original_cols  # input untouched
    for col in ("amount_to_avg_ratio", "log_amount", "merchant_code"):
        assert col in out.columns
    assert (out["merchant_code"] >= 0).all()


def test_split_dataset_is_stratified_and_disjoint() -> None:
    df = generate_synthetic_dataset(n_samples=1000, fraud_rate=0.2, seed=2)
    df = df.copy()
    df["rowid"] = np.arange(len(df))

    splits = split_dataset(df, test_size=0.2, val_size=0.2, seed=7)

    total = len(splits.train) + len(splits.val) + len(splits.test)
    assert total == len(df)

    ids = [set(part["rowid"]) for part in (splits.train, splits.val, splits.test)]
    assert ids[0].isdisjoint(ids[1])
    assert ids[0].isdisjoint(ids[2])
    assert ids[1].isdisjoint(ids[2])

    base_rate = df[LABEL_COLUMN].mean()
    for part in (splits.train, splits.val, splits.test):
        assert abs(part[LABEL_COLUMN].mean() - base_rate) < 0.05


# ---------------------------------------------------------------------------
# Text embedders
# ---------------------------------------------------------------------------
def test_hashing_embedder_deterministic_shape() -> None:
    emb = HashingTextEmbedder(dim=32)
    texts = ["unauthorized charge", "great service", "unauthorized charge"]
    a = emb.encode(texts)
    b = emb.encode(texts)
    assert a.shape == (3, 32)
    assert a.dtype == np.float32
    np.testing.assert_array_equal(a, b)
    # Identical inputs embed identically; different inputs differ.
    np.testing.assert_array_equal(a[0], a[2])
    assert not np.array_equal(a[0], a[1])


def test_transformer_embedder_uses_injected_encode_fn() -> None:
    fake = np.arange(6, dtype=np.float64).reshape(2, 3)
    emb = TransformerTextEmbedder(dim=3, encode_fn=lambda texts: fake)
    out = emb.encode(["a", "b"])
    assert out.shape == (2, 3)
    assert out.dtype == np.float32
    np.testing.assert_array_equal(out, fake.astype(np.float32))


# ---------------------------------------------------------------------------
# Trainer / hybrid model
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def trained():
    df = generate_synthetic_dataset(n_samples=900, fraud_rate=0.2, seed=3)
    splits = split_dataset(df, seed=3)
    result = train_hybrid(splits, tabular_params={"n_estimators": 60})
    return splits, result


def test_train_hybrid_learns_signal(trained) -> None:
    _, result = trained
    assert result.metrics["val_roc_auc"] > 0.9
    assert result.metrics["test_roc_auc"] > 0.85
    assert len(result.loss_curve) == 60  # one entry per boosting round
    assert set(result.feature_importance) == set(TABULAR_FEATURE_COLUMNS)


def test_hybrid_predict_proba_in_range(trained) -> None:
    splits, result = trained
    x, texts, y = splits.xy("test")
    proba = result.model.predict_proba(x, texts)
    assert proba.shape == (len(y),)
    assert proba.min() >= 0.0 and proba.max() <= 1.0
    preds = result.model.predict(x, texts)
    assert set(np.unique(preds)) <= {0, 1}


def test_tabular_branch_loss_curve_length() -> None:
    df = generate_synthetic_dataset(n_samples=300, seed=4)
    splits = split_dataset(df, seed=4)
    x_tr, _, y_tr = splits.xy("train")
    x_val, _, y_val = splits.xy("val")
    branch = TabularBranch({"n_estimators": 25}).fit(x_tr, y_tr, eval_set=[(x_val, y_val)])
    assert len(branch.loss_curve) == 25


# ---------------------------------------------------------------------------
# Registry: metrics, ONNX export, MLflow tracking
# ---------------------------------------------------------------------------
def test_evaluate_returns_expected_metrics() -> None:
    y = np.array([0, 0, 1, 1])
    proba = np.array([0.1, 0.2, 0.8, 0.9])  # perfectly separable
    metrics = evaluate(y, proba)
    assert set(metrics) == {"f1", "roc_auc", "pr_auc"}
    assert metrics["roc_auc"] == 1.0
    assert metrics["f1"] == 1.0


def test_onnx_export_matches_lightgbm(tmp_path) -> None:
    df = generate_synthetic_dataset(n_samples=400, seed=5)
    splits = split_dataset(df, seed=5)
    x_tr, _, y_tr = splits.xy("train")
    branch = TabularBranch({"n_estimators": 40}).fit(x_tr, y_tr)

    onnx_path = export_tabular_to_onnx(branch, n_features=x_tr.shape[1], path=tmp_path / "tab.onnx")
    assert onnx_path.exists()

    x_test, _, _ = splits.xy("test")
    onnx_proba = predict_onnx(onnx_path, x_test)
    lgbm_proba = branch.predict_proba(x_test)
    assert np.max(np.abs(onnx_proba - lgbm_proba)) < 1e-4


def test_log_training_run_records_to_mlflow(tmp_path, trained) -> None:
    from mlflow.tracking import MlflowClient

    _, result = trained
    tracking_uri = (tmp_path / "mlruns").as_uri()
    params = {"model_type": "hybrid_lgbm_text", "n_estimators": 60}

    run_id = log_training_run(
        result,
        params=params,
        tracking_uri=tracking_uri,
        experiment="phase3-test",
        run_name="unit",
    )

    client = MlflowClient(tracking_uri=tracking_uri)
    run = client.get_run(run_id)
    assert run.data.params["model_type"] == "hybrid_lgbm_text"
    assert "val_roc_auc" in run.data.metrics
    # The loss curve was logged as a multi-step metric history.
    history = client.get_metric_history(run_id, "val_binary_logloss")
    assert len(history) > 1


def test_save_versioned_model_increments(tmp_path) -> None:
    src = tmp_path / "model.onnx"
    src.write_bytes(b"onnx-bytes")
    registry = tmp_path / "registry"

    v1 = save_versioned_model(src, registry)
    v2 = save_versioned_model(src, registry)

    assert v1.parent.name == "v1"
    assert v2.parent.name == "v2"
    assert v1.exists() and v2.exists()
