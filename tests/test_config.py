"""Phase 1 verification: configuration loading and validation."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from fraud_pipeline.config import PipelineConfig, load_config


def test_defaults_are_valid() -> None:
    config = PipelineConfig()

    assert config.environment == "local"
    assert config.kafka.transactions_topic == "transactions"
    assert config.model.onnx_opset == 17
    assert config.serving.max_batch_size == 32
    assert 0.0 <= config.monitoring.drift_threshold <= 1.0


def test_load_bundled_config() -> None:
    """The shipped configs/pipeline.yaml loads and validates."""

    config = load_config()

    assert isinstance(config, PipelineConfig)
    assert config.serving.port == 8080
    assert config.model.framework == "lightgbm"


def test_load_missing_file_returns_defaults(tmp_path: Path) -> None:
    config = load_config(tmp_path / "does_not_exist.yaml")

    assert config == PipelineConfig()


def test_load_overrides_from_yaml(tmp_path: Path) -> None:
    config_file = tmp_path / "override.yaml"
    config_file.write_text(
        "environment: staging\nserving:\n  port: 9090\n",
        encoding="utf-8",
    )

    config = load_config(config_file)

    assert config.environment == "staging"
    assert config.serving.port == 9090
    # Untouched sections keep their defaults.
    assert config.kafka.bootstrap_servers == "localhost:9092"


def test_invalid_value_raises(tmp_path: Path) -> None:
    config_file = tmp_path / "bad.yaml"
    config_file.write_text(
        "monitoring:\n  drift_threshold: 5.0\n",
        encoding="utf-8",
    )

    with pytest.raises(ValidationError):
        load_config(config_file)


def test_non_mapping_yaml_raises(tmp_path: Path) -> None:
    config_file = tmp_path / "list.yaml"
    config_file.write_text("- just\n- a\n- list\n", encoding="utf-8")

    with pytest.raises(ValueError):
        load_config(config_file)
