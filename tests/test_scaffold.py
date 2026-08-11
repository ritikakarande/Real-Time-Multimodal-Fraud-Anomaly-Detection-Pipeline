"""Phase 1 verification: package imports and project scaffold are healthy."""

from __future__ import annotations

import importlib

import pytest

MODULES = [
    "fraud_pipeline",
    "fraud_pipeline.config",
    "fraud_pipeline.logging_utils",
    "fraud_pipeline.paths",
]


@pytest.mark.parametrize("module_name", MODULES)
def test_modules_import(module_name: str) -> None:
    """Every public module imports without side effects."""

    module = importlib.import_module(module_name)
    assert module is not None


def test_package_exposes_version() -> None:
    import fraud_pipeline

    assert isinstance(fraud_pipeline.__version__, str)
    assert fraud_pipeline.__version__.count(".") == 2


def test_public_api_is_exported() -> None:
    import fraud_pipeline

    for symbol in ("PipelineConfig", "load_config", "get_logger"):
        assert hasattr(fraud_pipeline, symbol)


def test_project_directories_exist() -> None:
    from fraud_pipeline.paths import CONFIGS_DIR, DEFAULT_CONFIG_PATH, PROJECT_ROOT

    assert (PROJECT_ROOT / "src" / "fraud_pipeline").is_dir()
    assert (PROJECT_ROOT / "tests").is_dir()
    assert (PROJECT_ROOT / "docker").is_dir()
    assert CONFIGS_DIR.is_dir()
    assert DEFAULT_CONFIG_PATH.is_file()
