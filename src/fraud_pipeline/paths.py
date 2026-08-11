"""Canonical filesystem locations for the pipeline.

Paths are resolved relative to the project root so scripts behave the same
whether they are launched from the repository root, a container, or a CI job.
"""

from __future__ import annotations

from pathlib import Path

# ``paths.py`` lives at ``<root>/src/fraud_pipeline/paths.py`` -> three parents up.
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]

CONFIGS_DIR: Path = PROJECT_ROOT / "configs"
DATA_DIR: Path = PROJECT_ROOT / "data"
MODELS_DIR: Path = PROJECT_ROOT / "models"
ARTIFACTS_DIR: Path = PROJECT_ROOT / "artifacts"

DEFAULT_CONFIG_PATH: Path = CONFIGS_DIR / "pipeline.yaml"

__all__ = [
    "PROJECT_ROOT",
    "CONFIGS_DIR",
    "DATA_DIR",
    "MODELS_DIR",
    "ARTIFACTS_DIR",
    "DEFAULT_CONFIG_PATH",
]
