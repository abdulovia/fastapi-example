"""Central project configuration: filesystem paths and MLflow tracking URI.

A single source of truth so every module (training, inference, service,
monitoring, scripts) resolves the same project root and experiment store.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# config.py lives at src/autoinspect/config.py -> parents[2] is the repo root.
PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    """Resolved project paths and tracking configuration."""

    project_root: Path = PROJECT_ROOT
    data_dir: Path = PROJECT_ROOT / "data"
    models_dir: Path = PROJECT_ROOT / "models"
    reports_dir: Path = PROJECT_ROOT / "reports"
    configs_dir: Path = PROJECT_ROOT / "configs"
    mlflow_db: Path = PROJECT_ROOT / "mlflow.db"
    mlflow_artifacts_dir: Path = PROJECT_ROOT / "mlartifacts"

    @property
    def mlflow_tracking_uri(self) -> str:
        """SQLite-backed tracking store unless overridden by ``MLFLOW_TRACKING_URI``.

        MLflow 3 puts the legacy file store (``./mlruns``) in maintenance mode, so we
        default to the recommended SQLite backend.
        """
        return os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{self.mlflow_db}")


settings = Settings()
