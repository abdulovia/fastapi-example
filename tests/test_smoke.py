"""Smoke tests: the package imports and core configuration resolves.

These exist so `make test` and CI are green from day one (epic E0).
"""

from __future__ import annotations

import autoinspect
from autoinspect.config import settings


def test_package_has_version() -> None:
    assert autoinspect.__version__


def test_project_root_resolves() -> None:
    assert settings.project_root.exists()
    assert (settings.project_root / "pyproject.toml").exists()


def test_mlflow_tracking_uri_is_set() -> None:
    uri = settings.mlflow_tracking_uri
    assert isinstance(uri, str) and uri
