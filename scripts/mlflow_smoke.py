"""Smoke-test MLflow tracking: log a single run with one param and one metric.

Usage:
    python scripts/mlflow_smoke.py      # or: make mlflow-smoke
    make mlflow                         # then open http://127.0.0.1:5000

Confirms the tracking store works end-to-end before any real training (epic E0 / T0.3).
"""

from __future__ import annotations

import mlflow

from autoinspect.config import settings


def main() -> None:
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment("smoke")

    with mlflow.start_run(run_name="smoke-test") as run:
        mlflow.log_param("hello", "world")
        mlflow.log_metric("answer", 42.0)
        print(f"Logged run {run.info.run_id}")
        print(f"Tracking URI: {settings.mlflow_tracking_uri}")
        print("View it with:  make mlflow   (http://127.0.0.1:5000)")


if __name__ == "__main__":
    main()
