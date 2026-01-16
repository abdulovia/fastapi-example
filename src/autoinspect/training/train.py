"""Baseline YOLO-seg training for AutoInspect AI (epic E2 / T2.1).

Fine-tunes an Ultralytics YOLO instance-segmentation model on the CarDD dataset
(produced by ``autoinspect.data.convert``) and logs hyperparameters, metrics
(box + mask mAP, per-class AP), training curves, sample predictions and the best
checkpoint to MLflow.

Usage:
    python -m autoinspect.training.train                       # config defaults
    python -m autoinspect.training.train --epochs 100 --batch 8
    python -m autoinspect.training.train --fraction 0.05 --epochs 2 --name smoke

Requires the ``train`` extra (ultralytics + a CUDA-matched torch build):
    make install-all        # or: pip install -e ".[train]"
"""

from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path
from typing import Any

import mlflow
import yaml

from autoinspect.config import settings

TRAIN_CONFIG = settings.configs_dir / "train.yaml"


def load_config() -> dict[str, Any]:
    with open(TRAIN_CONFIG, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _resolve(path_str: str) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else settings.project_root / p


def _clean_key(key: str) -> str:
    """Make an Ultralytics metric key safe for MLflow.

    Ultralytics emits keys such as ``metrics/mAP50-95(B)`` / ``(M)`` whose
    parentheses MLflow rejects; map the box/mask suffixes to ``_box`` / ``_mask``
    and replace any other disallowed character with ``_``.
    """
    key = key.replace("(B)", "_box").replace("(M)", "_mask")
    return re.sub(r"[^0-9A-Za-z_\-./ :]", "_", key)


def parse_args(cfg: dict[str, Any], argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a baseline YOLO-seg model on CarDD.")
    p.add_argument("--model", default=cfg["model"], help="pretrained weights / model yaml")
    p.add_argument("--data", default=cfg["data"], help="Ultralytics data.yaml")
    p.add_argument("--epochs", type=int, default=cfg["epochs"])
    p.add_argument("--imgsz", type=int, default=cfg["imgsz"])
    p.add_argument("--batch", type=int, default=cfg["batch"])
    p.add_argument("--seed", type=int, default=cfg.get("seed", 42))
    p.add_argument("--device", default=str(cfg.get("device", "0")))
    p.add_argument("--fraction", type=float, default=cfg.get("fraction", 1.0))
    p.add_argument("--name", default=cfg.get("name", "baseline"))
    p.add_argument("--experiment", default=cfg.get("experiment", "cardd-seg"))
    return p.parse_args(argv)


def _select_device(requested: str) -> str:
    import torch

    if requested != "cpu" and not torch.cuda.is_available():
        print("[warn] CUDA not available -> falling back to CPU (slow).")
        return "cpu"
    return requested


def _collect_metrics(results: Any) -> dict[str, float]:
    metrics: dict[str, float] = {}
    for key, value in (getattr(results, "results_dict", None) or {}).items():
        try:
            metrics[_clean_key(key)] = float(value)
        except (TypeError, ValueError):
            continue
    return metrics


def _log_per_class_ap(results: Any) -> None:
    names = getattr(results, "names", {}) or {}
    for task in ("box", "seg"):
        metric = getattr(results, task, None)
        maps = getattr(metric, "maps", None) if metric is not None else None
        if maps is None:
            continue
        for idx, ap in enumerate(maps):
            cname = _clean_key(str(names.get(idx, idx)))
            try:
                mlflow.log_metric(f"AP50-95_{task}/{cname}", float(ap))
            except (TypeError, ValueError):
                continue


def _log_artifacts(run_dir: Path) -> None:
    """Log Ultralytics' curves, confusion matrix and sample predictions."""
    for pattern in ("*.png", "results.csv", "val_batch*.jpg", "train_batch*.jpg", "args.yaml"):
        for f in sorted(run_dir.glob(pattern)):
            mlflow.log_artifact(str(f), artifact_path="train")


def main(argv: list[str] | None = None) -> int:
    cfg = load_config()
    args = parse_args(cfg, argv)

    data_yaml = _resolve(args.data)
    if not data_yaml.exists():
        raise SystemExit(f"data.yaml not found at {data_yaml}. Run: make convert")

    try:
        from ultralytics import YOLO
        from ultralytics import settings as ul_settings

        ul_settings.update({"mlflow": False})  # we log to MLflow manually below
    except ImportError as exc:  # pragma: no cover - depends on optional extra
        raise SystemExit("ultralytics is not installed. Run: make install-all") from exc

    device = _select_device(args.device)
    project_dir = _resolve(cfg.get("project", "runs/segment"))

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(args.experiment)

    params = {
        "model": args.model,
        "data": str(data_yaml),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "seed": args.seed,
        "device": device,
        "fraction": args.fraction,
    }

    with mlflow.start_run(run_name=args.name) as run:
        mlflow.log_params(params)

        model = YOLO(args.model)
        results = model.train(
            data=str(data_yaml),
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            seed=args.seed,
            device=device,
            fraction=args.fraction,
            project=str(project_dir),
            name=args.name,
            exist_ok=True,
            plots=True,
        )

        run_dir = Path(getattr(results, "save_dir", project_dir / args.name))
        metrics = _collect_metrics(results)
        if metrics:
            mlflow.log_metrics(metrics)
        _log_per_class_ap(results)
        _log_artifacts(run_dir)

        best = run_dir / "weights" / "best.pt"
        if best.exists():
            mlflow.log_artifact(str(best), artifact_path="weights")
            settings.models_dir.mkdir(parents=True, exist_ok=True)
            saved = settings.models_dir / f"{args.name}.pt"
            shutil.copy2(best, saved)
            print(f"[ok] best checkpoint -> {saved}")

        print(f"[ok] MLflow run {run.info.run_id} in experiment '{args.experiment}'")
        print(f"[ok] results dir: {run_dir}")
        for key in sorted(metrics):
            if "mAP50" in key:
                print(f"  {key} = {metrics[key]:.4f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
