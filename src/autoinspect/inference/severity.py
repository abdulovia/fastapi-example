"""Damage severity + indicative repair cost (epic E3 / T3.1).

Turns raw YOLO-seg detections into a business signal: each damage instance gets a
severity level (low / medium / high) from its type and relative mask area, plus an
indicative repair-cost range. Cost ranges live in ``configs/severity.yaml`` and are
explicit MVP assumptions, not real quotes.

The scoring functions are pure and unit-tested; ``assess_image`` is a thin wrapper
that runs the trained baseline on a photo.

    python -m autoinspect.inference.severity --image path/to/photo.jpg
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from autoinspect.config import settings

SEVERITY_CONFIG = settings.configs_dir / "severity.yaml"
DEFAULT_MODEL = settings.models_dir / "baseline_yolov8s.pt"
SEVERITY_ORDER = ("low", "medium", "high")


@dataclass(frozen=True)
class DamageAssessment:
    """A single damage instance with its derived business signals."""

    damage_type: str
    area_frac: float
    severity: str
    cost_low: float
    cost_high: float
    confidence: float = 1.0


def load_config(path: Path = SEVERITY_CONFIG) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _norm(name: str) -> str:
    """Normalize a class name so 'glass shatter' and 'glass_shatter' match."""
    return name.strip().lower().replace(" ", "_").replace("-", "_")


def classify_severity(damage_type: str, area_frac: float, cfg: dict[str, Any]) -> str:
    """Severity from relative area, raised to a per-type floor when configured."""
    th = cfg["area_thresholds"]
    if area_frac < th["low"]:
        level = "low"
    elif area_frac < th["medium"]:
        level = "medium"
    else:
        level = "high"

    floor = cfg.get("severity_floor", {}).get(_norm(damage_type))
    if floor and SEVERITY_ORDER.index(floor) > SEVERITY_ORDER.index(level):
        level = floor
    return level


def estimate_cost(severity: str, cfg: dict[str, Any]) -> tuple[float, float]:
    lo, hi = cfg["cost_ranges"][severity]
    return float(lo), float(hi)


def assess(
    damage_type: str, area_frac: float, cfg: dict[str, Any], confidence: float = 1.0
) -> DamageAssessment:
    severity = classify_severity(damage_type, area_frac, cfg)
    cost_low, cost_high = estimate_cost(severity, cfg)
    return DamageAssessment(damage_type, area_frac, severity, cost_low, cost_high, confidence)


def assess_image(
    image: str | Path,
    model_path: Path = DEFAULT_MODEL,
    cfg: dict[str, Any] | None = None,
    conf: float = 0.25,
) -> list[DamageAssessment]:
    """Run the trained model on one image and assess every detected damage."""
    cfg = cfg or load_config()
    try:
        from ultralytics import YOLO
    except ImportError as exc:  # pragma: no cover - optional extra
        raise SystemExit("ultralytics is not installed. Run: make install-all") from exc

    result = YOLO(str(model_path)).predict(str(image), conf=conf, verbose=False)[0]
    if result.masks is None:
        return []

    names = result.names
    mask_h, mask_w = result.masks.data.shape[-2:]
    denom = float(mask_h * mask_w)
    assessments: list[DamageAssessment] = []
    for i in range(len(result.boxes)):
        damage_type = names[int(result.boxes.cls[i])]
        area_frac = float(result.masks.data[i].sum()) / denom
        confidence = float(result.boxes.conf[i])
        assessments.append(assess(damage_type, area_frac, cfg, confidence))
    return assessments


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Assess damage severity + cost on a photo.")
    p.add_argument("--image", required=True)
    p.add_argument("--model", default=str(DEFAULT_MODEL))
    p.add_argument("--conf", type=float, default=0.25)
    args = p.parse_args(argv)

    results = assess_image(args.image, Path(args.model), load_config(), args.conf)
    if not results:
        print("No damage detected.")
        return 0

    print(f"{'type':16} {'severity':8} {'area%':>7} {'conf':>5}  cost")
    for d in results:
        print(
            f"{d.damage_type:16} {d.severity:8} {100 * d.area_frac:7.2f} "
            f"{d.confidence:5.2f}  {d.cost_low:.0f}-{d.cost_high:.0f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
