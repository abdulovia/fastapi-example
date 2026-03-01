"""Before/after damage diff for anti-fraud (epic E3 / T3.2).

The killer feature for car-sharing: given a "before" and an "after" photo of the
same car, flag the damage that is *new* in the after photo (attributable to the
current rental) instead of re-charging pre-existing damage.

Matching is deliberately simple — same class + bounding-box overlap (IoU) — per
the MVP plan, with no heavy re-identification. The matching functions are pure and
unit-tested; ``diff_images`` runs the trained baseline on a photo pair.

    python -m autoinspect.inference.diff --before before.jpg --after after.jpg
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from autoinspect.config import settings

DEFAULT_MODEL = settings.models_dir / "baseline_yolov8s.pt"
Box = tuple[float, float, float, float]  # x1, y1, x2, y2 (normalized 0..1)


@dataclass(frozen=True)
class Detection:
    damage_type: str
    box: Box
    confidence: float = 1.0


@dataclass
class DiffResult:
    new: list[Detection] = field(default_factory=list)  # in after, not in before
    preexisting: list[Detection] = field(default_factory=list)  # matched after dets
    resolved: list[Detection] = field(default_factory=list)  # in before, not in after


def _norm(name: str) -> str:
    return name.strip().lower().replace(" ", "_").replace("-", "_")


def iou(a: Box, b: Box) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def diff_detections(
    before: list[Detection], after: list[Detection], iou_thr: float = 0.3
) -> DiffResult:
    """Classify each detection as pre-existing, new, or resolved.

    An after-detection matches a before-detection of the same class with the
    highest IoU above ``iou_thr`` (one-to-one, greedy). Unmatched after-detections
    are *new*; unmatched before-detections are *resolved* (gone in the after photo).
    """
    result = DiffResult()
    matched: set[int] = set()
    for a in after:
        best_j, best_iou = -1, 0.0
        for j, b in enumerate(before):
            if j in matched or _norm(b.damage_type) != _norm(a.damage_type):
                continue
            score = iou(a.box, b.box)
            if score > best_iou:
                best_iou, best_j = score, j
        if best_iou >= iou_thr:
            matched.add(best_j)
            result.preexisting.append(a)
        else:
            result.new.append(a)
    result.resolved = [b for j, b in enumerate(before) if j not in matched]
    return result


def _detections_from_image(model: Any, image: str | Path, conf: float) -> list[Detection]:
    result = model.predict(str(image), conf=conf, verbose=False)[0]
    if result.boxes is None:
        return []
    names = result.names
    height, width = result.orig_shape
    dets: list[Detection] = []
    for i in range(len(result.boxes)):
        x1, y1, x2, y2 = (float(v) for v in result.boxes.xyxy[i])
        box = (x1 / width, y1 / height, x2 / width, y2 / height)
        dets.append(Detection(names[int(result.boxes.cls[i])], box, float(result.boxes.conf[i])))
    return dets


def diff_images(
    before: str | Path,
    after: str | Path,
    model_path: Path = DEFAULT_MODEL,
    conf: float = 0.25,
    iou_thr: float = 0.3,
) -> DiffResult:
    try:
        from ultralytics import YOLO
    except ImportError as exc:  # pragma: no cover - optional extra
        raise SystemExit("ultralytics is not installed. Run: make install-all") from exc

    model = YOLO(str(model_path))
    before_dets = _detections_from_image(model, before, conf)
    after_dets = _detections_from_image(model, after, conf)
    return diff_detections(before_dets, after_dets, iou_thr)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Flag NEW car damage between before/after photos.")
    p.add_argument("--before", required=True)
    p.add_argument("--after", required=True)
    p.add_argument("--model", default=str(DEFAULT_MODEL))
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.3)
    args = p.parse_args(argv)

    r = diff_images(args.before, args.after, Path(args.model), args.conf, args.iou)
    print(
        f"pre-existing: {len(r.preexisting)} | resolved/gone: {len(r.resolved)} | NEW: {len(r.new)}"
    )
    if r.new:
        print("\nNEW damage (attributable to this rental):")
        for d in r.new:
            cx, cy = (d.box[0] + d.box[2]) / 2, (d.box[1] + d.box[3]) / 2
            print(f"  - {d.damage_type:14} conf={d.confidence:.2f}  center=({cx:.2f}, {cy:.2f})")
    else:
        print("\nNo new damage detected.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
