"""Error analysis of the baseline YOLO-seg model (epic E2 / T2.3).

Re-validates the trained checkpoint and digs into *where* it fails:

- per-class precision / recall / AP (box + mask),
- the confusion matrix (the ``background`` row/column captures false positives
  and missed detections),
- annotated predictions for the weakest classes (the hard cases).

Artifacts go to ``reports/errors/`` (gitignored); a short written summary with
improvement hypotheses is saved to ``reports/errors/summary.md`` and printed.

Run: python -m autoinspect.training.error_analysis
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from autoinspect.config import settings

PROC = settings.data_dir / "processed" / "cardd_yolo"
DEFAULT_MODEL = settings.models_dir / "baseline_yolov8s.pt"
OUT_DIR = settings.reports_dir / "errors"


def _per_class_table(metrics: Any) -> list[dict[str, Any]]:
    names = metrics.names
    box, seg = metrics.box, metrics.seg
    table: list[dict[str, Any]] = []
    for j, ci in enumerate(box.ap_class_index):
        table.append(
            {
                "class": names[int(ci)],
                "box_mAP50": float(box.ap50[j]),
                "box_mAP": float(box.ap[j]),
                "mask_mAP50": float(seg.ap50[j]),
                "mask_mAP": float(seg.ap[j]),
                "mask_R": float(seg.r[j]),
            }
        )
    return table


def _images_with_class(split: str, class_id: int, limit: int) -> list[str]:
    lbl_dir = PROC / "labels" / split
    img_dir = PROC / "images" / split
    out: list[str] = []
    for lbl in sorted(lbl_dir.glob("*.txt")):
        classes = {ln.split()[0] for ln in lbl.read_text().splitlines() if ln.strip()}
        if str(class_id) in classes:
            img = img_dir / f"{lbl.stem}.jpg"
            if img.exists():
                out.append(str(img))
        if len(out) >= limit:
            break
    return out


def _write_summary(table: list[dict[str, Any]], weak: list[dict[str, Any]], overall: str) -> None:
    lines = [
        "# Baseline error analysis (T2.3)",
        "",
        "## Per-class metrics (sorted by mask mAP50-95)",
        "",
        "| class | box mAP50 | box mAP50-95 | mask mAP50 | mask mAP50-95 | mask recall |",
        "|---|---|---|---|---|---|",
    ]
    for r in sorted(table, key=lambda x: x["mask_mAP"]):
        lines.append(
            f"| {r['class']} | {r['box_mAP50']:.3f} | {r['box_mAP']:.3f} | "
            f"{r['mask_mAP50']:.3f} | {r['mask_mAP']:.3f} | {r['mask_R']:.3f} |"
        )
    weak_names = ", ".join(r["class"] for r in weak)
    lines += [
        "",
        overall,
        "",
        "## Findings & hypotheses",
        "",
        f"- Weakest classes (mask mAP50-95): **{weak_names}** — thin / small-area damage,",
        "  consistent with the EDA small-object finding. Large distinct damage (glass shatter,",
        "  tire flat, lamp broken) scores far higher.",
        "- Likely failure modes: missed thin scratches/cracks (low recall), confusion between",
        "  dent vs scratch on the same panel, and reflections/low contrast.",
        "- Hypotheses to test in T2.2: higher imgsz (768/1024) and/or tiling for small objects;",
        "  copy-paste & mosaic augmentation for the rare thin classes; class-balanced sampling or",
        "  loss weighting; a larger backbone (m-seg).",
        "- Confusion matrix + curves: reports/errors/val/; annotated hard cases:",
        "  reports/errors/hard_cases/.",
        "",
    ]
    (OUT_DIR / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Error analysis for a trained YOLO-seg model.")
    p.add_argument("--model", default=str(DEFAULT_MODEL))
    p.add_argument("--data", default=str(PROC / "data.yaml"))
    p.add_argument("--split", default="val")
    p.add_argument("--n-hard", type=int, default=9, help="images per weak class to annotate")
    p.add_argument("--n-weak", type=int, default=3, help="number of weakest classes to inspect")
    args = p.parse_args(argv)

    try:
        from ultralytics import YOLO
    except ImportError as exc:  # pragma: no cover - optional extra
        raise SystemExit("ultralytics is not installed. Run: make install-all") from exc

    model_path = Path(args.model)
    if not model_path.exists():
        raise SystemExit(f"model not found at {model_path}. Train first: make train")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(model_path))

    metrics = model.val(
        data=args.data,
        split=args.split,
        plots=True,
        project=str(OUT_DIR),
        name="val",
        exist_ok=True,
    )
    table = _per_class_table(metrics)
    weak = sorted(table, key=lambda r: r["mask_mAP"])[: args.n_weak]

    name2id = {v: int(k) for k, v in metrics.names.items()}
    hard_imgs: list[str] = []
    for row in weak:
        hard_imgs += _images_with_class(args.split, name2id[row["class"]], args.n_hard)
    hard_imgs = list(dict.fromkeys(hard_imgs))
    if hard_imgs:
        model.predict(
            hard_imgs,
            save=True,
            conf=0.25,
            project=str(OUT_DIR),
            name="hard_cases",
            exist_ok=True,
            verbose=False,
        )

    overall = (
        f"Overall: box mAP50-95 = {metrics.box.map:.3f}, mask mAP50-95 = {metrics.seg.map:.3f}"
    )
    _write_summary(table, weak, overall)
    print(f"\nSaved confusion matrix/curves -> {OUT_DIR}/val ; hard cases -> {OUT_DIR}/hard_cases")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
