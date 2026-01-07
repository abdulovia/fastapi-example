"""Convert CarDD COCO annotations to YOLO-seg format (epic E1 / T1.3).

- Preserves CarDD's official train/val/test splits (so metrics stay comparable
  to the paper's benchmarks); the actual ratios are logged.
- Each COCO polygon becomes a YOLO-seg line: "<cls> x1 y1 x2 y2 ..." normalized
  to [0, 1] by image width/height.
- Images are symlinked (not copied) into the YOLO layout to save disk.
- Emits an Ultralytics ``data.yaml``.

Run: python -m autoinspect.data.convert
"""

from __future__ import annotations

import json

import yaml

from autoinspect.config import settings

RAW_DIR = settings.data_dir / "raw" / "kaggle_cardd_coco"
OUT_DIR = settings.data_dir / "processed" / "cardd_yolo"
SPLITS = ("train", "val", "test")


def _norm_polygon(poly: list[float], w: int, h: int) -> list[str]:
    coords: list[str] = []
    for i in range(0, len(poly) - 1, 2):
        x = min(max(poly[i] / w, 0.0), 1.0)
        y = min(max(poly[i + 1] / h, 0.0), 1.0)
        coords.append(f"{x:.6f}")
        coords.append(f"{y:.6f}")
    return coords


def convert_split(split: str, cat2cls: dict[int, int]) -> dict[str, int]:
    with open(RAW_DIR / f"{split}.json", encoding="utf-8") as f:
        coco = json.load(f)
    images = {im["id"]: im for im in coco["images"]}

    label_lines: dict[int, list[str]] = {}
    skipped = 0
    for ann in coco["annotations"]:
        seg = ann.get("segmentation")
        if not isinstance(seg, list) or not seg:
            skipped += 1
            continue
        im = images[ann["image_id"]]
        cls = cat2cls[ann["category_id"]]
        lines = label_lines.setdefault(ann["image_id"], [])
        for poly in seg:
            if not isinstance(poly, list) or len(poly) < 6:
                skipped += 1
                continue
            coords = _norm_polygon(poly, im["width"], im["height"])
            lines.append(f"{cls} " + " ".join(coords))

    img_dir = OUT_DIR / "images" / split
    lbl_dir = OUT_DIR / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    n_img = n_labeled = 0
    for im in images.values():
        name = im["file_name"].split("/")[-1]
        src = (RAW_DIR / split / name).resolve()
        link = img_dir / name
        if not link.exists() and src.exists():
            link.symlink_to(src)
        n_img += 1
        lines = label_lines.get(im["id"], [])
        text = "\n".join(lines) + ("\n" if lines else "")
        (lbl_dir / f"{src.stem}.txt").write_text(text, encoding="utf-8")
        if lines:
            n_labeled += 1
    return {"images": n_img, "labeled": n_labeled, "skipped": skipped}


def main() -> None:
    with open(RAW_DIR / "train.json", encoding="utf-8") as f:
        cats = sorted(json.load(f)["categories"], key=lambda c: c["id"])
    cat2cls = {c["id"]: i for i, c in enumerate(cats)}
    names = [c["name"] for c in cats]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stats = {split: convert_split(split, cat2cls) for split in SPLITS}
    total = sum(s["images"] for s in stats.values())
    for split in SPLITS:
        s = stats[split]
        pct = 100 * s["images"] / total if total else 0.0
        print(
            f"[{split}] images={s['images']} ({pct:.1f}%) labeled={s['labeled']} skipped={s['skipped']}"
        )

    data_yaml = {
        "path": str(OUT_DIR.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": dict(enumerate(names)),
    }
    yaml_path = OUT_DIR / "data.yaml"
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data_yaml, f, sort_keys=False, allow_unicode=True)
    print(f"Wrote {yaml_path}")
    print(f"classes: {names}")


if __name__ == "__main__":
    main()
