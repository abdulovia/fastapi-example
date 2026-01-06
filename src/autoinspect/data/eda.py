"""Exploratory data analysis of the CarDD COCO dataset (epic E1 / T1.2).

Parses the train/val/test COCO annotation files and reports class balance,
object sizes (small-object prevalence) and annotation density, saving plots and
a markdown summary under reports/eda/.

Run: python -m autoinspect.data.eda
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from autoinspect.config import settings

matplotlib.use("Agg")

COCO_DIR = settings.data_dir / "raw" / "kaggle_cardd_coco"
SPLITS = ("train", "val", "test")
OUT_DIR = settings.reports_dir / "eda"

# COCO object-size thresholds (area in pixels^2).
SMALL = 32**2
LARGE = 96**2


def load_split(split: str) -> dict:
    with open(COCO_DIR / f"{split}.json", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cats = {c["id"]: c["name"] for c in load_split("train")["categories"]}
    class_names = [cats[i] for i in sorted(cats)]

    per_split_class: dict[str, Counter] = {}
    rel_areas: dict[str, list[float]] = defaultdict(list)
    size_buckets: Counter = Counter()
    anns_per_img_all: list[int] = []
    totals: dict[str, tuple[int, int]] = {}

    for split in SPLITS:
        d = load_split(split)
        imgs = {im["id"]: im for im in d["images"]}
        anns = d["annotations"]
        per_split_class[split] = Counter(cats[a["category_id"]] for a in anns)
        totals[split] = (len(imgs), len(anns))
        anns_per_img_all.extend(Counter(a["image_id"] for a in anns).values())
        for a in anns:
            im = imgs[a["image_id"]]
            img_area = im["width"] * im["height"]
            bbox_area = a["bbox"][2] * a["bbox"][3]
            rel_areas[cats[a["category_id"]]].append(bbox_area / img_area if img_area else 0.0)
            area = a.get("area", bbox_area)
            bucket = "small" if area < SMALL else ("large" if area > LARGE else "medium")
            size_buckets[bucket] += 1

    lines = [
        "# CarDD EDA summary (T1.2)",
        "",
        "## Split sizes",
        "",
        "| split | images | annotations |",
        "|---|---|---|",
    ]
    for s in SPLITS:
        lines.append(f"| {s} | {totals[s][0]} | {totals[s][1]} |")

    lines += [
        "",
        "## Annotations per class",
        "",
        "| class | train | val | test | total |",
        "|---|---|---|---|---|",
    ]
    grand: Counter = Counter()
    for name in class_names:
        row = [per_split_class[s].get(name, 0) for s in SPLITS]
        grand[name] = sum(row)
        lines.append(f"| {name} | {row[0]} | {row[1]} | {row[2]} | {grand[name]} |")
    most, least = grand.most_common(1)[0], min(grand.items(), key=lambda kv: kv[1])
    lines.append(
        f"\n- **Class imbalance:** {most[1]}/{least[1]} = {most[1] / least[1]:.1f}x "
        f"(most: {most[0]}; least: {least[0]})."
    )

    total_obj = sum(size_buckets.values())
    lines += ["", "## Object size (COCO area buckets)", ""]
    for b in ("small", "medium", "large"):
        lines.append(f"- {b}: {size_buckets[b]} ({100 * size_buckets[b] / total_obj:.1f}%)")

    api = np.array(anns_per_img_all)
    lines += [
        "",
        "## Annotations per image",
        "",
        f"- mean={api.mean():.2f}, median={np.median(api):.0f}, max={api.max()}",
    ]

    summary = "\n".join(lines) + "\n"
    (OUT_DIR / "summary.md").write_text(summary, encoding="utf-8")
    print(summary)

    # Plot 1: class distribution stacked by split.
    fig, ax = plt.subplots(figsize=(9, 5))
    bottom = np.zeros(len(class_names))
    for s in SPLITS:
        vals = np.array([per_split_class[s].get(n, 0) for n in class_names], dtype=float)
        ax.bar(class_names, vals, bottom=bottom, label=s)
        bottom += vals
    ax.set_title("CarDD annotations per class (stacked by split)")
    ax.set_ylabel("annotations")
    ax.legend()
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "class_distribution.png", dpi=120)
    plt.close(fig)

    # Plot 2: relative damage size per class (bbox area as % of image).
    fig, ax = plt.subplots(figsize=(9, 5))
    data = [np.array(rel_areas[n]) * 100 for n in class_names]
    ax.boxplot(data, tick_labels=class_names, showfliers=False)
    ax.set_yscale("log")
    ax.set_title("Relative damage size per class (bbox area as % of image)")
    ax.set_ylabel("% of image area (log)")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "object_sizes.png", dpi=120)
    plt.close(fig)

    # Plot 3: annotations per image.
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(api, bins=range(1, int(api.max()) + 2), align="left", color="#1B45E8")
    ax.set_title("Annotations per image")
    ax.set_xlabel("annotations in image")
    ax.set_ylabel("images")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "anns_per_image.png", dpi=120)
    plt.close(fig)

    print(f"Saved plots + summary.md to {OUT_DIR}")


if __name__ == "__main__":
    main()
