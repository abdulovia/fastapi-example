"""Dataset acquisition for AutoInspect AI (epic E1 / T1.1).

Downloads a configured dataset source (Kaggle / Roboflow), or documents the
manual step for the license-gated official CarDD dataset. Sources and the
target taxonomy live in ``configs/data.yaml``.

Usage:
    python -m autoinspect.data.download --list
    python -m autoinspect.data.download --source kaggle_cardd_yolo
    python -m autoinspect.data.download --source roboflow_cardd   # uses Roboflow credits

Credentials (never committed):
    Kaggle    ~/.kaggle/kaggle.json  (chmod 600)   or   env KAGGLE_USERNAME / KAGGLE_KEY
    Roboflow  env ROBOFLOW_API_KEY

Downloads are idempotent: a populated destination is skipped unless --force is
given (this protects limited Roboflow monthly credits).
"""

from __future__ import annotations

import argparse
import os
import sys
import zipfile
from pathlib import Path
from typing import Any

import yaml

from autoinspect.config import settings

DATA_CONFIG = settings.configs_dir / "data.yaml"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_config() -> dict[str, Any]:
    with open(DATA_CONFIG, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _resolve(path_str: str) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else settings.project_root / p


def _is_populated(directory: Path) -> bool:
    return directory.exists() and any(directory.iterdir())


def inventory(root: Path) -> str:
    """A one-line count of images / YOLO labels / COCO jsons under ``root``."""
    images = labels_txt = labels_json = 0
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        ext = p.suffix.lower()
        if ext in IMAGE_EXTS:
            images += 1
        elif ext == ".txt":
            labels_txt += 1
        elif ext == ".json":
            labels_json += 1
    return f"images={images}, yolo_txt={labels_txt}, coco_json={labels_json}"


def download_kaggle(slug: str, dest: Path, force: bool) -> None:
    if _is_populated(dest) and not force:
        print(f"[skip] {dest} already populated (use --force to redownload)")
        return
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError as exc:  # pragma: no cover - depends on optional extra
        raise SystemExit("kaggle is not installed. Run: make install-data") from exc

    dest.mkdir(parents=True, exist_ok=True)
    api = KaggleApi()
    api.authenticate()  # ~/.kaggle/kaggle.json or KAGGLE_USERNAME / KAGGLE_KEY
    print(f"[kaggle] downloading {slug} -> {dest}")
    api.dataset_download_files(slug, path=str(dest), unzip=True, quiet=False)
    print(f"[kaggle] done. {inventory(dest)}")


def download_roboflow(cfg: dict[str, Any], dest: Path, force: bool) -> None:
    if _is_populated(dest) and not force:
        print(f"[skip] {dest} already populated (use --force to redownload)")
        return
    api_key = os.environ.get("ROBOFLOW_API_KEY")
    if not api_key:
        raise SystemExit("Set ROBOFLOW_API_KEY (Roboflow downloads consume monthly credits).")
    try:
        from roboflow import Roboflow
    except ImportError as exc:  # pragma: no cover - depends on optional extra
        raise SystemExit("roboflow is not installed. Run: make install-data") from exc

    dest.mkdir(parents=True, exist_ok=True)
    print(f"[roboflow] {cfg['workspace']}/{cfg['project']} v{cfg['version']} -> {dest}")
    rf = Roboflow(api_key=api_key)
    project = rf.workspace(cfg["workspace"]).project(cfg["project"])
    project.version(int(cfg["version"])).download(
        cfg.get("export_format", "yolov8"), location=str(dest)
    )
    print(f"[roboflow] done. {inventory(dest)}")


def handle_manual(cfg: dict[str, Any]) -> None:
    note = str(cfg.get("note", "")).strip()
    print(f"[manual] {note}")
    archive = _resolve(cfg["archive"]) if cfg.get("archive") else None
    if archive and archive.exists():
        target = archive.with_suffix("")
        print(f"[manual] found archive {archive}; extracting -> {target}")
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(target)
        print(f"[manual] done. {inventory(target)}")
    elif archive:
        print(f"[manual] archive not present at {archive} yet — place it there and re-run.")


def main(argv: list[str] | None = None) -> int:
    cfg = load_config()
    sources: dict[str, Any] = cfg.get("sources", {})

    parser = argparse.ArgumentParser(description="Acquire a configured dataset source.")
    parser.add_argument("--source", help="source key from configs/data.yaml")
    parser.add_argument("--list", action="store_true", help="list available source keys")
    parser.add_argument("--force", action="store_true", help="redownload even if present")
    args = parser.parse_args(argv)

    if args.list or not args.source:
        print("Available sources (configs/data.yaml):")
        for key, sc in sources.items():
            kind = str(sc.get("kind"))
            fmt = str(sc.get("format", "?"))
            print(f"  {key:24} kind={kind:8} format={fmt}")
        if not args.source:
            print("\nPick one:  python -m autoinspect.data.download --source <key>")
        return 0

    if args.source not in sources:
        print(f"Unknown source '{args.source}'. Use --list.", file=sys.stderr)
        return 2

    sc = sources[args.source]
    kind = sc.get("kind")
    if kind == "kaggle":
        download_kaggle(sc["slug"], _resolve(sc["dest"]), args.force)
    elif kind == "roboflow":
        download_roboflow(sc, _resolve(sc["dest"]), args.force)
    elif kind == "manual":
        handle_manual(sc)
    else:
        print(f"Unknown kind '{kind}' for source '{args.source}'.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
