# AutoInspect AI

> Automatic car-damage assessment from photos — a reproducible, **open** MVP for car-sharing & rental fleets.
>
> _project. Method grounded in the CarDD dataset/paper; the implementation, product logic,
> service and MLOps wrapper are original work._

AutoInspect AI looks at a photo of a car and returns a structured, business-ready result:

- **Type** of damage — scratch / dent / crack / glass shatter / broken lamp / flat tire (CarDD taxonomy)
- **Where** it is — an instance mask (stretch goal: the body panel, e.g. *front-left door*)
- **Severity** — low / medium / high → an indicative repair-cost range
- **Before / after** — flags *new* damage between two photos (anti-fraud — the killer feature for car-sharing)

## Why

Manual damage inspection in car-sharing / rental is slow (~1 h per car), subjective, and dispute-prone
("who scratched it — me or the previous driver?"). AutoInspect AI turns a few photos into an objective
assessment in seconds. The market is validated by Tractable, Ravin AI, UVeye, Inspektlabs and Monk
(and Platforma in Russia); the differentiator here is an **open, cheap, edge-deployable** MVP.

## Architecture

```
CarDD data ──► YOLO-seg ──► inference (type + mask + severity) ──► FastAPI ──► Gradio demo
                  │                                                   │
              MLflow (experiments)         Docker · GitHub Actions CI · Evidently monitoring
```

_(Diagram expanded in T6.1.)_

## Tech stack

Python 3.11+, PyTorch, **Ultralytics YOLO-seg** · FastAPI + Gradio · MLflow · Docker ·
GitHub Actions · Evidently · ruff + black + pytest.

## Quickstart (WSL / Linux)

```bash
make install        # create .venv and install the package + dev tools
make test           # run the test suite
make lint           # ruff + black --check
make mlflow-smoke   # log a smoke run to MLflow
make mlflow         # open the MLflow UI at http://127.0.0.1:5000
make help           # list all commands
```

Heavy ML / serving dependencies live in optional extras, kept out of the default install:

```bash
make install-all    # dev + train (torch, ultralytics) + service (fastapi, gradio) + monitoring
```

> **GPU note:** the dev machine has an NVIDIA RTX 5050 (Blackwell, sm_120), which needs a CUDA 12.8
> PyTorch build. Install torch from the cu128 index *before* the `train` extra:
>
> ```bash
> pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
> pip install -e ".[train]"
> ```

## Data & training pipeline

```bash
make data SRC=kaggle_cardd_coco   # download CarDD (COCO mirror) -> data/raw/
make eda                          # class balance / object sizes / density -> reports/eda/
make convert                      # COCO annotations -> YOLO-seg layout -> data/processed/
make train                        # fine-tune baseline YOLO-seg, log to MLflow
```

Training is configured in [`configs/train.yaml`](configs/train.yaml) (model, epochs, imgsz, batch,
seed, …) and overridable on the CLI, e.g. `make train ARGS="--epochs 100 --batch 8"`. Each run logs
hyperparameters, box/mask mAP (overall + per class), curves, sample predictions and the best
checkpoint to MLflow.

## Baseline results (E2)

YOLOv8s-seg fine-tuned for 50 epochs on CarDD (imgsz 640, batch 16, seed 42), evaluated on the
810-image val split and tracked in MLflow (experiment `cardd-seg`):

| metric | box | mask |
|---|---|---|
| mAP@50 | 0.751 | 0.735 |
| mAP@50–95 | 0.595 | 0.561 |

Per-class **mask** mAP@50–95 shows where the model is strong vs weak:

| class | mask mAP@50–95 |
|---|---|
| glass shatter | 0.953 |
| tire flat | 0.916 |
| lamp broken | 0.749 |
| dent | 0.296 |
| scratch | 0.287 |
| crack | 0.161 |

**Error analysis (T2.3):** large, distinct damage (glass shatter, flat tire, broken lamp) is
essentially solved; thin / small-area damage (scratch, crack, dent) is the bottleneck — matching the
EDA small-object finding. Improvement hypotheses (T2.2): higher input resolution / tiling,
copy-paste & mosaic augmentation for the rare thin classes, class-balanced sampling, and a larger
backbone. Reproduce with `make error-analysis` (writes to `reports/errors/`).

## Project layout

```
src/autoinspect/
  config.py     # paths + MLflow tracking URI (single source of truth)
  data/         # dataset download, EDA, conversion, splits (E1)
  training/     # YOLO-seg training, experiments (E2)
  inference/    # prediction module: photo -> structured result (E4)
  service/      # FastAPI API + Gradio demo (E4)
  monitoring/   # Evidently drift reports (E5)
configs/        # data.yaml, severity mapping, ...
scripts/        # one-off scripts (mlflow smoke, ...)
tests/          # pytest
notebooks/      # EDA notebooks
reports/        # generated EDA / error-analysis artifacts
.github/workflows/   # CI (ruff + black + pytest)
```

> Note: the plan refers to modules as `src/training/…`; they live under the importable package
> `src/autoinspect/training/…` so the codebase imports cleanly as `import autoinspect`.

## Roadmap (epics)

| Epic | What | Status |
|---|---|---|
| E0 | Project skeleton & tooling (repo, lint/test, MLflow) | ✅ done |
| E1 | Data: CarDD / fallback, EDA, YOLO-seg format, splits | ✅ done |
| E2 | Baseline YOLO-seg, experiments, error analysis | ✅ baseline + error analysis (tuning deferred) |
| E3 | Severity, before/after anti-fraud, (stretch) panel | ✅ severity + anti-fraud (panel = stretch) |
| E4 | Inference module, FastAPI, Gradio demo | ⬜ |
| E5 | Docker, CI, monitoring, reproducible pipeline | ⬜ |
| E6 | README, demo cases, PDF, deck, CV, letter | ⬜ |

## Attribution

Dataset & method baseline: **CarDD: A New Dataset for Vision-Based Car Damage Detection**
(Wang et al., *IEEE T-ITS* 2023) — https://cardd-ustc.github.io/ .
The implementation, product logic (severity, before/after anti-fraud), service and MLOps wrapper
are original.

## License

MIT — see [LICENSE](LICENSE).
