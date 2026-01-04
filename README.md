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

> **GPU note:** the dev machine has an NVIDIA RTX 5050 (Blackwell, sm_120). When installing the
> `train` extra, a CUDA 12.8+ PyTorch build is required (handled in epic E2).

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
| E0 | Project skeleton & tooling (repo, lint/test, MLflow) | 🟡 in progress |
| E1 | Data: CarDD / fallback, EDA, YOLO-seg format, splits | ⬜ |
| E2 | Baseline YOLO-seg, experiments, error analysis | ⬜ |
| E3 | Severity, before/after anti-fraud, (stretch) panel | ⬜ |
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
