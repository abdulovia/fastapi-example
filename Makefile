.DEFAULT_GOAL := help
SHELL := /bin/bash

VENV := .venv
PY := $(VENV)/bin/python
PIP := $(VENV)/bin/pip

.PHONY: help venv install install-all install-data data eda convert train error-analysis lint format test mlflow mlflow-smoke clean

help:  ## Show this help
	@grep -hE '^[a-zA-Z_-]+:.*## ' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*## "}; {printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}'

venv:  ## Create local virtualenv (.venv)
	test -d $(VENV) || python3 -m venv $(VENV)

install: venv  ## Install package + dev tools (editable)
	$(PIP) install -U pip
	$(PIP) install -e ".[dev]"

install-all: venv  ## Install everything (dev + train + service + monitoring + data)
	$(PIP) install -U pip
	$(PIP) install -e ".[all]"

install-data: venv  ## Install dataset-acquisition deps (kaggle, roboflow)
	$(PIP) install -e ".[data]"

data:  ## Download a dataset source: make data SRC=<source-key>
	$(PY) -m autoinspect.data.download --source $(SRC)

eda:  ## Run CarDD EDA -> reports/eda/
	$(PY) -m autoinspect.data.eda

convert:  ## Convert CarDD COCO -> YOLO-seg layout (data/processed/)
	$(PY) -m autoinspect.data.convert

train:  ## Train baseline YOLO-seg (override: make train ARGS="--epochs 100")
	$(PY) -m autoinspect.training.train $(ARGS)

error-analysis:  ## Analyze baseline errors -> reports/errors/
	$(PY) -m autoinspect.training.error_analysis $(ARGS)

lint:  ## Run ruff + black --check
	$(PY) -m ruff check src tests scripts
	$(PY) -m black --check src tests scripts

format:  ## Auto-fix with ruff + black
	$(PY) -m ruff check --fix src tests scripts
	$(PY) -m black src tests scripts

test:  ## Run pytest
	$(PY) -m pytest

mlflow:  ## Launch MLflow UI at http://127.0.0.1:5000
	$(PY) -m mlflow ui --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts --host 127.0.0.1 --port 5000

mlflow-smoke:  ## Log a smoke-test run to MLflow
	$(PY) scripts/mlflow_smoke.py

clean:  ## Remove caches and build artifacts
	rm -rf build dist *.egg-info .pytest_cache .ruff_cache
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
