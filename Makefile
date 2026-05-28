PY ?= python
PKG := fairderm_eval

.PHONY: help install dev lint type test smoke audit docker clean

help:
	@echo "install  - editable install (no deps)"
	@echo "dev      - install dev + baseline extras"
	@echo "lint     - ruff + black --check + isort --check"
	@echo "type     - mypy --strict on the package"
	@echo "test     - pytest"
	@echo "smoke    - end-to-end offline audit on the smoke config"
	@echo "audit    - synth -> elicit -> audit -> report on the offline surrogate"
	@echo "docker   - build the container image"
	@echo "clean    - remove caches and build artefacts"

install:
	$(PY) -m pip install -e . --no-deps

dev:
	$(PY) -m pip install -e ".[dev,baselines]"

lint:
	ruff check .
	black --check .
	isort --check-only .

type:
	$(PY) -m mypy --strict src/$(PKG)

test:
	$(PY) -m pytest

smoke:
	$(PY) -m pytest tests/test_training_smoke.py

audit:
	$(PY) -m $(PKG) synth --out runs/demo/manifest.csv --n 240 --seed 7
	$(PY) -m $(PKG) elicit --manifest runs/demo/manifest.csv --model offline --prompt p4 --out runs/demo/responses.jsonl --seed 7
	$(PY) -m $(PKG) audit --responses runs/demo/responses.jsonl --out runs/demo/audit.json
	$(PY) -m $(PKG) report --audit runs/demo/audit.json --out runs/demo/report.md

docker:
	docker build -t fairderm-eval .

clean:
	rm -rf build dist *.egg-info src/*.egg-info .pytest_cache .mypy_cache .ruff_cache runs
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
