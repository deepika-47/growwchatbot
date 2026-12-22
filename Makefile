# Prefer the project venv when present; fall back to the active interpreter.
PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,$(if $(wildcard .venv/Scripts/python.exe),.venv/Scripts/python.exe,python))

.PHONY: install lint format typecheck test corpus serve eval

install:
	$(PYTHON) -m pip install -r requirements.txt -r requirements-dev.txt

lint:
	$(PYTHON) -m ruff check src tests
	$(PYTHON) -m ruff format --check src tests

format:
	$(PYTHON) -m ruff format src tests

typecheck:
	$(PYTHON) -m mypy --strict src/rag src/config.py

test:
	$(PYTHON) -m pytest -q

corpus:
	$(PYTHON) -m src.ingest.build

serve:
	$(PYTHON) -m uvicorn src.api.main:app --reload --port 8000

eval:
	$(PYTHON) -m eval.run_eval --golden eval/golden_set.json
