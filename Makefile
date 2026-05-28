.PHONY: help venv install install-hf dev baseline convert generate test parity clean

PYTHON ?= python3.12
VENV   ?= .venv
PIP    := $(VENV)/bin/pip
PY     := $(VENV)/bin/python

help:
	@echo "Targets:"
	@echo "  venv         Create the virtualenv at $(VENV) with $(PYTHON)"
	@echo "  install      pip install -e ."
	@echo "  install-hf   pip install -e .[hf,dev]   (heavy: torch + transformers)"
	@echo "  baseline     Run Phase 0 baseline script against HF reference"
	@echo "  convert      Run weight converter (Phase 3, NYI)"
	@echo "  generate     Run a sample generation (Phase 5, NYI)"
	@echo "  test         pytest"
	@echo "  parity       pytest tests/test_parity.py"
	@echo "  clean        Remove venv, caches, build artifacts"

venv:
	$(PYTHON) -m venv $(VENV)
	$(PIP) install --upgrade pip wheel setuptools

install: venv
	$(PIP) install -e .

install-hf: venv
	$(PIP) install -e ".[hf,dev]"

baseline:
	$(PY) scripts/00_baseline_hf.py

convert:
	$(PY) scripts/02_convert_weights.py

generate:
	$(PY) scripts/04_generate.py

test:
	$(PY) -m pytest

parity:
	$(PY) -m pytest tests/test_parity.py -v

clean:
	rm -rf $(VENV) build dist *.egg-info src/*.egg-info
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type d -name .pytest_cache -exec rm -rf {} +
