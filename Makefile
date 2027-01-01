# Convenience wrapper for CI and Unix contributors.
#
# The canonical interface is the `flywheel` CLI, because this project is
# developed on Windows where `make` is not installed. Every target here just
# forwards. If you are on Windows, use the python commands directly -- they are
# shown in the README.

PY ?= python
VENV_PY := .venv/bin/python

.PHONY: help install test lint types check selftest scenarios eval-dev eval-full eval-holdout report gate clean

help:
	@echo "install      create .venv (py3.11) and install with dev extras"
	@echo "check        lint + types + tests + gate  (free, no API key)"
	@echo "selftest     run the whole pipeline offline with scripted models"
	@echo "scenarios    render the scenario suite to YAML and show its shape"
	@echo "eval-dev     small live sweep for the inner loop (~\$$10)"
	@echo "eval-full    full live sweep (~\$$150 -- read the cost section first)"
	@echo "eval-holdout held-out split; run ONCE, at the very end"
	@echo "report       regenerate the chart and markdown report"
	@echo "gate         the CI regression gate on its own"

install:
	$(PY) -m venv .venv
	$(VENV_PY) -m pip install --upgrade pip
	$(VENV_PY) -m pip install -e ".[dev]"

lint:
	$(VENV_PY) -m ruff check src tests

types:
	$(VENV_PY) -m mypy

test:
	$(VENV_PY) -m pytest -m "not llm"

gate:
	$(VENV_PY) -m pytest tests/test_regression.py -q

check: lint types test gate
	@echo "All free checks passed. No tokens spent."

selftest:
	$(VENV_PY) -m flywheel.cli selftest --limit 15

scenarios:
	$(VENV_PY) -m flywheel.cli scenarios build
	$(VENV_PY) -m flywheel.cli scenarios list

# --- Live runs: these spend money -------------------------------------------

eval-dev:
	LLM_CACHE_ENABLED=false $(VENV_PY) -m flywheel.cli eval \
		--split tune --limit 20 --trials 3 --label dev --iteration 1

eval-full:
	LLM_CACHE_ENABLED=false $(VENV_PY) -m flywheel.cli eval \
		--split tune --trials 6 --label full --iteration 1

eval-holdout:
	LLM_CACHE_ENABLED=false $(VENV_PY) -m flywheel.cli eval \
		--split holdout --trials 6 --label holdout --iteration 99

report:
	$(VENV_PY) -m flywheel.cli report --split tune

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
