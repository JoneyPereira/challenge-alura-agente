PYTHON ?= python

.PHONY: install install-dev lint format test check ingest evaluate models run docker-build

install:
	$(PYTHON) -m pip install -r requirements.txt

install-dev:
	$(PYTHON) -m pip install -r requirements-dev.txt

lint:
	$(PYTHON) -m ruff check src tests
	$(PYTHON) -m ruff format --check src tests

format:
	$(PYTHON) -m ruff format src tests
	$(PYTHON) -m ruff check --fix src tests

test:
	$(PYTHON) -m pytest --cov=src --cov-report=term-missing

check: lint test

ingest:
	$(PYTHON) -m src.ingest

evaluate:
	$(PYTHON) -m src.evaluate

models:
	$(PYTHON) -m src.check_models

run:
	$(PYTHON) -m uvicorn src.main:app --reload

docker-build:
	docker build --platform linux/arm64 -t assistente-rag-split-payment:local .
