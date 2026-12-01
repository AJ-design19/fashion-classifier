PYTHON ?= python3
VENV := .venv
BIN := $(VENV)/bin

.PHONY: results venv install lint format test train serve docker-build clean

venv:
	$(PYTHON) -m venv $(VENV)
	@echo "Activate with: source $(VENV)/bin/activate (Windows: $(VENV)\\Scripts\\activate)"

install: venv
	$(BIN)/python -m pip install --upgrade pip
	$(BIN)/pip install -r requirements-dev.txt
	$(BIN)/pip install -e .

lint:
	$(BIN)/ruff check src tests scripts

format:
	$(BIN)/ruff format src tests scripts

test:
	$(BIN)/pytest -q

train:
	$(BIN)/python scripts/train.py

serve:
	$(BIN)/uvicorn fashion_classifier.api.main:create_app --factory --host 0.0.0.0 --port 8000 --reload

docker-build:
	docker build -t fashion-classifier:latest .

clean:
	rm -rf .pytest_cache .ruff_cache build dist *.egg-info

results:
	$(BIN)/python scripts/show_results.py
