# Fashion Classifier

An end-to-end machine learning and deep learning project that classifies clothing items
(T-shirt, trouser, pullover, dress, coat, sandal, shirt, sneaker, bag, ankle boot) using a
convolutional neural network built in PyTorch. The trained model is served through a
FastAPI application, tested with Postman, and delivered through a CI/CD pipeline.

## Project structure

```
fashion-classifier/
├── configs/                  # All tunable settings (YAML). No magic numbers in code.
│   └── config.yaml
├── src/fashion_classifier/   # Installable Python package (src layout)
│   ├── config.py             # Config loading and path resolution
│   ├── analysis/             # Exploratory data analysis (pandas + matplotlib)
│   │   └── eda.py
│   ├── data/                 # Data layer: download, splits, transforms, preprocessing
│   │   ├── loader.py
│   │   └── preprocessing.py
│   ├── models/               # Model architecture
│   │   └── cnn.py
│   ├── training/             # Training loop and end-to-end pipeline
│   │   ├── trainer.py
│   │   └── pipeline.py
│   ├── evaluation/           # Metrics, predictions, confusion matrix
│   │   └── evaluate.py
│   ├── services/             # Business logic used by the API (inference, reports)
│   │   ├── predictor.py
│   │   └── metrics_service.py
│   ├── api/                  # HTTP layer only: routes, schemas, app factory
│   │   ├── main.py
│   │   ├── routes.py
│   │   └── schemas.py
│   └── utils/                # Logging, seeding, environment guard
├── tests/                    # Unit and API tests (pytest)
├── scripts/                  # Command-line entry points
│   └── train.py
├── postman/                  # Postman collection and environment for API testing
├── docs/
│   ├── SDLC.md               # How the project moves from requirements to release
│   └── PERFORMANCE.md        # Techniques used to improve model performance
├── artifacts/                # Generated: model checkpoints and reports (git-ignored)
├── data/                     # Generated: raw and processed datasets (git-ignored)
├── .github/workflows/ci.yml  # CI/CD pipeline
├── Dockerfile
├── Makefile
├── pyproject.toml
├── requirements.txt
└── requirements-dev.txt
```

## Requirements mapping

| Requirement | Where it lives |
|---|---|
| Standard folder structure with separate folders per activity | `src/fashion_classifier/*` (one package per concern) |
| Services, data layer, main code, model, evals, training, testing, API layer | `services/`, `data/`, `models/`, `evaluation/`, `training/`, `tests/`, `api/` |
| Standard Python structure | `src` layout, `pyproject.toml`, `ruff` lint, `pytest`, type hints |
| Always run in a virtual environment | `make venv`, and `utils/env.py` refuses to run training outside a venv |
| Serve the model through an API with endpoints per task | `api/routes.py` (health, classes, model info, metrics, predict, batch predict) |
| Test with Postman | `postman/fashion_classifier.postman_collection.json` |
| Improve model performance | `docs/PERFORMANCE.md`, plus the augmentation, regularization and scheduling already in `training/` |
| ML pipeline | `training/pipeline.py`: data, EDA, train, evaluate, report |
| Matplotlib and Pandas | `analysis/eda.py`, `evaluation/evaluate.py`, `training/pipeline.py` |
| SDLC | `docs/SDLC.md` |
| CI/CD | `.github/workflows/ci.yml`, `Dockerfile` |

## Quick start

Requires Python 3.10 or newer.

```bash
# 1. Create and activate a virtual environment, then install dependencies
make venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
make install

# 2. Run the tests and linter
make lint
make test

# 3. Train the model. This downloads Fashion-MNIST into data/raw on first run.
make train
# Outputs: artifacts/models/best_model.pt and artifacts/reports/*
# (metrics.json, class_distribution.png, sample_grid.png, training_curves.png, confusion_matrix.png)

# 4. Serve the API
make serve
# Interactive docs: http://localhost:8000/docs
```

On CPU-only machines, install the CPU build of PyTorch before `make install` to save download time:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## API endpoints

All routes are prefixed with `/api/v1`.

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Liveness check and whether a model is loaded |
| GET | `/classes` | List of class names |
| GET | `/model/info` | Architecture, parameter count, validation accuracy |
| GET | `/metrics` | Latest test-set evaluation report |
| POST | `/predict?top_k=3` | Classify one image (multipart field `file`) |
| POST | `/predict/batch?top_k=3` | Classify up to 16 images (multipart field `files`) |

## Testing with Postman

1. Start the API with `make serve`.
2. In Postman, choose **Import** and select `postman/fashion_classifier.postman_collection.json`.
3. Optionally import `postman/fashion_local.postman_environment.json` and select it.
4. Run the collection with the Collection Runner. The requests include test scripts that assert status codes and response shape.
5. For the predict requests, choose any clothing photo for the `file` field.

To run the same collection from the terminal in CI, use Newman: `npx newman run postman/fashion_classifier.postman_collection.json -e postman/fashion_local.postman_environment.json`.

## Docker

```bash
docker build -t fashion-classifier .
docker run -p 8000:8000 -v "$(pwd)/artifacts:/app/artifacts" fashion-classifier
```

The model checkpoint is mounted from `artifacts/`, so the image does not need to contain training outputs.

## Configuration

All settings are in `configs/config.yaml`: data split, batch size, model dropout, learning rate, epochs, early-stopping patience, mixed precision, and paths. Change behaviour there rather than in code.

## Viewing results

After training finishes, print the metrics tables and open the charts:

```bash
make results            # macOS / Linux
python scripts/show_results.py   # Windows, or any OS
```

This prints the summary, the per-class precision/recall/F1 table, and the training history, then displays the confusion matrix, training curves, and class distribution charts. The same files are saved in `artifacts/reports/`.
