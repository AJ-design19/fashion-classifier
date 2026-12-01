# Software Development Life Cycle

This project follows an iterative SDLC. Each iteration produces a working, tested model and API, and each phase maps to concrete files in the repository.

## 1. Requirements

- Classify 28x28 grayscale clothing images into 10 categories (Fashion-MNIST).
- Expose predictions over HTTP so other services can call the model.
- Return a confidence score and top-k alternatives, not only a label.
- Reject non-image and oversized uploads.
- Report test accuracy and per-class metrics for every trained model.

Artifacts: this document, `README.md`.

## 2. Design

- Layered architecture: `api/` (HTTP only) -> `services/` (inference, reports) -> `models/` and `data/`.
- Configuration lives in `configs/config.yaml`, so behaviour changes do not require code changes.
- Model checkpoints store their own architecture config and class names, so the API can load them without the training code.

Artifacts: `src/fashion_classifier/` module layout, `configs/config.yaml`, the API contract in `api/schemas.py`.

## 3. Implementation

- Work in short branches (`feature/<name>`), merged to `develop` through pull requests.
- Use the virtual environment for all commands (`make venv`, `make install`).
- Follow the `ruff` lint rules and type hints.

Artifacts: source code, `pyproject.toml`, `Makefile`.

## 4. Testing

| Level | Tool | Location | What it checks |
|---|---|---|---|
| Unit | pytest | `tests/test_model.py`, `tests/test_preprocessing.py` | Shapes, preprocessing, invalid input |
| Service | pytest | `tests/test_predictor.py` | Ranking, batch behaviour |
| API | pytest + TestClient | `tests/test_api.py` | Status codes, validation, 503 when model missing |
| Contract / functional | Postman (Newman in CI if desired) | `postman/` | End-to-end requests against a running server |
| Model quality | Pipeline evaluation | `artifacts/reports/metrics.json` | Test accuracy and macro F1 |

Testing rules:
- Unit and API tests must not download data or need a GPU, so they run quickly in CI.
- A model change is accepted only if the pipeline's test metrics do not regress against the previous `metrics.json`.

## 5. Deployment

- `Dockerfile` builds a CPU image that runs the API with `uvicorn --factory`.
- The model checkpoint is mounted at runtime from `artifacts/`, so the image is independent of the trained weights and can be rebuilt without retraining.
- The health check hits `/api/v1/health`.

## 6. Maintenance

- Retrain on a schedule or when new data arrives (`make train`, or the manual `train` job in CI).
- Track model versions by keeping each run's `metrics.json` with its checkpoint.
- Watch request latency and error rates; the API logs model load and prediction failures.

## CI/CD pipeline

`.github/workflows/ci.yml`:

1. **On every push and pull request:** install dependencies in a virtual environment, run `ruff`, run `pytest`.
2. **After tests pass:** build the Docker image tagged with the commit SHA.
3. **On manual trigger with `run_training`:** train the model and upload `artifacts/` as a build artifact.

To extend to continuous delivery, push the tagged image to a registry on `main` and deploy it to your platform of choice, for example a container service. Store registry credentials as repository secrets, not in the repository.
