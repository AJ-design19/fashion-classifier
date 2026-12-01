"""Application factory. Run with: uvicorn fashion_classifier.api.main:create_app --factory"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI

from fashion_classifier import __version__
from fashion_classifier.api.routes import router
from fashion_classifier.config import load_config, resolve_path
from fashion_classifier.services.predictor import FashionPredictor
from fashion_classifier.utils.log_utils import get_logger

logger = get_logger(__name__)


def create_app(
    model_path: str | Path | None = None,
    report_dir: str | Path | None = None,
) -> FastAPI:
    cfg = load_config()
    checkpoint = resolve_path(model_path or cfg["api"]["model_path"])
    reports = resolve_path(report_dir or cfg["evaluation"]["report_dir"])

    app = FastAPI(
        title="Fashion Classifier API",
        version=__version__,
        description="Classify clothing images into 10 categories using a CNN trained on Fashion-MNIST.",
    )
    app.state.report_dir = reports

    if checkpoint.exists():
        app.state.predictor = FashionPredictor.from_checkpoint(checkpoint)
        logger.info("Loaded model from %s", checkpoint)
    else:
        app.state.predictor = None
        logger.warning("No checkpoint at %s. Prediction endpoints return 503 until training runs.", checkpoint)

    app.include_router(router)
    return app
