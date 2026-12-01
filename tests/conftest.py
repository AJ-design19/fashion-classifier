"""Shared fixtures. Tests never download data or require a trained model."""

from io import BytesIO

import pytest
import torch
from PIL import Image

from fashion_classifier.data.loader import CLASS_NAMES
from fashion_classifier.models.cnn import build_model


@pytest.fixture
def checkpoint_path(tmp_path):
    """Write an untrained checkpoint in the same format the training pipeline produces."""
    model = build_model(num_classes=10, dropout=0.3)
    path = tmp_path / "best_model.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_config": {"name": "fashion_cnn", "num_classes": 10, "dropout": 0.3},
            "class_names": CLASS_NAMES,
            "best_val_acc": 0.9,
            "epoch": 1,
        },
        path,
    )
    return path


@pytest.fixture
def sample_png_bytes() -> bytes:
    buf = BytesIO()
    Image.new("RGB", (120, 160), color=(240, 240, 240)).save(buf, format="PNG")
    return buf.getvalue()
