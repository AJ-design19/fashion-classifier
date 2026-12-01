"""Inference-time preprocessing for uploaded images."""

from __future__ import annotations

import io

import torch
from PIL import Image, ImageOps, ImageStat, UnidentifiedImageError
from torchvision import transforms

from fashion_classifier.data.loader import MEAN, STD

IMAGE_SIZE = 28

_to_tensor = transforms.Compose([transforms.ToTensor(), transforms.Normalize((MEAN,), (STD,))])


def bytes_to_tensor(image_bytes: bytes) -> torch.Tensor:
    """Convert raw image bytes into a normalised tensor of shape (1, 1, 28, 28)."""
    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("L")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("Could not decode the image. Upload a PNG or JPEG file.") from exc

    # Fashion-MNIST items are light on a dark background. Photos are often the opposite,
    # so invert bright-background images to match the training distribution.
    if ImageStat.Stat(image).mean[0] > 127:
        image = ImageOps.invert(image)

    image = image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
    return _to_tensor(image).unsqueeze(0)
