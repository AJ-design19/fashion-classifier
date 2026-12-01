import pytest
import torch

from fashion_classifier.data.preprocessing import bytes_to_tensor


def test_image_becomes_normalised_28x28_tensor(sample_png_bytes):
    tensor = bytes_to_tensor(sample_png_bytes)
    assert tensor.shape == (1, 1, 28, 28)
    assert tensor.dtype == torch.float32


def test_invalid_bytes_raise_value_error():
    with pytest.raises(ValueError):
        bytes_to_tensor(b"not an image")
