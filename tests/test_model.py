import torch

from fashion_classifier.models.cnn import build_model, count_parameters


def test_output_shape_matches_number_of_classes():
    model = build_model(num_classes=10, dropout=0.3).eval()
    logits = model(torch.randn(4, 1, 28, 28))
    assert logits.shape == (4, 10)


def test_model_has_trainable_parameters():
    assert count_parameters(build_model()) > 0
