from fashion_classifier.data.loader import CLASS_NAMES
from fashion_classifier.services.predictor import FashionPredictor


def test_predict_returns_ranked_top_k(checkpoint_path, sample_png_bytes):
    predictor = FashionPredictor.from_checkpoint(checkpoint_path)
    result = predictor.predict_bytes(sample_png_bytes, top_k=3)

    assert result["label"] in CLASS_NAMES
    assert len(result["top_k"]) == 3
    assert 0.0 <= result["confidence"] <= 1.0
    confidences = [item["confidence"] for item in result["top_k"]]
    assert confidences == sorted(confidences, reverse=True)


def test_predict_many_returns_one_result_per_image(checkpoint_path, sample_png_bytes):
    predictor = FashionPredictor.from_checkpoint(checkpoint_path)
    results = predictor.predict_many([sample_png_bytes, sample_png_bytes], top_k=2)
    assert len(results) == 2
    assert all(len(r["top_k"]) == 2 for r in results)
