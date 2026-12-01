import pytest
from fastapi.testclient import TestClient

from fashion_classifier.api.main import create_app


@pytest.fixture
def client(checkpoint_path, tmp_path):
    app = create_app(model_path=checkpoint_path, report_dir=tmp_path)
    with TestClient(app) as test_client:
        yield test_client


def test_health_reports_model_loaded(client):
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_loaded": True}


def test_classes_endpoint(client):
    response = client.get("/api/v1/classes")
    assert response.status_code == 200
    assert len(response.json()["classes"]) == 10


def test_model_info_endpoint(client):
    body = client.get("/api/v1/model/info").json()
    assert body["num_classes"] == 10
    assert body["parameters"] > 0


def test_predict_single_image(client, sample_png_bytes):
    response = client.post(
        "/api/v1/predict",
        files={"file": ("shirt.png", sample_png_bytes, "image/png")},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["filename"] == "shirt.png"
    assert len(body["top_k"]) == 3


def test_predict_batch(client, sample_png_bytes):
    files = [
        ("files", ("a.png", sample_png_bytes, "image/png")),
        ("files", ("b.png", sample_png_bytes, "image/png")),
    ]
    response = client.post("/api/v1/predict/batch", files=files)
    assert response.status_code == 200
    assert response.json()["count"] == 2


def test_predict_rejects_non_image_content_type(client):
    response = client.post(
        "/api/v1/predict",
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert response.status_code == 415


def test_predict_rejects_corrupt_image(client):
    response = client.post(
        "/api/v1/predict",
        files={"file": ("bad.png", b"garbage", "image/png")},
    )
    assert response.status_code == 422


def test_metrics_returns_404_before_training(client):
    assert client.get("/api/v1/metrics").status_code == 404


def test_predict_returns_503_when_model_missing(tmp_path, sample_png_bytes):
    app = create_app(model_path=tmp_path / "missing.pt", report_dir=tmp_path)
    with TestClient(app) as test_client:
        response = test_client.post(
            "/api/v1/predict",
            files={"file": ("shirt.png", sample_png_bytes, "image/png")},
        )
        assert response.status_code == 503
