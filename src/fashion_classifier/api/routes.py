"""HTTP routes. Thin layer: validation here, logic in services/."""

from typing import Any

from fastapi import APIRouter, File, HTTPException, Query, Request, UploadFile

from fashion_classifier.api.schemas import (
    BatchPredictionResponse,
    ClassesResponse,
    HealthResponse,
    ModelInfoResponse,
    PredictionResponse,
)
from fashion_classifier.services.metrics_service import load_metrics
from fashion_classifier.services.predictor import FashionPredictor

router = APIRouter(prefix="/api/v1", tags=["fashion"])

MAX_IMAGE_BYTES = 5 * 1024 * 1024
MAX_BATCH_SIZE = 16
TopK = Query(3, ge=1, le=10, description="How many of the most likely classes to return")


def get_predictor(request: Request) -> FashionPredictor:
    predictor = request.app.state.predictor
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Run `make train` first.")
    return predictor


async def read_image(upload: UploadFile) -> bytes:
    if not (upload.content_type or "").startswith("image/"):
        raise HTTPException(
            status_code=415,
            detail=f"'{upload.filename}' is not an image. Upload a PNG or JPEG file.",
        )
    data = await upload.read(MAX_IMAGE_BYTES + 1)
    if not data:
        raise HTTPException(status_code=400, detail=f"'{upload.filename}' is empty.")
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds the 5 MB limit.")
    return data


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    return HealthResponse(status="ok", model_loaded=request.app.state.predictor is not None)


@router.get("/classes", response_model=ClassesResponse)
def classes(request: Request) -> ClassesResponse:
    return ClassesResponse(classes=get_predictor(request).class_names)


@router.get("/model/info", response_model=ModelInfoResponse)
def model_info(request: Request) -> ModelInfoResponse:
    predictor = get_predictor(request)
    return ModelInfoResponse(class_names=predictor.class_names, **predictor.metadata)


@router.get("/metrics")
def metrics(request: Request) -> dict[str, Any]:
    report = load_metrics(request.app.state.report_dir)
    if report is None:
        raise HTTPException(status_code=404, detail="No evaluation report found. Run `make train` first.")
    return report


@router.post("/predict", response_model=PredictionResponse)
async def predict(
    request: Request,
    file: UploadFile = File(...),
    top_k: int = TopK,
) -> PredictionResponse:
    predictor = get_predictor(request)
    image_bytes = await read_image(file)
    try:
        result = predictor.predict_bytes(image_bytes, top_k=top_k)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return PredictionResponse(filename=file.filename, **result)


@router.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch(
    request: Request,
    files: list[UploadFile] = File(...),
    top_k: int = TopK,
) -> BatchPredictionResponse:
    if len(files) > MAX_BATCH_SIZE:
        raise HTTPException(status_code=413, detail=f"Send at most {MAX_BATCH_SIZE} images per request.")
    predictor = get_predictor(request)
    images = [await read_image(f) for f in files]
    try:
        results = predictor.predict_many(images, top_k=top_k)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    predictions = [PredictionResponse(filename=f.filename, **r) for f, r in zip(files, results, strict=False)]
    return BatchPredictionResponse(count=len(predictions), predictions=predictions)
