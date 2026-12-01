"""Request and response models for the HTTP API."""

from pydantic import BaseModel, Field


class TopKItem(BaseModel):
    label: str
    index: int
    confidence: float = Field(ge=0, le=1)


class PredictionResponse(BaseModel):
    filename: str | None = None
    label: str
    confidence: float = Field(ge=0, le=1)
    top_k: list[TopKItem]


class BatchPredictionResponse(BaseModel):
    count: int
    predictions: list[PredictionResponse]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool


class ModelInfoResponse(BaseModel):
    model_name: str
    num_classes: int
    class_names: list[str]
    best_val_accuracy: float
    parameters: int
    checkpoint_path: str


class ClassesResponse(BaseModel):
    classes: list[str]
