"""Inference service. Loads the checkpoint once and answers prediction requests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

from fashion_classifier.data.preprocessing import bytes_to_tensor
from fashion_classifier.models.cnn import build_model, count_parameters


class FashionPredictor:
    def __init__(
        self,
        model: nn.Module,
        class_names: list[str],
        metadata: dict[str, Any],
        device: torch.device,
    ) -> None:
        self.device = device
        self.model = model.to(device).eval()
        self.class_names = class_names
        self.metadata = metadata

    @classmethod
    def from_checkpoint(cls, path: str | Path, device: str = "cpu") -> "FashionPredictor":
        target = torch.device(device)
        checkpoint = torch.load(path, map_location=target, weights_only=True)
        model_cfg = checkpoint["model_config"]
        model = build_model(num_classes=model_cfg["num_classes"], dropout=model_cfg["dropout"])
        model.load_state_dict(checkpoint["model_state_dict"])
        metadata = {
            "model_name": model_cfg.get("name", "fashion_cnn"),
            "num_classes": model_cfg["num_classes"],
            "best_val_accuracy": float(checkpoint.get("best_val_acc", 0.0)),
            "parameters": count_parameters(model),
            "checkpoint_path": str(path),
        }
        return cls(model, checkpoint["class_names"], metadata, target)

    @torch.no_grad()
    def _probabilities(self, batch: torch.Tensor) -> torch.Tensor:
        logits = self.model(batch.to(self.device))
        return torch.softmax(logits, dim=1).cpu()

    def _format(self, probs: torch.Tensor, top_k: int) -> dict[str, Any]:
        k = min(top_k, len(self.class_names))
        values, indices = torch.topk(probs, k)
        top = [
            {
                "label": self.class_names[int(idx)],
                "index": int(idx),
                "confidence": round(float(val), 4),
            }
            for val, idx in zip(values, indices, strict=False)
        ]
        return {"label": top[0]["label"], "confidence": top[0]["confidence"], "top_k": top}

    def predict_bytes(self, image_bytes: bytes, top_k: int = 3) -> dict[str, Any]:
        probs = self._probabilities(bytes_to_tensor(image_bytes))[0]
        return self._format(probs, top_k)

    def predict_many(self, images: list[bytes], top_k: int = 3) -> list[dict[str, Any]]:
        batch = torch.cat([bytes_to_tensor(img) for img in images], dim=0)
        probs = self._probabilities(batch)
        return [self._format(p, top_k) for p in probs]
