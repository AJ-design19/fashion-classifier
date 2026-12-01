"""Training loop with mixed precision, cosine LR schedule, early stopping and checkpointing."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch import nn

from fashion_classifier.utils.log_utils import get_logger

logger = get_logger(__name__)


def get_device(preference: str) -> torch.device:
    if preference == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(preference)


def _run_epoch(
    model: nn.Module,
    loader: Any,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
) -> tuple[float, float]:
    is_train = optimizer is not None
    model.train(is_train)
    running_loss, correct, seen = 0.0, 0, 0

    with torch.set_grad_enabled(is_train):
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, labels)

            if is_train:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

            batch = labels.size(0)
            running_loss += loss.item() * batch
            correct += (logits.argmax(dim=1) == labels).sum().item()
            seen += batch

    return running_loss / seen, correct / seen


def train_model(
    model: nn.Module,
    loaders: dict[str, Any],
    train_cfg: dict[str, Any],
    checkpoint_path: Path,
    model_cfg: dict[str, Any],
    class_names: list[str],
) -> pd.DataFrame:
    """Train the model and keep the checkpoint with the best validation accuracy."""
    device = get_device(train_cfg["device"])
    model.to(device)
    use_amp = bool(train_cfg["mixed_precision"]) and device.type == "cuda"

    criterion = nn.CrossEntropyLoss(label_smoothing=train_cfg["label_smoothing"])
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=train_cfg["lr"], weight_decay=train_cfg["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=train_cfg["epochs"])
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    logger.info("Training on %s (mixed precision: %s)", device, use_amp)
    best_val_acc = 0.0
    patience = train_cfg["early_stopping_patience"]
    patience_left = patience
    history: list[dict[str, Any]] = []

    for epoch in range(1, train_cfg["epochs"] + 1):
        started = time.time()
        train_loss, train_acc = _run_epoch(
            model, loaders["train"], criterion, device, use_amp, optimizer, scaler
        )
        val_loss, val_acc = _run_epoch(model, loaders["val"], criterion, device, use_amp)
        scheduler.step()

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "lr": optimizer.param_groups[0]["lr"],
                "seconds": round(time.time() - started, 2),
            }
        )
        logger.info(
            "epoch %02d | train loss %.4f acc %.4f | val loss %.4f acc %.4f",
            epoch, train_loss, train_acc, val_loss, val_acc,
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_left = patience
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_config": model_cfg,
                    "class_names": class_names,
                    "best_val_acc": best_val_acc,
                    "epoch": epoch,
                },
                checkpoint_path,
            )
            logger.info("  saved new best checkpoint (val acc %.4f)", val_acc)
        else:
            patience_left -= 1
            if patience_left <= 0:
                logger.info("Early stopping at epoch %d (no improvement for %d epochs)", epoch, patience)
                break

    return pd.DataFrame(history)
