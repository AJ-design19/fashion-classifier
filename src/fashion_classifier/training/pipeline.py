"""End-to-end ML pipeline: data -> EDA -> train -> evaluate -> report."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from fashion_classifier.analysis.eda import (
    class_distribution,
    save_class_distribution_plot,
    save_history_plot,
    save_sample_grid,
)
from fashion_classifier.config import DEFAULT_CONFIG_PATH, load_config, resolve_path
from fashion_classifier.data.loader import CLASS_NAMES, build_datasets, build_loaders
from fashion_classifier.evaluation.evaluate import (
    collect_predictions,
    compute_metrics,
    plot_confusion_matrix,
)
from fashion_classifier.models.cnn import build_model, count_parameters
from fashion_classifier.training.trainer import get_device, train_model
from fashion_classifier.utils.log_utils import get_logger
from fashion_classifier.utils.seed import set_seed

logger = get_logger(__name__)


def run_pipeline(config_path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    cfg = load_config(config_path)
    set_seed(cfg["project"]["seed"])

    report_dir = resolve_path(cfg["evaluation"]["report_dir"])
    report_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = resolve_path(cfg["training"]["checkpoint_dir"]) / "best_model.pt"

    logger.info("Step 1/5: loading data")
    splits = build_datasets(cfg["data"], cfg["project"]["seed"])
    loaders = build_loaders(splits, cfg["data"])

    logger.info("Step 2/5: exploratory data analysis")
    counts = class_distribution(splits, CLASS_NAMES)
    counts.to_csv(report_dir / "class_distribution.csv", index=False)
    save_class_distribution_plot(counts, report_dir / "class_distribution.png")
    save_sample_grid(splits["test"], CLASS_NAMES, report_dir / "sample_grid.png")

    logger.info("Step 3/5: training")
    model_cfg = {
        "name": cfg["model"]["name"],
        "num_classes": cfg["model"]["num_classes"],
        "dropout": cfg["model"]["dropout"],
    }
    model = build_model(num_classes=model_cfg["num_classes"], dropout=model_cfg["dropout"])
    history = train_model(
        model, loaders, cfg["training"], checkpoint_path, model_cfg, CLASS_NAMES
    )
    history.to_csv(report_dir / "training_history.csv", index=False)
    save_history_plot(history, report_dir / "training_curves.png")

    logger.info("Step 4/5: evaluating the best checkpoint on the held-out test set")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    device = get_device(cfg["training"]["device"])
    y_true, y_pred = collect_predictions(model, loaders["test"], device)
    test_metrics = compute_metrics(y_true, y_pred, CLASS_NAMES)
    plot_confusion_matrix(y_true, y_pred, CLASS_NAMES, report_dir / "confusion_matrix.png")

    logger.info("Step 5/5: writing report")
    summary = {
        "model": model_cfg,
        "parameters": count_parameters(model),
        "best_epoch": checkpoint["epoch"],
        "best_val_accuracy": checkpoint["best_val_acc"],
        "epochs_run": len(history),
        "test": test_metrics,
    }
    (report_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info(
        "Pipeline finished. Test accuracy %.4f, macro F1 %.4f",
        test_metrics["accuracy"], test_metrics["macro_f1"],
    )
    return summary


if __name__ == "__main__":
    run_pipeline()
