"""Exploratory data analysis with pandas and matplotlib."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # headless rendering: works in CI, Docker and servers
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from torch.utils.data import Subset  # noqa: E402

from fashion_classifier.data.loader import MEAN, STD  # noqa: E402


def labels_from_dataset(dataset: Any) -> list[int]:
    """Return integer labels for a dataset or a Subset of one."""
    if isinstance(dataset, Subset):
        base = dataset.dataset
        return [int(base.targets[i]) for i in dataset.indices]
    return [int(t) for t in dataset.targets]


def class_distribution(splits: dict[str, Any], class_names: list[str]) -> pd.DataFrame:
    """Count examples per class for each split as a tidy DataFrame."""
    rows = []
    for split_name, dataset in splits.items():
        counts = (
            pd.Series(labels_from_dataset(dataset))
            .value_counts()
            .reindex(range(len(class_names)), fill_value=0)
        )
        for class_index, count in counts.items():
            rows.append(
                {
                    "split": split_name,
                    "class_index": int(class_index),
                    "class_name": class_names[int(class_index)],
                    "count": int(count),
                }
            )
    return pd.DataFrame(rows)


def save_class_distribution_plot(df: pd.DataFrame, path: Path) -> None:
    pivot = df.pivot_table(index="class_name", columns="split", values="count", sort=False)
    ax = pivot.plot(kind="bar", figsize=(12, 5), rot=45)
    ax.set_title("Examples per class and split")
    ax.set_ylabel("Count")
    fig = ax.get_figure()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_sample_grid(dataset: Any, class_names: list[str], path: Path, per_class: int = 4) -> None:
    """Show a grid of example images, one row per class."""
    labels = labels_from_dataset(dataset)
    fig, axes = plt.subplots(
        len(class_names), per_class, figsize=(per_class * 1.3, len(class_names) * 1.2)
    )
    for row, class_name in enumerate(class_names):
        indices = [i for i, label in enumerate(labels) if label == row][:per_class]
        for col in range(per_class):
            ax = axes[row][col]
            ax.set_xticks([])
            ax.set_yticks([])
            if col < len(indices):
                image, _ = dataset[indices[col]]
                denormalised = image.squeeze().numpy() * STD + MEAN
                ax.imshow(denormalised, cmap="gray")
        axes[row][0].set_ylabel(class_name, rotation=0, ha="right", va="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_history_plot(history: pd.DataFrame, path: Path) -> None:
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(11, 4))
    history.plot(x="epoch", y=["train_loss", "val_loss"], ax=ax_loss, marker="o", title="Loss")
    history.plot(x="epoch", y=["train_acc", "val_acc"], ax=ax_acc, marker="o", title="Accuracy")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
