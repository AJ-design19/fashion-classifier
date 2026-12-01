"""Print the results tables and display the saved charts.

Usage (inside the virtual environment):
    python scripts/show_results.py
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "artifacts" / "reports"
CHARTS = ["class_distribution.png", "training_curves.png", "confusion_matrix.png"]


def main() -> None:
    metrics_path = REPORTS / "metrics.json"
    if not metrics_path.exists():
        raise SystemExit("No results yet. Run training first: python scripts\\train.py")

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    test = metrics["test"]

    print("\n=== Summary (test set) ===")
    print(f"Accuracy     : {test['accuracy']:.4f}")
    print(f"Macro F1     : {test['macro_f1']:.4f}")
    print(f"Weighted F1  : {test['weighted_f1']:.4f}")
    print(f"Best epoch   : {metrics['best_epoch']} (val acc {metrics['best_val_accuracy']:.4f})")

    print("\n=== Per-class results ===")
    per_class = pd.DataFrame.from_dict(test["per_class"], orient="index")
    print(per_class.to_string())

    history_path = REPORTS / "training_history.csv"
    if history_path.exists():
        print("\n=== Training history ===")
        print(pd.read_csv(history_path).to_string(index=False))

    paths = [REPORTS / name for name in CHARTS if (REPORTS / name).exists()]
    if not paths:
        print("\nNo chart images found in artifacts/reports.")
        return

    fig, axes = plt.subplots(len(paths), 1, figsize=(10, 6 * len(paths)), squeeze=False)
    for ax, path in zip(axes[:, 0], paths, strict=False):
        ax.imshow(plt.imread(path))
        ax.set_title(path.name)
        ax.axis("off")
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
