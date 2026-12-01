"""Run the full training pipeline.

Usage (inside the virtual environment):
    python scripts/train.py
    python scripts/train.py --config configs/config.yaml
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fashion_classifier.config import DEFAULT_CONFIG_PATH  # noqa: E402
from fashion_classifier.training.pipeline import run_pipeline  # noqa: E402
from fashion_classifier.utils.env import require_virtualenv  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate the fashion classifier.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    args = parser.parse_args()

    require_virtualenv()
    summary = run_pipeline(args.config)
    test = summary["test"]
    print(f"Test accuracy: {test['accuracy']:.4f} | macro F1: {test['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
