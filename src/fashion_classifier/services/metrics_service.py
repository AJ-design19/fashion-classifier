"""Reads the evaluation report produced by the training pipeline."""

import json
from pathlib import Path
from typing import Any


def load_metrics(report_dir: Path) -> dict[str, Any] | None:
    path = report_dir / "metrics.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))
