"""``evaluate``: metrics, thresholds and figures for a finished run."""

from __future__ import annotations

import json
from pathlib import Path

from ..core.logging import setup_logging
from ..evaluation.evaluator import evaluate_run

log = setup_logging()


def run(run_dir: str | Path, limit: int | None = None) -> dict[str, object]:
    summary = evaluate_run(run_dir, limit=limit)
    return {
        "run_dir": str(run_dir),
        "thresholds": summary["threshold"]["thresholds"],
        "test_macro": summary["splits"]["test"]["macro"],
        "test_micro": summary["splits"]["test"]["micro"],
    }
