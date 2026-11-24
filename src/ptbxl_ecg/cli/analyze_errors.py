"""``analyze-errors``: select and document misclassified test cases."""

from __future__ import annotations

from pathlib import Path

from ..analysis.errors import analyze_errors
from ..core.logging import setup_logging

log = setup_logging()


def run(run_dir: str | Path, n: int = 5) -> dict[str, object]:
    return analyze_errors(run_dir, n=n)
