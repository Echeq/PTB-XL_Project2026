"""``report-assets``: collect numbers/figures for the Word document and slides."""

from __future__ import annotations

from pathlib import Path

from ..core.logging import setup_logging
from ..reporting.assets import build_report_assets

log = setup_logging()


def run(run_dir: str | Path, comparison: list[str] | None = None) -> dict[str, object]:
    comparison_dirs = [Path(path) for path in comparison] if comparison else None
    return build_report_assets(run_dir, comparison_dirs=comparison_dirs)
