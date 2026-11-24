"""``build-report`` and ``build-slides``: generate the two human deliverables."""

from __future__ import annotations

from pathlib import Path

from ..core.logging import setup_logging
from ..reporting.build_docx import build_docx
from ..reporting.build_pptx import build_pptx

log = setup_logging()


def report(
    run_dir: str | Path,
    out: str | Path,
    author: str,
    student_id: str,
) -> dict[str, object]:
    path = build_docx(run_dir, out, author=author, student_id=student_id)
    log.info("report written to %s", path)
    return {"path": str(path), "bytes": path.stat().st_size}


def slides(
    run_dir: str | Path,
    out: str | Path,
    author: str,
    student_id: str,
) -> dict[str, object]:
    path = build_pptx(run_dir, out, author=author, student_id=student_id)
    log.info("slides written to %s", path)
    return {"path": str(path), "bytes": path.stat().st_size}
