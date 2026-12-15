"""``package``: build the submission archive with the required name."""

from __future__ import annotations

from pathlib import Path

from ..core.logging import setup_logging
from ..reporting.package import package

log = setup_logging()


def run(
    report: str | Path,
    slides: str | Path,
    out_dir: str | Path,
    class_name: str,
    student_id: str,
    name: str,
    lean: bool = False,
) -> dict[str, object]:
    archive = package(
        out_dir,
        report,
        slides,
        class_name=class_name,
        student_id=student_id,
        name=name,
        lean=lean,
    )
    return {"archive": str(archive), "bytes": archive.stat().st_size}
