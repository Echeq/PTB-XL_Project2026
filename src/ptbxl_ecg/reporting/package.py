"""Build the submission zip with the exact required name and contents.

Included: report, slides, code, docs, configs, tests and light run artifacts.
Lean mode keeps the report, slides and code only (no runs/, reports/ or
weights). Excluded in both modes: raw data, caches, virtualenv, git metadata
and bytecode.
"""

from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path

from ..core.config import Config
from ..core.logging import setup_logging
from ..core.paths import ProjectPaths

log = setup_logging()

IGNORE = shutil.ignore_patterns(
    "__pycache__",
    "*.pyc",
    ".git",
    ".venv",
    "data",
    "*.zip",
    "*.npy",
    "*.ipynb_checkpoints",
)

LEAN_DOC_IGNORE = shutil.ignore_patterns(
    "__pycache__",
    "*.pyc",
    "presentation",
    "*.docx",
    "*.pptx",
    "*.pdf",
    "*.zip",
)

MAX_CHECKPOINT_BYTES = 30 * 1024 * 1024


def submission_name(class_name: str, student_id: str, name: str) -> str:
    """Exact archive name required by the brief."""
    return f"{class_name}_{student_id}_{name}_PTBXL_ECG多标签分类.zip"


def package(
    out_dir: str | Path,
    report: str | Path,
    slides: str | Path,
    class_name: str = "CLASS",
    student_id: str = "ID",
    name: str = "NAME",
    lean: bool = False,
) -> Path:
    paths = ProjectPaths.from_config(Config.load())
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    staging = out_dir / "submission"
    if staging.exists():
        shutil.rmtree(staging)
    (staging / "03_项目代码").mkdir(parents=True)

    shutil.copy2(report, staging / "01_实验报告.docx")
    shutil.copy2(slides, staging / "02_汇报PPT.pptx")

    code_dir = staging / "03_项目代码"
    for item in ("src", "tests", "configs", "docs", "scripts"):
        source = paths.root / item
        if source.is_dir():
            ignore = LEAN_DOC_IGNORE if lean and item == "docs" else IGNORE
            shutil.copytree(source, code_dir / item, ignore=ignore)
    root_files = ["README.md", "requirements.txt", "pyproject.toml", "AGENTS.md"]
    if lean:
        root_files.append(".gitignore")
    for item in root_files:
        source = paths.root / item
        if source.is_file():
            shutil.copy2(source, code_dir / item)

    if lean:
        submission_readme = paths.root / "SUBMISSION_README.md"
        shutil.copy2(submission_readme, staging / "README.md")
    else:
        runs_target = code_dir / "runs"
        for run_dir in sorted(paths.runs.glob("*")):
            if not run_dir.is_dir():
                continue
            summary_file = run_dir / "train_summary.json"
            if summary_file.is_file():
                try:
                    summary = json.loads(summary_file.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    summary = {}
                if summary.get("limit") is not None:
                    continue  # debug/smoke run, not a reported result
            target = runs_target / run_dir.name
            target.mkdir(parents=True, exist_ok=True)
            for file in run_dir.rglob("*"):
                if not file.is_file():
                    continue
                if file.suffix in {".npy", ".pyc"} or file.name == "download.log":
                    continue
                if file.suffix == ".pt" and file.stat().st_size > MAX_CHECKPOINT_BYTES:
                    continue
                relative = file.relative_to(run_dir)
                (target / relative).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(file, target / relative)

        # Tables and the collected JSON keep the report traceable to the code.
        reports_out = code_dir / "reports"
        for filename in ("report_data.json", "comparison.csv", "comparison.md"):
            source = paths.reports / filename
            if source.is_file():
                reports_out.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, reports_out / filename)
        if (paths.reports / "tables").is_dir():
            shutil.copytree(paths.reports / "tables", reports_out / "tables")

    archive = out_dir / submission_name(class_name, student_id, name)
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as handle:
        for file in sorted(staging.rglob("*")):
            if file.is_file():
                handle.write(file, file.relative_to(staging))

    log.info(
        "submission written to %s (%.1f MB)", archive, archive.stat().st_size / 1e6
    )
    return archive
