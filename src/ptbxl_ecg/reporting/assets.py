"""Collect every number and figure the report needs into ``reports/``.

The report is written from these files, never from memory: this module is the
single bridge between run artifacts and the Word document.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd

from ..core.config import Config
from ..core.logging import setup_logging
from ..core.paths import ProjectPaths
from ..domain.labels import LABELS
from .tables import markdown_table

log = setup_logging()


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def build_report_assets(
    run_dir: str | Path,
    comparison_dirs: list[str | Path] | None = None,
) -> dict[str, object]:
    """Copy figures and write Markdown tables + ``report_data.json``."""
    run_dir = Path(run_dir)
    cfg = Config.load(run_dir / "config.yaml")
    paths = ProjectPaths.from_config(cfg)

    tables_dir = paths.reports / "tables"
    figures_dir = paths.reports / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    payload: dict[str, object] = {"run": run_dir.name}

    # Figures (kept per run so two experiments do not overwrite each other).
    run_figures = run_dir / "figures"
    if run_figures.is_dir():
        target = figures_dir / run_dir.name
        target.mkdir(parents=True, exist_ok=True)
        for figure in sorted(run_figures.glob("*.png")):
            shutil.copy2(figure, target / figure.name)
        if (run_dir / "errors").is_dir():
            for figure in sorted((run_dir / "errors").glob("*.png")):
                shutil.copy2(figure, target / f"errors_{figure.name}")
        payload["figures_dir"] = str(target)

    # Task 1 tables.
    stats_dir = paths.data_processed / "stats"
    for name in (
        "dataset_stats.csv",
        "label_stats.csv",
        "label_by_split.csv",
        "nlabels_hist.csv",
        "cooccurrence_counts.csv",
        "signal_stats.csv",
        "top_scp_codes.csv",
    ):
        source = stats_dir / name
        if not source.is_file():
            continue
        frame = pd.read_csv(source)
        (tables_dir / name.replace(".csv", ".md")).write_text(
            markdown_table(frame), encoding="utf-8"
        )
        payload[name.replace(".csv", "")] = frame.to_dict(orient="records")

    # Metrics, thresholds, summary, training.
    for name in ("metrics_val.csv", "metrics_test.csv", "metrics_test_at_0.5.csv"):
        source = run_dir / name
        if source.is_file():
            frame = pd.read_csv(source)
            (tables_dir / name.replace(".csv", ".md")).write_text(
                markdown_table(frame, floatfmt=".4f"), encoding="utf-8"
            )
            payload[name.replace(".csv", "")] = frame.to_dict(orient="records")

    for name in ("thresholds.json", "metrics_summary.json", "train_summary.json"):
        data = _read_json(run_dir / name)
        if data:
            payload[name.replace(".json", "")] = data

    label_report = _read_json(paths.data_processed / "label_build_report.json")
    if label_report:
        payload["label_build_report"] = label_report

    split_audit = _read_json(stats_dir / "split_audit.json")
    if isinstance(split_audit, list) and split_audit:
        split_audit = split_audit[0]
    if split_audit:
        payload["split_audit"] = split_audit

    errors_summary = _read_json(run_dir / "errors" / "summary.json")
    if errors_summary:
        payload["errors"] = errors_summary
        errors_csv = run_dir / "errors" / "errors.csv"
        if errors_csv.is_file():
            frame = pd.read_csv(errors_csv)
            (tables_dir / "errors.md").write_text(
                markdown_table(
                    frame[
                        [
                            "ecg_id",
                            "true_labels",
                            "pred_labels",
                            "false_negatives",
                            "false_positives",
                            "hypothesis",
                        ]
                    ]
                ),
                encoding="utf-8",
            )

    quality_csv = run_dir / "errors" / "error_by_quality.csv"
    if quality_csv.is_file():
        frame = pd.read_csv(quality_csv)
        (tables_dir / "error_by_quality.md").write_text(
            markdown_table(frame, floatfmt=".3f"), encoding="utf-8"
        )
        payload["error_by_quality"] = frame.to_dict(orient="records")

    if comparison_dirs:
        from ..analysis.compare import compare_runs, comparison_summary

        table = compare_runs(comparison_dirs)
        table.to_csv(paths.reports / "comparison.csv", index=False)
        summary = comparison_summary(table)
        (tables_dir / "comparison.md").write_text(
            markdown_table(summary, floatfmt=".4f"), encoding="utf-8"
        )
        payload["comparison"] = summary.to_dict(orient="records")

    (paths.reports / "report_data.json").write_text(
        json.dumps(payload, indent=2, default=str), encoding="utf-8"
    )
    log.info("report assets written to %s", paths.reports)
    return {
        "reports_dir": str(paths.reports),
        "tables": sorted(path.name for path in tables_dir.glob("*.md")),
        "run": run_dir.name,
        "labels": list(LABELS),
    }
