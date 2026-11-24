"""Compare runs on the same test split (used for the class-weighting experiment)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..domain.labels import LABELS


def compare_runs(run_dirs: list[str | Path]) -> pd.DataFrame:
    """Long-format table with one row per run, label and metric.

    Requires each run to have been evaluated (``metrics_test.csv`` present).
    """
    frames = []
    for run_dir in run_dirs:
        run_dir = Path(run_dir)
        metrics_path = run_dir / "metrics_test.csv"
        if not metrics_path.is_file():
            raise FileNotFoundError(f"{metrics_path} missing; evaluate the run first")
        metrics = pd.read_csv(metrics_path)
        metrics.insert(0, "run", run_dir.name)
        frames.append(metrics)
    return pd.concat(frames, ignore_index=True)


def comparison_summary(table: pd.DataFrame) -> pd.DataFrame:
    """Wide table: label × metric with one column per run, plus a delta column."""
    runs = list(dict.fromkeys(table["run"]))
    metrics = ["auroc", "auprc", "precision", "recall", "f1"]
    rows = []
    for label in list(LABELS) + ["macro", "micro"]:
        subset = table.loc[table["label"] == label]
        for metric in metrics:
            row = {"label": label, "metric": metric}
            for run in runs:
                values = subset.loc[subset["run"] == run, metric]
                row[run] = float(values.iloc[0]) if len(values) else float("nan")
            if len(runs) >= 2:
                row["delta"] = row[runs[-1]] - row[runs[0]]
            rows.append(row)
    return pd.DataFrame(rows)
