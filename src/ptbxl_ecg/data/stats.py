"""Task 1 statistics: dataset size, label distribution, co-occurrence, quality.

Every table produced here is quoted directly in the report; nothing is computed
by hand.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..domain.labels import (
    LABELS,
    cooccurrence,
    label_counts,
    top_scp_codes,
)
from ..domain.splits import audit_splits


def dataset_summary(
    labels: pd.DataFrame, metadata: pd.DataFrame | None = None
) -> dict[str, object]:
    """Headline numbers for the report's dataset section.

    ``metadata`` is the *full* ``ptbxl_database.csv``; when given, the summary
    also reports the dataset totals (21,799 records / 18,869 patients) next to
    the retained diagnostic subset (21,388 records / 18,617 patients), so the
    two counts are never conflated.
    """
    n_records = int(len(labels))
    n_patients = int(labels["patient_id"].nunique())
    n_multi = int((labels["n_labels"] > 1).sum())
    summary: dict[str, object] = {
        "n_records": n_records,
        "n_patients": n_patients,
        "n_records_with_diagnostic": int(labels["has_diagnostic"].sum()),
        "n_records_without_diagnostic": int((~labels["has_diagnostic"]).sum()),
        "n_multi_label": n_multi,
        "pct_multi_label": 100.0 * n_multi / max(n_records, 1),
        "mean_labels_per_record": float(labels["n_labels"].mean()),
        "max_labels_per_record": int(labels["n_labels"].max()),
    }
    if metadata is not None:
        summary["n_records_total"] = int(len(metadata))
        summary["n_patients_total"] = int(metadata["patient_id"].nunique())
        summary["n_patients_retained"] = n_patients
    return summary


def label_by_split(labels: pd.DataFrame) -> pd.DataFrame:
    """Positives and percentage per label and split (long format)."""
    rows = []
    for split, subset in labels.groupby("split", sort=False):
        total = max(len(subset), 1)
        for label in LABELS:
            positives = int(subset[label].sum())
            rows.append(
                {
                    "split": split,
                    "label": label,
                    "positives": positives,
                    "percent": 100.0 * positives / total,
                    "n_records": len(subset),
                }
            )
    return pd.DataFrame(rows)


def n_labels_histogram(labels: pd.DataFrame) -> pd.DataFrame:
    counts = labels["n_labels"].value_counts().sort_index()
    return pd.DataFrame(
        {
            "n_labels": counts.index.astype(int),
            "n_records": counts.to_numpy(),
            "percent": 100.0 * counts.to_numpy() / max(len(labels), 1),
        }
    )


def signal_quality(
    x: np.ndarray, leads: tuple[str, ...], chunk: int = 512
) -> pd.DataFrame:
    """Per-lead amplitude and quality statistics over a memory-mapped array."""
    n = x.shape[0]
    sums = np.zeros(len(leads), dtype=np.float64)
    sums_sq = np.zeros(len(leads), dtype=np.float64)
    minima = np.full(len(leads), np.inf)
    maxima = np.full(len(leads), -np.inf)
    finite_count = 0
    total_count = 0
    saturated = np.zeros(len(leads), dtype=np.int64)

    for start in range(0, n, chunk):
        block = np.asarray(x[start : start + chunk], dtype=np.float64)
        finite = np.isfinite(block)
        finite_count += int(finite.sum())
        total_count += block.size
        clean = np.where(finite, block, 0.0)
        sums += clean.sum(axis=(0, 2))
        sums_sq += (clean**2).sum(axis=(0, 2))
        minima = np.minimum(minima, np.where(finite, block, np.inf).min(axis=(0, 2)))
        maxima = np.maximum(maxima, np.where(finite, block, -np.inf).max(axis=(0, 2)))
        saturated += (np.abs(clean) > 5.0).sum(axis=(0, 2))

    count = max(n, 1)
    mean = sums / (count * x.shape[2])
    variance = np.maximum(sums_sq / (count * x.shape[2]) - mean**2, 0.0)

    return pd.DataFrame(
        {
            "lead": list(leads),
            "min_mv": minima,
            "max_mv": maxima,
            "mean_mv": mean,
            "std_mv": np.sqrt(variance),
            "pct_non_finite": 100.0 * (total_count - finite_count) / max(total_count, 1),
            "n_saturated": saturated,
        }
    )


def build_all(
    labels: pd.DataFrame,
    metadata: pd.DataFrame,
    statements: pd.DataFrame,
    out_dir,
    x_train: np.ndarray | None = None,
    leads: tuple[str, ...] = (),
) -> dict[str, object]:
    """Write every Task 1 table to ``out_dir`` and return the summary dict."""
    from pathlib import Path

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = dataset_summary(labels, metadata=metadata)
    pd.DataFrame([summary]).to_csv(out_dir / "dataset_stats.csv", index=False)
    label_counts(labels).to_csv(out_dir / "label_stats.csv", index=False)
    label_by_split(labels).to_csv(out_dir / "label_by_split.csv", index=False)
    n_labels_histogram(labels).to_csv(out_dir / "nlabels_hist.csv", index=False)

    counts, percentages = cooccurrence(labels)
    counts.to_csv(out_dir / "cooccurrence_counts.csv")
    percentages.to_csv(out_dir / "cooccurrence_percent.csv")
    top_scp_codes(metadata, statements).to_csv(
        out_dir / "top_scp_codes.csv", index=False
    )

    audit = audit_splits(labels)
    pd.DataFrame([audit.as_dict()]).to_json(
        out_dir / "split_audit.json", orient="records", indent=2
    )

    if x_train is not None and leads:
        quality = signal_quality(x_train, leads)
        quality.to_csv(out_dir / "signal_stats.csv", index=False)
        summary["signal_quality_rows"] = len(quality)

    pd.DataFrame([summary]).to_csv(out_dir / "dataset_stats.csv", index=False)
    return summary
