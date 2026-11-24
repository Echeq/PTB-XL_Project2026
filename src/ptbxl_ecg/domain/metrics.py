"""Metric definitions and threshold selection.

All reported numbers come from here, so the report never has to be typed by
hand. Two aggregate rows are produced:

* ``macro``: unweighted mean over the five classes (every class counts once);
* ``micro``: computed once over the flattened ``(N * 5,)`` predictions, which
  weights classes by their frequency.

AUPRC uses ``average_precision_score`` (a step-wise average of precision), which
is the scikit-learn standard; it is *not* the trapezoidal area under the PR
curve. The report states this explicitly.
"""

from __future__ import annotations

import warnings
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.exceptions import UndefinedMetricWarning
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .labels import LABELS


def _safe_auroc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UndefinedMetricWarning)
            return float(roc_auc_score(y_true, y_prob))
    except ValueError:
        return float("nan")


def _safe_auprc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UndefinedMetricWarning)
            return float(average_precision_score(y_true, y_prob))
    except ValueError:
        return float("nan")


def _hard_predictions(y_prob: np.ndarray, thresholds: Sequence[float]) -> np.ndarray:
    return (y_prob >= np.asarray(thresholds, dtype=float)[None, :]).astype(np.uint8)


def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: Sequence[float] | None = None,
    labels: Sequence[str] = LABELS,
) -> pd.DataFrame:
    """Per-class metrics plus ``macro`` and ``micro`` aggregate rows.

    Parameters
    ----------
    y_true:
        ``(N, L)`` binary ground truth.
    y_prob:
        ``(N, L)`` predicted probabilities.
    thresholds:
        Per-class decision thresholds. Defaults to 0.5 for every class.
    """
    y_true = np.asarray(y_true).astype(np.uint8)
    y_prob = np.asarray(y_prob, dtype=float)
    if y_true.shape != y_prob.shape:
        raise ValueError(f"shape mismatch: {y_true.shape} vs {y_prob.shape}")
    n_labels = y_true.shape[1]
    if n_labels != len(labels):
        raise ValueError(f"expected {len(labels)} label columns, got {n_labels}")

    thresholds = (
        np.full(n_labels, 0.5, dtype=float)
        if thresholds is None
        else np.asarray(thresholds, dtype=float)
    )
    if thresholds.shape != (n_labels,):
        raise ValueError(f"expected {n_labels} thresholds, got {thresholds.shape}")

    y_pred = _hard_predictions(y_prob, thresholds)

    rows: list[dict[str, float | str]] = []
    for index, label in enumerate(labels):
        truth = y_true[:, index]
        rows.append(
            {
                "label": label,
                "support": int(truth.sum()),
                "threshold": float(thresholds[index]),
                "auroc": _safe_auroc(truth, y_prob[:, index]),
                "auprc": _safe_auprc(truth, y_prob[:, index]),
                "precision": float(
                    precision_score(truth, y_pred[:, index], zero_division=0)
                ),
                "recall": float(recall_score(truth, y_pred[:, index], zero_division=0)),
                "f1": float(f1_score(truth, y_pred[:, index], zero_division=0)),
            }
        )

    per_class = pd.DataFrame(rows)
    numeric = ["auroc", "auprc", "precision", "recall", "f1"]

    macro = {
        "label": "macro",
        "support": int(y_true.sum()),
        "threshold": float("nan"),
        **{column: float(per_class[column].mean(skipna=True)) for column in numeric},
    }

    flat_true = y_true.ravel()
    flat_prob = y_prob.ravel()
    flat_pred = y_pred.ravel()
    micro = {
        "label": "micro",
        "support": int(flat_true.sum()),
        "threshold": float("nan"),
        "auroc": _safe_auroc(flat_true, flat_prob),
        "auprc": _safe_auprc(flat_true, flat_prob),
        "precision": float(
            precision_score(flat_true, flat_pred, zero_division=0)
        ),
        "recall": float(recall_score(flat_true, flat_pred, zero_division=0)),
        "f1": float(f1_score(flat_true, flat_pred, zero_division=0)),
    }

    return pd.concat(
        [per_class, pd.DataFrame([macro, micro])], ignore_index=True
    )


def summarize(metrics: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Extract macro/micro rows as a plain dict (for JSON artifacts)."""
    out: dict[str, dict[str, float]] = {}
    for row_name in ("macro", "micro"):
        row = metrics.loc[metrics["label"] == row_name]
        if row.empty:
            continue
        record = row.iloc[0]
        out[row_name] = {
            column: float(record[column])
            for column in ("auroc", "auprc", "precision", "recall", "f1")
        }
    return out


def tune_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    low: float = 0.05,
    high: float = 0.95,
    step: float = 0.01,
    labels: Sequence[str] = LABELS,
) -> dict[str, object]:
    """Per-class threshold maximising F1 **on the validation split**.

    Ties are broken towards 0.5 so the result is stable and not accidentally
    extreme. The returned dict is serialised verbatim to ``thresholds.json``.
    """
    y_true = np.asarray(y_true).astype(np.uint8)
    y_prob = np.asarray(y_prob, dtype=float)
    grid = np.round(np.arange(low, high + step / 2, step), 4)

    chosen: list[float] = []
    best_f1: list[float] = []
    for index in range(y_true.shape[1]):
        truth = y_true[:, index]
        scores = [
            f1_score(truth, (y_prob[:, index] >= t).astype(np.uint8), zero_division=0)
            for t in grid
        ]
        scores_array = np.asarray(scores, dtype=float)
        top = np.nanmax(scores_array) if np.isfinite(scores_array).any() else 0.0
        candidates = np.flatnonzero(np.isclose(scores_array, top))
        best = candidates[np.argmin(np.abs(grid[candidates] - 0.5))]
        chosen.append(float(grid[best]))
        best_f1.append(float(top))

    return {
        "method": "per-class F1 maximisation on the validation split",
        "tuned_on": "val",
        "grid": {"low": low, "high": high, "step": step},
        "labels": list(labels),
        "thresholds": chosen,
        "val_f1_at_threshold": best_f1,
    }
