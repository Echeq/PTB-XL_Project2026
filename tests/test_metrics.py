"""Metrics are checked against hand-computed values, not against themselves."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ptbxl_ecg.domain.metrics import compute_metrics, summarize, tune_thresholds


def _five_columns(y: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Repeat a single-class example across the five label columns."""
    return np.tile(y[:, None], (1, 5)), np.tile(p[:, None], (1, 5))


def test_perfect_predictions() -> None:
    y = np.array([[1, 0, 1, 0, 1], [0, 1, 0, 1, 0]])
    metrics = compute_metrics(y, y.astype(float))
    per_class = metrics[metrics["label"] != "macro"]
    per_class = per_class[per_class["label"] != "micro"]
    assert np.allclose(per_class["auroc"], 1.0)
    assert np.allclose(per_class["f1"], 1.0)
    assert np.isclose(metrics.loc[metrics["label"] == "macro", "f1"].iloc[0], 1.0)


def test_hand_computed_precision_recall() -> None:
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.4, 0.35, 0.8])
    y5, p5 = _five_columns(y, p)

    metrics = compute_metrics(y5, p5, thresholds=[0.5] * 5)
    row = metrics.iloc[0]
    # predictions at 0.5: [0, 0, 0, 1] -> TP=1, FP=0, FN=1
    assert row["precision"] == pytest.approx(1.0)
    assert row["recall"] == pytest.approx(0.5)
    assert row["f1"] == pytest.approx(2 / 3)
    assert row["auroc"] == pytest.approx(0.75)  # 3 of 4 pairs ordered correctly


def test_macro_and_micro_rows_exist() -> None:
    rng = np.random.default_rng(0)
    y = (rng.random((32, 5)) > 0.5).astype(np.uint8)
    y[:, 4] = 0  # one class without positives -> AUROC must be NaN, not 1.0
    p = rng.random((32, 5))

    metrics = compute_metrics(y, p)
    assert list(metrics["label"])[:5] == ["NORM", "MI", "STTC", "CD", "HYP"]
    assert {"macro", "micro"} <= set(metrics["label"])
    assert np.isnan(metrics.loc[metrics["label"] == "HYP", "auroc"].iloc[0])

    summary = summarize(metrics)
    assert set(summary) == {"macro", "micro"}
    assert set(summary["macro"]) == {"auroc", "auprc", "precision", "recall", "f1"}


def test_threshold_is_chosen_on_the_supplied_split() -> None:
    # Perfectly separable: any threshold in (0.2, 0.8] gives F1 = 1.
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.8, 0.9])
    y5, p5 = _five_columns(y, p)

    result = tune_thresholds(y5, p5)
    assert result["tuned_on"] == "val"
    assert len(result["thresholds"]) == 5
    assert result["thresholds"][0] == pytest.approx(0.5)  # tie broken towards 0.5
    assert result["val_f1_at_threshold"][0] == pytest.approx(1.0)


def test_shape_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        compute_metrics(np.zeros((4, 5)), np.zeros((4, 4)))
    with pytest.raises(ValueError):
        compute_metrics(np.zeros((4, 5)), np.zeros((4, 5)), thresholds=[0.5, 0.5])
