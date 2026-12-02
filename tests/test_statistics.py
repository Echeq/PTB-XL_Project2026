"""Statistical rigor is checked against hand-computed values, not itself."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from ptbxl_ecg.domain.labels import LABELS
from ptbxl_ecg.evaluation.statistics import (
    aggregate_seed_runs,
    bootstrap_patient_ci,
    group_indices_by_patient,
    join_patient_ids,
    load_test_predictions,
)

N_LABELS = len(LABELS)


def _full_frame(values: np.ndarray) -> np.ndarray:
    """Repeat a single-column example across the five label columns."""
    return np.tile(values[:, None], (1, N_LABELS))


def _synthetic_predictions(
    seed: int = 7, n_records: int = 150, records_per_patient: int = 2
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    prevalence = np.array([0.60, 0.35, 0.45, 0.30, 0.12])
    y_true = (rng.random((n_records, N_LABELS)) < prevalence).astype(np.uint8)
    y_prob = np.clip(y_true + rng.normal(0.0, 0.3, y_true.shape), 0.0, 1.0)
    n_patients = n_records // records_per_patient
    patient_ids = np.repeat(np.arange(n_patients), records_per_patient)[:n_records]
    return y_true, y_prob, patient_ids


# --- deterministic reproducibility -----------------------------------------


def test_same_seed_reproduces_identical_intervals() -> None:
    y_true, y_prob, patient_ids = _synthetic_predictions()
    first = bootstrap_patient_ci(
        y_true, y_prob, patient_ids, n_resamples=200, seed=42, metric="auroc"
    )
    second = bootstrap_patient_ci(
        y_true, y_prob, patient_ids, n_resamples=200, seed=42, metric="auroc"
    )
    pd.testing.assert_frame_equal(first.to_frame(), second.to_frame())
    assert np.array_equal(first.samples, second.samples, equal_nan=True)
    # The point estimate must not depend on the seed.
    assert np.array_equal(first.point, second.point)


def test_point_estimate_independent_of_seed() -> None:
    y_true, y_prob, patient_ids = _synthetic_predictions()
    a = bootstrap_patient_ci(y_true, y_prob, patient_ids, n_resamples=50, seed=1)
    b = bootstrap_patient_ci(y_true, y_prob, patient_ids, n_resamples=50, seed=999)
    assert np.array_equal(a.point, b.point)


# --- CI sanity -------------------------------------------------------------


def test_ci_brackets_point_estimate_and_is_ordered() -> None:
    y_true, y_prob, patient_ids = _synthetic_predictions()
    result = bootstrap_patient_ci(
        y_true, y_prob, patient_ids, n_resamples=500, seed=0, metric="auroc"
    )
    frame = result.to_frame()
    assert np.all(frame["ci_lower"] <= frame["ci_upper"] + 1e-12)
    # The full-sample point estimate lies inside the percentile interval.
    assert np.all(frame["point"] >= frame["ci_lower"] - 1e-12)
    assert np.all(frame["point"] <= frame["ci_upper"] + 1e-12)
    assert np.all(frame["coverage"] == 1.0)
    assert result.n_patients == 75
    assert result.n_records == 150
    assert list(frame["label"]) == [*LABELS, "macro"]


def test_auprc_ci_is_ordered() -> None:
    y_true, y_prob, patient_ids = _synthetic_predictions(seed=11)
    result = bootstrap_patient_ci(
        y_true, y_prob, patient_ids, n_resamples=300, seed=3, metric="auprc"
    )
    assert np.all(result.lower <= result.upper + 1e-12)
    assert np.all(result.point >= result.lower - 1e-12)
    assert np.all(result.point <= result.upper + 1e-12)


def test_invalid_arguments_raise() -> None:
    y_true, y_prob, patient_ids = _synthetic_predictions(n_records=20)
    with pytest.raises(ValueError, match="metric must be one of"):
        bootstrap_patient_ci(y_true, y_prob, patient_ids, metric="f1")
    with pytest.raises(ValueError, match="confidence"):
        bootstrap_patient_ci(y_true, y_prob, patient_ids, confidence=1.5)
    with pytest.raises(ValueError, match="patient ids"):
        bootstrap_patient_ci(y_true, y_prob, patient_ids[:10])


# --- class-absent edge cases ----------------------------------------------


def test_class_absent_in_every_resample_is_reported_with_zero_coverage() -> None:
    rng = np.random.default_rng(5)
    healthy = rng.integers(0, 2, size=(80, 1)).astype(np.uint8)
    # NORM column empty, MI column populated, remaining columns empty too.
    y_true = np.hstack(
        [np.zeros((80, 1), dtype=np.uint8), healthy, np.zeros((80, 3), dtype=np.uint8)]
    )
    y_prob = np.clip(y_true + rng.normal(0.0, 0.3, y_true.shape), 0.0, 1.0)
    patient_ids = np.repeat(np.arange(40), 2)

    result = bootstrap_patient_ci(
        y_true, y_prob, patient_ids, n_resamples=100, seed=0, metric="auroc"
    )
    assert result.coverage[0] == 0.0
    assert np.isnan(result.point[0])
    assert np.isnan(result.lower[0])
    assert np.isnan(result.upper[0])
    # The healthy class and the macro row are still usable.
    assert result.coverage[1] == 1.0
    assert result.coverage[-1] == 1.0
    assert np.isfinite(result.lower[-1]) and np.isfinite(result.upper[-1])
    dumped = json.dumps(result.as_dict())
    assert json.loads(dumped)["rows"][0]["point"] is None


# --- patient grouping correctness ------------------------------------------


def test_records_of_one_patient_never_split_across_resample_units() -> None:
    # Patient p1 carries two records with *opposite* MI labels; patient p2 one
    # record. Patient-level resampling of {p1-pair, p2} can only produce MI
    # AUROCs of 0.75 (both patients), 1.0 (p1 twice) or NaN (p2 twice:
    # all-negative). If records were resampled individually, other values
    # (e.g. single-record samples) would appear.
    y_mi = np.array([1, 0, 0])
    y_prob_mi = np.array([1.0, 0.0, 1.0])
    y_true = np.zeros((3, N_LABELS), dtype=np.uint8)
    y_prob = np.zeros((3, N_LABELS), dtype=float)
    y_true[:, 1] = y_mi
    y_prob[:, 1] = y_prob_mi
    patient_ids = np.array(["p1", "p1", "p2"])

    result = bootstrap_patient_ci(
        y_true, y_prob, patient_ids, n_resamples=200, seed=0, metric="auroc"
    )
    mi_samples = result.samples[:, 1]
    finite = mi_samples[np.isfinite(mi_samples)]
    assert finite.size > 0
    assert np.all(np.isin(finite, [0.75, 1.0]))
    # The all-negative resample (p2 twice) must occur, so NaNs appear and the
    # reported coverage for MI is below 1.
    assert np.isnan(mi_samples).any()
    assert 0.0 < result.coverage[1] < 1.0
    assert result.n_patients == 2
    assert result.n_records == 3


def test_group_indices_keeps_a_patient_whole() -> None:
    patient_ids = ["a", "b", "a", "c", "a"]
    groups = group_indices_by_patient(patient_ids)
    assert list(groups["a"]) == [0, 2, 4]
    assert list(groups["b"]) == [1]
    assert list(groups["c"]) == [3]
    # First-appearance order is deterministic.
    assert list(groups) == ["a", "b", "c"]


# --- join correctness -------------------------------------------------------


@pytest.fixture()
def joined_csvs(tmp_path):
    cols: dict[str, list] = {"ecg_id": [10, 20, 30]}
    y_true_rows = [
        [1, 0, 1, 0, 0],
        [0, 1, 0, 1, 0],
        [1, 0, 0, 0, 1],
    ]
    y_prob_rows = [
        [0.9, 0.2, 0.8, 0.1, 0.05],
        [0.1, 0.7, 0.3, 0.6, 0.02],
        [0.8, 0.3, 0.4, 0.2, 0.5],
    ]
    for index, label in enumerate(LABELS):
        cols[f"y_true_{label}"] = [row[index] for row in y_true_rows]
        cols[f"y_prob_{label}"] = [row[index] for row in y_prob_rows]
    preds = pd.DataFrame(cols)
    labels = pd.DataFrame(
        {
            "ecg_id": [10, 20, 30, 30],
            "patient_id": [101, 101, 102, 102],
            "strat_fold": [10, 10, 10, 10],
        }
    )
    preds_path = tmp_path / "preds_test.csv"
    labels_path = tmp_path / "labels.csv"
    preds.to_csv(preds_path, index=False)
    labels.to_csv(labels_path, index=False)
    return preds_path, labels_path


def test_join_maps_ecg_id_to_patient_id(joined_csvs) -> None:
    preds_path, labels_path = joined_csvs
    y_true, y_prob, patient_ids, ecg_ids = load_test_predictions(
        preds_path.parent, labels_path
    )
    assert list(ecg_ids) == [10, 20, 30]
    assert list(patient_ids) == [101, 101, 102]  # duplicate label rows collapse
    assert y_true.shape == (3, N_LABELS)
    assert y_prob.shape == (3, N_LABELS)
    assert y_true[0, 0] == 1.0 and y_prob[0, 0] == pytest.approx(0.9)
    assert y_true[1, 1] == 1.0 and y_prob[1, 1] == pytest.approx(0.7)


def test_join_fails_loudly_on_unknown_ecg_id(tmp_path) -> None:
    preds = pd.DataFrame({"ecg_id": [10, 99], "y_prob_NORM": [0.1, 0.2]})
    labels = pd.DataFrame({"ecg_id": [10], "patient_id": [101]})
    with pytest.raises(LookupError, match="not found in labels"):
        join_patient_ids(preds, labels)


def test_join_runs_end_to_end_with_bootstrap(joined_csvs) -> None:
    preds_path, labels_path = joined_csvs
    y_true, y_prob, patient_ids, _ = load_test_predictions(preds_path.parent, labels_path)
    # Pad the two-column fixture columns with the remaining three empty
    # classes so the fixed five-label layout is satisfied.
    pad_true = np.hstack([y_true[:, :2], np.zeros((y_true.shape[0], N_LABELS - 2))])
    pad_prob = np.hstack([y_prob[:, :2], np.zeros((y_prob.shape[0], N_LABELS - 2))])
    result = bootstrap_patient_ci(
        pad_true,
        pad_prob,
        patient_ids,
        n_resamples=50,
        seed=0,
    )
    assert result.n_records == 3
    assert result.n_patients == 2
    assert list(result.names) == [*LABELS, "macro"]


# --- multi-seed aggregation -------------------------------------------------


def test_aggregation_hand_computed_mean_and_sample_std() -> None:
    rows = [
        {"config": "cfgA", "run": "a_s1", "metrics": {"auroc": 0.90, "auprc": 0.80, "f1": 0.70}},
        {"config": "cfgA", "run": "a_s2", "metrics": {"auroc": 0.94, "auprc": 0.84, "f1": 0.74}},
        {"config": "cfgB", "run": "b_s1", "metrics": {"auroc": 0.80, "auprc": 0.60, "f1": 0.50}},
    ]
    table = aggregate_seed_runs(rows)
    a = table[table["config"] == "cfgA"].iloc[0]
    assert a["n_seeds"] == 2
    assert a["macro_auroc_mean"] == pytest.approx(0.92)
    assert a["macro_auroc_std"] == pytest.approx(0.04 / np.sqrt(2))  # ddof=1
    assert a["macro_auprc_mean"] == pytest.approx(0.82)
    assert a["macro_f1_std"] == pytest.approx(0.04 / np.sqrt(2))
    b = table[table["config"] == "cfgB"].iloc[0]
    assert b["n_seeds"] == 1
    assert b["macro_auroc_std"] == 0.0
    assert b["macro_auroc_mean"] == pytest.approx(0.80)


def test_aggregation_accepts_flat_macro_keys() -> None:
    rows = [
        {"config": "x", "macro_auroc": 0.9, "macro_auprc": 0.8, "macro_f1": 0.7},
        {"config": "x", "macro_auroc": 0.9, "macro_auprc": 0.8, "macro_f1": 0.7},
    ]
    table = aggregate_seed_runs(rows)
    assert len(table) == 1
    assert table.iloc[0]["macro_auroc_mean"] == pytest.approx(0.9)
    assert table.iloc[0]["macro_auroc_std"] == 0.0


def test_aggregation_reads_run_directories(tmp_path) -> None:
    for name, auroc in (("seed1", 0.90), ("seed2", 0.94)):
        run = tmp_path / name
        run.mkdir()
        (run / "metrics_summary.json").write_text(
            json.dumps({"splits": {"test": {"macro": {"auroc": auroc, "auprc": 0.8, "f1": 0.7}}}})
        )
    table = aggregate_seed_runs([("model_x", tmp_path / "seed1"), ("model_x", tmp_path / "seed2")])
    assert table.iloc[0]["config"] == "model_x"
    assert table.iloc[0]["n_seeds"] == 2
    assert table.iloc[0]["macro_auroc_mean"] == pytest.approx(0.92)
    assert table.iloc[0]["macro_auroc_std"] == pytest.approx(0.04 / np.sqrt(2))


def test_aggregation_missing_metric_raises(tmp_path) -> None:
    with pytest.raises(KeyError, match="macro_auroc"):
        aggregate_seed_runs([{"config": "x", "macro_auprc": 0.8, "macro_f1": 0.7}])
    with pytest.raises(FileNotFoundError, match="metrics_summary.json"):
        aggregate_seed_runs([tmp_path / "nope"])


def test_real_test_predictions_join_and_bootstrap_smoke() -> None:
    """Sanity only: the saved smoke run's test predictions load and resample."""
    pytest.importorskip("ptbxl_ecg")
    # Runs artifacts may be absent on a fresh checkout; skip when missing.
    import os

    preds = "runs/resnet1d_base/preds_test.csv"
    labels = "data/processed/labels.csv"
    if not (os.path.isfile(preds) and os.path.isfile(labels)):
        pytest.skip("run artifacts not present")
    y_true, y_prob, patient_ids, _ = load_test_predictions("runs/resnet1d_base", labels)
    assert y_true.shape[1] == N_LABELS
    result = bootstrap_patient_ci(
        y_true, y_prob, patient_ids, n_resamples=60, seed=0, metric="auroc"
    )
    assert result.n_records == y_true.shape[0]
    assert np.all(result.lower <= result.upper + 1e-12)
    assert result.coverage[-1] == 1.0
