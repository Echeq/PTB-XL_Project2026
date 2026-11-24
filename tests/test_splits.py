"""Splits must be patient-safe; a silent leak invalidates the whole report."""

from __future__ import annotations

import pandas as pd
import pytest

from ptbxl_ecg.domain.splits import (
    LeakageError,
    add_split,
    assert_no_leakage,
    audit_splits,
    fold_to_split,
)


def test_fold_mapping() -> None:
    assert [fold_to_split(f) for f in range(1, 9)] == ["train"] * 8
    assert fold_to_split(9) == "val"
    assert fold_to_split(10) == "test"
    with pytest.raises(ValueError):
        fold_to_split(0)
    with pytest.raises(ValueError):
        fold_to_split(11)


def test_clean_partition_passes() -> None:
    frame = pd.DataFrame(
        {
            "patient_id": [1, 2, 3, 4, 5],
            "strat_fold": [1, 2, 9, 10, 3],
        }
    )
    audit = assert_no_leakage(add_split(frame))
    assert audit.is_clean
    assert audit.n_records == {"train": 3, "val": 1, "test": 1}


def test_patient_in_two_splits_is_rejected() -> None:
    frame = pd.DataFrame(
        {
            "patient_id": [1, 1, 2, 3],
            "strat_fold": [1, 10, 9, 2],  # patient 1 appears in train AND test
        }
    )
    with pytest.raises(LeakageError, match="leakage"):
        assert_no_leakage(add_split(frame))


def test_patient_in_two_folds_is_rejected() -> None:
    frame = pd.DataFrame(
        {
            "patient_id": [1, 1, 2, 3],
            "strat_fold": [1, 2, 9, 10],  # same patient, two different train folds
        }
    )
    audit = audit_splits(add_split(frame))
    assert audit.patients_in_multiple_folds == 1
    with pytest.raises(LeakageError):
        assert_no_leakage(add_split(frame))


def test_empty_split_is_rejected() -> None:
    frame = pd.DataFrame({"patient_id": [1, 2], "strat_fold": [1, 2]})
    with pytest.raises(LeakageError, match="empty split"):
        assert_no_leakage(add_split(frame))
