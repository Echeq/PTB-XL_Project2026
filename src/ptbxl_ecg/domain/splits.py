"""Patient-safe train/validation/test partitioning.

The official ``strat_fold`` column already groups records by patient, but we
never trust that silently: :func:`assert_no_leakage` checks it and fails loudly.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import pandas as pd

from ..core.constants import TEST_FOLD, TRAIN_FOLDS, VAL_FOLD


class Split(str, Enum):
    TRAIN = "train"
    VAL = "val"
    TEST = "test"


class LeakageError(RuntimeError):
    """A patient appears in more than one split, or a fold is inconsistent."""


def fold_to_split(fold: int) -> str:
    """Map an official ``strat_fold`` (1-10) to a split name."""
    fold = int(fold)
    if fold in TRAIN_FOLDS:
        return Split.TRAIN.value
    if fold == VAL_FOLD:
        return Split.VAL.value
    if fold == TEST_FOLD:
        return Split.TEST.value
    raise ValueError(f"unexpected strat_fold: {fold} (expected 1-10)")


def add_split(labels: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``labels`` with a ``split`` column."""
    frame = labels.copy()
    frame["split"] = frame["strat_fold"].map(fold_to_split)
    return frame


@dataclass(frozen=True)
class SplitAudit:
    n_records: dict[str, int]
    n_patients: dict[str, int]
    shared_patients: dict[str, int]
    patients_in_multiple_folds: int

    @property
    def is_clean(self) -> bool:
        return self.patients_in_multiple_folds == 0 and all(
            count == 0 for count in self.shared_patients.values()
        )

    def as_dict(self) -> dict[str, object]:
        return {
            "n_records": self.n_records,
            "n_patients": self.n_patients,
            "shared_patients": self.shared_patients,
            "patients_in_multiple_folds": self.patients_in_multiple_folds,
            "is_clean": self.is_clean,
        }


def audit_splits(labels: pd.DataFrame) -> SplitAudit:
    """Measure patient overlap between splits without raising."""
    if "split" not in labels.columns:
        labels = add_split(labels)

    patients = {
        split: set(labels.loc[labels["split"] == split, "patient_id"].unique())
        for split in (s.value for s in Split)
    }
    shared = {
        "train_val": len(patients["train"] & patients["val"]),
        "train_test": len(patients["train"] & patients["test"]),
        "val_test": len(patients["val"] & patients["test"]),
    }
    per_patient_folds = labels.groupby("patient_id")["strat_fold"].nunique()

    return SplitAudit(
        n_records={
            split: int((labels["split"] == split).sum())
            for split in (s.value for s in Split)
        },
        n_patients={split: len(ids) for split, ids in patients.items()},
        shared_patients=shared,
        patients_in_multiple_folds=int((per_patient_folds > 1).sum()),
    )


def assert_no_leakage(labels: pd.DataFrame) -> SplitAudit:
    """Audit the partition and raise :class:`LeakageError` if it is unsafe."""
    audit = audit_splits(labels)
    if not audit.is_clean:
        raise LeakageError(
            "patient leakage detected: "
            f"shared={audit.shared_patients}, "
            f"patients_in_multiple_folds={audit.patients_in_multiple_folds}"
        )
    empty = [split for split, n in audit.n_records.items() if n == 0]
    if empty:
        raise LeakageError(f"empty split(s): {empty}")
    return audit


def select(labels: pd.DataFrame, split: str) -> pd.DataFrame:
    """Rows belonging to one split, preserving the original order."""
    if "split" not in labels.columns:
        labels = add_split(labels)
    return labels.loc[labels["split"] == split]
