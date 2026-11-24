"""Pure domain logic: no file I/O, no torch. Everything here is unit-tested."""

from .labels import LABELS, NUM_LABELS, build_label_frame, build_targets
from .metrics import compute_metrics, summarize, tune_thresholds
from .splits import Split, add_split, assert_no_leakage, audit_splits, fold_to_split

__all__ = [
    "LABELS",
    "NUM_LABELS",
    "Split",
    "add_split",
    "assert_no_leakage",
    "audit_splits",
    "build_label_frame",
    "build_targets",
    "compute_metrics",
    "fold_to_split",
    "summarize",
    "tune_thresholds",
]
