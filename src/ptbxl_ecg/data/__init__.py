"""Adapters around PTB-XL files on disk: metadata, signals, preprocessing.

Everything that touches the filesystem or WFDB lives here, so `domain` stays
pure and testable.
"""

from .metadata import (
    dataset_fingerprint,
    load_metadata,
    load_scp_statements,
    record_base_path,
    record_hea_path,
)
from .preprocessing import apply_normalization, compute_norm_stats, filter_signals

__all__ = [
    "apply_normalization",
    "compute_norm_stats",
    "dataset_fingerprint",
    "filter_signals",
    "load_metadata",
    "load_scp_statements",
    "record_hea_path",
    "record_base_path",
]
