"""Reading PTB-XL metadata tables and locating waveform files."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

METADATA_FILE = "ptbxl_database.csv"
STATEMENTS_FILE = "scp_statements.csv"


class DataLayoutError(FileNotFoundError):
    """The expected PTB-XL tree is missing or incomplete."""


def load_metadata(data_root: str | Path) -> pd.DataFrame:
    """Load ``ptbxl_database.csv`` indexed by ``ecg_id``."""
    path = Path(data_root) / METADATA_FILE
    if not path.is_file():
        raise DataLayoutError(
            f"{path} not found. Point --data-root at the folder that contains "
            f"{METADATA_FILE} and records100/."
        )
    return pd.read_csv(path, index_col="ecg_id")


def load_scp_statements(data_root: str | Path) -> pd.DataFrame:
    """Load ``scp_statements.csv`` indexed by SCP code."""
    path = Path(data_root) / STATEMENTS_FILE
    if not path.is_file():
        raise DataLayoutError(f"{path} not found")
    return pd.read_csv(path, index_col=0)


def record_hea_path(data_root: str | Path, filename_lr: str) -> Path:
    """Resolve ``filename_lr`` (stored without extension) to its ``.hea``."""
    return Path(data_root) / f"{filename_lr}.hea"


def record_base_path(data_root: str | Path, filename_lr: str) -> Path:
    """Path to pass to :func:`wfdb.rdrecord` (without extension).

    wfdb 5.x appends ``.hea`` itself, so handing it a path that already ends in
    ``.hea`` produces ``..._lr.hea.hea``.
    """
    return Path(data_root) / filename_lr


def md5_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.md5()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dataset_fingerprint(data_root: str | Path) -> dict[str, str]:
    """MD5 of the metadata tables, recorded in every cache manifest.

    If the fingerprint changes, a stale cache would silently mix datasets, so
    the cache builder compares it before reusing files.
    """
    root = Path(data_root)
    fingerprint: dict[str, str] = {}
    for name in (METADATA_FILE, STATEMENTS_FILE):
        path = root / name
        if path.is_file():
            fingerprint[name] = md5_file(path)
    return fingerprint
