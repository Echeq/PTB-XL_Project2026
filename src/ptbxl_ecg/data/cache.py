"""Build and read the on-disk waveform cache.

Why a cache: reading 21.8k WFDB records on every experiment costs minutes, while
a memory-mapped float32 array loads in seconds. Signals are stored **filtered
but not normalised**, so the normalisation strategy can change without
rebuilding ~1 GB of data.

Layout (``data/processed/``)::

    X_train.npy  X_val.npy  X_test.npy      float32 (n, 12, 1000)
    Y_train.npy  ...                        uint8   (n, 5)
    meta_train.csv ...                      one row per record
    norm_stats.json                         per-lead mean/std from train
    cache_manifest.json                     provenance + quality counters
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb
from tqdm import tqdm

from ..core.constants import LEADS, SAMPLES_PER_RECORD
from ..core.logging import setup_logging
from ..domain.labels import LABELS
from .metadata import dataset_fingerprint, record_base_path
from .preprocessing import compute_norm_stats, design_bandpass, filter_signals

log = setup_logging()

META_COLUMNS = ["ecg_id", "patient_id", "strat_fold", "filename_lr", "n_labels"]


class CacheError(RuntimeError):
    """The cache cannot be built or is inconsistent with the dataset."""


@dataclass
class CacheResult:
    n_records: dict[str, int] = field(default_factory=dict)
    n_nan: int = 0
    n_saturated: int = 0
    max_abs_mv: float = 0.0
    elapsed_s: float = 0.0
    norm_stats: dict[str, list[float] | str | int] = field(default_factory=dict)


def _read_record(path: Path) -> np.ndarray:
    """Read one PTB-XL record as ``(12, 1000)`` float32 in mV."""
    record = wfdb.rdrecord(str(path))
    names = [str(name).upper() for name in record.sig_name]
    if names != list(LEADS):
        raise CacheError(f"{path.name}: unexpected lead order {names}")
    if record.p_signal is None:
        raise CacheError(f"{path.name}: no signal (digital-only record?)")

    signal = np.asarray(record.p_signal, dtype=np.float32).T  # (leads, samples)
    if signal.shape != (len(LEADS), SAMPLES_PER_RECORD):
        raise CacheError(f"{path.name}: unexpected shape {signal.shape}")
    return signal


def build_cache(
    labels: pd.DataFrame,
    data_root: str | Path,
    out_dir: str | Path,
    *,
    bandpass: tuple[float, float] | None = (0.5, 40.0),
    filter_order: int = 3,
    sampling_rate: float = 100.0,
    dtype: str = "float32",
    limit: int | None = None,
    overwrite: bool = False,
) -> CacheResult:
    """Materialise ``X/Y/meta`` per split, then compute train-only norm stats."""
    data_root = Path(data_root)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = out_dir / "cache_manifest.json"
    fingerprint = dataset_fingerprint(data_root)
    if manifest_path.is_file() and not overwrite:
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing.get("fingerprint") == fingerprint and existing.get("limit") == limit:
            log.info("cache already built for this dataset fingerprint; reusing")
            return CacheResult(
                n_records=existing["n_records"],
                n_nan=existing.get("n_nan", 0),
                n_saturated=existing.get("n_saturated", 0),
                max_abs_mv=existing.get("max_abs_mv", 0.0),
                elapsed_s=0.0,
                norm_stats=json.loads(
                    (out_dir / "norm_stats.json").read_text(encoding="utf-8")
                ),
            )
        log.warning("cache fingerprint mismatch; rebuilding")

    sos = (
        design_bandpass(sampling_rate, bandpass[0], bandpass[1], filter_order)
        if bandpass
        else None
    )

    started = time.perf_counter()
    result = CacheResult()

    for split in ("train", "val", "test"):
        subset = labels.loc[labels["split"] == split]
        if limit is not None:
            subset = subset.head(limit)
        n = len(subset)
        result.n_records[split] = n

        x_path = out_dir / f"X_{split}.npy"
        array = np.lib.format.open_memmap(
            x_path, mode="w+", dtype=np.dtype(dtype), shape=(n, len(LEADS), SAMPLES_PER_RECORD)
        )

        for row_index, row in enumerate(
            tqdm(
                subset.itertuples(index=False),
                total=n,
                desc=f"{split} records",
                unit="rec",
            )
        ):
            signal = _read_record(record_base_path(data_root, row.filename_lr))
            result.n_nan += int(np.isnan(signal).sum())
            result.max_abs_mv = max(result.max_abs_mv, float(np.nanmax(np.abs(signal))))
            result.n_saturated += int((np.abs(signal) > 5.0).sum())

            signal = np.nan_to_num(signal, nan=0.0, posinf=0.0, neginf=0.0)
            if sos is not None:
                signal = filter_signals(signal, sos)
            array[row_index] = signal

        array.flush()
        del array

        targets = subset[list(LABELS)].to_numpy(dtype=np.uint8)
        np.save(out_dir / f"Y_{split}.npy", targets)
        subset[META_COLUMNS].to_csv(out_dir / f"meta_{split}.csv", index=False)
        log.info("%s: %d records, %.1f MB", split, n, x_path.stat().st_size / 1e6)

    train_array = np.load(out_dir / "X_train.npy", mmap_mode="r")
    mean, std = compute_norm_stats(np.asarray(train_array))
    result.norm_stats = {
        "source": "train",
        "n_records": int(result.n_records.get("train", 0)),
        "leads": list(LEADS),
        "mean": [float(value) for value in mean],
        "std": [float(value) for value in std],
    }
    (out_dir / "norm_stats.json").write_text(
        json.dumps(result.norm_stats, indent=2), encoding="utf-8"
    )

    result.elapsed_s = time.perf_counter() - started
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "data_root": str(data_root),
        "fingerprint": fingerprint,
        "limit": limit,
        "bandpass": list(bandpass) if bandpass else None,
        "filter_order": filter_order,
        "sampling_rate": sampling_rate,
        "dtype": dtype,
        "labels": list(LABELS),
        "n_records": result.n_records,
        "n_nan": result.n_nan,
        "n_saturated": result.n_saturated,
        "max_abs_mv": result.max_abs_mv,
        "elapsed_s": round(result.elapsed_s, 1),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log.info(
        "cache built in %.1f s (nan=%d, saturated=%d, max|x|=%.2f mV)",
        result.elapsed_s,
        result.n_nan,
        result.n_saturated,
        result.max_abs_mv,
    )
    return result


def load_split(
    out_dir: str | Path, split: str
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Memory-map ``X`` and load ``Y``/metadata for one split."""
    out_dir = Path(out_dir)
    x_path = out_dir / f"X_{split}.npy"
    if not x_path.is_file():
        raise CacheError(f"{x_path} missing; run `ptbxl-ecg prepare` first")
    x = np.load(x_path, mmap_mode="r")
    y = np.load(out_dir / f"Y_{split}.npy")
    meta = pd.read_csv(out_dir / f"meta_{split}.csv")
    return x, y, meta


def load_norm_stats(out_dir: str | Path) -> tuple[np.ndarray, np.ndarray]:
    payload = json.loads((Path(out_dir) / "norm_stats.json").read_text(encoding="utf-8"))
    return (
        np.asarray(payload["mean"], dtype=np.float32),
        np.asarray(payload["std"], dtype=np.float32),
    )
