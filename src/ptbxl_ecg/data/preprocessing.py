"""Signal conditioning: band-pass filtering and per-lead normalisation.

Normalisation statistics must be computed on the **training split only**
(``compute_norm_stats`` is documented accordingly and the caller passes only
train data). Filtering is per-record, so it cannot leak information.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt


def design_bandpass(
    sampling_rate: float = 100.0,
    low: float = 0.5,
    high: float = 40.0,
    order: int = 3,
) -> np.ndarray:
    """Butterworth band-pass as second-order sections (stable at 100 Hz)."""
    nyquist = 0.5 * sampling_rate
    if not 0 < low < high < nyquist:
        raise ValueError(
            f"invalid band {low}-{high} Hz for fs={sampling_rate} Hz (Nyquist={nyquist})"
        )
    return butter(
        order, [low / nyquist, high / nyquist], btype="bandpass", output="sos"
    )


def filter_signals(signals: np.ndarray, sos: np.ndarray) -> np.ndarray:
    """Zero-phase filter along the sample axis.

    ``signals`` is ``(..., samples)`` and may be a single record ``(12, 1000)``
    or a batch ``(n, 12, 1000)``.
    """
    filtered = sosfiltfilt(sos, np.asarray(signals, dtype=np.float64), axis=-1)
    return filtered.astype(np.float32)


def compute_norm_stats(signals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-lead mean and standard deviation.

    **Pass training data only.** Shapes: ``(n, leads, samples)`` -> two
    ``(leads,)`` arrays. Computed in float64 to avoid drift on 17k records.
    """
    array = np.asarray(signals, dtype=np.float64)
    if array.ndim != 3:
        raise ValueError(f"expected (n, leads, samples), got {array.shape}")
    mean = array.mean(axis=(0, 2))
    std = array.std(axis=(0, 2))
    std = np.where(std < 1e-8, 1.0, std)
    return mean.astype(np.float32), std.astype(np.float32)


def apply_normalization(
    signals: np.ndarray, mean: np.ndarray, std: np.ndarray
) -> np.ndarray:
    """Broadcast per-lead statistics over any ``(..., leads, samples)`` array."""
    mean = np.asarray(mean, dtype=np.float32)[..., None]
    std = np.asarray(std, dtype=np.float32)[..., None]
    return (np.asarray(signals, dtype=np.float32) - mean) / std
