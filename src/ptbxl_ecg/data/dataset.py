"""Torch dataset over the memory-mapped cache.

Normalisation happens here, not in the cache, so the strategy can change without
rebuilding ~1 GB of signals. Statistics come from `norm_stats.json`, which is
computed on the training split only.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset


class ECGDataset(Dataset):
    """Yields ``(signal, target)`` pairs.

    Parameters
    ----------
    x:
        Array-like of shape ``(n, 12, 1000)``; a NumPy memmap is expected.
    y:
        ``(n, 5)`` binary targets.
    mean, std:
        Per-lead statistics of shape ``(12,)``.
    augment:
        Optional dict with ``gaussian_sigma``, ``max_shift``, ``lead_dropout``.
    seed:
        Base seed for augmentation randomness (worker-safe).
    """

    def __init__(
        self,
        x: np.ndarray,
        y: np.ndarray,
        mean: np.ndarray,
        std: np.ndarray,
        augment: dict[str, Any] | None = None,
        seed: int = 0,
    ) -> None:
        if len(x) != len(y):
            raise ValueError(f"X/Y length mismatch: {len(x)} vs {len(y)}")
        self.x = x
        self.y = y
        self.mean = np.asarray(mean, dtype=np.float32)[:, None]
        self.std = np.asarray(std, dtype=np.float32)[:, None]
        self.augment = augment or {}
        self.seed = int(seed)
        self.rng: np.random.Generator | None = None

    def __len__(self) -> int:
        return len(self.y)

    def _augment(self, signal: np.ndarray) -> np.ndarray:
        """In-place-safe augmentations on a normalised record."""
        if self.rng is None:  # lazily created per worker
            worker = torch.utils.data.get_worker_info()
            offset = 0 if worker is None else worker.id
            self.rng = np.random.default_rng(self.seed + offset)

        sigma = float(self.augment.get("gaussian_sigma", 0.0) or 0.0)
        if sigma > 0:
            signal = signal + self.rng.normal(0.0, sigma, size=signal.shape).astype(
                np.float32
            )

        max_shift = int(self.augment.get("max_shift", 0) or 0)
        if max_shift > 0:
            shift = int(self.rng.integers(-max_shift, max_shift + 1))
            if shift:
                signal = np.roll(signal, shift, axis=-1)

        dropout = float(self.augment.get("lead_dropout", 0.0) or 0.0)
        if dropout > 0:
            mask = self.rng.random(signal.shape[0]) < dropout
            if mask.any():
                signal = signal.copy()
                signal[mask] = 0.0

        return signal

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        signal = np.asarray(self.x[index], dtype=np.float32)
        signal = (signal - self.mean) / self.std
        if self.augment:
            signal = self._augment(signal)
        target = np.asarray(self.y[index], dtype=np.float32)
        return torch.from_numpy(signal), torch.from_numpy(target)
