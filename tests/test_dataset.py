"""Dataset contract: shapes, train-only normalisation, deterministic augmentation."""

from __future__ import annotations

import numpy as np
import torch

from ptbxl_ecg.data.dataset import ECGDataset


def _toy(n: int = 4) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(n, 12, 1000)).astype(np.float32)
    y = np.zeros((n, 5), dtype=np.uint8)
    y[:, 0] = 1
    mean = np.ones(12, dtype=np.float32)
    std = np.ones(12, dtype=np.float32)
    return x, y, mean, std


def test_item_shapes() -> None:
    x, y, mean, std = _toy()
    dataset = ECGDataset(x, y, mean, std)
    signal, target = dataset[0]
    assert signal.shape == (12, 1000)
    assert target.shape == (5,)
    assert signal.dtype == torch.float32
    assert target.dtype == torch.float32


def test_normalisation_is_applied() -> None:
    x, y, mean, std = _toy()
    mean = np.full(12, 2.0, dtype=np.float32)
    std = np.full(12, 2.0, dtype=np.float32)
    signal, _ = ECGDataset(x, y, mean, std)[0]
    expected = (x[0] - 2.0) / 2.0
    assert np.allclose(signal.numpy(), expected, atol=1e-6)


def test_augmentation_is_reproducible() -> None:
    x, y, mean, std = _toy()
    augment = {"gaussian_sigma": 0.1, "max_shift": 20, "lead_dropout": 0.5}
    first = ECGDataset(x, y, mean, std, augment=augment, seed=7)
    second = ECGDataset(x, y, mean, std, augment=augment, seed=7)
    assert np.allclose(first[0][0].numpy(), second[0][0].numpy())


def test_augmentation_changes_signal() -> None:
    x, y, mean, std = _toy()
    plain, _ = ECGDataset(x, y, mean, std)[0]
    noisy, _ = ECGDataset(
        x, y, mean, std, augment={"gaussian_sigma": 0.5, "max_shift": 50}, seed=1
    )[0]
    assert noisy.shape == plain.shape
    assert not np.allclose(noisy.numpy(), plain.numpy())


def test_length_mismatch_raises() -> None:
    x, y, mean, std = _toy(4)
    try:
        ECGDataset(x, y[:3], mean, std)
    except ValueError:
        return
    raise AssertionError("expected ValueError")
