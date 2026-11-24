"""Preprocessing: shapes, finiteness and train-only normalisation statistics."""

from __future__ import annotations

import numpy as np
import pytest

from ptbxl_ecg.data.preprocessing import (
    apply_normalization,
    compute_norm_stats,
    design_bandpass,
    filter_signals,
)


def test_bandpass_shape_and_rejection() -> None:
    signals = np.random.default_rng(0).normal(size=(2, 12, 1000)).astype(np.float32)
    sos = design_bandpass(100.0, 0.5, 40.0, 3)
    filtered = filter_signals(signals, sos)
    assert filtered.shape == signals.shape
    assert filtered.dtype == np.float32
    assert np.isfinite(filtered).all()

    with pytest.raises(ValueError):
        design_bandpass(100.0, 0.5, 60.0)  # above Nyquist


def test_norm_stats_are_per_lead() -> None:
    signals = np.zeros((10, 12, 1000), dtype=np.float32)
    signals[:, 3, :] = 2.0
    mean, std = compute_norm_stats(signals)
    assert mean.shape == (12,)
    assert mean[3] == pytest.approx(2.0)
    assert mean[0] == pytest.approx(0.0)
    assert np.all(std > 0)

    normalised = apply_normalization(signals, mean, std)
    assert normalised.shape == signals.shape
    assert np.allclose(normalised[:, 3, :], 0.0, atol=1e-5)


def test_zero_variance_lead_does_not_divide_by_zero() -> None:
    signals = np.ones((4, 12, 1000), dtype=np.float32)
    mean, std = compute_norm_stats(signals)
    assert np.all(std == 1.0)
    assert np.isfinite(apply_normalization(signals, mean, std)).all()
