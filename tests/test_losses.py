"""Loss contract: class weights come from the training split and are clipped."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from ptbxl_ecg.core.config import Config
from ptbxl_ecg.training.losses import build_loss, pos_weight_from_targets


def test_pos_weight_formula() -> None:
    # 10 records, class 0 has 5 positives -> 5/5 = 1; class 1 has 1 -> 9/1 = 9
    y = np.zeros((10, 5), dtype=np.uint8)
    y[:5, 0] = 1
    y[0, 1] = 1
    weights = pos_weight_from_targets(y)
    assert weights[0] == pytest.approx(1.0)
    assert weights[1] == pytest.approx(9.0)
    assert weights[2] == pytest.approx(10.0)  # no positives -> (10 - 1) / 1
    assert len(weights) == 5


def test_build_loss_plain() -> None:
    y = np.zeros((8, 5), dtype=np.uint8)
    criterion, info = build_loss(Config.load(), y)
    assert info["type"] == "bce"
    assert criterion.pos_weight is None


def test_build_loss_auto() -> None:
    y = np.zeros((8, 5), dtype=np.uint8)
    y[:4, 0] = 1
    cfg = Config.load().override("train.loss.pos_weight", "auto")
    criterion, info = build_loss(cfg, y)
    assert info["type"] == "bce_pos_weight"
    assert isinstance(criterion.pos_weight, torch.Tensor)
    assert criterion.pos_weight.shape == (5,)
    assert criterion.pos_weight[0] == pytest.approx(1.0)


def test_build_loss_explicit_and_invalid() -> None:
    y = np.zeros((8, 5), dtype=np.uint8)
    cfg = Config.load().override("train.loss.pos_weight", [1.0, 2.0, 3.0, 4.0, 5.0])
    _, info = build_loss(cfg, y)
    assert info["pos_weight"] == [1.0, 2.0, 3.0, 4.0, 5.0]

    bad = Config.load().override("train.loss.pos_weight", [1.0, 2.0])
    with pytest.raises(ValueError):
        build_loss(bad, y)
