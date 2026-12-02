"""Focal loss contract: gamma=0 recovers BCE, toy values match hand math."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from torch import nn

from ptbxl_ecg.core.config import Config
from ptbxl_ecg.training.losses import FocalLoss, build_loss


def test_gamma_zero_equals_plain_bce() -> None:
    torch.manual_seed(0)
    logits = torch.randn(4, 5)
    targets = torch.randint(0, 2, (4, 5)).float()
    focal = FocalLoss(gamma=0.0)
    bce = nn.functional.binary_cross_entropy_with_logits(logits, targets)
    assert focal(logits, targets) == pytest.approx(bce.item(), rel=1e-6)


def test_hand_computed_toy_value_gamma_two() -> None:
    # logit 0 -> p = 0.5; target 1 -> p_t = 0.5, BCE term = -log(0.5) = 0.6931
    # FL = (1 - 0.5)^2 * 0.6931 = 0.1733
    logits = torch.tensor([[0.0]])
    targets = torch.tensor([[1.0]])
    loss = FocalLoss(gamma=2.0)(logits, targets)
    expected = -(1.0 - 0.5) ** 2 * math.log(0.5)
    assert loss.item() == pytest.approx(expected, rel=1e-6)


def test_hand_computed_negative_element() -> None:
    # logit 0, target 0: p_t = 0.5 again, identical value for the negative side.
    logits = torch.tensor([[0.0]])
    targets = torch.tensor([[0.0]])
    loss = FocalLoss(gamma=2.0)(logits, targets)
    assert loss.item() == pytest.approx((0.5**2) * math.log(2.0), rel=1e-6)


def test_per_class_alpha() -> None:
    # Two elements, one positive in class 0 (alpha=0.9), one negative in
    # class 1 (1 - alpha = 0.1). Both logits 0 -> focal weight = 0.25.
    logits = torch.zeros(1, 2)
    targets = torch.tensor([[1.0, 0.0]])
    alpha = torch.tensor([0.9, 0.9])
    loss = FocalLoss(gamma=2.0, alpha=alpha)(logits, targets)
    expected = 0.25 * (0.9 * math.log(2.0) + 0.1 * math.log(2.0)) / 2.0
    assert loss.item() == pytest.approx(expected, rel=1e-6)

    # Alpha=0.5 halves every alpha_t (0.5 for both positives and negatives),
    # so the loss must be exactly half of the unweighted loss.
    half_loss = FocalLoss(gamma=2.0, alpha=torch.full((2,), 0.5))(logits, targets)
    none_loss = FocalLoss(gamma=2.0)(logits, targets)
    assert half_loss.item() == pytest.approx(0.5 * none_loss.item(), rel=1e-6)


def test_reduction_none_shape_and_mean() -> None:
    torch.manual_seed(1)
    logits = torch.randn(3, 5)
    targets = torch.randint(0, 2, (3, 5)).float()
    elementwise = FocalLoss(gamma=2.0, reduction="none")(logits, targets)
    assert elementwise.shape == (3, 5)
    assert torch.isfinite(elementwise).all()
    mean = FocalLoss(gamma=2.0, reduction="mean")(logits, targets)
    assert mean.item() == pytest.approx(elementwise.mean().item(), rel=1e-6)
    total = FocalLoss(gamma=2.0, reduction="sum")(logits, targets)
    assert total.item() == pytest.approx(elementwise.sum().item(), rel=1e-6)


def test_down_weights_easy_examples() -> None:
    # A confident correct prediction must be down-weighted vs plain BCE.
    logits = torch.tensor([[4.0]])  # p = 0.982, target 1
    targets = torch.tensor([[1.0]])
    focal = FocalLoss(gamma=2.0)(logits, targets).item()
    bce = nn.functional.binary_cross_entropy_with_logits(logits, targets).item()
    assert focal < bce
    assert focal == pytest.approx((1.0 - 0.98201379) ** 2 * bce, rel=1e-3)


def test_gradient_flows_on_tiny_model() -> None:
    torch.manual_seed(2)
    model = nn.Linear(16, 5)
    logits = model(torch.randn(4, 16))
    targets = torch.randint(0, 2, (4, 5)).float()
    loss = FocalLoss(gamma=2.0, alpha=torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0]))(
        logits, targets
    )
    loss.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, name
        assert torch.isfinite(param.grad).all(), name


def test_extreme_logits_stay_finite() -> None:
    logits = torch.tensor([[100.0, -100.0]])
    targets = torch.tensor([[1.0, 0.0]])
    loss = FocalLoss(gamma=2.0)(logits, targets)
    assert torch.isfinite(loss)


def test_invalid_arguments_rejected() -> None:
    with pytest.raises(ValueError):
        FocalLoss(gamma=-1.0)
    with pytest.raises(ValueError):
        FocalLoss(reduction="nope")


def test_build_loss_factory_focal() -> None:
    y = np.zeros((8, 5), dtype=np.uint8)
    cfg = Config.load().override("train.loss.type", "focal")
    criterion, info = build_loss(cfg, y)
    assert info["type"] == "focal"
    assert info["gamma"] == 2.0
    assert info["alpha"] is None
    assert isinstance(criterion, FocalLoss)
    assert criterion.gamma == 2.0


def test_build_loss_factory_focal_bad_alpha() -> None:
    y = np.zeros((8, 5), dtype=np.uint8)
    cfg = Config.load().override("train.loss.type", "focal").override(
        "train.loss.alpha", [1.0, 2.0]
    )
    with pytest.raises(ValueError):
        build_loss(cfg, y)
