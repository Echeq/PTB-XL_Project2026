"""Model contract: shapes, parameter budget, and config wiring."""

from __future__ import annotations

import pytest
import torch

from ptbxl_ecg.core.config import Config
from ptbxl_ecg.models.registry import build_model
from ptbxl_ecg.models.resnet1d import ResNet1D, count_parameters


def test_forward_shape_and_dtype() -> None:
    model = ResNet1D(base_channels=8, blocks=(1, 1, 1, 1), dropout=0.0)
    logits = model(torch.zeros(2, 12, 1000))
    assert logits.shape == (2, 5)
    assert logits.dtype == torch.float32


def test_parameter_budget() -> None:
    model = ResNet1D(base_channels=32, blocks=(1, 1, 1, 1))
    parameters = count_parameters(model)
    assert 2e5 < parameters < 3e6, f"unexpected size: {parameters}"


def test_invalid_blocks_rejected() -> None:
    with pytest.raises(ValueError):
        ResNet1D(blocks=(1, 1, 1))


def test_registry_uses_config() -> None:
    cfg = Config.load().override("model.base_channels", 16)
    model = build_model(cfg)
    assert isinstance(model, ResNet1D)
    assert model(torch.zeros(1, 12, 1000)).shape == (1, 5)


def test_unknown_model_name_rejected() -> None:
    cfg = Config.load().override("model.name", "transformer")
    with pytest.raises(ValueError):
        build_model(cfg)
