"""SE-ResNet1D contract: shapes, SE gating, parameter budget, registry wiring."""

from __future__ import annotations

import torch

from ptbxl_ecg.core.config import Config
from ptbxl_ecg.models.registry import build_model
from ptbxl_ecg.models.resnet1d import ResNet1D, count_parameters
from ptbxl_ecg.models.seresnet1d import SEGate1D, SEResNet1D

# Parameter budget for the matched comparison against resnet1d_base.
BASE_PARAMS = 359_749
BUDGET_RELATIVE_TOLERANCE = 0.10


def test_forward_shape_and_dtype() -> None:
    model = SEResNet1D(base_channels=8, blocks=(1, 1, 1, 1), dropout=0.0)
    logits = model(torch.zeros(2, 12, 1000))
    assert logits.shape == (2, 5)
    assert logits.dtype == torch.float32


def test_se_gate_reweights_channels() -> None:
    """Squeeze produces one scale per channel, broadcast over time, != 1."""
    gate = SEGate1D(channels=32, reduction=16)
    gate.eval()
    x = torch.ones(2, 32, 50)
    out = gate(x)
    assert out.shape == x.shape
    # Squeeze collapses time: the gate is constant per channel/sample.
    assert torch.allclose(out.std(dim=-1), torch.zeros(2, 32), atol=1e-6)
    # With default init the excitation output is not the identity (scale 1).
    assert not torch.allclose(out, x, atol=1e-4)
    # Gate values live in (0, 1) by construction of the sigmoid.
    assert (out >= 0.0).all() and (out <= 1.0 + 1e-6).all()


def test_se_gate_changes_block_output() -> None:
    """The same block with the gate disabled must differ from the gated one."""
    model = SEResNet1D(base_channels=8, blocks=(1, 1, 1, 1), dropout=0.0)
    model.eval()
    x = torch.randn(2, 12, 1000)

    gated = model(x)
    # Neutralize every SE gate (sigmoid output -> 1) by zeroing fc2 and
    # pushing fc1 through the ReLU/sigmoid to saturate at 1.
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, SEGate1D):
                module.fc1.weight.zero_()
                module.fc1.bias.zero_()
                module.fc2.weight.zero_()
                module.fc2.bias.fill_(6.0)  # sigmoid(6) ~= 0.9975, ~identity
    neutral = model(x)
    assert not torch.allclose(gated, neutral, atol=1e-4)


def test_parameter_budget_matched() -> None:
    model = SEResNet1D(base_channels=32, blocks=(1, 1, 1, 1))
    parameters = count_parameters(model)
    assert (
        abs(parameters - BASE_PARAMS) / BASE_PARAMS <= BUDGET_RELATIVE_TOLERANCE
    ), f"parameter count {parameters} is outside ±10% of base ({BASE_PARAMS})"


def test_registry_resolves_seresnet1d() -> None:
    cfg = Config.load().override("model.name", "seresnet1d")
    model = build_model(cfg)
    assert isinstance(model, SEResNet1D)
    assert model(torch.zeros(1, 12, 1000)).shape == (1, 5)


def test_registry_resolves_config_file() -> None:
    cfg = Config.load("configs/exp_seresnet.yaml")
    model = build_model(cfg)
    assert isinstance(model, SEResNet1D)
    assert model.se_reduction == 16
    assert not isinstance(build_model(Config.load("configs/base.yaml")), SEResNet1D)


def test_still_a_resnet1d_structurally() -> None:
    """Same stage layout as ResNet1D so Grad-CAM (stages[-1]) keeps working."""
    base = ResNet1D(base_channels=32, blocks=(1, 1, 1, 1))
    se = SEResNet1D(base_channels=32, blocks=(1, 1, 1, 1))
    assert len(se.stem) == len(base.stem)
    assert len(se.stages) == len(base.stages) == 4
    assert len(se.head) == len(base.head)
