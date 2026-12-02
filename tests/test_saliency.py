"""Saliency contract: hook wiring, map shapes, occlusion, figures, control rule."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from ptbxl_ecg.analysis.saliency import (
    find_target_layer,
    gradcam_1d,
    occlusion_saliency,
    plot_saliency_overlay,
    select_control_case,
)
from ptbxl_ecg.domain.labels import LABELS
from ptbxl_ecg.models.resnet1d import ResNet1D


@pytest.fixture
def model() -> ResNet1D:
    torch.manual_seed(0)
    net = ResNet1D(base_channels=8, blocks=(1, 1, 1, 1), dropout=0.0)
    net.eval()
    return net


def test_target_layer_is_final_conv_block(model: ResNet1D) -> None:
    assert find_target_layer(model) is model.stages[-1]


def test_gradcam_hook_fires_and_map_shape(model: ResNet1D) -> None:
    x = torch.randn(1, 12, 1000)
    fired: list[tuple[int, ...]] = []
    layer = find_target_layer(model)
    handle = layer.register_forward_hook(
        lambda _m, _i, output: fired.append(tuple(output.shape))
    )
    try:
        saliency = gradcam_1d(model, x, target_class=1, target_layer=layer)
    finally:
        handle.remove()

    assert fired, "forward hook on the final block never fired"
    assert fired[0][0] == 1
    assert saliency.shape == (12, 1000), f"expected (12, T), got {saliency.shape}"
    assert np.isfinite(saliency).all()
    assert saliency.min() >= 0.0
    assert saliency.max() == pytest.approx(1.0, abs=1e-5)


def test_gradcam_accepts_2d_input_and_unmodulated_leads(model: ResNet1D) -> None:
    saliency = gradcam_1d(model, torch.randn(12, 1000), target_class=0)
    assert saliency.shape == (12, 1000)
    broadcast = gradcam_1d(
        model, torch.randn(12, 1000), target_class=0, per_lead_modulation=False
    )
    assert np.allclose(broadcast[0], broadcast[-1]), "rows must be identical without modulation"


def test_occlusion_saliency_on_tiny_tensor(model: ResNet1D) -> None:
    x = torch.randn(12, 64)
    saliency = occlusion_saliency(model, x, target_class=2, window=8, stride=4)
    assert saliency.shape == (12, 64)
    assert np.isfinite(saliency).all()
    assert saliency.min() >= 0.0
    assert saliency.max() <= 1.0


def test_occlusion_rejects_invalid_window(model: ResNet1D) -> None:
    with pytest.raises(ValueError):
        occlusion_saliency(model, torch.randn(12, 64), target_class=0, window=0)


def test_saliency_figure_renders(model: ResNet1D, tmp_path) -> None:
    signal = torch.randn(12, 1000).numpy()
    saliency = gradcam_1d(model, signal, target_class=3)
    path = plot_saliency_overlay(
        signal, saliency, "Grad-CAM | test case | Saliency is suggestive, not causal.",
        tmp_path / "fig.png",
    )
    assert path.exists() and path.stat().st_size > 0


def test_control_case_selection_is_deterministic() -> None:
    preds = pd.DataFrame(
        {
            "ecg_id": [401, 402, 403],
            "y_pred_NORM": [1, 1, 0],
            "y_true_NORM": [1, 0, 0],
            "y_pred_MI": [0, 1, 0],
            "y_true_MI": [0, 1, 0],
            "y_pred_STTC": [0, 0, 1],
            "y_true_STTC": [0, 0, 1],
            "y_pred_CD": [0, 0, 1],
            "y_true_CD": [0, 0, 1],
            "y_pred_HYP": [0, 0, 0],
            "y_true_HYP": [0, 0, 0],
        }
    )
    # Only the first record is fully correct, and the rule is order-based,
    # so repeated calls return the same id.
    assert select_control_case(preds) == 401
    assert select_control_case(preds) == select_control_case(preds)

    all_wrong = preds.copy()
    for column in all_wrong.columns:
        if column.startswith("y_pred_"):
            all_wrong[column] = 1 - all_wrong[column.replace("y_pred_", "y_true_")]
    with pytest.raises(ValueError):
        select_control_case(all_wrong)
