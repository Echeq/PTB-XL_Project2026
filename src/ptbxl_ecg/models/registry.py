"""Model registry: the only place that maps a config name to a class."""

from __future__ import annotations

from torch import nn

from ..core.config import Config
from ..core.constants import N_LEADS
from ..domain.labels import NUM_LABELS
from .resnet1d import ResNet1D, count_parameters
from .seresnet1d import SEResNet1D

__all__ = ["build_model", "count_parameters"]


def build_model(cfg: Config) -> nn.Module:
    """Instantiate the model described by ``cfg.model``."""
    name = str(cfg.get("model.name"))
    if name == "resnet1d":
        return ResNet1D(
            n_leads=N_LEADS,
            n_classes=NUM_LABELS,
            base_channels=int(cfg.get("model.base_channels")),
            blocks=tuple(int(value) for value in cfg.get("model.blocks")),
            kernel_size=int(cfg.get("model.kernel_size")),
            dropout=float(cfg.get("model.dropout")),
        )
    if name == "seresnet1d":
        return SEResNet1D(
            n_leads=N_LEADS,
            n_classes=NUM_LABELS,
            base_channels=int(cfg.get("model.base_channels")),
            blocks=tuple(int(value) for value in cfg.get("model.blocks")),
            kernel_size=int(cfg.get("model.kernel_size")),
            dropout=float(cfg.get("model.dropout")),
            se_reduction=int(cfg.get("model.se_reduction", 16)),
        )
    raise ValueError(f"unknown model: {name}")
