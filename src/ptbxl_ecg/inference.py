"""Shared inference helper (used by training validation and by evaluation)."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader


@torch.no_grad()
def predict_probs(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(y_true uint8, y_prob float32)`` for a whole loader."""
    model.eval()
    targets: list[np.ndarray] = []
    probabilities: list[np.ndarray] = []

    for signals, labels in loader:
        logits = model(signals.to(device, non_blocking=True))
        probabilities.append(torch.sigmoid(logits).cpu().numpy())
        targets.append(labels.numpy())

    y_true = np.concatenate(targets).astype(np.uint8)
    y_prob = np.concatenate(probabilities).astype(np.float32)
    return y_true, y_prob
