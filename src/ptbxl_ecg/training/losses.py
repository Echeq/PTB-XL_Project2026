"""Loss construction, including the class-weighting experiment."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import nn

from ..core.config import Config


def pos_weight_from_targets(y: np.ndarray) -> np.ndarray:
    """``n_negatives / n_positives`` per class, clipped to [0.1, 100].

    Computed on the **training split only**: using val/test here would leak the
    label distribution of the evaluation data into the loss.
    """
    positives = np.asarray(y).sum(axis=0).astype(np.float64)
    total = float(len(y))
    negatives = total - positives
    positives = np.maximum(positives, 1.0)
    weights = negatives / positives
    return np.clip(weights, 0.1, 100.0).astype(np.float32)


def build_loss(cfg: Config, y_train: np.ndarray) -> tuple[nn.Module, dict[str, Any]]:
    """Return the criterion and a dict describing it (for the run metadata)."""
    raw = cfg.get("train.loss.pos_weight", None)

    if raw is None or raw is False:
        return nn.BCEWithLogitsLoss(), {"type": "bce", "pos_weight": None}

    if isinstance(raw, str) and raw.lower() == "auto":
        weights = pos_weight_from_targets(y_train)
        info = {"type": "bce_pos_weight", "pos_weight": [float(w) for w in weights]}
        return nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(weights, dtype=torch.float32)
        ), info

    weights = np.asarray(raw, dtype=np.float32)
    if weights.shape != (y_train.shape[1],):
        raise ValueError(
            f"pos_weight must be 'auto' or {y_train.shape[1]} numbers, got {weights}"
        )
    info = {"type": "bce_pos_weight", "pos_weight": [float(w) for w in weights]}
    return nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weights)), info
