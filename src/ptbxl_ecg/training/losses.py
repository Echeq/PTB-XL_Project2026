"""Loss construction, including the class-weighting and focal-loss experiments."""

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


class FocalLoss(nn.Module):
    """Multi-label focal loss on raw logits (Lin et al., 2018).

    ``FL = -alpha_t * (1 - p_t)^gamma * BCE(logits, targets)`` computed per
    element in the standard logit-space formulation: ``p = sigmoid(logit)``,
    ``p_t = p`` where the target is 1 and ``1 - p`` otherwise. ``gamma = 2.0``
    is the value from the paper and is used unchanged in the config; this
    ablation performs no hyperparameter tuning.

    Args:
        gamma: Focusing parameter; 0 recovers plain BCE.
        alpha: Optional per-class balancing weights (tensor of shape
            ``(n_classes,)``). ``None`` means alpha_t = 1 for every element.
            alpha is applied per class: ``alpha_t = alpha`` for positives and
            ``1 - alpha`` for negatives, as in the paper.
        reduction: ``"mean"`` (default, averaged over all elements),
            ``"sum"``, or ``"none"``.
        eps: Numerical guard clamping ``p`` to ``[eps, 1 - eps]``.
    """

    def __init__(
        self,
        gamma: float = 2.0,
        alpha: torch.Tensor | np.ndarray | None = None,
        reduction: str = "mean",
        eps: float = 1e-7,
    ) -> None:
        super().__init__()
        if reduction not in {"mean", "sum", "none"}:
            raise ValueError(f"invalid reduction: {reduction!r}")
        if gamma < 0:
            raise ValueError(f"gamma must be >= 0, got {gamma}")
        self.gamma = float(gamma)
        self.reduction = reduction
        self.eps = float(eps)
        self.register_buffer(
            "alpha",
            None if alpha is None else torch.as_tensor(alpha, dtype=torch.float32),
        )

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets = targets.to(logits.dtype)
        p = torch.sigmoid(logits)
        # Epsilon guards keep log/pow numerically stable for extreme logits.
        p = p.clamp(self.eps, 1.0 - self.eps)
        p_t = targets * p + (1.0 - targets) * (1.0 - p)
        bce = nn.functional.binary_cross_entropy_with_logits(
            logits, targets, reduction="none"
        )
        focal_term = (1.0 - p_t).pow(self.gamma) * bce
        if self.alpha is not None:
            alpha = self.alpha.to(logits.dtype)
            if alpha.ndim != 1 or alpha.shape[0] != logits.shape[-1]:
                raise ValueError(
                    f"alpha must have shape ({logits.shape[-1]},), got {tuple(alpha.shape)}"
                )
            alpha_t = targets * alpha + (1.0 - targets) * (1.0 - alpha)
            focal_term = alpha_t * focal_term
        if self.reduction == "mean":
            return focal_term.mean()
        if self.reduction == "sum":
            return focal_term.sum()
        return focal_term


def build_loss(cfg: Config, y_train: np.ndarray) -> tuple[nn.Module, dict[str, Any]]:
    """Return the criterion and a dict describing it (for the run metadata)."""
    loss_type = cfg.get("train.loss.type", None)
    if loss_type == "focal":
        gamma = float(cfg.get("train.loss.gamma", 2.0))
        alpha = cfg.get("train.loss.alpha", None)
        if alpha is not None:
            alpha_tensor = torch.tensor(np.asarray(alpha, dtype=np.float32))
            if alpha_tensor.shape != (y_train.shape[1],):
                raise ValueError(
                    f"alpha must be null or {y_train.shape[1]} numbers, got {alpha}"
                )
            alpha_info: list[float] | None = [float(a) for a in alpha_tensor]
        else:
            alpha_tensor = None
            alpha_info = None
        info = {"type": "focal", "gamma": gamma, "alpha": alpha_info}
        return FocalLoss(gamma=gamma, alpha=alpha_tensor), info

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
