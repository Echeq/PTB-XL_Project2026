"""1D residual network for 12-lead ECG windows.

Small on purpose: the project trains on CPU, and the assignment rewards a correct
and well-evaluated model rather than a large one. Output are logits (no sigmoid),
so training uses `BCEWithLogitsLoss`.
"""

from __future__ import annotations

from typing import Sequence

import torch
from torch import nn


def _norm(kind: str, channels: int) -> nn.Module:
    """BatchNorm is faster; GroupNorm is the fallback for tiny batches."""
    if kind == "group":
        groups = 8 if channels % 8 == 0 else 4
        return nn.GroupNorm(groups, channels)
    return nn.BatchNorm1d(channels)


class BasicBlock1D(nn.Module):
    """Two convolutions plus a shortcut, as in ResNet but along time."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 5,
        stride: int = 1,
        norm: str = "batch",
    ) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.conv1 = nn.Conv1d(
            in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=False
        )
        self.norm1 = _norm(norm, out_channels)
        self.conv2 = nn.Conv1d(
            out_channels, out_channels, kernel_size, padding=padding, bias=False
        )
        self.norm2 = _norm(norm, out_channels)
        self.act = nn.ReLU(inplace=True)

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, 1, stride=stride, bias=False),
                _norm(norm, out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        out = self.act(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        return self.act(out + residual)


class ResNet1D(nn.Module):
    """Residual CNN over ``(batch, 12, 1000)``.

    Parameters
    ----------
    n_leads, n_classes:
        Input channels and output logits.
    base_channels:
        Width of the first stage (32 gives ~0.7 M parameters).
    blocks:
        Number of residual blocks per stage.
    """

    def __init__(
        self,
        n_leads: int = 12,
        n_classes: int = 5,
        base_channels: int = 32,
        blocks: Sequence[int] = (1, 1, 1, 1),
        kernel_size: int = 7,
        dropout: float = 0.3,
        norm: str = "batch",
    ) -> None:
        super().__init__()
        if len(blocks) != 4:
            raise ValueError("blocks must have four entries (one per stage)")

        widths = [
            base_channels,
            base_channels * 2,
            base_channels * 4,
            base_channels * 4,
        ]

        self.stem = nn.Sequential(
            nn.Conv1d(n_leads, widths[0], kernel_size, stride=2, padding=kernel_size // 2, bias=False),
            _norm(norm, widths[0]),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
        )

        stages: list[nn.Module] = []
        in_channels = widths[0]
        for stage_index, (width, n_blocks) in enumerate(zip(widths, blocks)):
            stride = 1 if stage_index == 0 else 2
            stage: list[nn.Module] = []
            for block_index in range(n_blocks):
                block_stride = stride if block_index == 0 else 1
                stage.append(
                    BasicBlock1D(in_channels, width, kernel_size=5, stride=block_stride, norm=norm)
                )
                in_channels = width
            stages.append(nn.Sequential(*stage))
        self.stages = nn.Sequential(*stages)

        self.head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(in_channels, n_classes),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv1d):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
            elif isinstance(module, (nn.BatchNorm1d, nn.GroupNorm)):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return logits of shape ``(batch, n_classes)``."""
        x = self.stem(x)
        x = self.stages(x)
        return self.head(x)


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
