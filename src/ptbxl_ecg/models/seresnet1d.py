"""SE-ResNet1D: the project's ResNet1D with squeeze-and-excitation gating.

Architecture is identical to :class:`~ptbxl_ecg.models.resnet1d.ResNet1D`
(same stem, same stage widths, same head); the only change is a
squeeze-and-excitation (SE) gate inside every residual block, after the second
convolution and before the residual addition. The SE gate performs global
average pooling over time (squeeze), a low-rank FC bottleneck
(excitation, reduction ``r``), and a sigmoid that re-weights the channels, so
the network can learn which feature channels matter per sample while the
12-lead input and the temporal convolutions stay untouched.

Parameter budget: with ``base_channels=32`` and ``reduction=16`` the SE gates
add only a few thousand parameters on top of the 359,749 of the base model,
keeping the comparison at a matched budget (~±10 %).
"""

from __future__ import annotations

from typing import Sequence

import torch
from torch import nn

from .resnet1d import BasicBlock1D, ResNet1D, _norm, count_parameters

__all__ = ["SEResNet1D", "SEGate1D", "SEBasicBlock1D", "count_parameters"]


class SEGate1D(nn.Module):
    """Squeeze-and-excitation gate for ``(batch, channels, time)`` input.

    Squeeze: global average pooling over time. Excitation: two FC layers
    (``C -> C//r -> C``) with ReLU and a sigmoid. The sigmoid output is
    broadcast over time and multiplies the input channels.
    """

    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        hidden = max(1, channels // reduction)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc1 = nn.Linear(channels, hidden)
        self.fc2 = nn.Linear(hidden, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        squeezed = self.pool(x).squeeze(-1)  # (batch, channels)
        gate = self.fc2(torch.relu(self.fc1(squeezed)))
        gate = torch.sigmoid(gate).unsqueeze(-1)  # (batch, channels, 1)
        return x * gate


class SEBasicBlock1D(BasicBlock1D):
    """BasicBlock1D with an SE gate before the residual addition."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 5,
        stride: int = 1,
        norm: str = "batch",
        se_reduction: int = 16,
    ) -> None:
        super().__init__(in_channels, out_channels, kernel_size, stride, norm)
        self.se = SEGate1D(out_channels, se_reduction)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        out = self.act(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        out = self.se(out)
        return self.act(out + residual)


class SEResNet1D(ResNet1D):
    """ResNet1D with SE gating in every residual block.

    Identical constructor surface to :class:`~ptbxl_ecg.models.resnet1d.ResNet1D`
    plus ``se_reduction``; stages and head are wired exactly the same way, so
    Grad-CAM (``model.stages[-1]``) and the training/evaluation code work
    without changes.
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
        se_reduction: int = 16,
    ) -> None:
        nn.Module.__init__(self)
        if len(blocks) != 4:
            raise ValueError("blocks must have four entries (one per stage)")

        self.se_reduction = int(se_reduction)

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
                    SEBasicBlock1D(
                        in_channels,
                        width,
                        kernel_size=5,
                        stride=block_stride,
                        norm=norm,
                        se_reduction=self.se_reduction,
                    )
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
