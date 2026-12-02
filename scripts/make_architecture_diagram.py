"""Generate a compact, factual block diagram of the ResNet1D model.

Structure is transcribed from ``src/ptbxl_ecg/models/resnet1d.py`` and the base
run configuration (``base_channels=32, blocks=(1,1,1,1), kernel_size=7,
dropout=0.3``). Re-run with:

    .venv/bin/python scripts/make_architecture_diagram.py \
        --out reports/figures/resnet1d_base/architecture_diagram.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

# Factual pipeline of the base configuration (input 12 x 1000).
STAGES = [
    ("Input", "12 × 1000"),
    ("Stem\nConv1d k7 s2 + BN + ReLU\nMaxPool k3 s2", "32 × 250"),
    ("Stage 1\n1 × BasicBlock k5 s1", "32 × 250"),
    ("Stage 2\n1 × BasicBlock k5 s2", "64 × 125"),
    ("Stage 3\n1 × BasicBlock k5 s2", "128 × 63"),
    ("Stage 4\n1 × BasicBlock k5 s2", "128 × 32"),
    ("Head\nAvgPool → Dropout 0.3\nLinear 128 → 5", "5 logits"),
]

BOX_W = 1.42
BOX_H = 1.05
GAP = 0.28


def _draw(out_path: Path) -> None:
    total_w = len(STAGES) * BOX_W + (len(STAGES) - 1) * GAP
    fig, ax = plt.subplots(figsize=(5.5, 1.9), dpi=200)
    ax.set_xlim(-0.06, total_w + 0.06)
    ax.set_ylim(-0.42, BOX_H + 0.60)
    ax.axis("off")

    x = 0.0
    centers = []
    for index, (label, shape) in enumerate(STAGES):
        face = "#e8eef7" if index not in (0, len(STAGES) - 1) else "#f2f2f2"
        box = FancyBboxPatch(
            (x, 0.28),
            BOX_W,
            BOX_H,
            boxstyle="round,pad=0.02,rounding_size=0.06",
            linewidth=0.9,
            edgecolor="#4a5a6a",
            facecolor=face,
        )
        ax.add_patch(box)
        ax.text(
            x + BOX_W / 2,
            0.28 + BOX_H * 0.62,
            label,
            ha="center",
            va="center",
            fontsize=5.4,
            linespacing=1.25,
        )
        ax.text(
            x + BOX_W / 2,
            0.28 + BOX_H * 0.13,
            shape,
            ha="center",
            va="center",
            fontsize=5.2,
            color="#3a4a5a",
            style="italic",
        )
        centers.append(x)
        x += BOX_W + GAP

    for index in range(len(STAGES) - 1):
        start = centers[index] + BOX_W + 0.03
        end = centers[index + 1] - 0.03
        ax.add_patch(
            FancyArrowPatch(
                (start, 0.28 + BOX_H / 2),
                (end, 0.28 + BOX_H / 2),
                arrowstyle="-|>",
                mutation_scale=7,
                linewidth=0.9,
                color="#4a5a6a",
            )
        )

    ax.text(
        total_w / 2,
        0.10,
        "Each BasicBlock: Conv1d + BN + ReLU + Conv1d + BN, with identity/1×1 shortcut. "
        "SE variant adds channel attention (r = 16).",
        ha="center",
        va="center",
        fontsize=5.0,
        color="#4a5a6a",
    )

    fig.tight_layout(pad=0.15)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("reports/figures/resnet1d_base/architecture_diagram.png"),
    )
    args = parser.parse_args()
    _draw(args.out)
    print(f"architecture diagram written to {args.out}")


if __name__ == "__main__":
    main()
