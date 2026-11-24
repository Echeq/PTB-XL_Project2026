"""Figures for the report and the slides (Agg backend, no interactive windows)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve  # noqa: E402

from ..domain.labels import LABELS  # noqa: E402

DPI = 200
_COLORS = plt.get_cmap("tab10").colors


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


def roc_curves(y_true: np.ndarray, y_prob: np.ndarray, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(6, 5))
    for index, label in enumerate(LABELS):
        fpr, tpr, _ = roc_curve(y_true[:, index], y_prob[:, index])
        ax.plot(fpr, tpr, color=_COLORS[index], label=label, linewidth=1.6)
    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC per class")
    ax.legend(loc="lower right", fontsize=8)
    return _save(fig, path)


def pr_curves(y_true: np.ndarray, y_prob: np.ndarray, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(6, 5))
    for index, label in enumerate(LABELS):
        precision, recall, _ = precision_recall_curve(y_true[:, index], y_prob[:, index])
        prevalence = float(y_true[:, index].mean())
        ax.plot(recall, precision, color=_COLORS[index], label=label, linewidth=1.6)
        ax.axhline(prevalence, color=_COLORS[index], linestyle=":", linewidth=0.7, alpha=0.6)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-recall per class (dotted = prevalence)")
    ax.legend(loc="upper right", fontsize=8)
    return _save(fig, path)


def confusion_matrices(
    y_true: np.ndarray, y_pred: np.ndarray, path: Path
) -> Path:
    fig, axes = plt.subplots(1, len(LABELS), figsize=(3 * len(LABELS), 3))
    for index, label in enumerate(LABELS):
        matrix = confusion_matrix(y_true[:, index], y_pred[:, index], labels=[0, 1])
        ax = axes[index]
        ax.imshow(matrix, cmap="Blues")
        for row in range(2):
            for column in range(2):
                ax.text(
                    column,
                    row,
                    str(matrix[row, column]),
                    ha="center",
                    va="center",
                    color="black" if matrix[row, column] < matrix.max() / 2 else "white",
                    fontsize=9,
                )
        ax.set_title(label, fontsize=10)
        ax.set_xticks([0, 1], ["pred 0", "pred 1"], fontsize=8)
        ax.set_yticks([0, 1], ["true 0", "true 1"], fontsize=8)
    fig.suptitle("Confusion matrices at the selected thresholds")
    return _save(fig, path)


def training_curves(history_path: Path, path: Path) -> Path:
    history = pd.read_csv(history_path)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    axes[0].plot(history["epoch"], history["train_loss"], label="train")
    axes[0].plot(history["epoch"], history["val_loss"], label="val")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("BCE loss")
    axes[0].legend(fontsize=8)
    axes[1].plot(history["epoch"], history["val_auroc_macro"], color="C2")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Macro AUROC (val)")
    return _save(fig, path)


def label_distribution(label_stats_path: Path, path: Path) -> Path:
    stats = pd.read_csv(label_stats_path)
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.bar(stats["label"], stats["positives"], color=_COLORS[: len(stats)])
    for index, value in enumerate(stats["positives"]):
        ax.text(index, value, f"{int(value):,}", ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("Records with the label")
    ax.set_title("Label distribution (all records with a diagnostic statement)")
    return _save(fig, path)


def cooccurrence_heatmap(counts_path: Path, path: Path) -> Path:
    counts = pd.read_csv(counts_path, index_col=0)
    fig, ax = plt.subplots(figsize=(5, 4))
    image = ax.imshow(counts.to_numpy(), cmap="Blues")
    ax.set_xticks(range(len(counts)), counts.columns, fontsize=8)
    ax.set_yticks(range(len(counts)), counts.index, fontsize=8)
    for row in range(len(counts)):
        for column in range(len(counts)):
            value = int(counts.iloc[row, column])
            ax.text(
                column,
                row,
                f"{value:,}",
                ha="center",
                va="center",
                fontsize=7,
                color="white" if value > counts.to_numpy().max() / 2 else "black",
            )
    fig.colorbar(image, ax=ax, fraction=0.046)
    ax.set_title("Label co-occurrence (counts)")
    return _save(fig, path)
