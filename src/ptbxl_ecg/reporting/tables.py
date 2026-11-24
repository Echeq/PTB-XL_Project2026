"""Markdown table rendering (single place, so every table looks the same)."""

from __future__ import annotations

import pandas as pd


def markdown_table(frame: pd.DataFrame, floatfmt: str = ".4f", index: bool = False) -> str:
    """Render a DataFrame as a GitHub-flavoured Markdown table."""
    formatted = frame.copy()
    for column in formatted.columns:
        if pd.api.types.is_float_dtype(formatted[column]):
            formatted[column] = formatted[column].map(
                lambda value: "" if pd.isna(value) else format(float(value), floatfmt)
            )
    return formatted.to_markdown(index=index)


def render_metric_row(row: dict, fmt: str = ".4f") -> str:
    """One compact row for slide tables: ``0.9123 | 0.8455 | ...``."""
    keys = ("auroc", "auprc", "precision", "recall", "f1")
    return " | ".join(format(float(row[key]), fmt) for key in keys)
