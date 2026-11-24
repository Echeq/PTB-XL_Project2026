"""Label construction: SCP codes -> the five diagnostic superclasses.

This module is the single source of truth for label order. The rule implemented
here is exactly the one required by the assignment:

    1. keep rows of ``scp_statements.csv`` with ``diagnostic == 1``;
    2. map their ``diagnostic_class`` to one of ``LABELS``;
    3. for each record, the label is 1 if ANY of its ``scp_codes`` maps to that
       superclass (binary OR, never a count).

Nothing here reads files: the caller passes DataFrames, which keeps the logic
trivial to test with synthetic data.
"""

from __future__ import annotations

import ast
from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable, Mapping

import numpy as np
import pandas as pd

#: Canonical label order. Used by every CSV, figure, report and slide.
LABELS: tuple[str, ...] = ("NORM", "MI", "STTC", "CD", "HYP")
NUM_LABELS: int = len(LABELS)
LABEL_INDEX: dict[str, int] = {label: index for index, label in enumerate(LABELS)}


class LabelMappingError(ValueError):
    """The SCP statement table cannot be mapped onto ``LABELS``."""


@dataclass
class LabelBuildReport:
    """Counters that must be reported in the experiment report.

    Silent cleaning is a grading risk; every dropped or ignored code is counted
    here so the report can state the exact numbers.
    """

    n_records: int = 0
    n_with_diagnostic: int = 0
    n_without_diagnostic: int = 0
    n_parse_errors: int = 0
    n_zero_likelihood_records: int = 0
    #: Codes present in scp_statements.csv but with diagnostic == 0 (expected:
    #: rhythm/form statements). Counted, not an error.
    non_diagnostic_codes: Counter = field(default_factory=Counter)
    #: Codes absent from scp_statements.csv. Should be empty; if not, the
    #: mapping may be incomplete and the report must say so.
    unknown_codes: Counter = field(default_factory=Counter)
    codes_per_record: dict[int, int] = field(default_factory=dict)

    @property
    def n_unknown_codes(self) -> int:
        return int(sum(self.unknown_codes.values()))

    @property
    def n_non_diagnostic_codes(self) -> int:
        return int(sum(self.non_diagnostic_codes.values()))

    def as_dict(self) -> dict[str, object]:
        return {
            "n_records": self.n_records,
            "n_with_diagnostic": self.n_with_diagnostic,
            "n_without_diagnostic": self.n_without_diagnostic,
            "n_parse_errors": self.n_parse_errors,
            "n_zero_likelihood_records": self.n_zero_likelihood_records,
            "n_non_diagnostic_codes": self.n_non_diagnostic_codes,
            "n_unknown_codes": self.n_unknown_codes,
            "non_diagnostic_codes": dict(self.non_diagnostic_codes.most_common(20)),
            "unknown_codes": dict(self.unknown_codes.most_common(20)),
        }


def parse_scp_codes(value: object) -> dict[str, float]:
    """Parse the ``scp_codes`` column.

    PTB-XL stores a Python dict literal in a CSV cell, e.g.
    ``{'NORM': 100.0, 'SR': 0.0}``. Already-parsed dicts are passed through so
    the function is idempotent.
    """
    if isinstance(value, dict):
        return {str(code): float(likelihood) for code, likelihood in value.items()}
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return {}
    text = str(value).strip()
    if not text:
        return {}
    parsed = ast.literal_eval(text)
    if not isinstance(parsed, dict):
        raise ValueError(f"scp_codes is not a dict literal: {text!r}")
    return {str(code): float(likelihood) for code, likelihood in parsed.items()}


def superclass_map(scp_statements: pd.DataFrame) -> dict[str, str]:
    """Build ``{scp_code: superclass}`` from diagnostic statements only."""
    required = {"diagnostic", "diagnostic_class"}
    missing = required - set(scp_statements.columns)
    if missing:
        raise LabelMappingError(f"scp_statements.csv lacks columns: {sorted(missing)}")

    diagnostic_only = scp_statements[scp_statements["diagnostic"] == 1]
    mapping = (
        diagnostic_only["diagnostic_class"]
        .dropna()
        .astype(str)
        .to_dict()  # index is the SCP code
    )
    unexpected = set(mapping.values()) - set(LABELS)
    if unexpected:
        raise LabelMappingError(
            f"diagnostic_class values outside {LABELS}: {sorted(unexpected)}"
        )
    if not mapping:
        raise LabelMappingError("no diagnostic statements found in scp_statements.csv")
    return mapping


def build_targets(codes: Mapping[str, float], mapping: Mapping[str, str]) -> np.ndarray:
    """Return a ``(5,)`` uint8 vector for one record's SCP codes."""
    target = np.zeros(NUM_LABELS, dtype=np.uint8)
    for code in codes:
        superclass = mapping.get(code)
        if superclass is not None:
            target[LABEL_INDEX[superclass]] = 1
    return target


def target_matrix(
    codes_series: Iterable[Mapping[str, float]], mapping: Mapping[str, str]
) -> np.ndarray:
    """Stack per-record targets into ``(N, 5)``."""
    rows = [build_targets(codes, mapping) for codes in codes_series]
    if not rows:
        return np.zeros((0, NUM_LABELS), dtype=np.uint8)
    return np.vstack(rows).astype(np.uint8)


def build_label_frame(
    metadata: pd.DataFrame,
    scp_statements: pd.DataFrame,
) -> tuple[pd.DataFrame, LabelBuildReport]:
    """Build the label table used by every downstream stage.

    Parameters
    ----------
    metadata:
        Contents of ``ptbxl_database.csv`` indexed by ``ecg_id``.
    scp_statements:
        Contents of ``scp_statements.csv`` indexed by SCP code.

    Returns
    -------
    (labels, report)
        ``labels`` has one row per record, the five label columns in ``LABELS``
        order, plus ``n_labels`` and ``has_diagnostic``. ``report`` carries the
        counters required by the report.
    """
    missing = {"patient_id", "strat_fold", "filename_lr", "scp_codes"} - set(
        metadata.columns
    )
    if missing:
        raise LabelMappingError(f"ptbxl_database.csv lacks columns: {sorted(missing)}")

    mapping = superclass_map(scp_statements)
    known_codes = {str(code) for code in scp_statements.index}
    parsed_codes: list[dict[str, float]] = []
    report = LabelBuildReport(n_records=len(metadata))

    for raw in metadata["scp_codes"]:
        try:
            codes = parse_scp_codes(raw)
        except (ValueError, SyntaxError):
            report.n_parse_errors += 1
            codes = {}
        parsed_codes.append(codes)

    targets = target_matrix(parsed_codes, mapping)

    frame = pd.DataFrame(
        {
            "ecg_id": metadata.index.astype(int),
            "patient_id": metadata["patient_id"].astype(int).to_numpy(),
            "strat_fold": metadata["strat_fold"].astype(int).to_numpy(),
            "filename_lr": metadata["filename_lr"].astype(str).to_numpy(),
        }
    )
    for column in ("age", "sex", "report"):
        if column in metadata.columns:
            frame[column] = metadata[column].to_numpy()

    for index, label in enumerate(LABELS):
        frame[label] = targets[:, index]

    frame["n_labels"] = targets.sum(axis=1).astype(int)
    frame["has_diagnostic"] = frame["n_labels"] > 0

    report.n_with_diagnostic = int(frame["has_diagnostic"].sum())
    report.n_without_diagnostic = int((~frame["has_diagnostic"]).sum())
    report.codes_per_record = {
        int(n): int(count)
        for n, count in frame["n_labels"].value_counts().sort_index().items()
    }
    for codes in parsed_codes:
        if codes and all(likelihood == 0 for likelihood in codes.values()):
            report.n_zero_likelihood_records += 1
        for code in codes:
            if code not in known_codes:
                report.unknown_codes[code] += 1
            elif code not in mapping:
                report.non_diagnostic_codes[code] += 1

    return frame, report


def label_counts(frame: pd.DataFrame) -> pd.DataFrame:
    """Positive counts and percentages per label, in canonical order."""
    total = max(len(frame), 1)
    rows = []
    for label in LABELS:
        positives = int(frame[label].sum())
        rows.append(
            {
                "label": label,
                "positives": positives,
                "percent": 100.0 * positives / total,
            }
        )
    return pd.DataFrame(rows)


def cooccurrence(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """5x5 co-occurrence counts and row-normalised percentages."""
    matrix = frame[list(LABELS)].to_numpy().astype(np.int64)
    counts = matrix.T @ matrix
    counts_frame = pd.DataFrame(counts, index=list(LABELS), columns=list(LABELS))
    with np.errstate(divide="ignore", invalid="ignore"):
        percentages = np.where(
            np.diag(counts)[:, None] > 0,
            100.0 * counts / np.diag(counts)[:, None],
            0.0,
        )
    percentages_frame = pd.DataFrame(
        percentages, index=list(LABELS), columns=list(LABELS)
    )
    return counts_frame, percentages_frame


def top_scp_codes(
    metadata: pd.DataFrame, scp_statements: pd.DataFrame, n: int = 20
) -> pd.DataFrame:
    """Most frequent SCP codes and their superclass (``None`` if not diagnostic)."""
    mapping = superclass_map(scp_statements)
    counter: Counter = Counter()
    for raw in metadata["scp_codes"]:
        try:
            counter.update(parse_scp_codes(raw).keys())
        except (ValueError, SyntaxError):
            continue
    rows = [
        {"scp_code": code, "count": count, "superclass": mapping.get(code)}
        for code, count in counter.most_common(n)
    ]
    return pd.DataFrame(rows)
