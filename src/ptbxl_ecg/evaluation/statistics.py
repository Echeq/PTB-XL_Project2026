"""Statistical rigor for reported numbers.

Two building blocks:

- :func:`bootstrap_patient_ci` -- percentile confidence intervals for per-class
  and macro AUROC/AUPRC. The resampling unit is the *patient*: all records of a
  patient move together, mirroring the patient-integrity convention enforced by
  :func:`ptbxl_ecg.domain.splits.assert_no_leakage`. Resampling saved test
  predictions is inference-free reweighting of an already frozen evaluation
  set; nothing is fitted on the test data.
- :func:`aggregate_seed_runs` -- mean and sample standard deviation of the
  macro AUROC/AUPRC/F1 across training runs that share an identical config.

A class may be absent in a bootstrap resample, which makes its AUROC/AUPRC
undefined. Such resamples are skipped for that class only, and the fraction of
usable resamples is reported as coverage.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Hashable, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from ..domain.labels import LABELS

__all__ = [
    "BootstrapCI",
    "aggregate_seed_runs",
    "bootstrap_patient_ci",
    "group_indices_by_patient",
    "join_patient_ids",
    "load_test_predictions",
]

METRIC_CHOICES = ("auroc", "auprc")
MACRO_METRICS = ("auroc", "auprc", "f1")


# ---------------------------------------------------------------------------
# patient-level bootstrap confidence intervals
# ---------------------------------------------------------------------------


def _safe_auroc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """AUROC, or NaN when the class is absent (or all-present) in the sample."""
    positives = int(y_true.sum())
    if positives == 0 or positives == y_true.size:
        return float("nan")
    return float(roc_auc_score(y_true, y_prob))


def _safe_auprc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """AUPRC, or NaN when the class is absent (or all-present) in the sample."""
    positives = int(y_true.sum())
    if positives == 0 or positives == y_true.size:
        return float("nan")
    return float(average_precision_score(y_true, y_prob))


_METRIC_FUNCTIONS = {"auroc": _safe_auroc, "auprc": _safe_auprc}


def _macro_of(values: np.ndarray) -> float:
    """Mean over the classes that are defined, NaN when none are."""
    defined = values[~np.isnan(values)]
    return float(defined.mean()) if defined.size else float("nan")


def group_indices_by_patient(patient_ids: Sequence) -> dict[Hashable, np.ndarray]:
    """Map each patient to the record indices belonging to them.

    Insertion order follows the first appearance of each patient so repeated
    calls on identical input are deterministic. Records of one patient are
    never split across groups.
    """
    groups: dict[Hashable, list[int]] = {}
    for index, patient in enumerate(np.asarray(patient_ids).ravel().tolist()):
        groups.setdefault(patient, []).append(index)
    return {patient: np.asarray(indices, dtype=int) for patient, indices in groups.items()}


@dataclass(frozen=True)
class BootstrapCI:
    """Percentile confidence intervals for one metric, per class and macro.

    ``point``/``lower``/``upper``/``coverage`` are ``(L + 1,)`` arrays whose
    last entry is the macro aggregate; ``samples`` is the ``(n_resamples,
    L + 1)`` matrix of per-resample values with NaN where a value was
    undefined (e.g. the class was absent in that resample).
    """

    metric: str
    confidence: float
    n_resamples: int
    labels: tuple[str, ...]
    point: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    coverage: np.ndarray
    samples: np.ndarray
    n_patients: int
    n_records: int

    @property
    def names(self) -> list[str]:
        return [*self.labels, "macro"]

    def to_frame(self) -> pd.DataFrame:
        """One row per class plus ``macro``."""
        return pd.DataFrame(
            {
                "label": self.names,
                "point": self.point,
                "ci_lower": self.lower,
                "ci_upper": self.upper,
                "coverage": self.coverage,
            }
        )

    def as_dict(self) -> dict[str, object]:
        """JSON-safe summary; undefined values become ``None``."""

        def finite(value: float) -> float | None:
            value = float(value)
            return value if np.isfinite(value) else None

        return {
            "metric": self.metric,
            "confidence": self.confidence,
            "n_resamples": self.n_resamples,
            "n_patients": self.n_patients,
            "n_records": self.n_records,
            "rows": [
                {
                    "label": name,
                    "point": finite(point),
                    "ci_lower": finite(lower),
                    "ci_upper": finite(upper),
                    "coverage": finite(coverage),
                }
                for name, point, lower, upper, coverage in zip(
                    self.names, self.point, self.lower, self.upper, self.coverage
                )
            ],
        }


def bootstrap_patient_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    patient_ids: Sequence,
    n_resamples: int = 1000,
    seed: int = 0,
    metric: str = "auroc",
    confidence: float = 0.95,
    labels: Sequence[str] = LABELS,
) -> BootstrapCI:
    """Patient-level bootstrap percentile confidence intervals.

    Parameters
    ----------
    y_true:
        ``(N, L)`` binary ground truth (e.g. the ``y_true_*`` columns of
        ``runs/<run>/preds_test.csv``).
    y_prob:
        ``(N, L)`` predicted probabilities (``y_prob_*`` columns).
    patient_ids:
        Length-``N`` patient identifier per record, joined from
        ``data/processed/labels.csv`` on ``ecg_id``.
    n_resamples:
        Number of bootstrap replicates; each resamples ``P`` patients (with
        replacement) where ``P`` is the number of distinct patients.
    seed:
        Seed for :func:`numpy.random.default_rng`; identical seeds reproduce
        identical intervals.
    metric:
        ``"auroc"`` or ``"auprc"``.
    confidence:
        Interval mass, e.g. ``0.95`` for the 2.5/97.5 percentiles.
    labels:
        Class names in the fixed project order NORM, MI, STTC, CD, HYP.

    A class that is absent in a resample yields NaN for that replicate; the
    class's percentile interval is computed over the defined replicates only
    and ``coverage`` reports their fraction.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    if y_true.ndim != 2 or y_prob.ndim != 2 or y_true.shape != y_prob.shape:
        raise ValueError(f"expected matching (N, L) arrays, got {y_true.shape} and {y_prob.shape}")
    n_records, n_labels = y_true.shape
    if n_labels != len(labels):
        raise ValueError(f"expected {len(labels)} label columns, got {n_labels}")
    if len(patient_ids) != n_records:
        raise ValueError(f"expected {n_records} patient ids, got {len(patient_ids)}")
    if metric not in _METRIC_FUNCTIONS:
        raise ValueError(f"metric must be one of {METRIC_CHOICES}, got {metric!r}")
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be >= 1, got {n_resamples}")

    metric_fn = _METRIC_FUNCTIONS[metric]
    point_classes = np.array(
        [metric_fn(y_true[:, j], y_prob[:, j]) for j in range(n_labels)], dtype=float
    )
    point = np.append(point_classes, _macro_of(point_classes))

    groups = group_indices_by_patient(patient_ids)
    n_patients = len(groups)
    if n_patients < 2:
        raise ValueError(
            f"patient-level bootstrap needs at least 2 patients, got {n_patients}"
        )
    ordered_groups = list(groups.values())

    rng = np.random.default_rng(seed)
    samples = np.full((n_resamples, n_labels + 1), np.nan)
    for replicate in range(n_resamples):
        picked = rng.integers(0, n_patients, size=n_patients)
        index = np.concatenate([ordered_groups[k] for k in picked])
        values = np.array(
            [metric_fn(y_true[index, j], y_prob[index, j]) for j in range(n_labels)],
            dtype=float,
        )
        samples[replicate, :n_labels] = values
        samples[replicate, n_labels] = _macro_of(values)

    alpha = (1.0 - confidence) / 2.0
    lower = np.full(n_labels + 1, np.nan)
    upper = np.full(n_labels + 1, np.nan)
    coverage = np.zeros(n_labels + 1)
    for column in range(n_labels + 1):
        defined = samples[:, column][np.isfinite(samples[:, column])]
        coverage[column] = defined.size / n_resamples
        if defined.size:
            lower[column], upper[column] = np.percentile(
                defined, [100.0 * alpha, 100.0 * (1.0 - alpha)]
            )

    return BootstrapCI(
        metric=metric,
        confidence=confidence,
        n_resamples=n_resamples,
        labels=tuple(labels),
        point=point,
        lower=lower,
        upper=upper,
        coverage=coverage,
        samples=samples,
        n_patients=n_patients,
        n_records=n_records,
    )


# ---------------------------------------------------------------------------
# joining saved predictions to patient ids
# ---------------------------------------------------------------------------


def join_patient_ids(preds: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Attach ``patient_id`` to prediction rows via a 1:1 ``ecg_id`` join."""
    if "ecg_id" not in preds.columns:
        raise ValueError("preds frame is missing the 'ecg_id' column")
    missing = {"ecg_id", "patient_id"} - set(labels.columns)
    if missing:
        raise ValueError(f"labels frame is missing columns: {sorted(missing)}")

    ids = labels.loc[:, ["ecg_id", "patient_id"]].drop_duplicates("ecg_id")
    merged = preds.merge(ids, on="ecg_id", how="left", validate="many_to_one")
    unmatched = merged["patient_id"].isna()
    if unmatched.any():
        examples = merged.loc[unmatched, "ecg_id"].head(5).tolist()
        raise LookupError(
            f"{int(unmatched.sum())} ecg_id values not found in labels, e.g. {examples}"
        )
    return merged


def load_test_predictions(
    run_dir: str | os.PathLike[str],
    labels_csv: str | os.PathLike[str],
    split: str = "test",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load ``preds_<split>.csv`` and join patient ids from a labels CSV.

    Returns ``(y_true, y_prob, patient_ids, ecg_ids)`` in the prediction
    file's row order, with the five label columns in the fixed order
    NORM, MI, STTC, CD, HYP.
    """
    preds_path = Path(run_dir) / f"preds_{split}.csv"
    preds = pd.read_csv(preds_path)
    labels = pd.read_csv(labels_csv)
    merged = join_patient_ids(preds, labels)
    y_true = merged[[f"y_true_{label}" for label in LABELS]].to_numpy(dtype=float)
    y_prob = merged[[f"y_prob_{label}" for label in LABELS]].to_numpy(dtype=float)
    return y_true, y_prob, merged["patient_id"].to_numpy(), merged["ecg_id"].to_numpy()


# ---------------------------------------------------------------------------
# multi-seed aggregation
# ---------------------------------------------------------------------------


def _entry_from_path(path: Path, split: str) -> dict[str, object]:
    summary_path = path / "metrics_summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"{summary_path} missing; not a completed run directory")
    data = json.loads(summary_path.read_text())
    macro = data.get("splits", {}).get(split, {}).get("macro")
    if macro is None:
        raise KeyError(f"{summary_path} has no splits.{split}.macro section")
    return {
        "config": path.name,
        "run": path.name,
        **{name: float(macro[name]) for name in MACRO_METRICS},
    }


def _entry_from_row(row: object, split: str) -> dict[str, object]:
    """Normalize one run specification to ``{config, run, auroc, auprc, f1}``."""
    if isinstance(row, (str, os.PathLike)):
        return _entry_from_path(Path(row), split)
    if isinstance(row, (tuple, list)) and len(row) == 2:
        config, inner = row
        entry = _entry_from_row(inner, split)
        entry["config"] = config
        return entry
    if isinstance(row, Mapping):
        source: Mapping[str, object] = (
            row["metrics"] if isinstance(row.get("metrics"), Mapping) else row
        )
        prefix = "" if "auroc" in source else "macro_"
        values = {}
        for name in MACRO_METRICS:
            key = f"{prefix}{name}"
            if key not in source:
                raise KeyError(f"run row is missing the {key!r} metric")
            values[name] = float(source[key])  # type: ignore[arg-type]
        config = row.get("config", row.get("run", "default"))
        return {"config": config, "run": row.get("run", ""), **values}
    raise TypeError(f"unsupported run row type: {type(row)!r}")


def aggregate_seed_runs(
    run_metric_rows: Sequence[object],
    split: str = "test",
) -> pd.DataFrame:
    """Mean and sample standard deviation of macro metrics across seed runs.

    Parameters
    ----------
    run_metric_rows:
        Each element is one of

        - a mapping with either a ``metrics`` sub-mapping (``{"auroc",
          "auprc", "f1"}``) or flat ``macro_auroc``/``macro_auprc``/
          ``macro_f1`` keys, plus optional ``config`` and ``run`` keys;
        - a path to a run directory, whose ``metrics_summary.json``
          ``splits[split]["macro"]`` section is read (config defaults to the
          directory name);
        - a ``(config, path-or-mapping)`` pair to group path-loaded runs
          under a shared config name.

    split:
        Which split's macro metrics to read from run directories.

    Runs whose ``config`` is identical are aggregated together. The reported
    standard deviation is the sample standard deviation (ddof=1) across
    seeds; a config with a single seed reports 0.0.
    """
    entries = [_entry_from_row(row, split) for row in run_metric_rows]
    configs: list[object] = []
    for entry in entries:
        if entry["config"] not in configs:
            configs.append(entry["config"])

    rows = []
    for config in configs:
        subset = [entry for entry in entries if entry["config"] == config]
        row: dict[str, object] = {"config": config, "n_seeds": len(subset)}
        for name in MACRO_METRICS:
            values = np.array([float(entry[name]) for entry in subset], dtype=float)
            row[f"macro_{name}_mean"] = float(values.mean())
            row[f"macro_{name}_std"] = (
                float(values.std(ddof=1)) if values.size > 1 else 0.0
            )
        rows.append(row)
    return pd.DataFrame(rows)
