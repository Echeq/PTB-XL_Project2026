"""Probability calibration for the multi-label ECG task.

What this module does
---------------------
Temperature scaling (Guo et al., 2017) divides the model logits by a scalar
``T > 0`` before the sigmoid: ``p_cal = sigmoid(logit(p) / T)``.  ``T`` is
fitted on the **validation split only** — never on the test split, which is
reserved for the single final evaluation.  Both a *shared* temperature (one
scalar for all five classes) and a *per-class* variant (one scalar per
superclass) are supported.

What this module explicitly does NOT claim
------------------------------------------
Per-class temperature scaling is a **strictly monotone** transform of each
class's probabilities.  It therefore changes confidence (Brier, NLL, ECE,
reliability diagrams) but leaves every per-class ranking untouched: AUROC,
AUPRC, precision/recall/F1 at a fixed threshold, and the selected thresholds
are all unchanged.  Nothing here improves ranking metrics.

Probability-space fallback (important)
--------------------------------------
The saved prediction files (``preds_val.csv`` / ``preds_test.csv``) store
probabilities rounded to 6 decimals, *not* raw logits, so exact logit-space
optimisation is not possible from the artifacts.  This module recovers
**pseudo-logits** with the clipped logit transform
``z = log(p / (1 - p))``, clipping ``p`` to ``[1e-6, 1 - 1e-6]``, and fits
``T`` by minimising the validation NLL (or Brier score) in that space.  This
is the standard fallback when logits are unavailable; it is an approximation
(rounding + clipping slightly compress the logit scale), and the fitted
temperatures are reported as such in ``calibration.json``.

Bin-count caveat
----------------
ECE and the reliability diagrams use 10 equal-width bins by default.  On the
test split (n = 2,158 records, and HYP has only a handful of positives) the
per-bin estimates are noisy; the ECE values should be read as indicative
order-of-magnitude confidence quality, not as precise measurements.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit

from ..domain.labels import LABELS
from . import figures

#: Clipping bound used when recovering pseudo-logits from probabilities.
_PROB_EPS = 1e-6

#: Number of equal-width bins for ECE and reliability diagrams.
DEFAULT_N_BINS = 10

_ALLOWED_LOSSES = ("nll", "brier")

_CALIBRATION_NOTE = (
    "Temperature scaling is strictly monotone per class: it changes "
    "confidence (Brier, ECE) but not the ranking within each class, so "
    "AUROC/AUPRC and threshold-selected F1 are unchanged. Fitted on the "
    "validation split only; temperatures from pseudo-logits recovered with "
    "the clipped logit transform (stored predictions are probabilities). "
    "ECE uses 10 equal-width bins, which is noisy at n=2,158 test records."
)


# ---------------------------------------------------------------------------
# Core transforms
# ---------------------------------------------------------------------------
def _validate_arrays(y_prob: np.ndarray, y_true: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y_prob = np.asarray(y_prob, dtype=float)
    y_true = np.asarray(y_true).astype(np.uint8)
    if y_prob.ndim != 2 or y_true.ndim != 2 or y_prob.shape != y_true.shape:
        raise ValueError(f"expected matching (N, L) arrays, got {y_prob.shape} and {y_true.shape}")
    if y_prob.shape[0] == 0:
        raise ValueError("empty input arrays")
    if y_prob.min() < 0.0 or y_prob.max() > 1.0:
        raise ValueError("y_prob must lie in [0, 1]")
    return y_prob, y_true


def _temperatures_as_array(
    temperature: float | Sequence[float], n_labels: int
) -> np.ndarray:
    array = np.asarray(temperature, dtype=float)
    if array.ndim == 0:
        array = np.full(n_labels, float(array))
    if array.shape != (n_labels,):
        raise ValueError(f"expected {n_labels} temperatures, got shape {array.shape}")
    if np.any(array <= 0) or not np.all(np.isfinite(array)):
        raise ValueError("temperatures must be finite and strictly positive")
    return array


def _to_logits(y_prob: np.ndarray) -> np.ndarray:
    """Recover pseudo-logits via the clipped logit transform (see module docstring)."""
    p = np.clip(y_prob, _PROB_EPS, 1.0 - _PROB_EPS)
    return np.log(p) - np.log1p(-p)


def apply_temperature(
    y_prob: np.ndarray,
    temperature: float | Sequence[float],
) -> np.ndarray:
    """Apply temperature scaling to a ``(N, L)`` probability matrix.

    ``temperature`` is either one scalar shared by all classes or a
    per-class sequence of length ``L``.  For every ``T > 0`` the transform
    ``p -> sigmoid(logit(p) / T)`` is strictly increasing, so the ranking
    within each class is preserved by construction.
    """
    y_prob, _ = _validate_arrays(y_prob, y_prob)
    temperatures = _temperatures_as_array(temperature, y_prob.shape[1])
    logits = _to_logits(y_prob)
    return expit(logits / temperatures[None, :])


# ---------------------------------------------------------------------------
# Fitting (validation only)
# ---------------------------------------------------------------------------
def _nll_from_logits(z: np.ndarray, y_true: np.ndarray, temperature: float) -> float:
    """Binary cross-entropy of ``sigmoid(z / T)`` computed in logit space (stable)."""
    scaled = z / temperature
    # softplus(s) - y*s  ==  -[y*log(sigmoid(s)) + (1-y)*log(1-sigmoid(s))]
    return float(np.mean(np.logaddexp(0.0, scaled) - y_true * scaled))


def _brier_from_logits(z: np.ndarray, y_true: np.ndarray, temperature: float) -> float:
    p_cal = expit(z / temperature)
    return float(np.mean((p_cal - y_true) ** 2))


def fit_temperature(
    y_prob: np.ndarray,
    y_true: np.ndarray,
    per_class: bool = False,
    loss: str = "nll",
    split: str = "val",
) -> dict[str, object]:
    """Fit temperature(s) on the given split — **validation only**.

    Parameters
    ----------
    y_prob:
        ``(N, L)`` predicted probabilities (raw model probabilities, or the
        probabilities stored in ``preds_*.csv``).
    y_true:
        ``(N, L)`` binary ground truth for the *same* split.
    per_class:
        If ``False`` fit one shared scalar; if ``True`` fit one scalar per
        class (in the fixed label order ``NORM, MI, STTC, CD, HYP``).
    loss:
        ``"nll"`` (default) minimises validation NLL/BCE; ``"brier"``
        minimises the validation Brier score.
    split:
        Name of the split the data comes from.  Fitting is only allowed on
        ``"val"``; any other value (``"test"``, ``"train"``, ...) raises
        ``ValueError`` so the val-only policy is enforced in code.

    Returns
    -------
    dict with the fitted ``"temperature"`` (shared) or ``"temperatures"``
    (per-class, label order), plus bookkeeping fields.
    """
    if split != "val":
        raise ValueError(
            f"calibration must be fitted on the validation split only (got split={split!r})"
        )
    if loss not in _ALLOWED_LOSSES:
        raise ValueError(f"loss must be one of {_ALLOWED_LOSSES}, got {loss!r}")

    y_prob, y_true = _validate_arrays(y_prob, y_true)
    logits = _to_logits(y_prob)
    objective = _nll_from_logits if loss == "nll" else _brier_from_logits

    def _fit_class(z: np.ndarray, y: np.ndarray) -> float:
        result = minimize_scalar(
            lambda log_t: objective(z, y, float(np.exp(log_t))),
            bounds=(np.log(0.05), np.log(20.0)),
            method="bounded",
            options={"xatol": 1e-4},
        )
        return float(np.exp(result.x))

    if per_class:
        temperatures = [
            _fit_class(logits[:, index], y_true[:, index]) for index in range(y_true.shape[1])
        ]
        return {
            "temperatures": temperatures,
            "labels": list(LABELS),
            "loss": loss,
            "split": "val",
        }
    temperature = _fit_class(logits.ravel(), y_true.ravel())
    return {"temperature": temperature, "loss": loss, "split": "val"}


# ---------------------------------------------------------------------------
# Calibration metrics
# ---------------------------------------------------------------------------
def brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Multi-label Brier score: mean squared error over all ``(N * L)`` entries.

    Hand-checkable: ``y = [0, 1]``, ``p = [0.2, 0.8]`` gives
    ``(0.2**2 + 0.2**2) / 2 = 0.04``.
    """
    y_prob, y_true = _validate_arrays(y_prob, y_true)
    return float(np.mean((y_prob - y_true) ** 2))


def _bin_slices(y_prob_column: np.ndarray, n_bins: int) -> np.ndarray:
    """Equal-width bin index per record for one class (bins on [0, 1])."""
    bins = np.minimum((y_prob_column * n_bins).astype(int), n_bins - 1)
    return bins


def expected_calibration_error(
    y_prob: np.ndarray,
    y_true: np.ndarray,
    n_bins: int = DEFAULT_N_BINS,
) -> float:
    """Expected calibration error, macro-averaged over the classes.

    For each class, records are grouped into ``n_bins`` equal-width bins by
    predicted probability; each bin contributes ``|mean(p) - frac(positive)|``
    weighted by its size, and the per-class ECE is the weighted sum.  The
    returned value is the unweighted mean over classes.  With 10 bins on the
    test split (n = 2,158) the estimate is noisy (see module docstring).
    """
    y_prob, y_true = _validate_arrays(y_prob, y_true)
    per_class = _ece_per_class(y_prob, y_true, n_bins)
    return float(np.mean(per_class))


def _ece_per_class(y_prob: np.ndarray, y_true: np.ndarray, n_bins: int) -> np.ndarray:
    n_records = y_prob.shape[0]
    values = []
    for index in range(y_prob.shape[1]):
        bins = _bin_slices(y_prob[:, index], n_bins)
        total = 0.0
        for b in range(n_bins):
            mask = bins == b
            count = int(mask.sum())
            if count == 0:
                continue
            confidence = float(y_prob[mask, index].mean())
            accuracy = float(y_true[mask, index].mean())
            total += count * abs(confidence - accuracy)
        values.append(total / n_records)
    return np.asarray(values, dtype=float)


def calibration_summary(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = DEFAULT_N_BINS,
) -> dict[str, object]:
    """Brier and ECE (macro + per class) for one probability matrix."""
    y_prob, y_true = _validate_arrays(y_prob, y_true)
    ece_classes = _ece_per_class(y_prob, y_true, n_bins)
    return {
        "brier": brier_score(y_true, y_prob),
        "brier_per_class": [float(v) for v in np.mean((y_prob - y_true) ** 2, axis=0)],
        "ece": float(np.mean(ece_classes)),
        "ece_per_class": [float(v) for v in ece_classes],
        "n_bins": int(n_bins),
    }


# ---------------------------------------------------------------------------
# Run-level artefact: calibration.json + reliability diagrams
# ---------------------------------------------------------------------------
def write_calibration(
    run_dir: str | Path,
    y_val_true: np.ndarray,
    y_val_prob: np.ndarray,
    y_test_true: np.ndarray,
    y_test_prob: np.ndarray,
    n_bins: int = DEFAULT_N_BINS,
) -> dict[str, object]:
    """Fit temperatures on validation, score before/after, write artefacts.

    Writes ``<run_dir>/calibration.json`` and reliability diagrams
    ``figures/reliability_{split}_{before,after}.png``.  The JSON records
    both the shared and the per-class temperature with Brier/ECE before and
    after on validation and on test.
    """
    run_dir = Path(run_dir)

    shared_fit = fit_temperature(y_val_prob, y_val_true, per_class=False, split="val")
    per_class_fit = fit_temperature(y_val_prob, y_val_true, per_class=True, split="val")
    shared_t = float(shared_fit["temperature"])  # type: ignore[arg-type]
    per_class_t = [float(t) for t in per_class_fit["temperatures"]]  # type: ignore[index]

    payload: dict[str, object] = {
        "method": "temperature scaling (shared and per-class), fitted on the validation split only",
        "tuned_on": "val",
        "loss": str(shared_fit["loss"]),
        "input_space": "probabilities; pseudo-logits recovered with the clipped logit transform",
        "n_bins": int(n_bins),
        "n_records": {"val": int(len(y_val_true)), "test": int(len(y_test_true))},
        "shared": {"temperature": shared_t},
        "per_class": {
            "labels": list(LABELS),
            "temperatures": per_class_t,
        },
        "note": _CALIBRATION_NOTE,
    }

    val_true = np.asarray(y_val_true).astype(np.uint8)
    test_true = np.asarray(y_test_true).astype(np.uint8)
    val_prob = np.asarray(y_val_prob, dtype=float)
    test_prob = np.asarray(y_test_prob, dtype=float)

    for split, y_true, y_prob in (
        ("val", val_true, val_prob),
        ("test", test_true, test_prob),
    ):
        before = calibration_summary(y_true, y_prob, n_bins=n_bins)
        after_shared = calibration_summary(
            y_true, apply_temperature(y_prob, shared_t), n_bins=n_bins
        )
        after_per_class = calibration_summary(
            y_true, apply_temperature(y_prob, per_class_t), n_bins=n_bins
        )
        for key, summary in (
            ("before", before),
            ("after_shared", after_shared),
            ("after_per_class", after_per_class),
        ):
            payload.setdefault(key, {})[split] = summary  # type: ignore[union-attr]

        figures.reliability_diagram(
            y_true,
            y_prob,
            run_dir / "figures" / f"reliability_{split}_before.png",
            n_bins=n_bins,
            title=f"Reliability ({split}, before calibration)",
        )
        figures.reliability_diagram(
            y_true,
            apply_temperature(y_prob, per_class_t),
            run_dir / "figures" / f"reliability_{split}_after.png",
            n_bins=n_bins,
            title=f"Reliability ({split}, after per-class temperature scaling)",
        )

    (run_dir / "calibration.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    return payload
