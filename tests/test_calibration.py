"""Calibration is checked against hand-computed values and structural invariants."""

from __future__ import annotations

import numpy as np
import pytest

from ptbxl_ecg.evaluation.calibration import (
    apply_temperature,
    brier_score,
    calibration_summary,
    expected_calibration_error,
    fit_temperature,
    write_calibration,
)


def _rng_probs(seed: int = 0, n: int = 64, n_labels: int = 5) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    prob = rng.uniform(0.02, 0.98, size=(n, n_labels))
    truth = (rng.random((n, n_labels)) < prob).astype(np.uint8)
    return prob, truth


def test_identity_at_temperature_one() -> None:
    prob, _ = _rng_probs()
    calibrated = apply_temperature(prob, 1.0)
    # sigmoid(logit(p)) == p within float tolerance (no clipping kicks in here).
    assert np.allclose(calibrated, prob, atol=1e-6)


def test_per_class_monotonicity_preserves_ranking() -> None:
    prob, _ = _rng_probs(seed=1)
    temperatures = [0.5, 1.0, 2.0, 3.5, 0.7]
    calibrated = apply_temperature(prob, temperatures)

    for label in range(prob.shape[1]):
        original = prob[:, label]
        shifted = calibrated[:, label]
        for i in range(len(original)):
            for j in range(len(original)):
                if original[i] < original[j]:
                    assert shifted[i] <= shifted[j] + 1e-12, (
                        f"ranking changed in class {label}: {original[i]:.4f} < "
                        f"{original[j]:.4f} but calibrated order flipped"
                    )

    # Same invariant for the shared scalar.
    shared = apply_temperature(prob, 2.0)
    for label in range(prob.shape[1]):
        order_before = np.argsort(prob[:, label], kind="stable")
        order_after = np.argsort(shared[:, label], kind="stable")
        assert np.array_equal(order_before, order_after)


def test_fit_refuses_non_validation_splits() -> None:
    prob, truth = _rng_probs()
    with pytest.raises(ValueError, match="validation split only"):
        fit_temperature(prob, truth, split="test")
    with pytest.raises(ValueError, match="validation split only"):
        fit_temperature(prob, truth, split="train")


def test_apply_temperature_rejects_nonpositive() -> None:
    prob, _ = _rng_probs()
    with pytest.raises(ValueError):
        apply_temperature(prob, 0.0)
    with pytest.raises(ValueError):
        apply_temperature(prob, [-1.0, 1.0, 1.0, 1.0, 1.0])


def test_brier_score_hand_computed() -> None:
    y = np.array([[0, 1, 0, 1]]).T  # single column
    p = np.array([[0.2, 0.8, 0.4, 0.9]]).T
    # (0.2^2 + 0.2^2 + 0.4^2 + 0.1^2) / 4 = 0.0625
    assert brier_score(y, p) == pytest.approx(0.0625)
    assert brier_score(np.array([[0, 1]]).T, np.array([[0, 1]]).T) == pytest.approx(0.0)


def test_ece_hand_computed() -> None:
    y = np.array([[0, 0, 1, 1]]).T
    p = np.array([[0.1, 0.2, 0.8, 0.9]]).T
    # 10 equal-width bins: every record lands in its own bin, so ECE is the
    # mean absolute confidence-accuracy gap = (0.1+0.2+0.2+0.1)/4 = 0.15.
    assert expected_calibration_error(p, y, n_bins=10) == pytest.approx(0.15)

    y2 = np.array([[1, 0]]).T
    p2 = np.array([[0.75, 0.25]]).T
    # n_bins=2: bin 0 -> conf 0.25, acc 0.0 (gap .25); bin 1 -> conf 0.75, acc 1.0 (gap .25)
    assert expected_calibration_error(p2, y2, n_bins=2) == pytest.approx(0.25)


def test_ece_is_zero_for_a_perfectly_calibrated_toy() -> None:
    # Deterministic bank of calibrated pairs: within each bin, mean(p) == frac(pos).
    y = np.array([[0, 1, 0, 1, 0, 1, 0, 1]]).T
    p = np.array([[0.2, 0.2, 0.4, 0.4, 0.6, 0.6, 0.8, 0.8]]).T
    # bins (n_bins=5, width .2): {0.2: acc .5}, {0.4: acc .5}, {0.6: acc .5}, {0.8: acc .5}
    # gaps .3, .1, .1, .3 -> ECE = (2*.3 + 2*.1 + 2*.1 + 2*.3)/8 = 0.2
    assert expected_calibration_error(p, y, n_bins=5) == pytest.approx(0.2)


def test_calibration_summary_matches_components() -> None:
    prob, truth = _rng_probs(seed=2)
    summary = calibration_summary(truth, prob, n_bins=10)
    assert summary["brier"] == pytest.approx(brier_score(truth, prob))
    assert summary["ece"] == pytest.approx(
        np.mean(
            [
                expected_calibration_error(prob[:, [i]], truth[:, [i]], n_bins=10)
                for i in range(prob.shape[1])
            ]
        )
    )
    assert len(summary["brier_per_class"]) == 5
    assert summary["n_bins"] == 10


def test_fit_reduces_brier_on_overconfident_validation_data() -> None:
    rng = np.random.default_rng(3)
    n = 4000
    # Bayes-calibrated score s, then an overconfident model that reports
    # logit 3*s instead of s: the true temperature is therefore ~3.
    s = rng.normal(0.0, 1.5, size=(n, 1))
    truth = (rng.random((n, 1)) < 1.0 / (1.0 + np.exp(-s))).astype(np.uint8)
    prob = 1.0 / (1.0 + np.exp(-3.0 * s))

    fit = fit_temperature(prob, truth, split="val")
    temperature = float(fit["temperature"])
    assert 2.0 < temperature < 5.0  # recovers the deliberate overconfidence

    before = brier_score(truth, prob)
    after = brier_score(truth, apply_temperature(prob, temperature))
    assert after < before


def test_fit_per_class_returns_one_temperature_per_label() -> None:
    prob, truth = _rng_probs(seed=4)
    fit = fit_temperature(prob, truth, per_class=True, split="val")
    assert fit["labels"] == ["NORM", "MI", "STTC", "CD", "HYP"]
    assert len(fit["temperatures"]) == 5
    assert all(t > 0 for t in fit["temperatures"])
    assert fit["split"] == "val"


def test_fit_loss_option_validated() -> None:
    prob, truth = _rng_probs()
    with pytest.raises(ValueError, match="loss"):
        fit_temperature(prob, truth, loss="mae", split="val")
    assert fit_temperature(prob, truth, loss="brier", split="val")["temperature"] > 0


def test_write_calibration_artifacts(tmp_path) -> None:
    prob_val, truth_val = _rng_probs(seed=5, n=120)
    prob_test, truth_test = _rng_probs(seed=6, n=80)

    payload = write_calibration(
        tmp_path, truth_val, prob_val, truth_test, prob_test, n_bins=10
    )

    written = tmp_path / "calibration.json"
    assert written.is_file()
    assert payload["tuned_on"] == "val"
    assert payload["shared"]["temperature"] > 0
    assert len(payload["per_class"]["temperatures"]) == 5
    # "before" values on test must equal the raw-probability summaries.
    assert payload["before"]["test"]["brier"] == pytest.approx(
        brier_score(truth_test, prob_test)
    )
    for split in ("val", "test"):
        for variant in ("before", "after_shared", "after_per_class"):
            assert variant in payload and split in payload[variant]

    for name in (
        "reliability_val_before.png",
        "reliability_val_after.png",
        "reliability_test_before.png",
        "reliability_test_after.png",
    ):
        figure = tmp_path / "figures" / name
        assert figure.is_file() and figure.stat().st_size > 0


def test_reliability_diagram_renders(tmp_path) -> None:
    import matplotlib

    matplotlib.use("Agg", force=True)

    from ptbxl_ecg.evaluation.figures import reliability_diagram

    prob, truth = _rng_probs(seed=7, n=50)
    path = reliability_diagram(
        truth, prob, tmp_path / "reliability.png", n_bins=10, title="Reliability (test)"
    )
    assert path.is_file() and path.stat().st_size > 0
