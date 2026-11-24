"""Error analysis: case selection, 12-lead plots and quality cross-tabulation.

The selection is deterministic and covers false negatives, false positives and
borderline cases, from distinct patients where possible. Each case gets a short
hypothesis *category* (never a diagnosis).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import wfdb  # noqa: E402

from ..core.config import Config  # noqa: E402
from ..core.constants import LEADS  # noqa: E402
from ..core.logging import setup_logging  # noqa: E402
from ..core.paths import ProjectPaths  # noqa: E402
from ..data.metadata import load_metadata, record_base_path  # noqa: E402
from ..data.preprocessing import design_bandpass, filter_signals  # noqa: E402
from ..domain.labels import LABELS  # noqa: E402

log = setup_logging()

#: Recording-problem flags (a plausible cause of a miss).
NOISE_FLAGS = ("static_noise", "burst_noise", "electrodes_problems")
#: Waveform characteristics, clinical phenomena and annotation reliability.
CONTEXT_FLAGS = (
    "baseline_drift",
    "extra_beats",
    "pacemaker",
    "validated_by_human",
    "second_opinion",
)


def _error_table(preds: pd.DataFrame, thresholds: np.ndarray) -> pd.DataFrame:
    rows = []
    for record in preds.itertuples(index=False):
        probabilities = np.array([getattr(record, f"y_prob_{label}") for label in LABELS])
        truth = np.array([getattr(record, f"y_true_{label}") for label in LABELS])
        predicted = (probabilities >= thresholds).astype(int)

        false_negatives = [
            LABELS[i] for i in range(len(LABELS)) if truth[i] == 1 and predicted[i] == 0
        ]
        false_positives = [
            LABELS[i] for i in range(len(LABELS)) if truth[i] == 0 and predicted[i] == 1
        ]
        rows.append(
            {
                "ecg_id": int(record.ecg_id),
                "true_labels": ", ".join(LABELS[i] for i in range(len(LABELS)) if truth[i]),
                "pred_labels": ", ".join(LABELS[i] for i in range(len(LABELS)) if predicted[i]),
                "false_negatives": ", ".join(false_negatives),
                "false_positives": ", ".join(false_positives),
                "n_fn": len(false_negatives),
                "n_fp": len(false_positives),
                "n_errors": len(false_negatives) + len(false_positives),
                "max_prob": float(probabilities.max()),
                "min_prob_on_positives": float(
                    probabilities[truth == 1].min() if truth.sum() else 0.0
                ),
                **{f"prob_{label}": float(probabilities[i]) for i, label in enumerate(LABELS)},
                **{f"true_{label}": int(truth[i]) for i, label in enumerate(LABELS)},
            }
        )
    return pd.DataFrame(rows)


def _select_cases(table: pd.DataFrame, n: int) -> pd.DataFrame:
    """Deterministic selection alternating false negatives and false positives.

    Each pick comes from a different class when possible, so the case study covers
    the five labels instead of repeating the most-missed class.
    """
    chosen: list[int] = []
    used_patients: set[int] = set()

    def best_per_class(kind: str) -> list[int]:
        indexes: list[int] = []
        column = "false_negatives" if kind == "fn" else "false_positives"
        for label in LABELS:
            pool = table.loc[table["n_errors"] > 0]
            pool = pool.loc[pool[column].str.contains(label, regex=False)]
            if pool.empty:
                continue
            if kind == "fn":
                pool = pool.sort_values(f"prob_{label}")
            else:
                pool = pool.sort_values(f"prob_{label}", ascending=False)
            for row_index, row in pool.iterrows():
                patient = int(row.get("patient_id", -1))
                if row_index in chosen or patient in used_patients:
                    continue
                indexes.append(int(row_index))
                break
        return indexes

    fn_queue = best_per_class("fn")
    fp_queue = best_per_class("fp")

    while len(chosen) < n and (fn_queue or fp_queue):
        queue = fn_queue if (len(chosen) % 2 == 0 and fn_queue) else fp_queue or fn_queue
        row_index = queue.pop(0)
        if row_index in chosen:
            continue
        chosen.append(row_index)
        used_patients.add(int(table.loc[row_index, "patient_id"]))

    if len(chosen) < n:
        borderline = table.loc[
            (table["n_errors"] > 0)
            & (table["max_prob"] > 0.4)
            & (table["max_prob"] < 0.6)
        ].sort_values("max_prob")
        for row_index in borderline.index:
            if len(chosen) >= n:
                break
            if int(row_index) not in chosen:
                chosen.append(int(row_index))

    if len(chosen) < n:
        for row_index in table.loc[table["n_errors"] > 0].sort_values(
            "n_errors", ascending=False
        ).index:
            if len(chosen) >= n:
                break
            if int(row_index) not in chosen:
                chosen.append(int(row_index))

    return table.loc[chosen].reset_index(drop=True)


def _plot_case(
    data_root: Path,
    filename_lr: str,
    ecg_id: int,
    title: str,
    path: Path,
    bandpass: tuple[float, float] | None,
) -> None:
    record = wfdb.rdrecord(str(record_base_path(data_root, filename_lr)))
    signal = np.asarray(record.p_signal, dtype=np.float32)
    if bandpass:
        signal = filter_signals(signal.T, design_bandpass(100.0, bandpass[0], bandpass[1])).T

    seconds = np.arange(signal.shape[0]) / float(record.fs or 100.0)
    fig, axes = plt.subplots(6, 2, figsize=(11, 7), sharex=True)
    for index, lead in enumerate(LEADS):
        axis = axes[index % 6, index // 6]
        axis.plot(seconds, signal[:, index], linewidth=0.9, color="C0")
        axis.set_ylabel(lead, fontsize=8, rotation=0, labelpad=12)
        axis.tick_params(labelsize=7)
        axis.grid(alpha=0.2)
    axes[-1, 0].set_xlabel("Time (s)")
    axes[-1, 1].set_xlabel("Time (s)")
    fig.suptitle(title, fontsize=10)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def _hypothesis(row: pd.Series, thresholds: np.ndarray) -> str:
    if row.get("quality_issue", False):
        return "signal artefact or poor recording quality"
    if row["n_fn"] and float(row["min_prob_on_positives"]) < 0.2:
        return "confident miss: pattern not represented or label ambiguity"
    if row["n_fp"] and float(row["max_prob"]) > 0.8:
        return "confident false positive: comorbidity or annotation noise"
    probabilities = np.array([row[f"prob_{label}"] for label in LABELS])
    if np.any((probabilities > 0.4) & (probabilities < 0.6)):
        return "borderline probability near the decision threshold"
    return "co-occurring classes / label noise"


def analyze_errors(
    run_dir: str | Path,
    n: int = 5,
    data_root: str | Path | None = None,
) -> dict[str, object]:
    """Write ``errors/``: error table, case cards, plots and quality statistics."""
    run_dir = Path(run_dir)
    cfg = Config.load(run_dir / "config.yaml")
    paths = ProjectPaths.from_config(cfg)
    root = Path(data_root) if data_root is not None else paths.data_raw

    thresholds = np.asarray(
        json.loads((run_dir / "thresholds.json").read_text(encoding="utf-8"))["thresholds"]
    )
    preds = pd.read_csv(run_dir / "preds_test.csv")
    table = _error_table(preds, thresholds)

    labels = pd.read_csv(paths.data_processed / "labels.csv")
    labels = labels.set_index("ecg_id")
    table = table.join(
        labels[["patient_id", "filename_lr", "age", "sex", "report"]],
        on="ecg_id",
        how="left",
    )

    metadata = load_metadata(root)
    flag_columns = [flag for flag in NOISE_FLAGS + CONTEXT_FLAGS if flag in metadata.columns]
    quality = metadata[flag_columns].copy()
    noise_columns = [flag for flag in NOISE_FLAGS if flag in quality.columns]
    quality["quality_issue"] = (
        quality[noise_columns].fillna(False).astype(bool).any(axis=1)
        if noise_columns
        else False
    )
    table = table.join(quality, on="ecg_id", how="left")

    selected = _select_cases(table, n)
    selected["hypothesis"] = [
        _hypothesis(row, thresholds) for _, row in selected.iterrows()
    ]

    out_dir = run_dir / "errors"
    out_dir.mkdir(parents=True, exist_ok=True)
    selected.to_csv(out_dir / "errors.csv", index=False)

    bandpass = cfg.get("data.bandpass")
    for _, row in selected.iterrows():
        title = (
            f"ecg_id {int(row['ecg_id'])} | true: {row['true_labels'] or 'none'}"
            f" | predicted: {row['pred_labels'] or 'none'}"
        )
        _plot_case(
            root,
            str(row["filename_lr"]),
            int(row["ecg_id"]),
            title,
            out_dir / f"case_{int(row['ecg_id']):05d}.png",
            tuple(bandpass) if bandpass else None,
        )

    # Aggregate: are errors over-represented in poor-quality recordings?
    table["is_error"] = table["n_errors"] > 0
    rows = []
    for flag in NOISE_FLAGS + CONTEXT_FLAGS:
        if flag not in table.columns:
            continue
        present = table[flag].fillna(False).astype(bool)
        # A flag with no contrast (never true, or always true) gives no information.
        if not present.any() or present.all():
            continue
        rows.append(
            {
                "flag": flag,
                "n_records": int(present.sum()),
                "error_rate_with": float(table.loc[present, "is_error"].mean()),
                "error_rate_without": float(table.loc[~present, "is_error"].mean()),
            }
        )
    quality_stats = pd.DataFrame(rows)
    quality_stats.to_csv(out_dir / "error_by_quality.csv", index=False)

    _write_cases_markdown(selected, out_dir / "cases.md", thresholds)

    summary = {
        "n_test_records": int(len(table)),
        "n_records_with_error": int(table["is_error"].sum()),
        "error_rate": float(table["is_error"].mean()),
        "selected_cases": [int(value) for value in selected["ecg_id"]],
        "false_negatives_per_class": {
            label: int((table["false_negatives"].str.contains(label, regex=False)).sum())
            for label in LABELS
        },
        "false_positives_per_class": {
            label: int((table["false_positives"].str.contains(label, regex=False)).sum())
            for label in LABELS
        },
        "quality_effects": quality_stats.to_dict(orient="records"),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log.info(
        "errors: %d/%d test records (%.1f%%); %d cases written",
        summary["n_records_with_error"],
        summary["n_test_records"],
        100 * summary["error_rate"],
        len(selected),
    )
    return summary


def _write_cases_markdown(
    selected: pd.DataFrame, path: Path, thresholds: np.ndarray
) -> None:
    lines = [
        "# Misclassified test cases",
        "",
        f"Thresholds (from validation): {', '.join(f'{l}={t:.2f}' for l, t in zip(LABELS, thresholds))}",
        "",
        "Cases were selected deterministically to cover false negatives, false",
        "positives and borderline probabilities. Hypotheses are descriptive, not",
        "diagnoses.",
        "",
        "| ecg_id | true | predicted | FN | FP | hypothesis |",
        "|---|---|---|---|---|---|",
    ]
    for _, row in selected.iterrows():
        lines.append(
            f"| {int(row['ecg_id'])} | {row['true_labels'] or '-'} | "
            f"{row['pred_labels'] or '-'} | {row['false_negatives'] or '-'} | "
            f"{row['false_positives'] or '-'} | {row['hypothesis']} |"
        )

    for _, row in selected.iterrows():
        probabilities = ", ".join(
            f"{label}={float(row[f'prob_{label}']):.3f}" for label in LABELS
        )
        report_text = str(row.get("report") or "").strip() or "(no clinical report)"
        lines += [
            "",
            f"## ecg_id {int(row['ecg_id'])} — {row['hypothesis']}",
            "",
            f"![case](case_{int(row['ecg_id']):05d}.png)",
            "",
            f"- Patient: {row.get('patient_id')} · age {row.get('age')} · sex {row.get('sex')}",
            f"- True labels: {row['true_labels'] or 'none'}",
            f"- Predicted: {row['pred_labels'] or 'none'}",
            f"- Probabilities: {probabilities}",
            f"- False negatives: {row['false_negatives'] or '-'}; false positives: {row['false_positives'] or '-'}",
            f"- Quality flags: baseline_drift={row.get('baseline_drift')}, static_noise={row.get('static_noise')}, burst_noise={row.get('burst_noise')}, electrodes={row.get('electrodes_problems')}",
            f"- Clinical report (dataset text): _ {report_text} _",
            "",
            "Reading: describe the visible signal and the probability; do not infer a diagnosis.",
        ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
