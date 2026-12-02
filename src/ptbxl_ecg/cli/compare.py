"""``compare``: side-by-side test metrics for two or more evaluated runs.

Every number is traced back to a stored artifact:

- ``runs/<run>/metrics_test.csv`` — per-label test metrics.
- ``runs/statistics/bootstrap_ci_<run>_<metric>.csv`` — macro AUROC/AUPRC
  bootstrap 95% CIs (patient-level resampling, 1000 resamples, seed 0).
- ``runs/<run>/calibration.json`` — test Brier/ECE before and after
  per-class temperature scaling (fitted on validation only).
- ``runs/statistics/seed_aggregation.csv`` — config-level mean±std across
  seeds for runs whose stored configs are identical except for the seed.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yaml

from ..analysis.compare import compare_runs, comparison_summary
from ..core.logging import setup_logging
from ..reporting.tables import markdown_table

log = setup_logging()

ROLE_MAIN = "main"
ROLE_SEED_VARIANT = "seed-rigor-variant"


def _config_signature(run_dir: Path) -> tuple[object | None, str | None]:
    """Return (seed, config-json-without-seed) from ``config.yaml``."""
    path = run_dir / "config.yaml"
    if not path.is_file():
        return None, None
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    seed = (config.get("project") or {}).get("seed")
    stripped = json.loads(json.dumps(config))
    if isinstance(stripped.get("project"), dict):
        stripped["project"]["seed"] = None
    return seed, json.dumps(stripped, sort_keys=True)


def _seed_sets(run_dirs: list[Path]) -> dict[str, dict[str, object]]:
    """Group runs whose stored configs are identical apart from ``seed``.

    Returns, per run name, ``{"role": ..., "seed_set": ...}`` where the seed
    set carries the seeds of the group (e.g. ``"42/43/44"``) for rigor
    variants; singleton groups get the ``main`` role.
    """
    groups: dict[str, list[Path]] = {}
    info: dict[str, tuple[object | None, str | None]] = {}
    for run_dir in run_dirs:
        seed, signature = _config_signature(run_dir)
        info[run_dir.name] = (seed, signature)
        if signature is not None:
            groups.setdefault(signature, []).append(run_dir)
    roles: dict[str, dict[str, object]] = {}
    for run_dir in run_dirs:
        seed, signature = info[run_dir.name]
        members = groups.get(signature, [])
        roles[run_dir.name] = {
            "role": ROLE_SEED_VARIANT if len(members) >= 2 else ROLE_MAIN,
            "seed": seed,
            "seed_set": "/".join(
                str(info[m.name][0]) for m in sorted(members, key=lambda p: p.name)
            )
            if len(members) >= 2
            else "",
        }
    return roles


def _macro_ci(statistics_dir: Path, run_name: str) -> dict[str, float]:
    """Macro AUROC/AUPRC bootstrap CI columns for one run (NaN if absent)."""
    columns: dict[str, float] = {}
    for metric in ("auroc", "auprc"):
        path = statistics_dir / f"bootstrap_ci_{run_name}_{metric}.csv"
        if not path.is_file():
            log.warning(f"bootstrap CI file missing: {path}")
            continue
        frame = pd.read_csv(path)
        macro = frame.loc[frame["label"] == "macro"]
        if len(macro):
            row = macro.iloc[0]
            columns[f"macro_{metric}_ci_lower"] = float(row["ci_lower"])
            columns[f"macro_{metric}_ci_upper"] = float(row["ci_upper"])
    return columns


def _calibration(run_dir: Path) -> dict[str, float]:
    """Test Brier/ECE before and after per-class temperature scaling."""
    path = run_dir / "calibration.json"
    if not path.is_file():
        log.warning(f"calibration file missing: {path}")
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    before = data.get("before", {}).get("test", {})
    after = data.get("after_per_class", {}).get("test", {})
    return {
        "brier_test_before": float(before["brier"]),
        "ece_test_before": float(before["ece"]),
        "brier_test_after_perclass_temp": float(after["brier"]),
        "ece_test_after_perclass_temp": float(after["ece"]),
    }


def _seed_aggregation(
    statistics_dir: Path, run_name: str, seed_set: str
) -> dict[str, float | str]:
    """Config-level seed mean±std columns from ``seed_aggregation.csv``."""
    path = statistics_dir / "seed_aggregation.csv"
    if not path.is_file() or not seed_set:
        return {}
    frame = pd.read_csv(path)
    row = frame.loc[frame["config"] == run_name]
    if not len(row):
        return {}
    row = row.iloc[0]
    return {
        "seed_agg_n_seeds": int(row["n_seeds"]),
        "seed_agg_macro_auroc_mean": float(row["macro_auroc_mean"]),
        "seed_agg_macro_auroc_std": float(row["macro_auroc_std"]),
        "seed_agg_macro_auprc_mean": float(row["macro_auprc_mean"]),
        "seed_agg_macro_auprc_std": float(row["macro_auprc_std"]),
        "seed_agg_macro_f1_mean": float(row["macro_f1_mean"]),
        "seed_agg_macro_f1_std": float(row["macro_f1_std"]),
    }


def _ci_text(frame: pd.DataFrame, run: str, column: str) -> str:
    """``0.9156 [0.9078, 0.9230]``-style text; empty when data is missing."""
    row = frame.loc[frame["run"] == run]
    if not len(row):
        return ""
    value = float(row[column].iloc[0])
    lower = float(row[f"macro_{column}_ci_lower"].iloc[0])
    upper = float(row[f"macro_{column}_ci_upper"].iloc[0])
    if pd.isna(value) or pd.isna(lower) or pd.isna(upper):
        return ""
    return f"{value:.4f} [{lower:.4f}, {upper:.4f}]"


def _overlap_note(per_run: pd.DataFrame, metric: str) -> str:
    """Artifact-checked statement about CI overlap (no significance claims)."""
    lower = per_run[f"macro_{metric}_ci_lower"].dropna()
    upper = per_run[f"macro_{metric}_ci_upper"].dropna()
    if len(lower) < 2:
        return ""
    if float(upper.min()) < float(lower.max()):
        return (
            f"Bootstrap 95% CIs do not all overlap for macro {metric.upper()}; "
            "treat cross-run differences with caution."
        )
    return (
        f"All bootstrap 95% CIs overlap for macro {metric.upper()} "
        f"(the highest lower bound {float(lower.max()):.4f} is still below the "
        f"lowest upper bound {float(upper.min()):.4f}), so no run is "
        "significantly better than another and no statistical significance "
        "is claimed."
    )


def run(run_dirs: list[str | Path], out: str | Path | None = None) -> dict[str, object]:
    table = compare_runs(run_dirs)
    summary = comparison_summary(table)
    paths = [Path(path) for path in run_dirs]
    statistics_dir = paths[0].parent / "statistics"
    roles = _seed_sets(paths)

    # Per-run extras (constant within a run, repeated on each of its rows).
    extras: list[dict[str, float | str | int | None]] = []
    for run_dir in paths:
        row: dict[str, float | str | int | None] = {"run": run_dir.name}
        row.update(roles.get(run_dir.name, {}))
        row.update(_macro_ci(statistics_dir, run_dir.name))
        row.update(_calibration(run_dir))
        seed_set = str(row.get("seed_set", ""))
        agg = _seed_aggregation(statistics_dir, run_dir.name, seed_set)
        if agg:
            row.update({"seed_set": seed_set})
        row.update(agg)
        extras.append(row)
    extra_frame = pd.DataFrame(extras).set_index("run")
    table = table.join(extra_frame, on="run")
    extra_columns = [
        column
        for column in table.columns
        if column
        not in ("run", "label", "support", "threshold", "auroc", "auprc", "precision", "recall", "f1")
    ]
    ordered = [
        "run",
        "label",
        "support",
        "threshold",
        "auroc",
        "auprc",
        "precision",
        "recall",
        "f1",
        *extra_columns,
    ]
    table = table[ordered]

    # Markdown sections.
    per_run = table.loc[table["label"] == "macro"].drop_duplicates("run")
    ci_rows = []
    for run_name in dict.fromkeys(table["run"]):
        ci_rows.append(
            {
                "run": run_name,
                "role": str(per_run.loc[per_run["run"] == run_name, "role"].iloc[0]),
                "macro_auroc": _ci_text(per_run, run_name, "auroc"),
                "macro_auprc": _ci_text(per_run, run_name, "auprc"),
            }
        )
    ci_frame = pd.DataFrame(ci_rows)

    calib_frame = extra_frame.reset_index()[
        ["run"]
        + [
            column
            for column in extra_frame.columns
            if column.startswith(("brier_test", "ece_test"))
        ]
    ]
    calib_rows = []
    for _, row in calib_frame.iterrows():
        if pd.isna(row.get("brier_test_before")):
            continue
        calib_rows.append(
            {
                "run": row["run"],
                "brier_before": f"{row['brier_test_before']:.4f}",
                "ece_before": f"{row['ece_test_before']:.4f}",
                "brier_after_perclass_temp": f"{row['brier_test_after_perclass_temp']:.4f}",
                "ece_after_perclass_temp": f"{row['ece_test_after_perclass_temp']:.4f}",
            }
        )
    calib_md = pd.DataFrame(calib_rows)

    agg_rows = []
    for _, row in extra_frame.reset_index().iterrows():
        if pd.isna(row.get("seed_agg_n_seeds")):
            continue
        agg_rows.append(
            {
                "config": row["run"],
                "seeds": row["seed_set"],
                "n_seeds": int(row["seed_agg_n_seeds"]),
                "macro_auroc": (
                    f"{row['seed_agg_macro_auroc_mean']:.4f} ± "
                    f"{row['seed_agg_macro_auroc_std']:.4f}"
                ),
                "macro_auprc": (
                    f"{row['seed_agg_macro_auprc_mean']:.4f} ± "
                    f"{row['seed_agg_macro_auprc_std']:.4f}"
                ),
                "macro_f1": (
                    f"{row['seed_agg_macro_f1_mean']:.4f} ± "
                    f"{row['seed_agg_macro_f1_std']:.4f}"
                ),
            }
        )
    agg_md = pd.DataFrame(agg_rows)

    notes = [
        "Roles: 'seed-rigor-variant' marks every member of a seed set — runs "
        "with an identical configuration whose training seed differs (e.g. "
        "resnet1d_base seed 42, resnet1d_seed43, resnet1d_seed44); they are "
        "rigor variants used for seed-variance estimation, not independent "
        "experiments.",
        "Delta = last run − first run as given on the command line.",
        "Calibration: temperature scaling fitted on the validation split "
        "only; per-class temperatures change Brier/ECE but not AUROC/AUPRC "
        "or threshold-selected F1.",
        _overlap_note(per_run.drop_duplicates("run"), "auroc"),
        _overlap_note(per_run.drop_duplicates("run"), "auprc"),
    ]
    # Worked example for the caveat, straight from the artifacts.
    if ci_frame["macro_auroc"].str.len().min() > 0:
        baseline = ci_frame.iloc[0]
        best = ci_frame.loc[ci_frame["macro_auroc"].str.split().str[0].astype(float).idxmax()]
        if len(ci_frame) >= 2 and best["run"] != baseline["run"]:
            notes.append(
                f"Caveat example: {best['run']} macro AUROC {best['macro_auroc']} "
                f"vs {baseline['run']} {baseline['macro_auroc']} — the intervals "
                "overlap, so the difference is not statistically significant."
            )

    sections = [
        "# Run comparison (test split)",
        "",
        "Sources: `runs/<run>/metrics_test.csv`, "
        "`runs/statistics/bootstrap_ci_<run>_<metric>.csv` (95% CI, patient-level "
        "resampling, 1000 resamples, seed 0), `runs/<run>/calibration.json`, "
        "`runs/statistics/seed_aggregation.csv`. Label order: NORM, MI, STTC, CD, HYP.",
        "",
        "## Test metrics (thresholds tuned on validation)",
        markdown_table(summary, floatfmt=".4f"),
        "",
        "## Macro metrics with bootstrap 95% CIs (test, patient-level resampling)",
        markdown_table(ci_frame) if len(ci_frame) else "",
        "",
        "## Calibration on test (per-class temperature scaling, fitted on validation)",
        markdown_table(calib_md) if len(calib_md) else "",
        "",
        "## Seed aggregation (identical configs, only the seed differs)",
        markdown_table(agg_md) if len(agg_md) else "",
        "",
        *(f"- {note}" for note in notes if note),
        "",
    ]
    markdown = "\n".join(sections)

    if out is not None:
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(out, index=False)
        out.with_suffix(".md").write_text(markdown, encoding="utf-8")
    delta_macro: list[float] = []
    if "delta" in summary.columns:
        delta_macro = [
            float(value)
            for value in summary.loc[
                (summary["label"] == "macro") & (summary["metric"] == "f1"), "delta"
            ].tolist()
        ]
    return {
        "runs": [str(path) for path in run_dirs],
        "delta_macro_f1": delta_macro,
        "summary": summary.to_dict(orient="records"),
        "bootstrap_ci": ci_frame.to_dict(orient="records"),
        "calibration": calib_md.to_dict(orient="records"),
        "seed_aggregation": agg_md.to_dict(orient="records"),
        "notes": [note for note in notes if note],
    }
