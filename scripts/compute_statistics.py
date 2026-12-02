#!/usr/bin/env python3
"""Compute reported statistics artifacts for the PTB-XL project.

Re-runnable script (no model training, no source changes). It reads only
existing run artifacts and ``data/processed/labels.csv`` and writes to
``runs/statistics/``:

1. Seed aggregation (macro AUROC/AUPRC/F1 mean ± std across seeds) from
   ``metrics_summary.json`` files -> ``seed_aggregation.csv`` / ``.json``
   (both test and validation splits).
2. Patient-level bootstrap percentile confidence intervals (n_resamples=1000,
   seed=0, confidence=0.95, metrics AUROC and AUPRC) on the TEST split for
   each reported run -> ``bootstrap_ci_<run>_<metric>.csv`` plus a combined
   ``bootstrap_ci_all_runs.csv`` and ``bootstrap_ci_index.json``.

Usage::

    .venv/bin/python scripts/compute_statistics.py [--output runs/statistics]

All numbers are computed from the artifacts via
``ptbxl_ecg.evaluation.statistics``; nothing is hand-entered.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from ptbxl_ecg.evaluation.statistics import (  # noqa: E402
    aggregate_seed_runs,
    bootstrap_patient_ci,
    load_test_predictions,
)

LABELS_CSV = REPO_ROOT / "data" / "processed" / "labels.csv"
RUNS_DIR = REPO_ROOT / "runs"

# (run_dir_name, config_name) pairs for the multi-seed aggregation: the three
# directories share the resnet1d_base configuration and differ only in seed.
SEED_RUNS = [
    ("resnet1d_base", "resnet1d_base"),
    ("resnet1d_seed43", "resnet1d_base"),
    ("resnet1d_seed44", "resnet1d_base"),
]

# Runs that get bootstrap CIs on the test split.
BOOTSTRAP_RUNS = [
    "resnet1d_base",
    "resnet1d_weighted",
    "resnet1d_seed43",
    "resnet1d_seed44",
    "seresnet1d_base",
    "resnet1d_focal",
]

BOOTSTRAP_PARAMS = {"n_resamples": 1000, "seed": 0, "confidence": 0.95}
BOOTSTRAP_METRICS = ("auroc", "auprc")


def write_seed_aggregation(output_dir: Path) -> dict:
    """Aggregate macro metrics across seed runs for test and val splits."""
    index: dict[str, object] = {}
    for split in ("test", "val"):
        rows = [(config, RUNS_DIR / run) for run, config in SEED_RUNS]
        frame = aggregate_seed_runs(rows, split=split)
        csv_path = output_dir / f"seed_aggregation.csv"
        json_path = output_dir / "seed_aggregation.json"

        if split == "test":
            frame.to_csv(csv_path, index=False)
        else:
            # Append the val columns as extra rows tagged with the split so a
            # single CSV holds both; keep the primary test file authoritative.
            frame.insert(1, "split", split)
            csv_path = output_dir / "seed_aggregation_val.csv"
            frame.to_csv(csv_path, index=False)

        index[split] = {
            "rows": frame.to_dict(orient="records"),
            "sources": [
                str(RUNS_DIR / run / "metrics_summary.json") for run, _ in SEED_RUNS
            ],
        }
        print(
            f"[seed-aggregation] {split}: "
            + "; ".join(
                f"{r['config']} (n={r['n_seeds']}) "
                f"AUROC {r['macro_auroc_mean']:.4f}±{r['macro_auroc_std']:.4f}"
                for _, r in frame.iterrows()
            )
        )

    with open(json_path, "w") as handle:
        json.dump({"splits": index}, handle, indent=2)
    return index


def write_bootstrap_cis(output_dir: Path) -> dict:
    """Patient-level bootstrap CIs on the test split for every reported run."""
    combined_rows: list[dict] = []
    index: dict[str, object] = {
        "params": {
            **BOOTSTRAP_PARAMS,
            "metrics": list(BOOTSTRAP_METRICS),
            "resampling_unit": "patient",
            "split": "test",
            "labels_csv": str(LABELS_CSV),
        },
        "runs": {},
    }

    for run in BOOTSTRAP_RUNS:
        run_dir = RUNS_DIR / run
        y_true, y_prob, patient_ids, _ = load_test_predictions(
            run_dir, LABELS_CSV, split="test"
        )
        run_index: dict[str, object] = {"run_dir": str(run_dir), "metrics": {}}
        for metric in BOOTSTRAP_METRICS:
            ci = bootstrap_patient_ci(
                y_true,
                y_prob,
                patient_ids,
                n_resamples=BOOTSTRAP_PARAMS["n_resamples"],
                seed=BOOTSTRAP_PARAMS["seed"],
                metric=metric,
                confidence=BOOTSTRAP_PARAMS["confidence"],
            )
            frame = ci.to_frame()
            frame.insert(0, "run", run)
            frame.to_csv(output_dir / f"bootstrap_ci_{run}_{metric}.csv", index=False)
            for row in frame.to_dict(orient="records"):
                combined_rows.append(row)
            run_index["metrics"][metric] = ci.as_dict()
            print(
                f"[bootstrap] {run} {metric}: n_patients={ci.n_patients} "
                f"n_records={ci.n_records} macro "
                f"{ci.point[-1]:.4f} [{ci.lower[-1]:.4f}, {ci.upper[-1]:.4f}] "
                f"coverage={ci.coverage[-1]:.3f}"
            )
        index["runs"][run] = run_index

    combined = pd_from_rows(combined_rows)
    combined.to_csv(output_dir / "bootstrap_ci_all_runs.csv", index=False)
    with open(output_dir / "bootstrap_ci_index.json", "w") as handle:
        json.dump(index, handle, indent=2)
    return index


def pd_from_rows(rows: list[dict]):
    import pandas as pd

    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        default=str(RUNS_DIR / "statistics"),
        help="Output directory (created; existing files are overwritten).",
    )
    args = parser.parse_args()
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    write_seed_aggregation(output_dir)
    write_bootstrap_cis(output_dir)
    print(f"Done. Artifacts in {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
