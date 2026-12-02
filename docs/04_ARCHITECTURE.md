# 04 — Architecture (modular monolith)

**Version:** 1.2 · **Date:** 2026-12-01 (reflects the implemented skeleton and the 2026-12-01 innovation layer)

## 1. Why "modular monolith"

One installable package, one deployable artifact, but strict internal boundaries:
`domain` is pure and testable, `data` owns all I/O, `cli` is the only entry point.
No microservices, no plugin system, no premature abstraction — just module seams
that let us replace the model or the metrics without touching the data layer.

Dependency direction:

```
        cli ──▶ data ──▶ domain
         │        │
         ├──▶ training ──▶ models
         │        │
         └──▶ evaluation ──▶ domain
                  │
              analysis
   core ◀── everything      (core never imports the others)
```

Rules enforced by review:

- `domain` imports only `core` (no pandas I/O, no torch).
- `data` may import `domain` and `core`; never `training` or `cli`.
- `training`, `evaluation`, `analysis` may import `data`, `models`, `domain`.
- `cli` imports everything; nothing imports `cli`.
- `models` imports only `torch` and `core`.

---

## 2. Repository layout (current)

```
MedicalAI/
├── AGENTS.md
├── README.md                     # deliverable: setup, data, commands, results
├── pyproject.toml                # package metadata, pytest config, entry point
├── requirements.txt              # frozen (uv pip freeze)
├── .gitignore                    # data/, runs/, .venv/
├── configs/
│   ├── base.yaml
│   └── exp_weighted.yaml         # only loss.pos_weight differs
├── docs/                         # 00..09
├── data/                         # NOT versioned
│   ├── raw/ptb-xl/1.0.3/         # dataset + records100/ + records500/
│   └── processed/                # labels.csv, cache, stats, norm_stats.json
├── src/ptbxl_ecg/
│   ├── core/
│   │   ├── config.py             # YAML + defaults, dotted access
│   │   ├── constants.py          # LEADS, folds, sampling rate
│   │   ├── logging.py
│   │   ├── paths.py
│   │   └── seeding.py
│   ├── domain/
│   │   ├── labels.py             # LABELS, SCP mapping, co-occurrence
│   │   ├── splits.py             # folds, leakage audit
│   │   └── metrics.py            # per-class + macro/micro, thresholds
│   ├── data/
│   │   ├── metadata.py           # CSV loading, record paths, MD5
│   │   ├── preprocessing.py      # band-pass, train-only normalisation
│   │   ├── cache.py              # .npy cache build/load
│   │   └── stats.py              # Task 1 tables, signal quality
│   └── cli/
│       ├── main.py               # argparse dispatch
│       ├── check_data.py
│       └── prepare.py
├── tests/                        # 87 tests, all green (2026-12-01)
├── runs/                         # artifacts, NOT versioned
└── reports/                      # figures/tables extracted for the report
```

**Implemented after the skeleton (same boundaries):**

```
├── models/
│   ├── registry.py               # build_model(cfg) — resnet1d and seresnet1d
│   ├── resnet1d.py               # 359,749 parameters at base_channels=32
│   └── seresnet1d.py             # SE-ResNet1D (squeeze-and-excitation), 364,859 params
├── training/
│   ├── losses.py                 # BCEWithLogits + pos_weight: auto; FocalLoss (γ=2)
│   └── engine.py                 # loop, early stopping, checkpoints, provenance
├── evaluation/
│   ├── evaluator.py              # thresholds on val, metrics + preds CSVs, figures
│   ├── figures.py                # ROC/PR/confusion/curves/distribution
│   ├── statistics.py             # patient-level bootstrap CIs, multi-seed aggregation
│   └── calibration.py            # temperature scaling (shared/per-class), val-only guard
├── analysis/
│   ├── errors.py                 # case selection, 12-lead plots, quality cross-tab
│   ├── compare.py                # baseline vs experiment tables
│   └── saliency.py               # 1D Grad-CAM (final block) + occlusion fallback
├── reporting/
│   ├── assets.py                 # collects tables/figures into reports/ (additive loaders
│   │                             #   for CI, calibration and saliency artifacts)
│   ├── build_docx.py             # Word report generator
│   ├── build_pptx.py             # slide deck generator
│   └── package.py                # submission zip with the required name
├── inference.py                  # shared predict_probs(model, loader)
├── cli/                          # check-data, prepare, train, evaluate,
│                                 # analyze-errors, compare, report-assets,
│                                 # build-report, build-slides, package
│                                 # (compare extended: seed-set detection,
│                                 #  CI and calibration columns)
└── scripts/
    └── compute_statistics.py     # orchestrates seeds + bootstrap + calibration
```

**Innovation layer (2026-12-01):** the additions above keep the same seams.
`statistics.py` and `calibration.py` sit in `evaluation` (they read preds CSVs
and model outputs only); `saliency.py` sits in `analysis` and may import
`models`; `seresnet1d.py` registers through the existing `registry.py`
(`build_model(cfg)`); `FocalLoss` is selected through the loss branch in
`training/losses.py` (config `train.loss.name: focal`, γ=2). No rule of §1 was
violated.

---

## 3. Data contracts

These are the "loading and label mapping" points. If a contract changes, update
tests, README and the report.

### 3.1 Label order

```python
# src/ptbxl_ecg/domain/labels.py
LABELS: tuple[str, ...] = ("NORM", "MI", "STTC", "CD", "HYP")
NUM_LABELS = 5
```

- Never repeat the literal list anywhere else.
- Every CSV, figure and table derives its order from `LABELS`.
- The report and slides must respect exactly this order.

### 3.2 `data/processed/labels.csv`

| column | type | description |
|---|---|---|
| `ecg_id` | int | record id (index of `ptbxl_database.csv`) |
| `patient_id` | int | for the leakage audit |
| `strat_fold` | int | 1–10, official |
| `split` | str | `train` / `val` / `test` |
| `filename_lr` | str | relative 100 Hz path |
| `NORM, MI, STTC, CD, HYP` | int 0/1 | **in that order** |
| `n_labels` | int | row sum (0–5) |
| `has_diagnostic` | bool | `n_labels > 0` |
| `age`, `sex`, `report` | passthrough | context for error analysis only |

### 3.3 Waveform cache (`data/processed/`)

| file | shape / content |
|---|---|
| `X_train.npy`, `X_val.npy`, `X_test.npy` | `float32 (n, 12, 1000)`, mV, band-pass filtered, **not** normalised |
| `Y_train.npy`, … | `uint8 (n, 5)` |
| `meta_train.csv`, … | `ecg_id, patient_id, strat_fold, filename_lr, n_labels` |
| `norm_stats.json` | `{"source": "train", "n_records": …, "leads": [...], "mean": [...], "std": [...]}` |
| `cache_manifest.json` | MD5 fingerprint of the CSVs, filter settings, quality counters |

Rationale: keeping the cache unnormalised lets us switch normalisation strategy
without recomputing ~1 GB of data. Normalisation happens in the `Dataset`.

### 3.4 `thresholds.json`

```json
{
  "method": "per-class F1 maximisation on the validation split",
  "tuned_on": "val",
  "grid": {"low": 0.05, "high": 0.95, "step": 0.01},
  "labels": ["NORM", "MI", "STTC", "CD", "HYP"],
  "thresholds": [0.48, 0.31, 0.42, 0.55, 0.27],
  "val_f1_at_threshold": [0.93, 0.78, 0.71, 0.85, 0.62]
}
```

A file without `"tuned_on": "val"` is invalid.

### 3.5 Run directory

```
runs/<run_name>/
├── config.yaml            # exact config used
├── env.txt                # pip freeze + torch version + CPU
├── git_commit.txt         # or "no-git"
├── label_counts.csv       # positives per class and split
├── history.csv            # epoch, train_loss, val_loss, val_auroc_macro, lr, secs
├── best.pt / last.pt
├── thresholds.json
├── metrics_val.csv
├── metrics_test.csv
├── metrics_summary.json   # macro and micro, both splits
├── preds_val.csv
├── preds_test.csv         # ecg_id, y_true_<L>, y_prob_<L>, y_pred_<L>
├── figures/               # roc, pr, cm_<label>, training_curves
└── errors/                # errors.csv, cases.md, caso_XX.png
```

`preds_test.csv` is what makes every metric recomputable without retraining: it
is the safety net for consistency between code, report and slides.

---

## 4. CLI

```bash
ptbxl-ecg check-data --sample 500        # verify the dataset tree
ptbxl-ecg prepare                        # labels, splits, stats, cache
ptbxl-ecg prepare --no-cache             # labels and stats only
ptbxl-ecg train --config configs/base.yaml --run-name resnet1d_base
ptbxl-ecg evaluate --run runs/resnet1d_base
```

Planned:

```bash
ptbxl-ecg analyze-errors --run runs/resnet1d_base --n 5
ptbxl-ecg compare --runs runs/resnet1d_base runs/resnet1d_weighted --out reports/comparison.csv
ptbxl-ecg report-assets --run runs/resnet1d_base --comparison runs/resnet1d_base runs/resnet1d_weighted
ptbxl-ecg build-report --run runs/resnet1d_base --out 01_实验报告.docx --author "..." --student-id "..."
ptbxl-ecg build-slides --run runs/resnet1d_base --out 02_汇报PPT.pptx
ptbxl-ecg package --report 01_实验报告.docx --slides 02_汇报PPT.pptx \
  --class-name CLASS --student-id ID --name NAME
```

Transversal flags: `--config`, `--data-root`, `--limit`, `--log-level`.

`--limit` is mandatory so the README can be verified in minutes without the full
dataset.

---

## 5. Configuration schema

Defaults live in `core/config.py`; YAML files override them. `configs/base.yaml`
and `configs/exp_weighted.yaml` must differ **only** in `train.loss.pos_weight`;
a small script/test checks that.

Key knobs:

```yaml
project:  {name, seed}
paths:    {data_root, processed_dir, runs_dir, reports_dir}
data:     {sampling_rate, duration_s, n_leads, bandpass, filter_order, exclude_without_diagnostic}
model:    {name, base_channels, blocks, kernel_size, dropout}
train:    {batch_size, epochs, lr, weight_decay, optimizer, scheduler,
           early_stopping_patience, monitor, num_workers, loss.pos_weight, augment}
eval:     {threshold: {method, low, high, step}}
```

---

## 6. Model design

Minimal `ResNet1D`, suited to CPU:

```
input (B, 12, 1000)
→ conv1d(12→C, k=7) + BN + ReLU
→ 4 residual stages, channels [C, 2C, 4C, 4C]
   each stage: 2 × [conv1d(k=5, pad=2) + BN + ReLU] with identity/projection shortcut
→ stride 2 between stages (1000 → 62)
→ AdaptiveAvgPool1d(1) → dropout → Linear(4C, 5)
output: logits (B, 5)   # no sigmoid; sigmoid only at evaluation time
```

- Target: 0.3–1.5 M parameters.
- No sigmoid in the model ⇒ `BCEWithLogitsLoss` is numerically stable.
- Pure `torch.nn`, no exotic dependencies.

---

## 7. Metrics contract

`compute_metrics(y_true, y_prob, thresholds)` returns five class rows plus
`macro` and `micro`:

| column | computation |
|---|---|
| `auroc` | `roc_auc_score(y_true[:, i], y_prob[:, i])` |
| `auprc` | `average_precision_score(...)` (documented as AP, not trapezoidal area) |
| `precision/recall/f1` | at `thresholds[i]`, `zero_division=0` |
| `support` | true positives |
| `macro` | unweighted mean over the five classes |
| `micro` | flatten `y_true`/`y_prob` to `N*5` and compute once |

Edge case: a class without positives makes AUROC undefined → return `NaN`, log a
warning, mention it in the report. Never fill it with 1.0 or drop the row.

---

## 8. Determinism and environment

| Aspect | Decision |
|---|---|
| Python | 3.12 via `uv venv --python 3.12` |
| Seeds | `random`, `numpy`, `torch`; `torch.use_deterministic_algorithms(True, warn_only=True)` |
| Threads | `torch.set_num_threads(8)`, documented |
| DataLoader | seeded `worker_init_fn` and `generator` |
| Split | deterministic by `strat_fold`, no shuffle |
| Versions | `pip freeze` into `runs/<name>/env.txt` |

Installed and frozen on 2026-11-24: Python 3.12.16, torch 2.15.0+cpu, numpy 2.5.5,
pandas 3.1.1, scikit-learn 1.9.1, scipy 1.18.1, wfdb 5.2.0, matplotlib, PyYAML.

---

## 9. Code conventions

- Type hints on public functions; `from __future__ import annotations`.
- `logging`, never `print` (except CLI JSON output).
- Pure functions in `domain/` so they can be tested without data.
- No mutable global state; configuration is passed explicitly.
- Fixed output filenames (the report consumes them).
- No `os.chdir`, no absolute paths.
