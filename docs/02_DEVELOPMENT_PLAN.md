# 02 — Development plan

**Version:** 1.1 · **Date:** 2026-11-24 (F0–F1 partially completed ahead of schedule)

## 0. Strategy

Build a **minimum vertical slice** first (data → labels → split → small model →
real metrics in a CSV), then improve. Reasons:

- 40 % of the grade is code, and 10 of those points are "loading and labels".
- A complete pipeline early avoids the classic "perfect notebook, nothing reproducible".
- The report and slides are written **from artifacts** (`runs/*/metrics_*.csv`), not memory.

Working rules:

1. Nothing is done unless it can be repeated with a README command.
2. Every phase ends with a verifiable **gate**; no moving on with a red gate.
3. Numbers are frozen when F3 closes and never touched again.
4. Compute budget: CPU-only, one training run ≤ 3 h. If an experiment exceeds it,
   shrink the model, never the evaluation.

---

## 1. Phases

Effort in person-days of part-time work (≈ 4–5 effective hours).

### F0 — Environment and skeleton · 0.5 d — **DONE**

| | |
|---|---|
| Result | Python 3.12.16 venv, torch 2.15.0+cpu, numpy 2.5.5, pandas 3.1.1, sklearn 1.9.1, wfdb 5.2.0 |
| Result | `requirements.txt` frozen, modular package installed editable, `ptbxl-ecg` entry point |
| Gate G0 | `pytest -q` green from a clean shell · **passed (19 tests at the time; 87 today)** |

### F1 — Data, labels, statistics · 1.0 d — **DONE**

| | |
|---|---|
| Result | Dataset v1.0.3 extracted, CRC verified, 21,799 `.hea` present |
| Result | `labels.csv` (21,388 rows), splits 17,084 / 2,146 / 2,158, 0 shared patients |
| Result | Task 1 tables in `data/processed/stats/` |
| Gate G1 | Label counts match the published PTB-XL distribution · **passed** |
| Gate G1 | NORM most frequent, HYP least frequent, 24 % multi-label · **passed** |

### F1b — Waveform cache · 0.3 d — **IN PROGRESS**

- 21,388 records → `X_{split}.npy` float32 `(n, 12, 1000)`, filtered 0.5–40 Hz.
- `norm_stats.json` computed from train, `cache_manifest.json` with MD5 fingerprint.
- Gate: `X_train.shape == (17084, 12, 1000)` and no NaNs in a random sample.

### F2 — Baseline end-to-end · 1.5 d — **DONE**

| | |
|---|---|
| Result | `ECGDataset` (train-only normalisation, augmentation hooks), `ResNet1D` (359,749 params), `BCEWithLogitsLoss`, AdamW + cosine, early stopping, run provenance |
| Result | `ptbxl-ecg train` / `ptbxl-ecg evaluate` write every artifact in `runs/<name>/` |
| Measured (smoke, 1,024 records, 2 epochs) | 4.1 s/epoch, val macro AUROC 0.866, test macro AUROC 0.851 |
| Gate G2 | **passed**: metrics CSV has 5 class rows + macro + micro; figures generated |
| Extrapolation | 17,084 records ≈ 70 s/epoch ⇒ 40 epochs ≈ 45–60 min on this CPU |

### F3 — Real training and thresholds · 1.5–2 d — **DONE**

| | |
|---|---|
| Result | Baseline `runs/resnet1d_base`: best epoch 4, early stop at 12, 33.5 s/epoch |
| Result | Test macro AUROC 0.9156 · AUPRC 0.8008 · F1 0.7268; micro F1 0.7606 |
| Gate G3 | **passed**: per-class metrics complete, thresholds from val (`NORM 0.48, MI 0.40, STTC 0.43, CD 0.40, HYP 0.17`), test evaluated once |
| Observation | Validation AUROC peaks at epoch 4 and declines afterwards → the model overfits quickly at lr 1e-3; a lower learning rate or stronger augmentation is the first refinement candidate |

### F4 — Comparison experiment · 1.0 d — **DONE**

| | |
|---|---|
| Result | `runs/resnet1d_weighted` (only `loss.pos_weight: auto` differs): macro F1 0.7335 vs 0.7268 baseline |
| Finding | HYP F1 +0.0368 and MI F1 +0.0092, CD −0.0099, STTC −0.0036; macro AUROC unchanged (−0.0006) |
| Gate G4 | **passed**: same split, seed and budget; `reports/comparison.csv` with per-class deltas |

### F5 — Error analysis and figures · 1.0 d — **DONE**

| | |
|---|---|
| Result | `runs/resnet1d_base/errors/`: 890/2,158 test records with ≥1 error (41.2 %), 5 case cards with 12-lead plots |
| Result | Quality cross-tab: `extra_beats` 56.3 % vs 39.8 % error rate, `second_opinion` 51.5 % vs 40.9 % |
| Gate G5 | **passed**: each case has id, truth, prediction, probabilities, threshold, hypothesis and figure |

### F6 — Word report · 2.0 d — **DONE**

| | |
|---|---|
| Result | `01_实验报告.docx`: 10 pages total, ~8 body pages, 7 tables, 6 figures |
| Gate G6 | **passed**: every number generated from `reports/report_data.json` (no hand-typed values) |

### F7 — Slides and rehearsal · 1.0 d — **DONE**

| | |
|---|---|
| Result | `02_汇报PPT.pptx`: 11 slides, 16:9, figures and tables generated from the same payload |
| Gate G7 | numbers identical to the report; rehearsal still pending |

### F8 — Packaging · 0.5 d — **DONE (with placeholders)**

| | |
|---|---|
| Result | `dist/CLASS_ID_NAME_PTBXL_ECG多标签分类.zip`, 8.6 MB, no raw data, no smoke run |
| Pending | replace `CLASS`, `ID`, `NAME` and `Student Name` with the real values, then rebuild |

**Postscript (2026-12-01):** the innovation layer was executed after F8:
seed aggregation and patient-level bootstrap CIs (`runs/statistics/`),
calibration (`runs/*/calibration.json`), saliency maps, an SE-ResNet1D run
(`runs/seresnet1d_base/`) and a focal-loss ablation (`runs/resnet1d_focal/`,
plus `runs/resnet1d_seed43/` and `runs/resnet1d_seed44/`). Report and deck
were rebuilt (10 body pages hard cap; 12 slides); the zip is still pending
the student's class/ID/name.

---

## 2. Calendar

| Day | Block | Milestone |
|---|---|---|
| 1 | F0 + download | **M0: environment ready** *(done)* |
| 2 | F1 labels, splits, stats, tests | **M1: dataset and labels verified** *(done)* |
| 3–4 | F1b cache + F2 pipeline with 2 epochs | **M2: reproducible baseline with real metrics** |
| 5–6 | F3 real training + thresholds | M3a: final model |
| 7 | F4 comparison | M3b: comparison table |
| 8 | F5 errors + figures | **M3: results frozen** |
| 9–10 | F6 report | M4a: `.docx` |
| 11–12 | F7 slides + rehearsal | M4b: `.pptx` |
| 13 | F8 packaging and verification | **M5: submission** |
| 14 | Buffer | — |

If the real deadline is shorter, apply the cut order in `03_PRIORITIES.md` §5.

---

## 3. Critical path

```
F0 → F1 → F1b → F2 → F3 → F5 → F6 → F7 → F8
                     ↘ F4 ↗
```

- **Blocks everything:** F1 (labels/splits). An error there invalidates the report.
- **Parallelisable with writing:** F5 (figures) while drafting F6.
- **Blocks nothing:** F4, therefore the first to cut.

---

## 4. Definition of done (global)

An artifact is finished when:

1. It is produced by a command documented in the README, from a clean checkout.
2. Its output exists in `runs/` with a timestamp.
3. It is covered by a test or a verifiable gate.
4. If it appears in the report/slides, the number matches exactly.

---

## 5. Time-risk playbook

| Signal | Immediate action |
|---|---|
| F1 > 1.5 d | Use 100 Hz only; cache and move on; no 500 Hz exploration |
| F2 not end-to-end by day 4 | 4 convolutional blocks; `--limit` to debug |
| F3 > 3 h per run | 20 epochs, half the channels, larger batch |
| Day 8 without frozen results | Freeze what exists, move to the report; drop F4 |
| Day 10 without a report draft | Write the mandatory structure with available numbers, fill later |

**Never cut:** leakage audit, per-class + macro/micro metrics, ≥ 5 error cases,
numeric consistency. These are explicit rubric points.
