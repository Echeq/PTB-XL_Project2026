# 00 — Objective (restated after dataset inspection)

**Status:** agreed baseline · **Date:** 2026-11-24 · **Language:** English (project default)

## 1. One-sentence objective

Train and honestly evaluate a deep model that, given a 10-second 12-lead ECG
(100 Hz) from PTB-XL v1.0.3, predicts the presence of each of the five
diagnostic superclasses — `NORM, MI, STTC, CD, HYP` — independently, and report
per-class and macro/micro AUROC, AUPRC, precision, recall and F1 on the official
held-out test fold, with an error analysis that a reviewer can reproduce.

## 2. What "done" means

A submission is complete when all six statements hold:

1. `ptbxl-ecg prepare` rebuilds labels, splits, statistics and the waveform
   cache from a clean checkout with the dataset in place.
2. One command trains a model; one command evaluates it; both are in the README.
3. `metrics_test.csv` contains five class rows plus `macro` and `micro`, and the
   thresholds used were selected on validation only.
4. At least five misclassified test records are analysed with figures and a
   categorised hypothesis.
5. The Word report (6–10 body pages) and the 8–12 slide deck quote exactly the
   numbers in `runs/`.
6. The zip named `班级_学号_姓名_PTBXL_ECG多标签分类.zip` contains
   `01_实验报告.docx`, `02_汇报PPT.pptx` and `03_项目代码/` with a working README.

## 3. Verified facts (measured 2026-11-24, not estimated)

| Fact | Value |
|---|---|
| PTB-XL version | 1.0.3, archive 1.84 GB, CRC verified |
| Records / patients in metadata | 21,799 / 18,869 |
| `.hea` files on disk | 21,799 (no missing) |
| Records with a diagnostic superclass | 21,388 (98.11 %) |
| Records without any diagnostic statement | 411 (1.89 %) — excluded, and reported |
| Positive records: NORM / MI / STTC / CD / HYP | 9,514 / 5,469 / 5,235 / 4,898 / 2,649 |
| Multi-label records | 5,144 (24.05 %), mean 1.30 labels/record, max 4 |
| Split sizes (records) | train 17,084 · val 2,146 · test 2,158 |
| Split sizes (patients) | train 14,823 · val 1,917 · test 1,877 |
| Patients shared between splits | **0** |
| Signal shape | 12 leads × 1,000 samples (10 s at 100 Hz), mV |

Label counts match the published PTB-XL distribution, which is the strongest
available evidence that the SCP → superclass mapping is correct.

## 4. Scope

**In:** reproducible data pipeline, one 1D CNN trained from scratch, one
controlled comparison (class weighting), full metric suite, threshold protocol,
error analysis, report, slides, packaging.

**Out:** clinical deployment, web UI, ensembles, 500 Hz data, hyper-parameter
sweeps, manual label cleaning, pre-trained weights.

## 5. Constraints that shape every decision

| Constraint | Consequence |
|---|---|
| No GPU; 8 CPU cores, 23 GB RAM | Model ≤ 1.5 M parameters, ≤ 3 h per run, batch 64 |
| Python 3.14 has no PyTorch wheels | Environment pinned to Python 3.12 via `uv` |
| 40 of 100 points are code | Domain logic (labels/splits/metrics) is tested first |
| Leakage is penalised directly | Patient-level audit and train-only normalisation are enforced in code |
| Report and slides must agree with code | Every number originates in `runs/**/*.csv` or `*.json` |

## 6. Current progress

| Stage | State |
|---|---|
| Dataset downloaded, verified, extracted | done |
| Python 3.12 environment + dependencies | done (`requirements.txt` frozen) |
| Modular monolith skeleton | done |
| Labels, splits, metrics, preprocessing | done, 19 unit tests green |
| Task 1 statistics (real numbers) | done |
| Waveform cache (21,388 records) | done (152 s, 0 NaN) |
| Dataset, model, training, evaluation | done — smoke run green (33 tests) |
| Full training run (F3) | done — test macro AUROC 0.9156, F1 0.7268 |
| Comparison experiment (F4) | done — weighted macro F1 0.7335 (+0.0067), HYP +0.0368 |
| Error analysis (F5) | done — 41.2 % of test records with ≥1 error; 5 cases; quality cross-tab |
| Report, slides, packaging | done — 10-page `.docx` (hard cap met), 12 slides, zip pending student class/ID/name |
| Innovation layer | done — seeds, patient-level bootstrap CIs, calibration, saliency, SE-ResNet1D (364,859 params) and focal-loss ablation; 87 tests green |

## 7. Decision log pointer

Methodological choices (excluding the 411 records, 100 Hz, threshold rule,
model size) are recorded with their rationale in `08_DECISIONS_AND_RISKS.md`.
If this objective changes, add an entry there instead of editing history.
