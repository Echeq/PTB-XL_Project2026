# 06 — Evaluation and analysis

**Version:** 1.2 · **Date:** 2026-12-01 (statistical rigour and calibration implemented, §6)
Ten code points, eight report points and ten slide points depend on this document.

---

## 1. Mandatory metrics

For every class *c* ∈ `{NORM, MI, STTC, CD, HYP}` and every relevant split:

| Metric | Definition | Implementation |
|---|---|---|
| AUROC | area under the ROC curve, threshold-free | `sklearn.metrics.roc_auc_score` |
| AUPRC | average precision | `average_precision_score` (AP, not the trapezoidal area) |
| Precision | TP / (TP + FP) at the chosen threshold | `precision_score(zero_division=0)` |
| Recall | TP / (TP + FN) | `recall_score(zero_division=0)` |
| F1 | harmonic mean of P and R | `f1_score(zero_division=0)` |
| Support | number of true positives | `y_true.sum()` |

Aggregates:

- **Macro:** unweighted mean over the five classes (every class counts once) —
  this is what the rubric asks for.
- **Micro:** flatten `y_true` and `y_prob` to `(N×5,)` and compute once.
- Report both. A large macro/micro gap is itself a finding for the discussion
  (NORM dominates micro).

Rules:

- `accuracy` is never a headline metric.
- `NaN` when a class has no positives: documented, never filled in.
- Report **val and test**. Val is for selection; test is the final number, once.

---

## 2. Threshold protocol (ER-03)

This is where credibility is easy to lose, and the brief is explicit.

### 2.1 Procedure

1. Train; select the checkpoint by `val_auroc_macro` (threshold-free).
2. For each class, sweep `t ∈ {0.05, 0.06, …, 0.95}` (91 values) on **validation**
   and pick the `t` maximising that class's F1.
3. Freeze the result in `thresholds.json` with `tuned_on: "val"`, the grid and the
   validation F1 achieved.
4. Apply those exact values to test. Do not re-tune.
5. Report **two scenarios**: (a) fixed 0.5, (b) tuned. The primary is (b); the
   text says (a) is included as a reference.

### 2.2 Sentence to put in the report

> "Thresholds were optimised per class by maximising F1 on the validation split
> (fold 9) and applied unchanged to the test split (fold 10). The 0.5 threshold is
> reported as a reference to show the effect of class imbalance."

That sentence, with the real numbers, covers the requirement completely.

### 2.3 Mistakes to avoid

- Tuning on test predictions → leakage, direct penalty.
- One global threshold without justification (allowed, but must be stated).
- Optimising AUROC and then reporting F1 at an invented threshold.
- Picking the threshold that maximises the *micro* score and calling it "the best".

---

## 3. Evaluation artifacts

### 3.1 `metrics_<split>.csv`

```
label,auroc,auprc,precision,recall,f1,support,threshold
NORM,...
MI,...
STTC,...
CD,...
HYP,...
macro,...
micro,...
```

Every number in the report comes from this file. Nothing is typed by hand.

### 3.2 `metrics_summary.json`

```json
{
  "split": "test",
  "n_records": 0,
  "threshold": {"method": "per_class_f1_on_val"},
  "macro": {"auroc": 0.0, "auprc": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0},
  "micro": {"auroc": 0.0, "auprc": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0},
  "at_threshold_0_5": {"macro": {}, "micro": {}}
}
```

Values are filled by the code; this document contains no results.

### 3.3 Report and slide tables

| Table | Source | Section |
|---|---|---|
| T1. Dataset statistics | `stats/dataset_stats.csv` | §3 |
| T2. Distribution and co-occurrence | `stats/label_stats.csv`, `cooccurrence_*.csv` | §3 |
| T3. Per-class metrics (test, tuned thresholds) | `metrics_test.csv` | §5 |
| T4. Macro/micro, 0.5 vs tuned | `metrics_summary.json` | §5 |
| T5. Baseline vs experiment | `comparison.csv` | §5 |
| T6. The five error cases | `errors/errors.csv` | §6 |

### 3.4 Figures

| Figure | Content | Used in |
|---|---|---|
| F1 | Label distribution (bars) + histogram of labels per record | report + slide |
| F2 | Co-occurrence heatmap 5×5 | report |
| F3 | Model architecture diagram | report + slide |
| F4 | Training curves (loss and macro AUROC) | report |
| F5 | ROC per class (five curves) | report |
| F6 | PR per class + prevalence baseline | report + slide |
| F7 | 2×2 confusion matrices per class (or a table) | report |
| F8 | 12-lead ECG example with true labels and predicted probabilities | slides |

Conventions: `dpi=200`, font ≥ 10 pt, consistent colours, titles in the report's
language, no `plt.show()`. Saved in `runs/<run>/figures/` and copied to
`reports/figures/`.

### 3.5 Rigor and calibration artifacts (2026-12-01)

| Artifact | Content |
|---|---|
| `runs/statistics/seed_aggregation.csv` | mean ± std of test macro metrics over seeds 42/43/44 |
| `runs/statistics/bootstrap_ci_<run>_<auroc\|auprc>.csv` | patient-level percentile 95 % CIs, per class + macro |
| `runs/<run>/calibration.json` | temperatures, `tuned_on: "val"`, Brier/ECE before/after (shared and per-class) |
| `runs/<run>/errors/saliency/` | 1D Grad-CAM + occlusion figures for 5 cases + control, `saliency_summary.json` |

---

## 4. Comparison experiment (FR-11)

For the comparison to be valid:

| Element | Rule |
|---|---|
| Data | identical splits and cache |
| Seed | same (or mean of 3 with the same list) |
| Budget | same max epochs and early-stopping criterion |
| Variable | **one** only (e.g. `pos_weight`) |
| Test | evaluated once per model, with that model's val thresholds |
| Report | table with `baseline`, `experiment`, `Δ` per class + macro/micro |

Recommended option: **class weighting** with
`pos_weight = n_negatives / n_positives` per class, computed on train. It costs
no extra compute and directly addresses the imbalance. Augmentation (Gaussian
noise, time shift, lead dropout) is the alternative if time allows.

Expected outcome (to verify, not assume): weighting raises recall/F1 of the rare
classes (HYP, MI) and slightly lowers NORM precision, with macro AUROC roughly
unchanged. If the numbers say otherwise, report what they say.

---

## 5. Error analysis (≥ 5 cases)

### 5.1 Selection

From the test split, using `preds_test.csv`:

- Candidates = records with at least one error (`y_pred != y_true`).
- Diversity rule:
  1. at least one false negative (FN) per class that has FNs;
  2. at least two false positives (FP);
  3. include borderline cases (`0.4 < p < 0.6`) and confident errors (`p < 0.1`
     or `p > 0.9`);
  4. prefer distinct patients.
- If a class has no errors, say so — that is a result, not a gap.

### 5.2 Case card

| Field | Content |
|---|---|
| `ecg_id`, `patient_id` | traceability |
| Age / sex | context from the CSV |
| True labels | e.g. `MI, STTC` |
| Predicted probabilities | five values |
| Applied thresholds | five values |
| Error type | FN / FP / partial |
| Figure | 12 leads, 2 × 6 grid, same scale |
| Signal quality | from `baseline_drift`, `static_noise`, etc. |
| Hypothesis | one of: imbalance, borderline, label noise, comorbidity, artefact |
| Comment | 2–3 descriptive sentences |

### 5.3 Tone

Describe the signal and the probability; do not diagnose. "The model misses ST
changes in V2–V3" is acceptable; "the patient had an acute infarction" is not.
The brief states this is not a medical device.

### 5.4 What the section must conclude

- Errors per class (FN vs FP) and their relation to prevalence.
- Whether annotation noise (`validated_by_human`) is a plausible cause.
- Whether the model systematically confuses a pair of classes (MI↔STTC, say) —
  cross-check with co-occurrence.
- Limitations: 100 Hz, single seed, no clinical context, five grouped superclasses.

---

## 6. Statistical rigour and calibration (implemented 2026-12-01)

The "Could" tier of `03_PRIORITIES.md` is done. Artifacts live in
`runs/statistics/` and `runs/<run>/calibration.json` / `runs/<run>/errors/saliency/`;
the code is `evaluation/statistics.py`, `evaluation/calibration.py` and
`analysis/saliency.py`, orchestrated by `scripts/compute_statistics.py`.

### 6.1 Multi-seed aggregation

- 3 seeds (42, 43, 44) of `resnet1d_base` → `runs/statistics/seed_aggregation.csv`.
- Report mean ± std of the test macro metrics; the numbers come only from that
  CSV (as measured: macro AUROC 0.9136 ± 0.0040, macro F1 0.7298 ± 0.0032).

### 6.2 Bootstrap confidence intervals

- Resampling unit: **patient** (`patient_id`), not record — patients contribute
  several records, so record-level resampling would understate the variance
  (ADR-014).
- 1,000 resamples, seed 0, percentile 95 % CI, per class and macro, per run
  (`runs/statistics/bootstrap_ci_<run>_<metric>.csv`).
- **CI-overlap honesty rule:** overlapping CIs mean "no detectable difference".
  As measured, ALL pairwise macro CIs overlap, so **no significance claims are
  made between runs**; differences between models are reported as observed
  values only. A significance claim would require non-overlapping CIs.

### 6.3 Calibration protocol

- Temperature scaling (shared and per-class) fitted on the **validation split
  only**; the fitting code refuses validation or test data as fitting input by
  construction (ADR-015, `evaluation/calibration.py`).
- Temperature scaling is strictly monotone per class: it changes confidence
  (Brier, ECE) but not the ranking within each class, so AUROC, AUPRC and
  threshold-selected F1 are unchanged. Always frame it that way — never
  "calibration improved AUROC".
- Report Brier and ECE before/after for every run, exactly as measured. ECE
  uses 10 equal-width bins, which is noisy at n = 2,158 test records. The
  improvement is a result, not an assumption: the base run improves
  (Brier 0.0879 → 0.0872, ECE 0.0289 → 0.0174) while the weighted run's ECE
  worsens (0.0866 → 0.0904) and is reported as-is.
- Calibration output does not replace the stored probabilities or thresholds;
  `calibration.json` records `tuned_on: "val"` like `thresholds.json`.

### 6.4 Saliency (supporting evidence only)

- 1D Grad-CAM on the final ResNet1D block, with an occlusion fallback for the
  cases Grad-CAM cannot cover (`analysis/saliency.py`).
- Produced for the 5 misclassified error cases plus one deterministic control
  (the first all-correct test record) in `runs/<run>/errors/saliency/`.
- Interpretation caveat that must accompany every saliency figure: the maps
  are **suggestive, not causal** — they show where the model looked, not why
  the decision was correct.

---

## 7. Evaluation checklist

- [ ] `metrics_val.csv` and `metrics_test.csv` with 5 classes + macro + micro
- [ ] `metrics_summary.json` with both threshold scenarios
- [ ] `thresholds.json` with `tuned_on: "val"` and the grid used
- [ ] `preds_test.csv` complete (N×5 probabilities + predictions)
- [ ] Test evaluated once, with the final checkpoint
- [ ] Figures F1–F8 generated and visually reviewed
- [ ] `comparison.csv` with per-class Δ
- [ ] `errors/` with ≥ 5 cases, figures and hypotheses
- [ ] `seed_aggregation.csv`, `bootstrap_ci_*.csv` and `calibration.json`
      present for every reported run
- [ ] No significance claim between runs (all pairwise macro CIs overlap)
- [ ] No number in the report without a CSV behind it
