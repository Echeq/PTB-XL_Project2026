# 03 — Priorities

**Version:** 1.2 · **Date:** 2026-12-01 (Could tier completed; see §2)

## 1. Where the points are

| Block | Points | Effort density | Comment |
|---|---:|---|---|
| Code | 40 | High | 10 points just for loading data and mapping labels correctly |
| Report | 30 | Medium | 8 pts results + 7 pts discussion come from artifacts already produced |
| Slides | 30 | Medium | The 10 pts "results analysis" is the same material as the report |

The code is the multiplier: a clean pipeline produces the 40 code points, the
report tables and the slide figures at once. Hence the order is **correctness
first, performance second**.

The rubric explicitly rewards *mapping correctness, experimental rigour,
credibility and analysis quality* over the single best metric. An honest 0.89
with a clear analysis beats a suspicious 0.93.

---

## 2. MoSCoW

### Must (no submission without these)

| # | Item | Requirement |
|---|---|---|
| M1 | SCP → 5 superclasses with `diagnostic == 1` | FR-03 |
| M2 | Fixed order `NORM, MI, STTC, CD, HYP` | FR-04 |
| M3 | Official split 1–8/9/10, disjoint patients, audited | FR-05, FR-06 |
| M4 | Normalisation from train only | FR-07 |
| M5 | One trained deep model | FR-10 |
| M6 | Per-class + macro + micro metrics on val and test | ER-01, ER-02 |
| M7 | Documented threshold, tuned on val | ER-03 |
| M8 | README with commands that work | DR-04, DR-05 |
| M9 | Report 6–10 pages with cover/abstract/keywords/references | DR-02 |
| M10 | 8–12 slides | DR-03 |
| M11 | ≥ 5 misclassified cases analysed | FR-13 |

### Should (clearly raises the grade)

| # | Item | Protects |
|---|---|---|
| S1 | Tests for labels/splits/metrics/preprocessing | 10 pts reproducibility |
| S2 | Comparison experiment (class weighting) | 8 pts methods + rigour |
| S3 | ROC/PR curves and confusion matrices | 10 pts analysis |
| S4 | Task 1 statistics in CSV (co-occurrence, multi-label) | 10 pts loading/labels |
| S5 | Training log and timings | credibility |
| S6 | Discussion of imbalance, label noise, limitations | 7 pts discussion |

### Could (if time remains) — **ALL DONE** (2026-12-01, artifacts verified)

- **Done** — Mean ± std over 3 seeds (`runs/statistics/seed_aggregation.csv`).
- **Done** — Bootstrap confidence intervals for macro AUROC: patient-level,
  1,000 resamples, seed 0 (`runs/statistics/bootstrap_ci_*.csv`).
- **Done** — Grad-CAM / lead-wise saliency: 1D Grad-CAM on the final ResNet1D
  block + occlusion fallback, 5 misclassified cases + a deterministic control
  (`runs/<run>/errors/saliency/`).
- **Done** — A second architecture as an extra comparison: SE-ResNet1D,
  364,859 params (+1.4 %), arch-only config diff (`runs/seresnet1d_base/`).
- **Done** — Calibration (Brier score, ECE): temperature scaling (shared +
  per-class) fitted on validation only (`runs/<run>/calibration.json`).

Beyond this list, a focal-loss run (γ=2, untuned paper value,
`runs/resnet1d_focal/`) was added as a third loss for the comparison; see
ADR-016 in `08_DECISIONS_AND_RISKS.md`. Two extra constraints came with this
work: the report was consolidated to stay within 10 body pages and heavy
training is now serialized on CPU (ADR-019, ADR-018).

### Won't (explicitly out)

- Massive hyper-parameter search.
- Ensembles of many models.
- 500 Hz data.
- Web app or interactive demo.
- Manual annotation or eyeball cleaning of labels.

---

## 3. Impact / effort ranking

| Priority | Action | Impact | Effort | When |
|---|---|---|---|---|
| 1 | `labels.py` + synthetic-case tests | Very high | 2 h | **done** |
| 2 | Leakage audit (patient + normalisation scope) | Very high | 1 h | **done** |
| 3 | `metrics.py` with macro/micro + `preds_test.csv` | Very high | 3 h | **done** |
| 4 | Reproducible baseline with 2 epochs | Very high | 4 h | day 3–4 |
| 5 | Auto-generated metrics table (CSV → Markdown) | High | 1 h | day 4 |
| 6 | Threshold tuning on validation + `thresholds.json` | High | 1 h | day 6 |
| 7 | 5 error cases with figures | High | 3 h | day 8 |
| 8 | README with copy-paste commands | High | 1 h | day 8 |
| 9 | Comparison experiment | Medium | 4 h | day 7 |
| 10 | 3 seeds / bootstrap CI | Low | 4 h | **done** (2026-12-01) |

**Rule:** do not start item *n+1* before closing item *n*.

---

## 4. Anti-patterns that lose points

| Anti-pattern | Why it hurts | Correct alternative |
|---|---|---|
| Reporting accuracy | Explicitly forbidden by the brief | AUROC/AUPRC/P/R/F1 + macro/micro |
| Choosing the threshold on test | Leakage, direct penalty | Sweep on val, freeze, apply to test |
| Mean/std over all data | Normalisation leakage | Train-only statistics |
| Oversampling before the split | Duplicates patients across splits | Loss weighting (`pos_weight`) |
| Dropping odd records silently | Reads as manipulation | Document count and rule |
| Typing metrics by hand into the report | Inconsistency risk | Copy from `runs/*/metrics_test.csv` |
| Notebook as the only code | 10 reproducibility points at risk | Scripts + CLI + tests |
| Terminal screenshots in the report | Presentation penalty | Real tables |
| Huge model with no compute budget | Never finishes | Small model, well evaluated |
| Clinical over-interpretation of errors | Undefendable claims | Describe the signal, state a hypothesis |

---

## 5. Cut order when time is short

Cut top-down, never the reverse:

1. **Drop:** 3 seeds / bootstrap CI / Grad-CAM / second architecture.
2. **Drop:** the second comparison (keep only `pos_weight`, cheap and defensible).
3. **Simplify:** report to 6–7 pages (the allowed minimum), keeping every section.
4. **Simplify:** slides to 8.
5. **Simplify:** epochs 40 → 20.
6. **Never:** leakage audit, full metrics, error analysis, numeric consistency.

---

## 6. Suggested time budget

| Activity | % of time |
|---|---:|
| Data, labels, splits, tests | 20 % |
| Model and training | 25 % |
| Evaluation and error analysis | 20 % |
| Report | 20 % |
| Slides and rehearsal | 10 % |
| Packaging and verification | 5 % |

If "model" exceeds 40 %, you are over-investing in metrics and neglecting 60
points of report + presentation.

---

## 7. Performance expectations (for calibration, not copying)

Literature with 1D CNN / ResNet1D trained from scratch on PTB-XL (5 superclasses,
100 Hz): **macro AUROC on test ≈ 0.90–0.93**, with NORM and CD above HYP and MI in
AUPRC because of class imbalance. A result of 0.88–0.92 is perfectly defensible
with a good analysis; chasing 0.95+ at the cost of rigour is the most expensive
mistake in this assignment.

If macro AUROC comes out **< 0.85**, suspect the **label mapping** or the
**split** before the model.
