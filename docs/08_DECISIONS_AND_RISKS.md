# 08 — Decisions and risks

**Version:** 1.1 · **Date:** 2026-11-24

## 1. Decision log (lightweight ADRs)

Context → decision → consequences. To change a decision, add a new entry; never
delete history. Update the affected documents in the same commit.

### ADR-001 — Python 3.12 via `uv`, CPU-only

- **Context:** the host has Python 3.14.8 without PyTorch wheels, no GPU, 8 cores,
  23 GB RAM.
- **Decision:** `uv venv --python 3.12`; CPU training; model ≤ 1.5 M parameters.
- **Consequences:** reproducible install; 1–3 h training; no large or pre-trained
  models; runtime must be measured and reported.

### ADR-002 — 100 Hz version only

- **Decision:** `records100/` exclusively; `records500/` is present but unused.
- **Consequences:** less QRS detail; sufficient for five superclasses; stated as a
  limitation.

### ADR-003 — Canonical order `NORM, MI, STTC, CD, HYP`

- **Decision:** constant `LABELS` is the only source; everything derives from it.
- **Consequences:** any new table must be generated from `LABELS`; a test enforces it.

### ADR-004 — Exclude the 411 records without a diagnostic statement

- **Context:** some ECGs only carry rhythm/form codes. Treating them as negative in
  all five classes is a strong assumption.
- **Decision:** exclude them from train/val/test (21,799 → 21,388); report 411 and
  1.89 % in the report.
- **Consequences:** smaller N; must be justified in the text; `has_diagnostic`
  remains in `labels.csv` so the decision is reversible.

### ADR-005 — Own ResNet1D, trained from scratch

- **Context:** no GPU, no ECG pre-trained weights available, brief asks for "at
  least one deep model".
- **Decision:** four-stage ResNet1D, 0.3–1.5 M parameters, `BCEWithLogitsLoss`.
- **Consequences:** fast, interpretable, reproducible; expected macro AUROC 0.88–0.93.

### ADR-006 — Per-class thresholds maximising F1 on validation

- **Decision:** sweep 0.05–0.95 (step 0.01) on val, freeze in `thresholds.json`,
  apply to test; also report the 0.5 scenario.
- **Consequences:** higher F1; must not be presented as the only valid result.

### ADR-007 — Cache unnormalised signals

- **Decision:** cache band-pass filtered mV values; normalise in the `Dataset`.
- **Consequences:** ~1 GB on disk; changing normalisation does not require a rebuild;
  the manifest records the settings for reproducibility.

### ADR-008 — One comparison experiment, `pos_weight`

- **Decision:** BCE without weighting vs BCE with `pos_weight` computed on train.
- **Consequences:** negligible extra cost, clear story about imbalance;
  augmentation becomes future work.

### ADR-009 — Notebooks for exploration only

- **Decision:** no reported result is produced in a notebook; everything goes
  through `ptbxl-ecg` commands.
- **Consequences:** useful notebook analysis is promoted to a package function.

### ADR-010 — English is the project language

- **Context:** the team works in Spanish, the course is taught in Chinese, and the
  brief accepts English artefacts.
- **Decision:** documentation, code, identifiers, docstrings, commit messages and
  the README are in English. The report/slides language is confirmed with the
  instructor (Q-02); if Chinese is required, the code and figures stay in English.
- **Consequences:** all `docs/` were rewritten in English; Spanish remains only as
  the spoken working language.

### ADR-011 — Modular monolith instead of scripts or microservices

- **Context:** a course project needs clarity and reproducibility, not deployment
  infrastructure.
- **Decision:** one installable package with `core`, `domain`, `data`, `models`,
  `training`, `evaluation`, `analysis`, `cli`; strict dependency direction; a single
  CLI entry point.
- **Consequences:** `domain` is pure and unit-tested; I/O is isolated; the model or
  the metrics can be replaced without touching data code.

### ADR-012 — Separate "non-diagnostic" from "unknown" SCP codes

- **Context:** the first implementation lumped both into one counter (30,286
  occurrences), which hides whether the mapping is incomplete.
- **Decision:** count codes with `diagnostic == 0` separately from codes absent
  from `scp_statements.csv`. The latter should be zero.
- **Consequences:** the report can state "N rhythm/form codes ignored, 0 unmapped
  codes", which is auditable. Both counters are in `label_build_report.json`.

### ADR-013 — Accept early stopping at epoch 12 for the baseline

- **Context:** validation macro AUROC peaks at epoch 4 and declines afterwards
  (0.9216 → 0.9085 by epoch 11), while training loss keeps falling from 0.345 to
  0.148. The model overfits quickly at lr 1e-3 with 17k records.
- **Decision:** keep the epoch-4 checkpoint as the baseline and report the
  behaviour; do not re-tune mid-project.
- **Consequences:** the baseline is honest and reproducible, but leaves
  performance on the table. The refinement phase (lower lr, stronger
  augmentation, early-stopping patience on AUPRC) is the first candidate
  improvement and must be reported as a separate run, not as a replacement.

### ADR-014 — Patient-level bootstrap for confidence intervals

- **Context:** the 2,158 test records come from fewer patients than records;
  resampling records would overstate the effective sample size.
- **Decision:** bootstrap confidence intervals resample `patient_id` (all
  records of a drawn patient enter the replicate), mirroring the
  patient-level leakage-audit convention used for the splits.
- **Consequences:** CIs are honest w.r.t. patient variability; they are stored
  in `runs/statistics/` and quoted in the report as intervals, not point
  estimates.

### ADR-015 — Temperature scaling fitted on validation only

- **Context:** calibration needs a data split not used for training, and the
  test set must remain untouched until final evaluation.
- **Decision:** temperature scaling is fitted on validation ONLY, enforced by
  a code guard that raises if test data is passed. Calibration is never framed
  as improving AUROC — temperature scaling is monotone per class and changes
  only the confidence/NLL/reliability story.
- **Consequences:** calibration metrics (`calibration.json`) are reproducible
  and leak-free; the report describes calibration as a reliability improvement.

### ADR-016 — Focal loss gamma=2 (paper value), untuned

- **Context:** the imbalance-handling comparison (BCE with `pos_weight`) could
  be extended to focal loss, but tuning gamma would need many CPU runs.
- **Decision:** use gamma=2, the paper value, without tuning; a single run
  (`runs/resnet1d_focal/`) is reported as an honest ablation.
- **Consequences:** one extra number set, no hyperparameter search claims;
  the ablation is clearly labelled as a single-run result.

### ADR-017 — SE-ResNet1D evaluated at matched parameter budget

- **Context:** adding squeeze-and-excitation blocks changes the parameter
  count, making naive comparisons misleading.
- **Decision:** SE-ResNet1D is evaluated at a matched parameter budget
  (364,859 vs 359,749 for the base ResNet1D), with one configuration and no
  tuning.
- **Consequences:** the comparison is parameter-fair and reproducible;
  per-epoch cost differences are documented rather than tuned away.

### ADR-018 — Heavy training serialized on CPU

- **Context:** concurrent torch runs caused ~20x per-epoch slowdown
  (~950 s/epoch vs ~40 s/epoch solo) via thread oversubscription.
- **Decision:** serialize all heavy training runs; run one torch process at a
  time on the CPU-only machine.
- **Consequences:** predictable wall-clock times; the slow-down is recorded as
  a lesson rather than a permanent constraint.

### ADR-019 — Report stays at 10 body pages (hard cap)

- **Context:** the assignment caps the report body at 10 pages; new statistics
  results could blow the budget.
- **Decision:** keep the report at 10 body pages (hard cap met) and fold new
  results in by consolidating: the training-curves figure was dropped and the
  co-occurrence figure was replaced by prose.
- **Consequences:** every added section displaced existing material; content
  parity with slides is maintained at summary level.

---

## 2. Risk register

Probability / impact: H = high, M = medium, L = low.

| ID | Risk | P | I | Mitigation | Trigger |
|---|---|---|---|---|---|
| R1 | Label mapping error | L | H | Synthetic tests; counts match literature; 20 records reviewed by hand | Absurd counts at G1 |
| R2 | Patient leakage | L | H | `assert_no_leakage`; audit JSON | assertion fails |
| R3 | Download incomplete | L | M | CRC verified, 21,799 headers, MD5 stored | `check-data` reports missing |
| R4 | Training too slow on CPU | M | H | Small model; 20–40 epochs; measure s/epoch at F2; `--limit` | > 5 min/epoch |
| R5 | Test peeking during development | M | H | One final `evaluate`; log date and hash | changes after seeing test |
| R6 | Inconsistent numbers across deliverables | H | M | Single source (`runs/`); checklist §5 of doc 07 | number differs |
| R7 | No time left for the report | M | H | Freeze results on day 8; cut F4 before F6 | day 10 without draft |
| R8 | Code not reproducible (paths, deps) | M | M | `--data-root`, pinned requirements, clean-venv test | G8 failure |
| R9 | Clinical over-interpretation in discussion | M | M | Hypothesis vocabulary; explicit ethical note | diagnostic claims |
| R10 | Loss of artifacts | L | H | `runs/` copied to cloud; git for code; never delete caches | disk failure |
| R11 | Report language confirmed too late | M | M | Ask in week 1 (Q-02) | no answer before F6 |
| R12 | Weak headline metric (< 0.85) | L | M | Check labels and split before architecture; report the truth | G3 red |
| R13 | Cache/dataset mismatch after metadata change | L | M | MD5 fingerprint in `cache_manifest.json` | fingerprint differs → rebuild |

---

## 3. Open questions

| ID | Question | To whom | Blocks |
|---|---|---|---|
| Q-01 | Submission and presentation dates | Instructor | Planning |
| Q-02 | Language of report and slides | Instructor | F6, F7 |
| Q-03 | Class, student ID and name for the zip | Student | F8 |
| Q-04 | GPU or server available? | Instructor | Model size |
| Q-05 | Are pre-trained weights allowed? | Instructor | ADR-005 |
| Q-06 | Is excluding the 411 records acceptable? | Instructor (or document) | ADR-004 |
| Q-07 | Must weights be submitted, or is retraining enough? | Instructor | Zip contents |

---

## 4. Change log

| Date | Change | Documents affected |
|---|---|---|
| 2026-11-23 | Initial planning documentation (Spanish) | all |
| 2026-11-24 | Documentation rewritten in English; objective restated with measured data; ADR-010…012 added; dataset and environment completed | all |
| 2026-11-24 | Full pipeline completed: baseline and weighted runs evaluated, 5 error cases, report and slides generated, submission zip built; ADR-013 added | 00, 02, 07, 08 |
| 2026-12-01 | Innovation layer added: patient-level bootstrap CIs, seed aggregation, calibration (temperature scaling), saliency, SE-ResNet1D and focal-loss ablations; report rebuilt at 10 body pages, deck rebuilt at 12 slides; ADR-014…019 added; zip pending student data | 00, 02, 03, 04, 06, 07, 08 |
| 2026-12-02 | Git history purged of `dist/` and `reports/` paths per user decision; pre-rewrite hashes are local provenance only | README, 08 |
