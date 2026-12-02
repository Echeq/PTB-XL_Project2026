# Documentation index

Working documentation for the PTB-XL multi-label ECG project.
The course brief (Chinese `.docx`) and its English translation are local-only
working references (`dist/local/`); they remain the source of truth but are not
published in this repo.

| # | Document | Purpose | When to use it |
|---|---|---|---|
| 00 | [Objective](00_OBJECTIVE.md) | Restated goal, definition of done, verified facts | First; before any coding |
| 01 | [Requirements](01_REQUIREMENTS.md) | What is mandatory, with acceptance criteria | When planning or reviewing |
| 02 | [Development plan](02_DEVELOPMENT_PLAN.md) | Phases, gates, milestones, calendar | Daily |
| 03 | [Priorities](03_PRIORITIES.md) | What to build first, what to cut | When time is short |
| 04 | [Architecture](04_ARCHITECTURE.md) | Module boundaries, data contracts, CLI | When adding code |
| 05 | [Data and labels](05_DATA_AND_LABELS.md) | Dataset, label mapping, splits, preprocessing | Data work (F1) |
| 06 | [Evaluation](06_EVALUATION.md) | Metrics, threshold protocol, error analysis | F3–F5 and writing |
| 07 | [Deliverables](07_DELIVERABLES.md) | Packaging, page/slide budget, checklists | Before submission |
| 08 | [Decisions and risks](08_DECISIONS_AND_RISKS.md) | ADRs, risk register, open questions | When something changes |
| 09 | [Getting started](09_GETTING_STARTED.md) | Exact commands, environment, troubleshooting | First session |

## Reading order

1. `00_OBJECTIVE.md` — what we are building and what counts as finished (5 min).
2. `03_PRIORITIES.md` — where the points are.
3. `05_DATA_AND_LABELS.md` + `04_ARCHITECTURE.md` — before touching data or code.
4. `02_DEVELOPMENT_PLAN.md` — the order and the stop conditions.

## Rules for this folder

- **English only** (project default language, see `08_DECISIONS_AND_RISKS.md` ADR-010).
- Numbers quoted in the report/slides must come from generated artifacts
  (`runs/**/*.csv`, `runs/**/*.json`), never from these documents.
- When a requirement changes, update it here **and** log it in `08_DECISIONS_AND_RISKS.md`.

## Repository state

- [x] Assignment brief + translation (local reference only, not published)
- [x] Dataset v1.0.3 downloaded, CRC-verified, extracted
- [x] Python 3.12 environment, dependencies, `requirements.txt`
- [x] Modular monolith skeleton (`src/ptbxl_ecg/`)
- [x] Labels, splits, metrics, preprocessing + 19 tests
- [x] Task 1 statistics on real data
- [x] Waveform cache (21,388 records, 152 s, 0 NaN)
- [x] Dataset, ResNet1D, training loop, evaluation, figures (33 tests)
- [x] Smoke run end-to-end (`runs/smoke/`)
- [x] Full training (F3) → comparison (F4) → error analysis (F5) → report/slides
      (baseline + weighted runs, 5 error cases, 10-page `.docx`, slide deck,
      submission zip with placeholders)
- [x] Innovation layer (2026-12-01): 3-seed rigor (test macro AUROC 0.9136 ± 0.0040,
      macro F1 0.7298 ± 0.0032), patient-level bootstrap CIs (base macro AUROC
      0.9156 [0.9078, 0.9230]; all pairwise macro CIs overlap → no significance
      claims), temperature-scaling calibration fitted on val only, 1D
      Grad-CAM/occlusion saliency (5 cases + deterministic control), SE-ResNet1D
      (364,859 params, macro AUROC 0.9167) and focal loss γ=2 (macro F1 0.7386);
      test suite grew 33 → 87 passing
- [x] Deliverables rebuilt with the new results (`dist/submission/`:
      10-page report, 12-slide deck); zip **not** rebuilt — student data pending
