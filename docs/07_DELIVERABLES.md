# 07 — Deliverables and checklists

**Version:** 1.2 · **Date:** 2026-12-01

> **Current state (2026-12-01):** report rebuilt at 10 body pages (hard cap
> met); deck rebuilt at 12 slides (1 new: statistical rigor + calibration);
> new table/figure families added — bootstrap confidence intervals, seed
> aggregation, calibration (reliability), saliency maps. The submission zip
> is **NOT rebuilt**: it is pending the student's class/ID/name.

## 1. Final package

Exact name (mandatory):

```
班级_学号_姓名_PTBXL_ECG多标签分类.zip
```

Contents:

```
班级_学号_姓名_PTBXL_ECG多标签分类.zip
├── 01_实验报告.docx
├── 02_汇报PPT.pptx
└── 03_项目代码/
    ├── README.md
    ├── requirements.txt
    ├── pyproject.toml
    ├── configs/
    ├── src/ptbxl_ecg/
    ├── tests/
    ├── docs/                  # optional, shows process quality
    └── runs/                  # light artifacts only: CSV, JSON, figures, best.pt if small
```

**Forbidden inside the zip:** `data/raw/`, `records100/`, `records500/`, `X_*.npy`,
`.venv/`, `__pycache__/`, `.git/`, notebooks with large outputs.

Weights: if `best.pt` is < 30 MB, include it and document the config that produced
it. Otherwise exclude it and explain in the README how to retrain (command and
expected time).

---

## 2. README (DR-04, DR-05) — mandatory structure

```markdown
# PTB-XL ECG Multi-Label Classification

## 1. Summary            (3 lines: task, model, headline result)
## 2. Environment         (Python 3.12, uv, pip install -r requirements.txt, CPU/GPU)
## 3. Data                (download link, expected path, folder layout, licence)
## 4. Labels              (exact order, mapping rule, resulting record count)
## 5. Splits              (folds 1-8/9/10, patient audit result)
## 6. Commands            (check-data / prepare / train / evaluate / analyze-errors)
## 7. Results             (macro/micro table + pointer to runs/)
## 8. Repository layout
## 9. Limitations and ethical note (not a medical device)
## 10. Citations
```

Quality bar: a classmate with the dataset downloaded must reproduce the results
table **without asking anything**. That is the standard for the 10 reproducibility
points.

---

## 3. Word report (DR-02)

Body: **6–10 pages** (excluding cover, references, appendices). 11–12 pt, 1.15
line spacing, numbered figures cited in the text.

| # | Section | Length | Minimum content | Data source |
|---|---|---|---|---|
| — | Cover | 1 p. | Title, course, name, student ID, date | — |
| — | Abstract + keywords | 0.3 p. | 150–250 words: task, method, result, conclusion; 4–6 keywords | — |
| 1 | Introduction | 0.7 p. | Why multi-label ECG; why PTB-XL; objective | — |
| 2 | Task definition | 0.5 p. | Five superclasses, multi-label, `y ∈ {0,1}^5` | `LABELS` |
| 3 | Data and labels | 1.5 p. | PTB-XL v1.0.3, 100 Hz, SCP mapping, rules, counts, Tables 1–2 | `stats/` |
| 4 | Method | 1.5 p. | Preprocessing, split, architecture, loss, optimiser, hyper-parameters, HW/SW | `config.yaml`, `env.txt` |
| 5 | Results | 2.0 p. | Per-class table, macro/micro, thresholds, comparison, ROC/PR/CM | `metrics_*.csv` |
| 6 | Error analysis and discussion | 1.5 p. | ≥ 5 cases, imbalance, label noise, limitations | `errors/` |
| 7 | Conclusion | 0.3 p. | What was done, what was learned, next step | — |
| — | References | — | PTB-XL, paper, sklearn, PyTorch/WFDB | — |

Formatting: tables must match the slides exactly (generate both from the same
CSV). No terminal screenshots, no full code listings.

---

## 4. Slides (DR-03)

**8–12 slides**, 8–10 minutes. Suggested 11:

| # | Slide | Single message | Min |
|---|---|---|---|
| 1 | Title | Task + name | 0.2 |
| 2 | Motivation | One ECG can carry several diagnoses → multi-label | 0.8 |
| 3 | Dataset | PTB-XL: 21.8k ECG, 12 leads, 5 superclasses | 0.8 |
| 4 | Labels and mapping | SCP → superclass; how `Y` is built | 1.0 |
| 5 | Distribution and co-occurrence | Imbalance + real multi-label structure (F1, F2) | 1.0 |
| 6 | Preprocessing and split | 100 Hz, train-only normalisation, folds 1–8/9/10 | 0.8 |
| 7 | Model | ResNet1D diagram, loss, training | 1.2 |
| 8 | Experimental setup | Hyper-parameters, val thresholds, seed, CPU budget | 0.7 |
| 9 | Results | Per-class table + macro/micro; ROC/PR | 1.5 |
| 10 | Comparison and errors | Experiment vs baseline + 1–2 cases | 1.2 |
| 11 | Limitations and conclusion | Honesty + lessons | 0.8 |

Rules: ≤ 6 lines of text per slide, one large figure per slide, numbers identical
to the report, rehearse with a timer at least twice.

### Likely questions (prepare a 30-second answer)

1. Why multi-label instead of multi-class?
2. How did you prevent patient leakage?
3. Why this threshold and not 0.5?
4. How did you handle class imbalance?
5. Why 100 Hz and not 500 Hz?
6. What does AUPRC mean and why does it matter here?
7. Why does the model fail on HYP?
8. What would you improve with more time or a GPU?

---

## 5. Cross-deliverable consistency (DR-07)

One mistake here is visible during the defence:

- [ ] Order `NORM, MI, STTC, CD, HYP` in: `LABELS`, `labels.csv`,
      `metrics_*.csv`, report tables, slide tables and figures.
- [ ] Record and patient counts identical in README, report and slides (and equal
      to `dataset_stats.csv`).
- [ ] Macro/micro in the report = slides = `metrics_summary.json`.
- [ ] Model parameter count identical in report, slides and `env.txt`/log.
- [ ] Thresholds quoted = `thresholds.json`.
- [ ] Model/experiment name identical in all three (`resnet1d_base`).
- [ ] Same checkpoint-selection metric in report and code (`val_auroc_macro`).
- [ ] Training time quoted = the one in `history.csv`.

---

## 6. Final verification (G8)

Run in a clean directory or a fresh venv:

```bash
# 1. Install
uv venv --python 3.12 && source .venv/bin/activate
uv pip install --index-url https://download.pytorch.org/whl/cpu torch
uv pip install -r requirements.txt
uv pip install -e . --no-build-isolation

# 2. Tests
pytest -q

# 3. Smoke test without the full dataset
ptbxl-ecg check-data --sample 200
ptbxl-ecg prepare --limit 64 --no-cache
ptbxl-ecg train --limit 64 --epochs 1 --run-name smoke_check
ptbxl-ecg evaluate --run runs/smoke_check

# 4. Full pipeline (the artifacts quoted in the report)
ptbxl-ecg train --config configs/base.yaml --run-name resnet1d_base
ptbxl-ecg evaluate --run runs/resnet1d_base
ptbxl-ecg analyze-errors --run runs/resnet1d_base --n 5
ptbxl-ecg compare --runs runs/resnet1d_base runs/resnet1d_weighted --out reports/comparison.csv
ptbxl-ecg report-assets --run runs/resnet1d_base \
  --comparison runs/resnet1d_base runs/resnet1d_weighted
ptbxl-ecg build-report --run runs/resnet1d_base --out 01_实验报告.docx
ptbxl-ecg build-slides --run runs/resnet1d_base --out 02_汇报PPT.pptx
ptbxl-ecg package --report 01_实验报告.docx --slides 02_汇报PPT.pptx \
  --class-name CLASS --student-id ID --name NAME

# 4. Leakage audit
cat data/processed/stats/split_audit.json

# 5. Absolute-path check
grep -rnE "/(home|Users)/|[A-Z]:/" --include="*.py" --include="*.yaml" src configs

# 6. Zip size and contents
unzip -l 班级_学号_姓名_PTBXL_ECG多标签分类.zip | head -50
du -sh 班级_学号_姓名_PTBXL_ECG多标签分类.zip
```

Criteria: `pytest` green; smoke test under 10 minutes; the grep only matches
comments; zip < 200 MB and no raw data.

### Packaging checklist

- [ ] Exact zip name (class, student ID, name correct)
- [ ] `01_实验报告.docx` opens with no broken fonts, 6–10 body pages
- [ ] `02_汇报PPT.pptx` has 8–12 slides and opens correctly
- [ ] `03_项目代码/README.md` with copy-paste commands
- [ ] `requirements.txt` with pinned versions
- [ ] No `data/raw`, no `.npy`, no `.venv`, no `__pycache__`
- [ ] No absolute paths
- [ ] Citations in the report and README
- [ ] Ethical note ("not a medical device") in report and README
- [ ] Backup copy of the zip in the cloud
