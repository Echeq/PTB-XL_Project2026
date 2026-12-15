# PTB-XL ECG Multi-Label Classification

Multi-label classification of 12-lead ECGs from the public
[PTB-XL v1.0.3](https://physionet.org/content/ptb-xl/1.0.3/) dataset into the five
diagnostic superclasses **NORM, MI, STTC, CD, HYP**.

> Course project. Not a medical device.

**Status:** data pipeline, labels, model, training, evaluation, figures, report
and slides are implemented and verified end-to-end (87 passing tests). Reported
runs live under `runs/`; the lean submission package contains the report, slides
and code only. See `docs/00_OBJECTIVE.md` and `docs/02_DEVELOPMENT_PLAN.md`.

---

## 1. Environment

Python 3.12 (PyTorch has no wheels for 3.14), CPU-only by design.

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install --index-url https://download.pytorch.org/whl/cpu torch
uv pip install -r requirements.txt
uv pip install -e . --no-build-isolation
```

Verified versions: Python 3.12.16, torch 2.15.0+cpu, numpy 2.5.5, pandas 3.1.1,
scikit-learn 1.9.1, scipy 1.18.1, wfdb 5.2.0, matplotlib, PyYAML.

Tests: `pytest -q` → 87 passed.

---

## 2. Data

Download the official archive (1.84 GB) and extract it:

```bash
mkdir -p data/raw/ptb-xl && cd data/raw
curl -L -C - -o ptb-xl-1.0.3.zip \
  https://physionet-open.s3.amazonaws.com/ptb-xl/ptb-xl-1.0.3.zip
unzip -tq ptb-xl-1.0.3.zip
unzip -q ptb-xl-1.0.3.zip -d ptb-xl
mv ptb-xl/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3 ptb-xl/1.0.3
```

Expected layout (`data/raw/ptb-xl/1.0.3/`):

```
ptbxl_database.csv          # 21,799 records
scp_statements.csv          # 71 SCP statements
records100/00000/00001_lr.dat|.hea
records500/...              # not used (5x compute, no benefit here)
```

Licence: Creative Commons Attribution 4.0 International.
Raw waveforms are **never** committed or packaged.

---

## 3. Labels

Construction rule (implemented in `src/ptbxl_ecg/domain/labels.py`):

1. Keep SCP statements with `diagnostic == 1` in `scp_statements.csv`.
2. Map each to its `diagnostic_class`.
3. For a record, a label is 1 if **any** of its `scp_codes` maps to that
   superclass (binary OR, never a count).

Fixed order everywhere:

```python
LABELS = ("NORM", "MI", "STTC", "CD", "HYP")
```

Measured on v1.0.3 (2026-11-24):

| Label | Positives |
|---|---:|
| NORM | 9,514 |
| MI | 5,469 |
| STTC | 5,235 |
| CD | 4,898 |
| HYP | 2,649 |

21,388 records (of 21,799) carry at least one diagnostic superclass; the 411
without one (1.89 %) are excluded and the count is reported. 24.05 % of records
are multi-label (mean 1.30 labels, max 4).

---

## 4. Splits

Official `strat_fold`: folds 1–8 train, 9 validation, 10 test.

| Split | Records | Patients |
|---|---:|---:|
| train | 17,084 | 14,823 |
| val | 2,146 | 1,917 |
| test | 2,158 | 1,877 |

Patients shared between splits: **0** (audited in code, see
`data/processed/stats/split_audit.json`). Normalisation statistics are computed on
train only.

---

## 5. Commands

```bash
# verify the dataset tree
ptbxl-ecg check-data --sample 500

# labels + splits + Task 1 statistics (seconds)
ptbxl-ecg prepare --no-cache

# full preparation incl. waveform cache (~10 min)
ptbxl-ecg prepare

# smoke test
ptbxl-ecg prepare --limit 64 --no-cache

# train (writes runs/<name>/)
ptbxl-ecg train --config configs/base.yaml --run-name resnet1d_base

# evaluate: thresholds from validation, metrics and figures for val + test
ptbxl-ecg evaluate --run runs/resnet1d_base

# error analysis, run comparison and report figures/tables
ptbxl-ecg analyze-errors --run runs/resnet1d_base --n 5
ptbxl-ecg compare --runs runs/resnet1d_base runs/resnet1d_weighted \
  --out reports/comparison.csv
ptbxl-ecg report-assets --run runs/resnet1d_base \
  --comparison runs/resnet1d_base runs/resnet1d_weighted

# rebuild the human deliverables and the submission archive
ptbxl-ecg build-report --run runs/resnet1d_base --out 01_实验报告.docx
ptbxl-ecg build-slides --run runs/resnet1d_base --out 02_汇报PPT.pptx
ptbxl-ecg package --report 01_实验报告.docx --slides 02_汇报PPT.pptx \
  --class-name CLASS --student-id ID --name NAME --lean

# run the test suite
pytest -q
```

Fast smoke run (about 15 s):

```bash
ptbxl-ecg train --limit 1024 --epochs 2 --run-name smoke
ptbxl-ecg evaluate --run runs/smoke
```

Model weights are not shipped in the lean submission package. Retrain the
reported baseline from scratch with
`ptbxl-ecg train --config configs/base.yaml --run-name resnet1d_base`
(about 7 minutes on CPU, 12 epochs), then run the evaluation commands above.

Optional: the public repository with full experiment history is at https://github.com/Echeq/PTB-XL_Project2026.

---

## 6. Repository layout

```
configs/            YAML configs (base vs class-weighted)
docs/               objective, requirements, plan, architecture, evaluation, ADRs
src/ptbxl_ecg/
  core/             config, paths, logging, seeding, constants
  domain/           labels, splits, metrics (pure, unit-tested)
  data/             metadata, preprocessing, cache, dataset, statistics
  models/           ResNet1D + registry
  training/         losses, training loop, run provenance
  evaluation/       thresholds, metrics, predictions, figures
  inference.py      shared sigmoid/prediction helper
  cli/              check-data, prepare, train, evaluate
tests/              labels, splits, metrics, preprocessing, model, dataset, losses
data/               raw dataset + processed cache (git-ignored)
runs/               per-experiment artifacts (git-ignored)
```

---

## 7. Results

Test split (fold 10), thresholds selected per class on validation (fold 9) and
applied unchanged. Numbers are read from `runs/resnet1d_base/metrics_test.csv`.

| Label | AUROC | AUPRC | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|---:|---:|
| NORM | 0.9411 | 0.9179 | 0.8192 | 0.9034 | 0.8593 | 963 |
| MI | 0.9078 | 0.7885 | 0.7024 | 0.7036 | 0.7030 | 550 |
| STTC | 0.9314 | 0.8212 | 0.7562 | 0.7562 | 0.7562 | 521 |
| CD | 0.9016 | 0.8200 | 0.7671 | 0.6774 | 0.7195 | 496 |
| HYP | 0.8961 | 0.6562 | 0.5541 | 0.6450 | 0.5961 | 262 |
| **macro** | **0.9156** | **0.8008** | 0.7198 | 0.7372 | **0.7268** | 2792 |
| **micro** | 0.9285 | 0.8432 | 0.7494 | 0.7722 | 0.7606 | 2792 |

Comparison with class weighting (`pos_weight`), identical data, seed and budget:

| | Baseline | Weighted | Δ |
|---|---:|---:|---:|
| macro F1 | 0.7268 | 0.7335 | +0.0067 |
| HYP F1 | 0.5961 | 0.6330 | +0.0368 |
| MI F1 | 0.7030 | 0.7122 | +0.0092 |
| CD F1 | 0.7195 | 0.7096 | −0.0099 |
| macro AUROC | 0.9156 | 0.9150 | −0.0006 |

The weighting trades a little CD/STTC F1 for a clearly better HYP (the rarest
class), leaving the ranking metric unchanged. 41.2 % of test records have at
least one label error; errors are more frequent in records flagged with
`extra_beats` (56.3 % vs 39.8 %) and `second_opinion` (51.5 % vs 40.9 %), which
supports annotation/ambiguity as a main source of residual error.

> A smoke run (`runs/smoke`, 1,024 records, 2 epochs) exists only to validate the
> pipeline and is excluded from the report and the submission package.

---

## 8. Limitations and ethical note

- 100 Hz signals, five grouped superclasses, single seed unless stated.
- Labels inherit the annotation noise of the original clinical reports.
- The model is an academic exercise, not a medical device; it must not be used
  for diagnosis.

---

## 9. Citations

- Wagner, P., Strodthoff, N., Bousseljot, R.-D., Kreiseler, D., Lunze, F. I.,
  Samek, W., Schaeffter, T. (2020). PTB-XL, a large publicly available
  electrocardiography dataset. *Scientific Data* 7, 154.
  <https://doi.org/10.1038/s41597-020-0495-6>
- Goldberger, A. et al. PhysioNet. <https://physionet.org/content/ptb-xl/1.0.3/>
- scikit-learn, PyTorch, WFDB, NumPy, pandas, SciPy, Matplotlib.

---

## 10. History note

Repository history was rewritten on 2026-12-02 to remove generated deliverables
and report assets (`dist/`, `reports/`) from all commits. Commit hashes recorded
in `runs/*/git_commit.txt` and docs dated before 2026-12-02 refer to
pre-rewrite history and are kept for local provenance only.
