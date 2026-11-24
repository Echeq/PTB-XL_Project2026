# PTB-XL ECG Multi-Label Classification

Multi-label classification of 12-lead ECGs from the public
[PTB-XL v1.0.3](https://physionet.org/content/ptb-xl/1.0.3/) dataset into the five
diagnostic superclasses **NORM, MI, STTC, CD, HYP**.

> Course project. Not a medical device.

**Status:** data pipeline and label construction complete and verified; model
training in progress. See `docs/00_OBJECTIVE.md` for the restated objective and
`docs/02_DEVELOPMENT_PLAN.md` for the roadmap.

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

Tests: `pytest -q` → 19 passed.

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
```

Planned (next phase):

```bash
ptbxl-ecg train --config configs/base.yaml --run-name resnet1d_base
ptbxl-ecg evaluate --run runs/resnet1d_base
ptbxl-ecg analyze-errors --run runs/resnet1d_base --n 5
```

---

## 6. Repository layout

```
configs/            YAML configs (base vs class-weighted)
docs/               objective, requirements, plan, architecture, evaluation, ADRs
src/ptbxl_ecg/
  core/             config, paths, logging, seeding, constants
  domain/           labels, splits, metrics (pure, unit-tested)
  data/             metadata, preprocessing, cache, statistics
  cli/              check-data, prepare
tests/              labels, splits, metrics, preprocessing
data/               raw dataset + processed cache (git-ignored)
runs/               per-experiment artifacts (git-ignored)
```

---

## 7. Results

Not available yet: the training phase is the next milestone. All reported numbers
will be generated into `runs/<run>/metrics_*.csv` and quoted from there.

---

## 8. Limitations and ethical note

- 100 Hz signals, five grouped superclasses, single seed unless stated.
- Labels inherit the annotation noise of the original clinical reports.
- The model is an academic exercise; it must not be used for diagnosis.

---

## 9. Citations

- Wagner, P., Strodthoff, N., Bousseljot, R.-D., Kreiseler, D., Lunze, F. I.,
  Samek, W., Schaeffter, T. (2020). PTB-XL, a large publicly available
  electrocardiography dataset. *Scientific Data* 7, 154.
  <https://doi.org/10.1038/s41597-020-0495-6>
- Goldberger, A. et al. PhysioNet. <https://physionet.org/content/ptb-xl/1.0.3/>
- scikit-learn, PyTorch, WFDB, NumPy, pandas, SciPy, Matplotlib.
