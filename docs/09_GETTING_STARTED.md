# 09 — Getting started (F0/F1, completed)

**Version:** 1.1 · **Date:** 2026-11-24
Everything below was executed on this machine and produced the artifacts listed.

---

## 0. Environment facts

| Item | Value |
|---|---|
| OS / CPU / RAM | Linux, 8 cores, 23 GB (no GPU) |
| System Python | 3.14.8 — **no PyTorch wheels**, not used |
| Project Python | 3.12.16 via `uv` |
| torch | 2.15.0+cpu |
| numpy / pandas / sklearn / scipy / wfdb | 2.5.5 / 3.1.1 / 1.9.1 / 1.18.1 / 5.2.0 |
| Disk free | ~140 GB |
| Dataset | PTB-XL v1.0.3, 1.84 GB zip, extracted |

---

## 1. Environment creation (done)

```bash
cd /home/echeq/Projects/MedicalAI

uv venv --python 3.12 .venv
source .venv/bin/activate

# CPU-only PyTorch (~200 MB instead of ~2 GB of CUDA wheels)
uv pip install --index-url https://download.pytorch.org/whl/cpu torch

uv pip install numpy pandas scipy scikit-learn wfdb matplotlib pyyaml tqdm tabulate pytest

# freeze exactly what was resolved
uv pip freeze > requirements.txt

# install the project itself (entry point `ptbxl-ecg`)
uv pip install -e . --no-build-isolation
```

Recreating the environment elsewhere:

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install --index-url https://download.pytorch.org/whl/cpu torch
uv pip install -r requirements.txt
uv pip install -e . --no-build-isolation
```

Verification:

```bash
python -VV                       # Python 3.12.16
ptbxl-ecg --version              # ptbxl-ecg 0.1.0
pytest -q                        # 87+ passed
```

---

## 2. Dataset (done)

```bash
mkdir -p data/raw/ptb-xl && cd data/raw
curl -L -C - -o ptb-xl-1.0.3.zip \
  https://physionet-open.s3.amazonaws.com/ptb-xl/ptb-xl-1.0.3.zip
unzip -tq ptb-xl-1.0.3.zip
unzip -q ptb-xl-1.0.3.zip -d ptb-xl
mv ptb-xl/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3 ptb-xl/1.0.3
```

Bulk alternative (equivalent, many small files):

```bash
wget -r -N -c -np https://physionet.org/files/ptb-xl/1.0.3/
```

Result on disk:

```
data/raw/ptb-xl/1.0.3/{ptbxl_database.csv, scp_statements.csv, records100/, records500/}
data/raw/ptb-xl-1.0.3.zip     1.84 GB (can be deleted after extraction)
```

---

## 3. Pipeline commands

```bash
# 1. Verify the tree (fast, checks 500 headers by default when --sample is given)
ptbxl-ecg check-data --sample 500

# 2. Labels + splits + Task 1 statistics only (seconds)
ptbxl-ecg prepare --no-cache

# 3. Full preparation: adds the waveform cache (~10 min for 21,388 records)
ptbxl-ecg prepare

# 4. Smoke test on 64 records per split
ptbxl-ecg prepare --limit 64 --no-cache

# 5. Aggregated statistics (seed aggregation, patient-level bootstrap CIs)
python scripts/compute_statistics.py
```

Produced by step 3:

```
data/processed/
├── labels.csv                 21,388 rows, 12 columns
├── label_build_report.json    counters required by the report
├── norm_stats.json            train-only per-lead mean/std
├── cache_manifest.json        MD5 fingerprint + quality counters
├── X_train.npy                (17084, 12, 1000) float32
├── X_val.npy                  (2146, 12, 1000)
├── X_test.npy                 (2158, 12, 1000)
├── Y_*.npy                    uint8 (n, 5)
├── meta_*.csv
└── stats/
    ├── dataset_stats.csv
    ├── label_stats.csv
    ├── label_by_split.csv
    ├── cooccurrence_counts.csv / cooccurrence_percent.csv
    ├── nlabels_hist.csv
    ├── top_scp_codes.csv
    ├── signal_stats.csv
    └── split_audit.json
```

---

## 4. First test to keep green

`tests/test_labels.py` contains the contract that matters most:

```python
def test_label_order_is_canonical():
    assert LABELS == ("NORM", "MI", "STTC", "CD", "HYP")

def test_two_codes_same_superclass_are_binary(statements):
    mapping = superclass_map(statements)
    target = build_targets({"IMI": 80.0, "ASMI": 60.0}, mapping)
    assert target.sum() == 1          # binary OR, not a count
```

```bash
pytest -q tests/test_labels.py
```

That file plus `tests/test_splits.py` covers the 10 "data loading and label
mapping" points.

---

## 5. Order of work for the next sessions

1. Confirm the cache shape and a random record's range (sanity check).
2. `models/resnet1d.py` + `models/registry.py`.
3. `data/dataset.py` with normalisation and augmentation hooks.
4. `training/engine.py` → train 2 epochs with `--limit 64` (gate G2).
5. Full training, threshold tuning on val, single test evaluation (gate G3).
6. `pos_weight` comparison (gate G4).
7. Error analysis, figures, report, slides, packaging.

---

## 6. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `No matching distribution found for torch` | Python 3.14 | use the 3.12 venv |
| ~2 GB torch download | default index includes CUDA | `--index-url https://download.pytorch.org/whl/cpu` |
| `FileNotFoundError: ..._lr.hea.hea` | passing `.hea` to `wfdb.rdrecord` | use the extension-less path (`record_base_path`) |
| `scp_codes` will not parse | it is a dict literal in a CSV cell | `ast.literal_eval` (already handled) |
| Training extremely slow | `num_workers` competing with torch threads | `num_workers=2`, `torch.set_num_threads(8)` |
| High memory in the loader | batch 256 × 12 × 1000 float32 | batch 64 |
| `cache fingerprint mismatch` | metadata CSV changed | intentional rebuild; check `cache_manifest.json` |
| `patient leakage detected` | split altered | never edit folds; re-run `prepare` |
