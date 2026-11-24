# 05 — Data and labels

**Version:** 1.1 · **Date:** 2026-11-24
This is the most sensitive document in the project: an error here invalidates the
report (10 code points plus the credibility of everything else).

---

## 1. Source and verification

- Official page: <https://physionet.org/content/ptb-xl/1.0.3/>
- Paper: Wagner et al., *Scientific Data* 7, 154 (2020), <https://doi.org/10.1038/s41597-020-0495-6>
- Licence: **Creative Commons Attribution 4.0 International** (as shown on the page)
- Archive: `ptb-xl-1.0.3.zip`, 1,839,504,686 bytes, CRC verified with `unzip -t`

Verified on this machine:

| Check | Result |
|---|---|
| `ptbxl_database.csv` rows | 21,799 |
| Distinct `patient_id` | 18,869 |
| `.hea` files under `records100/` | 21,799 |
| Missing headers for CSV rows | 0 |
| MD5 `ptbxl_database.csv` | `62f764c8be6aa5df7202230fd5123064` |
| MD5 `scp_statements.csv` | `733e3dbf3f6bd96c22fd651da003a9ec` |
| `records500/` present | yes (not used) |

### Directory layout

```
data/raw/ptb-xl/1.0.3/
├── ptbxl_database.csv
├── scp_statements.csv
├── records100/00000/00001_lr.dat / .hea
├── records100/01000/...
└── records500/...            # not used (5x compute for no grading benefit)
```

`filename_lr` is stored **without extension** (`records100/00000/00001_lr`).
`wfdb.rdrecord` must receive that extension-less path: wfdb 5.x appends `.hea`
itself, so passing `..._lr.hea` yields `..._lr.hea.hea` and fails. This is
handled in `data/metadata.py::record_base_path` and cost us one debugging cycle.

---

## 2. Metadata used

| Column | Use |
|---|---|
| `ecg_id` | primary key, traceability |
| `patient_id` | leakage audit |
| `strat_fold` | official partition (1–10) |
| `filename_lr` | path to the 100 Hz record |
| `scp_codes` | annotations |
| `age`, `sex` | context in error analysis (not model input) |
| `report` | clinical text, **only** to interpret error cases; never a feature |
| `baseline_drift`, `static_noise`, `burst_noise`, `electrodes_problems` | signal quality, for error discussion |
| `validated_by_human`, `second_opinion` | annotation reliability (label-noise discussion) |
| `device`, `site`, `nurse` | **not used**: shortcut-learning risk |

Using `report` or `device` as input would leak clinical information. This decision
is stated in the report's methodology section.

---

## 3. Building the five labels (FR-03)

### 3.1 Algorithm (implemented in `domain/labels.py`)

```python
LABELS = ("NORM", "MI", "STTC", "CD", "HYP")

meta = pd.read_csv(data_root / "ptbxl_database.csv", index_col="ecg_id")
meta["scp_codes"] = meta["scp_codes"].apply(ast.literal_eval)

agg = pd.read_csv(data_root / "scp_statements.csv", index_col=0)
agg = agg[agg["diagnostic"] == 1]                 # diagnostic statements only
code2super = agg["diagnostic_class"].to_dict()    # e.g. "IMI" -> "MI"

target = zeros(5)
for code in scp_codes:
    if code in code2super:
        target[LABELS.index(code2super[code])] = 1   # binary OR, never a count
```

Guaranteed properties, each covered by a test:

1. **Binary, not cumulative:** `IMI + ASMI → MI = 1`, not 2.
2. **Non-diagnostic codes ignored** (`diagnostic == 0`: rhythm, form, etc.).
3. **Unknown codes ignored and counted separately** from non-diagnostic ones.
4. **No manual "fixing"** of clinically odd combinations (e.g. `NORM` beside an
   abnormality): the dataset is taken as-is and the case is discussed.

### 3.2 Measured result

| Metric | Value |
|---|---|
| Records with ≥ 1 diagnostic superclass | 21,388 (98.11 %) |
| Records without any diagnostic statement | **411 (1.89 %)** |
| Multi-label records | 5,144 (24.05 %) |
| Mean labels per record | 1.30 |
| Max labels per record | 4 |

Per-label positives (all records with a diagnostic statement):

| Label | Positives | % of 21,388 |
|---|---:|---:|
| NORM | 9,514 | 44.48 |
| MI | 5,469 | 25.57 |
| STTC | 5,235 | 24.48 |
| CD | 4,898 | 22.90 |
| HYP | 2,649 | 12.39 |

These counts reproduce the published PTB-XL distribution, which is the strongest
available evidence that the mapping is correct. The co-occurrence matrix
(`data/processed/stats/cooccurrence_counts.csv`) shows the expected structure:
MI↔STTC (1,339) and MI↔CD (1,794) are strong, NORM↔MI is essentially absent (1).

### 3.3 Edge cases: decision and justification

| Case | Measured | Decision |
|---|---|---|
| No diagnostic superclass | 411 | **Exclude** from train/val/test; count and percentage reported |
| Non-diagnostic code (rhythm/form) | 30,286 occurrences (dominated by `SR` 16,748) | Ignore by design; counted in `label_build_report.json` |
| Code absent from `scp_statements.csv` | counted separately | Ignore and report; should be 0 |
| All likelihoods equal to 0 | counted | Keep the code (standard practice); mention in limitations |
| Record with 5 labels | possible | Keep |

> **Why exclude the 411:** treating them as negatives in all five classes assumes
> they are normal in all five, which is not established. Keeping them would add
> label noise. The alternative (keep as all-zero rows) is defensible; the choice
> and the exact count are stated in the report, never silent.

---

## 4. Partition (FR-05, FR-06)

```python
split = "train" if fold <= 8 else ("val" if fold == 9 else "test")
```

Measured, with the 411 excluded:

| Split | Records | Patients |
|---|---:|---:|
| train (folds 1–8) | 17,084 | 14,823 |
| val (fold 9) | 2,146 | 1,917 |
| test (fold 10) | 2,158 | 1,877 |

Audit (`data/processed/stats/split_audit.json`):

- patients shared train/val: **0**
- patients shared train/test: **0**
- patients shared val/test: **0**
- patients appearing in more than one fold: **0**

The audit runs in code (`assert_no_leakage`) and fails loudly, so a future change
to the split cannot slip through silently.

---

## 5. Preprocessing

| Step | Default | Note |
|---|---|---|
| Sampling rate | 100 Hz, 1,000 samples, 10 s | 500 Hz discarded |
| Layout | `(12, 1000)`, channels first | matches `Conv1d` |
| Units | mV (as delivered by WFDB) | report the observed range |
| Filter | Butterworth band-pass 0.5–40 Hz, order 3, `sosfiltfilt` | Nyquist is 50 Hz |
| NaN / inf | counted, then set to 0 before filtering | reported in the manifest |
| Saturation | count `|x| > 5 mV` per lead | quality indicator |
| Normalisation | per-lead z-score, **train statistics only** | applied in the `Dataset` |

`norm_stats.json` records `"source": "train"` and the number of records used.
Val/test use those same numbers; they are never recomputed.

An alternative that is allowed (documented, not default): per-record, per-lead
standardisation, which uses no information from other records and therefore
cannot leak.

---

## 6. Task 1 statistics produced

`data/processed/stats/`:

| File | Content |
|---|---|
| `dataset_stats.csv` | records, patients, with/without diagnostic, multi-label count and %, mean/max labels |
| `label_stats.csv` | positives and percentage per label |
| `label_by_split.csv` | positives and percentage per label and split |
| `cooccurrence_counts.csv`, `cooccurrence_percent.csv` | 5×5 matrices |
| `nlabels_hist.csv` | records with 0,1,2,3,4,5 labels |
| `top_scp_codes.csv` | 20 most frequent SCP codes and their superclass |
| `signal_stats.csv` | per-lead min/max/mean/std, non-finite %, saturation count |
| `split_audit.json` | patient counts and overlaps |
| `data_check.json` | dataset tree verification |

Sanity checks (gate G1, all passed):

| Check | Expected | Measured |
|---|---|---|
| patients < records | yes | 18,869 < 21,799 |
| Σ positives > records | yes | 27,765 > 21,388 |
| Most frequent label | NORM | NORM |
| Least frequent label | HYP | HYP |
| Multi-label fraction | substantial | 24.05 % |
| Any label > 60 % | no | max 44.48 % |
| Shared patients | 0 | 0 |

---

## 7. Cache and performance

- 21,388 × 12 × 1,000 × 4 B ≈ **1.03 GB** → fits in RAM (23 GB available).
- Built once (WFDB decoding is the slow part), then memory-mapped in seconds.
- Stored filtered but **not** normalised, so the normalisation strategy can change
  without recomputing.
- `--limit N` builds a reduced cache for smoke tests.
- `num_workers=2` so the loader does not compete with torch's 8 compute threads.
- The manifest stores the MD5 fingerprint of both CSVs: if the metadata changes,
  the cache is rebuilt instead of being silently reused.

---

## 8. F1 checklist

- [x] `check-data` passes: all `.hea` present, hashes stored
- [x] `labels.csv` generated with the five columns in `LABELS` order
- [x] Label tests green (including two-codes-one-superclass)
- [x] Split tests green (disjoint patients, folds 1–8/9/10)
- [x] `norm_stats.json` with `source: train` and record count
- [x] `stats/*.csv` generated and reviewed
- [x] `n_no_diag`, `n_unknown_codes`, `n_zero_likelihood` recorded
- [x] Cache generated; `X_train` has the expected shape
- [ ] Numbers copied to `stats_frozen.md` for the report
