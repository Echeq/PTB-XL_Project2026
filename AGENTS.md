# AGENTS.md

## Repository state
- Contains the Chinese assignment brief `PTB-XL_ECG多标签分类课程作业任务书.docx` and its English translation `docs/PTB-XL_ECG_MultiLabel_Classification_Assignment.md`.
- `docs/README.md` indexes the working documentation (all in English): objective, requirements, plan, priorities, architecture/data contracts, label construction, evaluation protocol, deliverables checklist, ADRs/risks, and setup commands. Read those before writing code, and keep them consistent with what you build.
- Implemented: installable package `src/ptbxl_ecg/` (core, domain, data, models, training, evaluation, cli), CLI `ptbxl-ecg` (`check-data`, `prepare`, `train`, `evaluate`), 33 passing tests, `requirements.txt`, YAML configs.
- A verified end-to-end smoke run exists at `runs/smoke/` (1,024 records, 2 epochs). It validates the pipeline only; it is not a reportable result.
- The PTB-XL v1.0.3 dataset is already downloaded at `data/raw/ptb-xl/1.0.3/` and is git-ignored. `data/processed/` holds `labels.csv`, `X/Y/meta_*.npy`, `norm_stats.json`, `cache_manifest.json`, and `stats/`. Recreate with `ptbxl-ecg prepare`.
- Stack: Python 3.12 venv (`.venv`, created with `uv`; system Python 3.14 has no PyTorch wheels), CPU-only (no GPU), torch 2.15.0+cpu.
- **Project language is English** for code, identifiers, docstrings, docs, README and commit messages (ADR-010 in `docs/08_DECISIONS_AND_RISKS.md`).
- The Chinese brief is the source of truth; the file in `docs/` is a translation. `read` cannot parse `.docx`. Read the translation, or extract the original with:

```bash
python3 - <<'PY'
import re, zipfile
x = zipfile.ZipFile("PTB-XL_ECG多标签分类课程作业任务书.docx").read("word/document.xml").decode()
for p in re.findall(r"<w:p[ >].*?</w:p>", x, re.S):
    t = "".join(re.findall(r"<w:t[^>]*>(.*?)</w:t>", p, re.S))
    if t.strip(): print(t)
PY
```

- No framework is prescribed ("at least one deep model"). When adding code, add a README covering environment setup, data path, label construction, training, and evaluation commands.

## Task and labels
- 12-lead ECG multi-label classification on PTB-XL v1.0.3 (100 Hz version recommended).
- Use one fixed label order in code, report, and slides: `NORM, MI, STTC, CD, HYP`.
- Build labels from `ptbxl_database.csv` `scp_codes`; keep only SCP codes with `diagnostic == 1` in `scp_statements.csv`, then map through `diagnostic_class`.

## Data and splits (grading-sensitive)
- Data page: <https://physionet.org/content/ptb-xl/1.0.3/>. Never commit raw ECG files or derived waveforms; model weights may be committed, or document how to retrain.
- Verified locally: 21,799 records / 18,869 patients; 21,388 records carry a diagnostic superclass; the 411 without one (1.89 %) are excluded and reported (ADR-004). Do not change this without updating the report.
- Use the official `strat_fold`: folds 1–8 train (17,084), 9 validation (2,146), 10 test (2,158).
- Keep every `patient_id` entirely within one split; never split a patient's records across sets. `assert_no_leakage` enforces this.
- Fit normalization statistics on the training set only.
- Use the test set only for final evaluation; tune any decision threshold on validation only.
- `wfdb.rdrecord` must receive the extension-less path (`filename_lr`); passing `.hea` produces `.hea.hea`.

## Evaluation
- Per class, report AUROC, AUPRC, precision, recall, and F1. Also report macro and micro averages; accuracy alone is insufficient.
- Provide a confusion matrix or per-label predictions, and state the threshold-selection method.
- Analyze at least 5 misclassified cases; discuss class imbalance, label noise, and limitations.

## Submission
- README must document environment, data path, label construction, and exact training/testing commands.
- Required deliverables: Word report (6–10 body pages), 8–12 slide deck, and runnable code with README plus dependency list.
- Package as `班级_学号_姓名_PTBXL_ECG多标签分类.zip` containing `01_实验报告.docx`, `02_汇报PPT.pptx`, and `03_项目代码/`.
- Code, report, and slides must agree on label order and reported numbers. No data leakage or fabricated results.
