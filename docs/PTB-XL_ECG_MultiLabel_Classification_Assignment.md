# Course Assignment Brief

## ECG Multi-Label Classification Based on the PTB-XL Dataset

**Deliverables:** Word experiment report + presentation slides + complete code

| Item | Requirement |
|---|---|
| Task | 12-lead ECG multi-label classification of five diagnostic superclasses |
| Dataset | PTB-XL, v1.0.3 recommended |
| Grading | In-class presentation 30 points; code 40 points; Word report 30 points |

> English translation of `docs/PTB-XL_ECG多标签分类课程作业任务书.docx`. Required submission filenames are retained in Chinese.

## 1. Project Background and Objectives

Electrocardiography (ECG) is an important clinical examination for assessing the heart's electrical activity. A single ECG may show multiple diagnostic findings at the same time; for example, myocardial infarction-related findings and ST-T changes may coexist. This project therefore uses multi-label classification: the model predicts the presence or absence of each diagnostic category independently, rather than forcing each ECG to belong to only one category.

Students will obtain a public dataset, map diagnostic codes, compute label statistics, preprocess signals, train models, evaluate performance, and present their results. The key learning points are standardized data splitting, multi-label loss functions, and evaluation metrics.

## 2. Dataset and Download

- PTB-XL official data page: <https://physionet.org/content/ptb-xl/1.0.3/>
- Dataset paper: Wagner et al., "PTB-XL, a large publicly available electrocardiography dataset," Scientific Data, 2020. <https://doi.org/10.1038/s41597-020-0495-6>
- Approximately 21,800 10-second ECG records from approximately 18,900 patients.
- Each record contains 12 leads; waveform versions are provided at 500 Hz and 100 Hz. For this course experiment, start with the 100 Hz version.
- `ptbxl_database.csv`: record metadata and `scp_codes` diagnostic codes.
- `scp_statements.csv`: diagnostic code descriptions and fields such as `diagnostic`, `diagnostic_class`, and `diagnostic_subclass`.

### Download steps

1. Visit the PhysioNet page above and read the data description, license agreement, and file list.
2. Download `ptbxl_database.csv`, `scp_statements.csv`, and the `records100/` waveform files.
3. Follow the official instructions for web or bulk download. If `wget` is installed, you can try:

```bash
wget -r -N -c -np https://physionet.org/files/ptb-xl/1.0.3/
```

Download methods and the file list are subject to the current instructions on the official page. When submitting code, do not package or publicly upload the raw ECG data.

## 3. Task Definition and Label Construction

This assignment uses the five official PTB-XL diagnostic superclasses as labels: NORM, MI, STTC, CD, and HYP. Use the SCP codes in `scp_codes`, and map codes with `diagnostic=1` in `scp_statements.csv` to `diagnostic_class`.

| Label | Meaning (summary) |
|---|---|
| NORM | Normal ECG |
| MI | Myocardial infarction |
| STTC | ST-T changes |
| CD | Conduction disturbance |
| HYP | Hypertrophy-related abnormality |

## 4. Experimental Tasks and Technical Requirements

### Task 1: Data exploration

- Report the number of records, number of patients, and the number and proportion of positive samples for each label.
- Analyze label co-occurrence and count ECGs with more than one label.

### Task 2: Preprocessing and data splitting

- Load the 12-lead waveforms and document the sampling rate, duration, and input tensor shape.
- Fit normalization parameters using only the training set.
- Prefer the official folds: 1–8 for training, 9 for validation, and 10 for testing.
- Do not split records from the same patient across different sets; use the test set only for final evaluation.

### Task 3: Model training

- Implement at least one deep learning model.
- It is recommended to add one comparison experiment, such as class weighting, data augmentation, or a change in network architecture.

### Task 4: Model evaluation

- At minimum, report AUROC, AUPRC, precision, recall, and F1-score for each class.
- Also report macro-average and micro-average metrics; do not report accuracy alone.
- Provide a confusion matrix or per-label prediction results, and explain the threshold selection method. If you tune the threshold, use only the validation set.
- If conditions permit, analyze at least 5 misclassified cases and discuss class imbalance, label noise, and model limitations.

## 5. Deliverables

### 1. Word experiment report (required)

- Cover page, abstract, and keywords.
- Project background and multi-label task definition.
- Dataset introduction, diagnostic code mapping, and construction rules for the five labels.
- Data statistics, label distribution/co-occurrence, preprocessing, and data splitting.
- Model architecture, loss function, training setup, and software/hardware environment.
- Experimental results tables, per-class metrics, macro/micro metrics, and necessary figures and tables.
- Error cases, discussion, limitations, conclusion, and references.
- Suggested main body length: 6–10 pages (excluding the cover page, references, and appendices).

### 2. Presentation slides (required)

- Suggested 8–12 slides: research background, task definition, dataset and label mapping, label distribution, model architecture, experimental setup, main results, error analysis, limitations, and summary.

### 3. Code and run instructions (required)

- The README must describe the environment, data path, label construction, and training and testing commands.
- The code must fix the label order and output per-class and overall evaluation metrics.
- Do not submit raw data files; you may submit model weights or explain how to retrain the model.
- Do not submit only screenshots or fragmented code that cannot run.

## 6. In-Class Presentation Requirements

- Suggested duration: 8–10 minutes.

## 7. Grading Criteria (100 points total)

| Item | Points | Assessment criteria |
|---|---:|---|
| In-class presentation | 30 | Structure and presentation 6; understanding of methods 8; results analysis 10; Q&A 6 |
| Code implementation | 40 | Data loading and label mapping 10; model training 10; metric implementation 10; reproducibility and coding standards 10 |
| Word report | 30 | Completeness of structure 5; method description 7; results presentation 8; discussion and limitations 7; formatting and citations 3 |

Grading emphasizes the correctness of label mapping, experimental rigor, credibility of results, and quality of analysis, rather than a single highest metric. Points will be deducted as appropriate for data leakage, fabricated results, or inconsistency between the report and the code.

## 8. Submission and Academic Integrity

- Archive name (required exactly): `班级_学号_姓名_PTBXL_ECG多标签分类.zip` (English gloss: `<class>_<student ID>_<name>_PTBXL_ECG_MultiLabel_Classification.zip`). It must contain at least `01_实验报告.docx`, `02_汇报PPT.pptx`, and `03_项目代码` (including the README and dependency list).
- Cite the sources of the dataset, paper, open-source code, and models. Do not fabricate experimental results.
- The label order and results must be consistent across the report, slides, and code.
- This assignment is for teaching and research only and does not constitute a medical diagnostic tool.

## References

- PTB-XL official data page: <https://physionet.org/content/ptb-xl/1.0.3/>
- Wagner et al. PTB-XL, a large publicly available electrocardiography dataset. Scientific Data, 2020. <https://doi.org/10.1038/s41597-020-0495-6>
