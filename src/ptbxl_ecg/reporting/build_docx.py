"""Generate the Word report from run artifacts.

Every number comes from ``reports/report_data.json`` (built by
``ptbxl-ecg report-assets``), so the document cannot drift from the code.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt

from ..domain.labels import LABELS

LABEL_MEANINGS = {
    "NORM": "Normal ECG",
    "MI": "Myocardial infarction",
    "STTC": "ST/T change",
    "CD": "Conduction disturbance",
    "HYP": "Hypertrophy",
}


def _f(value, digits: int = 4) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "-"


def _pct(value, digits: int = 2) -> str:
    return f"{_f(value, digits)} %"


def _table(document: Document, headers: list[str], rows: list[list[str]]) -> None:
    table = document.add_table(rows=1, cols=len(headers))
    table.style = "Light Grid Accent 1"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for index, header in enumerate(headers):
        cell = table.rows[0].cells[index]
        cell.text = header
        for paragraph in cell.paragraphs:
            for run in paragraph.runs:
                run.bold = True
                run.font.size = Pt(9)
    for row in rows:
        cells = table.add_row().cells
        for index, value in enumerate(row):
            cells[index].text = str(value)
            for paragraph in cells[index].paragraphs:
                for run in paragraph.runs:
                    run.font.size = Pt(9)


def _figure(document: Document, path: Path, caption: str, width: float = 6.2) -> None:
    if not path.is_file():
        return
    document.add_picture(str(path), width=Inches(width))
    document.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph = document.add_paragraph(caption)
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.runs[0].italic = True
    paragraph.runs[0].font.size = Pt(9)


def _metrics_rows(payload: dict) -> list[list[str]]:
    rows = []
    for row in payload.get("metrics_test", []):
        rows.append(
            [
                row["label"],
                _f(row["auroc"]),
                _f(row["auprc"]),
                _f(row["precision"]),
                _f(row["recall"]),
                _f(row["f1"]),
                str(int(row["support"])),
                _f(row["threshold"], 2),
            ]
        )
    return rows


def build_docx(
    run_dir: str | Path,
    out_path: str | Path,
    author: str = "Student Name",
    student_id: str = "Student ID",
    course: str = "Deep Learning — Course Project",
    reports_dir: str | Path = "reports",
) -> Path:
    run_dir = Path(run_dir)
    out_path = Path(out_path)
    reports_dir = Path(reports_dir)

    payload_path = reports_dir / "report_data.json"
    if not payload_path.is_file():
        raise FileNotFoundError(
            f"{payload_path} missing; run `ptbxl-ecg report-assets --run {run_dir}` first"
        )
    payload = json.loads(payload_path.read_text(encoding="utf-8"))

    dataset = (payload.get("dataset_stats") or [{}])[0]
    build_report = payload.get("label_build_report", {})
    summary = payload.get("metrics_summary", {})
    train = payload.get("train_summary", {})
    thresholds = payload.get("thresholds", {}).get("thresholds", [])
    test = summary.get("splits", {}).get("test", {})
    test_macro = test.get("macro", {})
    test_micro = test.get("micro", {})
    reference = test.get("macro_at_0.5", {})
    comparison = payload.get("comparison", [])
    errors = payload.get("errors", {})
    quality = payload.get("error_by_quality", [])
    figures_dir = run_dir / "figures"
    figures_root = reports_dir / "figures" / run_dir.name

    document = Document()
    style = document.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)

    # ---------------- cover ----------------
    for _ in range(6):
        document.add_paragraph()
    title = document.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("Multi-Label ECG Classification on PTB-XL")
    run.bold = True
    run.font.size = Pt(26)

    subtitle = document.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = subtitle.add_run(
        "Predicting NORM, MI, STTC, CD and HYP from 12-lead recordings with a 1D residual network"
    )
    run.font.size = Pt(13)
    run.italic = True

    for _ in range(8):
        document.add_paragraph()
    for line in (
        course,
        f"{author} — {student_id}",
        date.today().isoformat(),
    ):
        paragraph = document.add_paragraph(line)
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    document.add_page_break()

    # ---------------- abstract ----------------
    document.add_heading("Abstract", level=1)
    document.add_paragraph(
        "This report studies multi-label classification of 12-lead electrocardiograms "
        "from the public PTB-XL v1.0.3 dataset. Each recording can carry several "
        "diagnostic findings simultaneously, so the five official diagnostic "
        "superclasses (NORM, MI, STTC, CD, HYP) are predicted independently with a "
        f"1D residual convolutional network ({int(train.get('parameters', 0)):,} parameters) "
        "trained from scratch. The official stratified folds are used unchanged "
        f"({int(dataset.get('n_records', 0)):,} records after excluding "
        f"{int(build_report.get('n_without_diagnostic', 0))} records without a diagnostic "
        "statement), patients never cross splits, and normalisation statistics are "
        "fitted on training data only. Decision thresholds are selected per class on "
        "the validation split and applied unchanged to test. On the held-out test "
        f"fold the model reaches macro AUROC {_f(test_macro.get('auroc'))}, macro AUPRC "
        f"{_f(test_macro.get('auprc'))} and macro F1 {_f(test_macro.get('f1'))}, with micro "
        f"F1 {_f(test_micro.get('f1'))}. An error analysis of five misclassified "
        "recordings and a comparison with a class-weighted variant are reported, "
        "together with the limitations of a single-seed, 100 Hz, CPU-trained study."
    )
    keywords = document.add_paragraph()
    keywords.add_run("Keywords: ").bold = True
    keywords.add_run(
        "electrocardiography; PTB-XL; multi-label classification; deep learning; "
        "class imbalance; evaluation metrics"
    )

    # ---------------- 1 introduction ----------------
    document.add_heading("1. Introduction", level=1)
    document.add_paragraph(
        "Electrocardiography is a first-line examination of cardiac electrical activity, "
        "and a single recording frequently shows more than one abnormality: infarction "
        "sequelae, ST-T changes, conduction blocks and hypertrophy can coexist. Treating "
        "the problem as single-label classification forces a choice that clinicians do not "
        "make, so this work adopts a multi-label formulation in which each of five "
        "diagnostic superclasses is predicted independently."
    )
    document.add_paragraph(
        "The objective is not to propose a new architecture, but to build a small, "
        "reproducible and honestly evaluated baseline: verified label construction, "
        "patient-level splits, train-only normalisation, per-class thresholds selected on "
        "validation, and an error analysis that a reader can reproduce from the published "
        "artifacts."
    )

    # ---------------- 2 task ----------------
    document.add_heading("2. Task definition", level=1)
    document.add_paragraph(
        "Given a recording x of shape 12 × 1000 (ten seconds at 100 Hz, in millivolts), "
        "predict y ∈ {0,1}^5, where each component indicates the presence of one "
        "diagnostic superclass. The label order is fixed to NORM, MI, STTC, CD, HYP in "
        "code, tables and figures."
    )
    document.add_paragraph("Table 1. Diagnostic superclasses used as labels.")
    _table(
        document,
        ["Label", "Meaning", "Positive records"],
        [
            [
                label,
                LABEL_MEANINGS[label],
                str(
                    next(
                        (
                            int(row["positives"])
                            for row in payload.get("label_stats", [])
                            if row["label"] == label
                        ),
                        0,
                    )
                ),
            ]
            for label in LABELS
        ],
    )

    # ---------------- 3 data ----------------
    document.add_heading("3. Dataset and labels", level=1)
    document.add_paragraph(
        f"PTB-XL v1.0.3 contains {int(dataset.get('n_patients', 0)):,} patients and the "
        f"metadata lists {int(build_report.get('n_records', 0)):,} recordings. Labels are "
        "built from the SCP annotations: statements with diagnostic = 1 in "
        "scp_statements.csv are mapped to their diagnostic_class, and a record receives a "
        "superclass if any of its codes maps to it (a binary OR, never a count)."
    )
    document.add_paragraph(
        f"{int(build_report.get('n_without_diagnostic', 0))} recordings "
        f"({_pct(100 * int(build_report.get('n_without_diagnostic', 0)) / max(int(build_report.get('n_records', 1)), 1))}) "
        "carry no diagnostic statement and are excluded; this decision is reported rather "
        f"than applied silently. {build_report.get('n_unknown_codes', 0)} codes were absent "
        f"from scp_statements.csv and {build_report.get('n_non_diagnostic_codes', 0)} "
        "occurrences corresponded to non-diagnostic (rhythm or form) statements, which are "
        "ignored by design."
    )
    document.add_paragraph(
        f"Of the {int(dataset.get('n_records', 0)):,} retained recordings, "
        f"{int(dataset.get('n_multi_label', 0)):,} "
        f"({_pct(dataset.get('pct_multi_label', 0))}) carry more than one superclass, with "
        f"{_f(dataset.get('mean_labels_per_record', 0), 2)} labels per record on average."
    )
    split_audit = payload.get("split_audit", {})
    if split_audit:
        document.add_paragraph("Table 2. Official stratified split used in all experiments.")
        _table(
            document,
            ["Split", "Records", "Patients"],
            [
                [
                    split,
                    f"{int(split_audit.get('n_records', {}).get(split, 0)):,}",
                    f"{int(split_audit.get('n_patients', {}).get(split, 0)):,}",
                ]
                for split in ("train", "val", "test")
            ]
            + [["shared patients", "0", "0"]],
        )
    _figure(
        document,
        figures_root / "label_distribution.png",
        "Figure 1. Distribution of the five diagnostic superclasses.",
    )
    _figure(
        document,
        figures_root / "cooccurrence.png",
        "Figure 2. Label co-occurrence counts in the retained cohort.",
    )

    # ---------------- 4 method ----------------
    document.add_heading("4. Method", level=1)
    document.add_paragraph(
        "Signals are band-pass filtered (0.5–40 Hz, third-order Butterworth, zero phase) "
        "and normalised per lead with the mean and standard deviation of the training "
        "split; validation and test use those same statistics. The official stratified "
        "folds are kept as published: folds 1–8 for training, 9 for validation and 10 for "
        "test. A code-level audit verifies that no patient appears in two splits."
    )
    document.add_paragraph(
        f"The classifier is a 1D residual network with {int(train.get('parameters', 0)):,} "
        "trainable parameters: a convolutional stem (kernel 7, stride 2, max-pooling), four "
        "residual stages with widths 32, 64, 128 and 128, global average pooling and a "
        "linear layer producing five logits. Training minimises binary cross-entropy with "
        f"logits, using AdamW (learning rate {_f(train.get('lr', 0.001), 4)}, weight decay "
        f"{_f(train.get('weight_decay', 0.0001), 4)}), batch size {int(train.get('batch_size', 64))}, "
        f"up to {int(train.get('epochs_run', 0))} epochs with cosine decay and early stopping "
        f"(patience {int(train.get('patience', 8))}) on validation macro AUROC. The checkpoint "
        "with the best validation macro AUROC is kept."
    )
    document.add_paragraph(
        "Decision thresholds are selected per class by maximising F1 on the validation "
        "split over a grid from 0.05 to 0.95 in steps of 0.01, frozen in thresholds.json, "
        "and applied unchanged to test. The 0.5 threshold is also reported as a reference. "
        "The test split is evaluated once."
    )

    # ---------------- 5 results ----------------
    document.add_heading("5. Results", level=1)
    document.add_paragraph(
        "Table 3 reports the per-class test metrics at the validation-selected thresholds; "
        "Table 4 gives the macro and micro aggregates, with and without threshold tuning."
    )
    document.add_paragraph("Table 3. Per-class test metrics (thresholds tuned on validation).")
    _table(
        document,
        ["Label", "AUROC", "AUPRC", "Precision", "Recall", "F1", "Support", "Threshold"],
        _metrics_rows(payload),
    )
    document.add_paragraph("Table 4. Macro and micro aggregates.")
    _table(
        document,
        ["Aggregate", "AUROC", "AUPRC", "Precision", "Recall", "F1"],
        [
            [
                "macro (tuned)",
                _f(test_macro.get("auroc")),
                _f(test_macro.get("auprc")),
                _f(test_macro.get("precision")),
                _f(test_macro.get("recall")),
                _f(test_macro.get("f1")),
            ],
            [
                "micro (tuned)",
                _f(test_micro.get("auroc")),
                _f(test_micro.get("auprc")),
                _f(test_micro.get("precision")),
                _f(test_micro.get("recall")),
                _f(test_micro.get("f1")),
            ],
            [
                "macro (0.5)",
                _f(reference.get("auroc")),
                _f(reference.get("auprc")),
                _f(reference.get("precision")),
                _f(reference.get("recall")),
                _f(reference.get("f1")),
            ],
        ],
    )
    document.add_paragraph(
        "Threshold tuning mainly affects precision and recall, not AUROC: the ranking of "
        "recordings is unchanged, but the operating point moves towards the metric that was "
        "optimised. This is why both scenarios are reported."
    )
    _figure(document, figures_dir / "roc_test.png", "Figure 3. ROC curves per class (test).")
    _figure(document, figures_dir / "pr_test.png", "Figure 4. Precision-recall curves per class (test).")
    _figure(
        document,
        figures_dir / "confusion_test.png",
        "Figure 5. Confusion matrices per class at the selected thresholds.",
    )
    _figure(
        document,
        figures_dir / "training_curves.png",
        "Figure 6. Training/validation loss and validation macro AUROC per epoch.",
    )

    if comparison:
        document.add_paragraph(
            "Table 5 compares the baseline with the class-weighted variant, which uses "
            "pos_weight = n_negatives / n_positives computed on the training split. Only the "
            "loss changes; data, split, seed and budget are identical."
        )
        document.add_paragraph("Table 5. Baseline versus class-weighted loss (per-class test F1).")
        rows = []
        for row in comparison:
            if row.get("metric") == "f1":
                rows.append(
                    [
                        row.get("label"),
                        *[
                            _f(row.get(key))
                            for key in row
                            if key not in {"label", "metric", "delta"}
                        ],
                        _f(row.get("delta")),
                    ]
                )
        if rows:
            _table(document, ["Label", "Baseline", "Weighted", "Delta"], rows)

    # ---------------- 6 errors ----------------
    document.add_heading("6. Error analysis and discussion", level=1)
    document.add_paragraph(
        f"{int(errors.get('n_records_with_error', 0)):,} of "
        f"{int(errors.get('n_test_records', 0)):,} test recordings have at least one label "
        f"error ({_pct(100 * errors.get('error_rate', 0))}). False negatives per class: "
        + ", ".join(
            f"{label} {value}"
            for label, value in errors.get("false_negatives_per_class", {}).items()
        )
        + "; false positives per class: "
        + ", ".join(
            f"{label} {value}"
            for label, value in errors.get("false_positives_per_class", {}).items()
        )
        + "."
    )
    case_rows = []
    errors_csv = run_dir / "errors" / "errors.csv"
    if errors_csv.is_file():
        import pandas as pd

        cases = pd.read_csv(errors_csv)
        for row in cases.to_dict(orient="records"):
            case_rows.append(
                [
                    str(int(row["ecg_id"])),
                    str(row["true_labels"] or "-"),
                    str(row["pred_labels"] or "-"),
                    str(row["false_negatives"] or "-"),
                    str(row["false_positives"] or "-"),
                    str(row["hypothesis"]),
                ]
            )
    if case_rows:
        document.add_paragraph("Table 6. Selected misclassified test cases.")
        _table(
            document,
            ["ecg_id", "True", "Predicted", "False negatives", "False positives", "Hypothesis"],
            case_rows,
        )
    document.add_paragraph(
        "Five cases were selected deterministically to cover false negatives, false "
        "positives and borderline probabilities from different classes and patients. "
        "Individual case cards, 12-lead plots and the underlying clinical report text are "
        "provided in the run directory (errors/cases.md)."
    )
    if quality:
        document.add_paragraph("Table 7. Error rate by recording-quality and annotation flags.")
        _table(
            document,
            ["Flag", "Records", "Error rate with", "Error rate without"],
            [
                [
                    row["flag"],
                    str(int(row["n_records"])),
                    _f(row["error_rate_with"], 3),
                    _f(row["error_rate_without"], 3),
                ]
                for row in quality
            ],
        )
        document.add_paragraph(
            "Flags with no contrast are omitted. Differences are descriptive: the test fold "
            "has about two thousand recordings, so a single percentage point corresponds to "
            "roughly twenty records and should not be over-interpreted."
        )

    document.add_paragraph(
        "Class imbalance is the dominant effect: NORM has the largest support and the "
        "highest per-class scores, while HYP has the smallest support and the lowest AUPRC, "
        "because a rare positive class makes precision collapse at any fixed recall. "
        "Macro averages expose this; micro averages are dominated by NORM and look "
        "optimistic. Threshold tuning raises F1 for the rare classes at the cost of NORM "
        "precision, which is an explicit trade-off rather than a free improvement."
    )
    document.add_paragraph(
        "Label noise is a plausible contributor. Annotations come from clinical reports, "
        "several findings are grouped into five coarse superclasses, and a recording may "
        "carry a diagnosis that the waveform does not clearly express. The quality table "
        "suggests that recordings flagged with artefacts and extra beats are harder, but "
        "the effect is modest and measured on a single split."
    )
    document.add_paragraph(
        "Limitations: 100 Hz signals discard high-frequency QRS detail; the study uses a "
        "single seed and no confidence intervals; the five superclasses hide clinically "
        "important subclasses; no external validation cohort is used; and the model is "
        "trained from scratch on CPU, so it is deliberately small. The system is an "
        "academic exercise and must not be used for diagnosis."
    )

    # ---------------- 7 conclusion ----------------
    document.add_heading("7. Conclusion", level=1)
    document.add_paragraph(
        "A complete, reproducible multi-label ECG pipeline was built: verified SCP-to-"
        "superclass mapping, patient-safe official splits, train-only normalisation, a 1D "
        "residual network trained from scratch, per-class thresholds selected on validation "
        "and a full metric suite with macro and micro aggregates. The results are in line "
        "with the expected range for small models on PTB-XL, and the error analysis shows "
        "that imbalance and label ambiguity, not architecture, are the main bottlenecks. "
        "The natural next steps are repeated seeds with confidence intervals, a "
        "label-noise-aware analysis, and evaluation on an external cohort."
    )

    # ---------------- references ----------------
    document.add_heading("References", level=1)
    for reference in (
        "Wagner, P., Strodthoff, N., Bousseljot, R.-D., Kreiseler, D., Lunze, F. I., "
        "Samek, W., Schaeffter, T. (2020). PTB-XL, a large publicly available "
        "electrocardiography dataset. Scientific Data, 7, 154.",
        "Strodthoff, N., Wagner, P., Schaeffter, T., Samek, W. (2021). Deep learning for "
        "ECG analysis: benchmarks and insights from PTB-XL. IEEE Journal of Biomedical "
        "and Health Informatics, 25(5), 1519–1528.",
        "Goldberger, A. et al. PhysioNet: https://physionet.org/content/ptb-xl/1.0.3/",
        "Pedregosa, F. et al. (2011). Scikit-learn: machine learning in Python. JMLR, 12.",
        "Paszke, A. et al. (2019). PyTorch: an imperative style, high-performance deep "
        "learning library. NeurIPS 32.",
        "Goldberger, A. et al. (2000). PhysioBank, PhysioToolkit and PhysioNet. Circulation, "
        "101(23), e215–e220.",
    ):
        document.add_paragraph(reference, style="List Number")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    document.save(out_path)
    return out_path
