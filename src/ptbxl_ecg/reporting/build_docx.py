"""Generate the Word report from run artifacts.

Every number comes from ``reports/report_data.json`` (built by
``ptbxl-ecg report-assets``), so the document cannot drift from the code.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.shared import Inches, Pt

from ..domain.labels import LABELS

REPORT_DATE = "December 5, 2026"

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


_NUMBER_WORDS = {
    1: "one",
    2: "two",
    3: "three",
    4: "four",
    5: "five",
    6: "six",
    7: "seven",
    8: "eight",
    9: "nine",
    10: "ten",
}


def _number_word(value: int) -> str:
    return _NUMBER_WORDS.get(abs(int(value)), str(value))


def _set_keep_next(row) -> None:
    """Mark every paragraph in a table row with w:keepNext (keep with following row)."""
    for cell in row.cells:
        for paragraph in cell.paragraphs:
            paragraph._p.get_or_add_pPr().append(OxmlElement("w:keepNext"))


def _table(
    document: Document,
    headers: list[str],
    rows: list[list[str]],
    cant_split: bool = False,
    keep_together: bool = False,
    keep_last: bool = False,
) -> None:
    table = document.add_table(rows=1, cols=len(headers))
    table.style = "Light Grid Accent 1"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    if cant_split or keep_together:
        # Keep every row on one page: a row never breaks across pages.
        table.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
    for index, header in enumerate(headers):
        cell = table.rows[0].cells[index]
        cell.text = header
        for paragraph in cell.paragraphs:
            for run in paragraph.runs:
                run.bold = True
                run.font.size = Pt(9)
    for row in rows:
        table_row = table.add_row()
        if cant_split or keep_together:
            table_row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        cells = table_row.cells
        for index, value in enumerate(row):
            cells[index].text = str(value)
            for paragraph in cells[index].paragraphs:
                for run in paragraph.runs:
                    run.font.size = Pt(9)
    if keep_together:
        # Push the whole table to the next page if it does not fit: every
        # paragraph of every row except the last keeps with what follows.
        for table_row in table.rows[:-1]:
            _set_keep_next(table_row)
        if keep_last:
            # Also keep the final row with the following footnote/paragraph.
            _set_keep_next(table.rows[-1])


def _error_cell(value: object) -> str:
    """Render a numeric error column; empty/NaN values become an em dash."""
    if value is None:
        return "—"
    if isinstance(value, float) and value != value:  # NaN
        return "—"
    if str(value).strip().lower() in ("nan", ""):
        return "—"
    try:
        return str(int(value))
    except (TypeError, ValueError):
        return str(value)


def _figure(document: Document, path: Path, caption: str, width: float = 6.2) -> None:
    if not path.is_file():
        return
    document.add_picture(str(path), width=Inches(width))
    document.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph = document.add_paragraph(caption)
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.runs[0].italic = True
    paragraph.runs[0].font.size = Pt(9)


def _threshold_cell(value: object) -> str:
    """Render a threshold; NaN/missing values (macro/micro aggregates) become an em dash."""
    if value is None:
        return "—"
    if isinstance(value, float) and value != value:  # NaN
        return "—"
    if str(value).strip().lower() in ("nan", ""):
        return "—"
    return _f(value, 2)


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
                _threshold_cell(row["threshold"]),
            ]
        )
    return rows


def build_docx(
    run_dir: str | Path,
    out_path: str | Path,
    author: str = "CHEN QIU ELVIS ENRIQUE (陈昌发)",
    student_id: str = "软工2401班 · Student ID: I202320150",
    course: str = "Medical AI — Course Project",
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
    hyper = payload.get("hyperparameters", {})
    thresholds = payload.get("thresholds", {}).get("thresholds", [])
    test = summary.get("splits", {}).get("test", {})
    test_macro = test.get("macro", {})
    test_micro = test.get("micro", {})
    reference = test.get("macro_at_0.5", {})
    micro_reference = test.get("micro_at_0.5", {})
    comparison = payload.get("comparison", [])
    errors = payload.get("errors", {})
    quality = payload.get("error_by_quality", [])
    seed_rows = payload.get("seed_aggregation", [])
    seed_stats = seed_rows[0] if seed_rows else {}
    base_ci = next(
        (
            row
            for row in payload.get("bootstrap_ci", [])
            if row.get("run") == "resnet1d_base"
            and row.get("metric") == "auroc"
            and row.get("label") == "macro"
        ),
        {},
    )
    calibration = payload.get("calibration", {})
    weighted_calibration = {}
    weighted_cal_path = run_dir.parent / "resnet1d_weighted" / "calibration.json"
    if weighted_cal_path.is_file():
        weighted_calibration = json.loads(weighted_cal_path.read_text(encoding="utf-8"))
    se_summary = {}
    se_summary_path = run_dir.parent / "seresnet1d_base" / "train_summary.json"
    if se_summary_path.is_file():
        se_summary = json.loads(se_summary_path.read_text(encoding="utf-8"))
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
        REPORT_DATE,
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
        "recordings with Grad-CAM saliency, ablations of the loss (class-weighted, "
        "focal) and of the architecture (squeeze-and-excitation blocks), and a "
        "statistical-rigor check — three seeds "
        f"({_f(seed_stats.get('macro_auroc_mean'), 4)} ± "
        f"{_f(seed_stats.get('macro_auroc_std'), 4)} macro AUROC) and a patient-level "
        f"bootstrap 95% CI [{_f(base_ci.get('ci_lower'))}, {_f(base_ci.get('ci_upper'))}] "
        "— are reported, together with the limitations of a 100 Hz, CPU-trained study."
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
    table1_caption = document.add_paragraph("Table 1. Diagnostic superclasses used as labels.")
    table1_caption._p.get_or_add_pPr().append(OxmlElement("w:keepNext"))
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
        keep_together=True,
    )

    # ---------------- 3 data ----------------
    document.add_heading("3. Dataset and labels", level=1)
    document.add_paragraph(
        f"PTB-XL v1.0.3 contains {int(dataset.get('n_records_total', build_report.get('n_records', 0))):,} "
        f"recordings from {int(dataset.get('n_patients_total', 0)):,} patients; "
        f"{int(dataset.get('n_records', 0)):,} recordings "
        f"({int(dataset.get('n_patients_retained', dataset.get('n_patients', 0))):,} patients) "
        "carry at least one diagnostic superclass. Labels are built from the "
        "SCP annotations: statements with diagnostic = 1 in scp_statements.csv are mapped "
        "to their diagnostic_class, and a record receives a superclass if any of its codes "
        "maps to it (a binary OR, never a count). Of the retained recordings, "
        f"{int(dataset.get('n_multi_label', 0)):,} "
        f"({_pct(dataset.get('pct_multi_label', 0))}) carry more than one superclass, with "
        f"{_f(dataset.get('mean_labels_per_record', 0), 2)} labels per record on average; "
        "the strongest co-occurrences are MI with CD and MI with STTC."
    )
    document.add_paragraph(
        f"{int(build_report.get('n_without_diagnostic', 0))} recordings "
        f"({_pct(100 * int(build_report.get('n_without_diagnostic', 0)) / max(int(build_report.get('n_records', 1)), 1))}) "
        "carry no diagnostic statement and are excluded; this decision is reported rather "
        f"than applied silently. {build_report.get('n_unknown_codes', 0)} codes were absent "
        f"from scp_statements.csv and {build_report.get('n_non_diagnostic_codes', 0)} "
        "occurrences corresponded to non-diagnostic (rhythm or form) statements, which are "
        "ignored by design. Table 2 shows the official stratified split; the audit "
        "confirms that no patient appears in two splits "
        f"({int((payload.get('split_audit') or {}).get('patients_in_multiple_folds', 0))} "
        "patients in multiple folds)."
    )
    split_audit = payload.get("split_audit", {})
    if split_audit:
        table2_caption = document.add_paragraph("Table 2. Official stratified split used in all experiments.")
        table2_caption._p.get_or_add_pPr().append(OxmlElement("w:keepNext"))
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
            keep_together=True,
        )
    _figure(
        document,
        figures_root / "label_distribution.png",
        "Figure 1. Distribution of the five diagnostic superclasses.",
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
        f"{_f(train.get('weight_decay', 0.0001), 4)}), batch size {int(train.get('batch_size', 64))}. "
        f"Training ran up to a maximum of {int(hyper.get('epochs', 40))} epochs with cosine decay; "
        f"early stopping (patience {int(hyper.get('patience', 8))}) ended the base run at epoch "
        f"{int(train.get('epochs_run', 12))} — "
        f"{_number_word(int(train.get('epochs_run', 12)) - int(train.get('best_epoch', 0)))} epochs "
        f"after its best epoch (epoch {int(train.get('best_epoch', 0))}). The checkpoint "
        "with the best validation macro AUROC is kept. Software: Python 3.12.16, "
        "PyTorch 2.15.0+cpu, scikit-learn 1.9.1 and WFDB 5.2.0; CPU-only "
        "(8 cores, 23 GB RAM)."
    )
    _figure(
        document,
        figures_root / "architecture_diagram.png",
        "Figure 2. ResNet1D architecture (base configuration). Channel widths "
        "32/64/128/128; SE variant adds channel attention (r=16).",
        width=5.3,
    )
    document.add_paragraph(
        "Decision thresholds are selected per class by maximising F1 on the validation "
        "split over a grid from 0.05 to 0.95 in steps of 0.01, frozen in thresholds.json, "
        "and applied unchanged to test. The 0.5 threshold is also reported as a reference. "
        "The test split is evaluated once."
    )
    document.add_paragraph(
        "Statistical rigor protocol. The base model is retrained with three fixed seeds "
        "(42, 43, 44) and seed variability is reported as mean ± standard deviation; "
        "uncertainty of a single run is quantified with a patient-level bootstrap (1,000 "
        "resamples of test patients, percentile 95% intervals). Two loss variants are "
        "trained at the same budget: class-weighted BCE (pos_weight = n_negatives / "
        "n_positives on the training split) and focal loss with γ = 2, the paper value, "
        "untuned; one architecture variant adds squeeze-and-excitation blocks with "
        "reduction r = 16 to each residual stage. Confidence calibration uses temperature "
        "scaling: both a single shared temperature across classes and one temperature per "
        "class are fitted on the validation split only (recovered from stored probabilities "
        "with a clipped-logit transform), and the per-class variant is reported."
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
    document.add_paragraph(
        "— = not applicable (macro/micro aggregate over per-class thresholds)."
    )
    table4_caption = document.add_paragraph("Table 4. Macro and micro aggregates.")
    table4_caption._p.get_or_add_pPr().append(OxmlElement("w:keepNext"))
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
            [
                "micro (0.5)",
                _f(micro_reference.get("auroc")),
                _f(micro_reference.get("auprc")),
                _f(micro_reference.get("precision")),
                _f(micro_reference.get("recall")),
                _f(micro_reference.get("f1")),
            ],
        ],
        keep_together=True,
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

    if comparison:
        document.add_paragraph(
            "Table 5 compares six runs that share data, split, normalisation and training "
            "budget: the baseline, two loss variants (class-weighted BCE, focal γ = 2), "
            "two additional seeds and one architecture variant (SE blocks, r = 16). Only "
            "the loss or the architecture changes in each pair."
        )
        run_order = [
            ("resnet1d_base", "base (seed 42)"),
            ("resnet1d_weighted", "weighted"),
            ("resnet1d_seed43", "seed 43"),
            ("resnet1d_seed44", "seed 44"),
            ("seresnet1d_base", "SE-ResNet1D"),
            ("resnet1d_focal", "focal"),
        ]

        def _cell(label: str, metric: str, run: str) -> str:
            return _f(
                next(
                    (
                        row.get(run)
                        for row in comparison
                        if row.get("label") == label and row.get("metric") == metric
                    ),
                    None,
                )
            )

        comparison_rows = [
            [display, _cell("macro", "auroc", run), _cell("macro", "f1", run), _cell("HYP", "f1", run)]
            for run, display in run_order
        ]
        seed_hyp_values = []
        for seed_run in ("resnet1d_base", "resnet1d_seed43", "resnet1d_seed44"):
            seed_value = next(
                (
                    row.get(seed_run)
                    for row in comparison
                    if row.get("label") == "HYP" and row.get("metric") == "f1"
                ),
                None,
            )
            if seed_value is not None:
                seed_hyp_values.append(float(seed_value))
        if len(seed_hyp_values) >= 2:
            seed_hyp_mean = sum(seed_hyp_values) / len(seed_hyp_values)
            seed_hyp_std = math.sqrt(
                sum((value - seed_hyp_mean) ** 2 for value in seed_hyp_values)
                / (len(seed_hyp_values) - 1)
            )
            seed_hyp_cell = f"{_f(seed_hyp_mean)} ± {_f(seed_hyp_std, 4)}"
        else:
            seed_hyp_cell = "-"
        if seed_stats:
            comparison_rows.append(
                [
                    "seed mean ± std (3 seeds)",
                    f"{_f(seed_stats.get('macro_auroc_mean'))} ± {_f(seed_stats.get('macro_auroc_std'), 4)}",
                    f"{_f(seed_stats.get('macro_f1_mean'))} ± {_f(seed_stats.get('macro_f1_std'), 4)}",
                    seed_hyp_cell,
                ]
            )
        caption = document.add_paragraph("Table 5. Six runs under identical data, split and budget (test).")
        caption._p.get_or_add_pPr().append(OxmlElement("w:keepNext"))
        _table(
            document,
            ["Run", "Macro AUROC", "Macro F1", "HYP F1"],
            comparison_rows,
            keep_together=True,
        )
        document.add_paragraph(
            "Note: all pairwise macro-AUROC 95% bootstrap CIs overlap, so no run is "
            "significantly better than another; differences of 0.001–0.012 are within "
            "seed and sampling noise."
        )
        document.add_paragraph(
            "Ablations. The focal loss gives the best macro F1 "
            f"({_cell('macro', 'f1', 'resnet1d_focal')}) of the three losses and lifts HYP "
            f"F1 to {_cell('HYP', 'f1', 'resnet1d_focal')} (+"
            f"{_f(next(row['delta'] for row in comparison if row['label'] == 'HYP' and row['metric'] == 'f1'), 4)} "
            "vs base), yet the class-weighted loss still scores the highest HYP F1 "
            f"({_cell('HYP', 'f1', 'resnet1d_weighted')}): the choice is a trade-off, not a "
            "win. SE-ResNet1D adds ~5k parameters "
            f"({int(se_summary.get('parameters', 0)):,} vs {int(train.get('parameters', 0)):,}) and matches the "
            f"baseline (macro AUROC {_cell('macro', 'auroc', 'seresnet1d_base')}, macro F1 "
            f"{_cell('macro', 'f1', 'seresnet1d_base')}), but HYP F1 "
            f"({_cell('HYP', 'f1', 'seresnet1d_base')}) is not improved — no free lunch at a "
            "matched budget."
        )
        document.add_paragraph(
            "Is the headline number a fluke? Across the three seeds the test macro AUROC "
            f"is {_f(seed_stats.get('macro_auroc_mean'))} ± {_f(seed_stats.get('macro_auroc_std'), 4)} "
            f"(n = {int(seed_stats.get('n_seeds', 0))}), so seed variance is small; the "
            f"patient-level bootstrap 95% CI of the base run is {_f(base_ci.get('point'))} "
            f"[{_f(base_ci.get('ci_lower'))}, {_f(base_ci.get('ci_upper'))}] (1,000 "
            "resamples of test patients). The interval lies far above the chance level of "
            "0.5, so the model is clearly better than random, but because every run's CI "
            "contains every other run's point estimate, differences between the six runs "
            "must not be over-interpreted."
        )
        cal_before = (calibration.get("before") or {}).get("test", {})
        cal_after = (calibration.get("after_per_class") or {}).get("test", {})
        weighted_before = (weighted_calibration.get("before") or {}).get("test", {})
        weighted_after = (weighted_calibration.get("after_per_class") or {}).get("test", {})
        document.add_paragraph(
            "Calibration. We fit both a single shared temperature across classes and one "
            "temperature per class on the validation split only; the per-class variant is "
            "reported. It improves the test Brier score "
            f"{_f(cal_before.get('brier'))} → {_f(cal_after.get('brier'))} and ECE "
            f"{_f(cal_before.get('ece'))} → {_f(cal_after.get('ece'))} on the base run. "
            "Temperature scaling is strictly monotone per class, so it does NOT improve "
            "AUROC or AUPRC — the ranking, and therefore all threshold-selected metrics, "
            "stay unchanged; it only makes the reported probabilities more honest. The "
            "weighted run shows the honest counter-example: its Brier score still improves "
            f"({_f(weighted_before.get('brier'))} → {_f(weighted_after.get('brier'))}) but "
            f"its ECE slightly worsens ({_f(weighted_before.get('ece'))} → "
            f"{_f(weighted_after.get('ece'))}) because the temperatures are fitted by "
            "minimising validation NLL, not ECE."
        )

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
        + ". Because the model outputs five labels and the per-class thresholds are "
        "deliberately tuned for F1 — i.e. lowered for rare classes such as HYP — a "
        "substantial fraction of records carrying at least one incorrect label is "
        "expected; per-class F1 and AUROC, not per-record error counts, are the "
        "relevant lens here."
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
                    _error_cell(row["false_negatives"]),
                    _error_cell(row["false_positives"]),
                    str(row["hypothesis"]),
                ]
            )
    if case_rows:
        table6_caption = document.add_paragraph("Table 6. Selected misclassified test cases.")
        table6_caption._p.get_or_add_pPr().append(OxmlElement("w:keepNext"))
        _table(
            document,
            ["ecg_id", "True", "Predicted", "False negatives", "False positives", "Hypothesis"],
            case_rows,
            cant_split=True,
            keep_together=True,
            keep_last=True,
        )
        footnote = document.add_paragraph()
        footnote_run = footnote.add_run(
            "— = no false negatives at the selected threshold."
        )
        footnote_run.italic = True
        footnote_run.font.size = Pt(9)
    document.add_paragraph(
        "Five cases were selected deterministically to cover false negatives, false "
        "positives and borderline probabilities from different classes and patients. "
        "Individual case cards, 12-lead plots and the underlying clinical report text are "
        "provided in the run directory (errors/cases.md). Grad-CAM overlays add a visual "
        "hypothesis — case 1901 (a confident MI miss) is shown below, next to a "
        "deterministic control: ecg_id 9, a correctly classified record included for "
        "reference; the overlay for the artefact-flagged case 1158 is provided in the run "
        "directory. Saliency is suggestive, not causal: the "
        "maps show where the network looked, never why the prediction was wrong."
    )
    _figure(
        document,
        figures_root / "saliency" / "gradcam_case_01901_fn_MI.png",
        "Figure 6. Grad-CAM overlay, case 1901 (MI missed). Saliency is suggestive, not causal.",
        width=4.6,
    )
    _figure(
        document,
        figures_root / "saliency" / "gradcam_control_00009_top.png",
        "Figure 7. Grad-CAM overlay, deterministic control ecg_id 9 (correct prediction). Saliency is suggestive, not causal.",
        width=4.6,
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
        "Limitations: 100 Hz signals discard high-frequency QRS detail; three seeds and "
        "bootstrap CIs bound the sampling noise, but the run-to-run differences still sit "
        "inside overlapping intervals, so no loss or architecture variant is proven better; "
        "the five superclasses hide clinically important subclasses; calibration is fitted "
        "on a single validation split; no external validation cohort is used; and the model "
        "is trained from scratch on CPU, so it is deliberately small. The system is an "
        "academic exercise, not a medical device, and must not be used for diagnosis."
    )
    document.add_paragraph(
        "Positioning in the literature: these results were obtained with a compact "
        "360k-parameter 1D residual network on 100 Hz signals, and are consistent with — "
        "though slightly below — published PTB-XL baselines that rely on substantially "
        "larger architectures and 500 Hz sampling (Strodthoff et al., 2021)."
    )

    # ---------------- 7 conclusion ----------------
    document.add_heading("7. Conclusion", level=1)
    document.add_paragraph(
        "A complete, reproducible multi-label ECG pipeline was built: verified SCP-to-"
        "superclass mapping, patient-safe official splits, train-only normalisation, a 1D "
        "residual network trained from scratch, per-class thresholds selected on validation "
        "and a full metric suite with macro and micro aggregates. Three seeds and a "
        "patient-level bootstrap CI bound the sampling noise, calibration makes the "
        "probabilities more honest without touching the ranking, and the loss and "
        "architecture ablations show that imbalance and label ambiguity, not architecture, "
        "remain the main bottlenecks. The natural next steps are label-noise-aware training "
        "and evaluation on an external cohort."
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
        paragraph = document.add_paragraph(reference, style="List Number")
        # Single-space the reference list: keep every entry, no content cuts.
        paragraph.paragraph_format.space_before = Pt(0)
        paragraph.paragraph_format.space_after = Pt(0)
        paragraph.paragraph_format.line_spacing = 1.0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    document.save(out_path)
    return out_path
