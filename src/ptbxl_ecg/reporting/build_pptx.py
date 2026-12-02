"""Generate the slide deck from the same artifacts as the report."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

from ..domain.labels import LABELS

ACCENT = RGBColor(0x1F, 0x4E, 0x79)
TEXT = RGBColor(0x22, 0x22, 0x22)


def _f(value, digits: int = 3) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "-"


def _new_slide(prs: Presentation, title: str) -> object:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    box = slide.shapes.add_textbox(Inches(0.6), Inches(0.35), Inches(12.1), Inches(0.8))
    frame = box.text_frame
    frame.text = title
    paragraph = frame.paragraphs[0]
    paragraph.font.size = Pt(30)
    paragraph.font.bold = True
    paragraph.font.color.rgb = ACCENT
    line = slide.shapes.add_shape(1, Inches(0.6), Inches(1.15), Inches(12.1), Inches(0.03))
    line.fill.solid()
    line.fill.fore_color.rgb = ACCENT
    line.line.fill.background()
    return slide


def _bullets(slide, items: list[str], left: float = 0.7, top: float = 1.5, width: float = 6.0, size: int = 18) -> None:
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(5.2))
    frame = box.text_frame
    frame.word_wrap = True
    for index, item in enumerate(items):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.text = item
        paragraph.font.size = Pt(size)
        paragraph.font.color.rgb = TEXT
        paragraph.space_after = Pt(10)


def _table(slide, headers: list[str], rows: list[list[str]], left: float, top: float, width: float, height: float) -> None:
    shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(left), Inches(top), Inches(width), Inches(height))
    table = shape.table
    for column, header in enumerate(headers):
        cell = table.cell(0, column)
        cell.text = header
        for paragraph in cell.text_frame.paragraphs:
            paragraph.font.size = Pt(12)
            paragraph.font.bold = True
    for row_index, row in enumerate(rows, start=1):
        for column, value in enumerate(row):
            cell = table.cell(row_index, column)
            cell.text = str(value)
            for paragraph in cell.text_frame.paragraphs:
                paragraph.font.size = Pt(11)


def _picture(slide, path: Path, left: float, top: float, width: float) -> None:
    if path.is_file():
        slide.shapes.add_picture(str(path), Inches(left), Inches(top), width=Inches(width))


def build_pptx(
    run_dir: str | Path,
    out_path: str | Path,
    author: str = "Student Name",
    student_id: str = "Student ID",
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
    train = payload.get("train_summary", {})
    hyper = payload.get("hyperparameters", {})
    threshold_payload = payload.get("thresholds", {})
    thresholds = threshold_payload.get("thresholds", [])
    summary = payload.get("metrics_summary", {})
    test = summary.get("splits", {}).get("test", {})
    test_macro = test.get("macro", {})
    test_micro = test.get("micro", {})
    reference = test.get("macro_at_0.5", {})
    errors = payload.get("errors", {})
    comparison = payload.get("comparison", [])
    seed_aggregation = payload.get("seed_aggregation", [])
    seed_stats = next(
        (row for row in seed_aggregation if row.get("config") == run_dir.name),
        next(iter(seed_aggregation), {}),
    )
    base_ci = next(
        (
            row
            for row in payload.get("bootstrap_ci", [])
            if row.get("run") == run_dir.name
            and row.get("metric") == "auroc"
            and row.get("label") == "macro"
        ),
        {},
    )
    calibration = payload.get("calibration", {})
    cal_before = (calibration.get("before") or {}).get("test", {})
    cal_after = (calibration.get("after_per_class") or {}).get("test", {})
    weighted_calibration = {}
    weighted_cal_path = run_dir.parent / "resnet1d_weighted" / "calibration.json"
    if weighted_cal_path.is_file():
        weighted_calibration = json.loads(weighted_cal_path.read_text(encoding="utf-8"))
    weighted_cal_after = (weighted_calibration.get("after_per_class") or {}).get("test", {})
    figures = reports_dir / "figures" / run_dir.name

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    # 1 — title
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    box = slide.shapes.add_textbox(Inches(0.9), Inches(2.2), Inches(11.5), Inches(1.6))
    frame = box.text_frame
    frame.text = "Multi-Label ECG Classification on PTB-XL"
    frame.paragraphs[0].font.size = Pt(42)
    frame.paragraphs[0].font.bold = True
    frame.paragraphs[0].font.color.rgb = ACCENT

    box = slide.shapes.add_textbox(Inches(0.9), Inches(3.8), Inches(11.5), Inches(1.2))
    frame = box.text_frame
    frame.text = "Five diagnostic superclasses from 12-lead recordings with a 1D residual network"
    frame.paragraphs[0].font.size = Pt(20)
    frame.paragraphs[0].font.color.rgb = TEXT

    box = slide.shapes.add_textbox(Inches(0.9), Inches(5.6), Inches(11.5), Inches(1.0))
    frame = box.text_frame
    frame.text = f"{author} — {student_id} · {date.today().isoformat()}"
    frame.paragraphs[0].font.size = Pt(14)

    # 2 — motivation
    slide = _new_slide(prs, "One ECG, several diagnoses")
    _bullets(
        slide,
        [
            "Clinical reports often list several findings at once:",
            "   infarction + ST-T change + conduction block",
            "Single-label classification forces an arbitrary choice.",
            "Multi-label: five independent binary decisions",
            f"   {', '.join(LABELS)}",
            f"{int(dataset.get('n_multi_label', 0)):,} of "
            f"{int(dataset.get('n_records', 0)):,} records carry more than one label.",
        ],
    )

    # 3 — dataset
    slide = _new_slide(prs, "PTB-XL v1.0.3: 21.8k recordings, 12 leads")
    _bullets(
        slide,
        [
            f"{int(build_report.get('n_records', 0)):,} records · "
            f"{int(dataset.get('n_patients', 0)):,} patients",
            "100 Hz · 10 s · 12 leads · mV",
            f"{int(build_report.get('n_without_diagnostic', 0))} records without a "
            "diagnostic statement, excluded and reported",
            "Official folds: 1–8 train, 9 validation, 10 test",
            "No patient appears in two splits (audited in code)",
        ],
        width=5.8,
    )
    _picture(slide, figures / "label_distribution.png", 6.6, 1.6, 6.1)

    # 4 — labels
    slide = _new_slide(prs, "From SCP codes to five superclasses")
    _bullets(
        slide,
        [
            "Keep statements with diagnostic = 1",
            "Map through diagnostic_class",
            "Binary OR: two MI codes still give one MI label",
            "Order fixed everywhere:",
            "   NORM · MI · STTC · CD · HYP",
            f"{build_report.get('n_unknown_codes', 0)} unmapped codes · "
            f"{build_report.get('n_non_diagnostic_codes', 0)} non-diagnostic (rhythm/form)",
        ],
        width=6.0,
    )
    label_rows = [
        [row["label"], str(int(row["positives"])), f"{float(row['percent']):.1f} %"]
        for row in payload.get("label_stats", [])
    ]
    _table(slide, ["Label", "Positives", "Share"], label_rows, 6.8, 1.7, 5.8, 3.2)

    # 5 — imbalance
    slide = _new_slide(prs, "The dataset is imbalanced and correlated")
    _picture(slide, figures / "cooccurrence.png", 0.6, 1.5, 5.9)
    _bullets(
        slide,
        [
            f"NORM {int((payload.get('label_stats') or [{}])[0].get('positives', 0)):,} vs "
            "HYP "
            f"{int((payload.get('label_stats') or [{}])[-1].get('positives', 0)):,}",
            "MI ↔ STTC and MI ↔ CD co-occur strongly",
            "HYP is the rarest class → lowest AUPRC",
            "Macro averages expose this; micro hides it",
        ],
        left=6.9,
        width=5.8,
        top=1.8,
    )

    # 6 — preprocessing and split
    slide = _new_slide(prs, "Preprocessing and patient-safe splits")
    _bullets(
        slide,
        [
            "Band-pass 0.5–40 Hz (third-order Butterworth, zero phase)",
            "Per-lead z-score, statistics from training only",
            "Folds kept exactly as published: 1–8 / 9 / 10",
            "Audit: 0 patients shared, 0 patients in two folds",
            "Cache stored unnormalised → strategy can change without recompute",
        ],
    )
    split_audit = payload.get("split_audit", {}) or {}
    split_rows = [
        [
            split,
            str(split_audit.get("n_records", {}).get(split, "-")),
            str(split_audit.get("n_patients", {}).get(split, "-")),
        ]
        for split in ("train", "val", "test")
    ]
    _table(slide, ["Split", "Records", "Patients"], split_rows, 7.4, 1.7, 5.2, 2.4)

    # 7 — model
    slide = _new_slide(prs, "Model: compact 1D residual network")
    _bullets(
        slide,
        [
            f"{int(train.get('parameters', 0)):,} parameters, trained from scratch",
            "Stem: conv k=7, stride 2 + max-pool",
            "4 residual stages: 32 → 64 → 128 → 128 channels",
            "Global average pooling → dropout → linear(5)",
            "Logits + BCEWithLogits (no sigmoid in the model)",
            f"Chosen for CPU: up to {int(hyper.get('epochs', 40))} epochs · early stopping → "
            f"{int(train.get('epochs_run', 12))} epochs in practice "
            f"(~{round(int(train.get('epochs_run', 12)) * float(train.get('seconds_per_epoch', 0)) / 60)} min CPU)",
        ],
    )

    # 8 — setup
    slide = _new_slide(prs, "Training and evaluation protocol")
    _bullets(
        slide,
        [
            f"{str(hyper.get('optimizer', 'adamw')).title()} · lr {hyper.get('lr', 0.001)} · "
            f"weight decay {hyper.get('weight_decay', 0.0001)}",
            f"Batch {hyper.get('batch_size', 64)} · up to {hyper.get('epochs', 40)} epochs · "
            f"cosine decay · patience {hyper.get('patience', 8)}",
            "Checkpoint on validation macro AUROC",
            "Thresholds: per class, F1-maximising, validation only",
            "Thresholds frozen, then applied once to test",
            "Also reported: fixed 0.5 as a reference",
        ],
    )

    # 9 — results
    slide = _new_slide(prs, "Results on the held-out test fold")
    rows = [
        [
            row["label"],
            _f(row["auroc"]),
            _f(row["auprc"]),
            _f(row["precision"], 2),
            _f(row["recall"], 2),
            _f(row["f1"], 2),
        ]
        for row in payload.get("metrics_test", [])
    ]
    _table(slide, ["Label", "AUROC", "AUPRC", "Prec.", "Rec.", "F1"], rows, 0.6, 1.5, 7.4, 3.6)
    _bullets(
        slide,
        [
            f"Macro AUROC {_f(test_macro.get('auroc'))}",
            f"Macro F1 {_f(test_macro.get('f1'))}",
            f"Micro F1 {_f(test_micro.get('f1'))}",
            f"Bootstrap CI macro AUROC "
            f"[{_f(base_ci.get('ci_lower'), 4)}, {_f(base_ci.get('ci_upper'), 4)}]",
            "Tuning moves the operating point,",
            "not the ranking (AUROC unchanged)",
        ],
        left=8.4,
        width=4.4,
        top=1.7,
        size=16,
    )

    # 10 — statistical rigor and calibration
    slide = _new_slide(prs, "Statistical rigor and calibration")
    _bullets(
        slide,
        [
            f"3 seeds (42/43/44): macro AUROC "
            f"{_f(seed_stats.get('macro_auroc_mean'), 4)} ± {_f(seed_stats.get('macro_auroc_std'), 4)}",
            f"Bootstrap CI (patient-level, 1000 resamples): "
            f"{_f(base_ci.get('point'), 4)} "
            f"[{_f(base_ci.get('ci_lower'), 4)}, {_f(base_ci.get('ci_upper'), 4)}]",
            "All pairwise CIs overlap — no significance claims",
            f"Calibration (per-class T, val-only): "
            f"ECE {_f(cal_before.get('ece'), 4)} → {_f(cal_after.get('ece'), 4)}, "
            f"Brier {_f(cal_before.get('brier'), 4)} → {_f(cal_after.get('brier'), 4)}",
            f"Monotone per class → ranking unchanged "
            f"(weighted run: Brier improves, ECE {_f(weighted_cal_after.get('ece'), 4)} — reported as-is)",
        ],
        size=16,
    )
    _picture(slide, figures / "reliability_test_before.png", 0.7, 4.3, 5.9)
    _picture(slide, figures / "reliability_test_after.png", 6.8, 4.3, 5.9)

    # 11 — comparison and errors
    slide = _new_slide(prs, "Class weighting and the errors that remain")
    run_columns = [
        "resnet1d_base",
        "resnet1d_weighted",
        "resnet1d_seed43",
        "resnet1d_seed44",
        "seresnet1d_base",
        "resnet1d_focal",
    ]
    run_names = {
        "resnet1d_base": "base (42)",
        "resnet1d_weighted": "weighted",
        "resnet1d_seed43": "seed43",
        "resnet1d_seed44": "seed44",
        "seresnet1d_base": "SE-ResNet1D",
        "resnet1d_focal": "focal",
    }
    _macro_f1 = next(
        (row for row in comparison if row.get("label") == "macro" and row.get("metric") == "f1"),
        {},
    )
    _macro_auroc = next(
        (row for row in comparison if row.get("label") == "macro" and row.get("metric") == "auroc"),
        {},
    )
    _hyp_f1 = next(
        (row for row in comparison if row.get("label") == "HYP" and row.get("metric") == "f1"),
        {},
    )
    comp_table_rows = [
        [run_names[column], _f(_macro_auroc.get(column), 4), _f(_macro_f1.get(column), 4)]
        for column in run_columns
    ]
    _table(
        slide,
        ["Run", "Macro AUROC", "Macro F1"],
        comp_table_rows
        + [
            [
                "seed mean±std (3 seeds)",
                f"{_f(seed_stats.get('macro_auroc_mean'), 4)}±{_f(seed_stats.get('macro_auroc_std'), 4)}",
                f"{_f(seed_stats.get('macro_f1_mean'), 4)}±{_f(seed_stats.get('macro_f1_std'), 4)}",
            ]
        ],
        0.6,
        1.5,
        6.2,
        4.0,
    )
    _bullets(
        slide,
        [
            "All macro CIs overlap (95%, patient-level bootstrap)",
            f"Focal: best macro F1 ({_f(_macro_f1.get('resnet1d_focal'), 4)}); "
            f"weighted still best HYP F1 ({_f(_hyp_f1.get('resnet1d_weighted'), 4)})",
            f"{int(errors.get('n_records_with_error', 0)):,} / "
            f"{int(errors.get('n_test_records', 0)):,} test records with ≥1 error "
            f"({100 * float(errors.get('error_rate', 0)):.1f} %)",
            "Errors concentrate on the rare classes (HYP, MI)",
            "Five cases analysed with 12-lead plots",
            "Quality flags: artefacts and extra beats are harder",
        ],
    )

    # 11 — limitations
    slide = _new_slide(prs, "Limitations and takeaways")
    _bullets(
        slide,
        [
            "100 Hz discards high-frequency QRS detail",
            "Five coarse superclasses hide subclasses",
            "No external validation cohort",
            "Academic exercise — not a medical device",
            "",
            "What transfers: verified labels, patient-safe splits,",
            "train-only normalisation, honest threshold protocol.",
        ],
        size=17,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(out_path)
    return out_path
