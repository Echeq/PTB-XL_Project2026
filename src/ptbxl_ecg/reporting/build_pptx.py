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
    author: str = "CHEN QIU ELVIS ENRIQUE (陈昌发)",
    student_id: str = "软工2401班 · Student ID: I202320150",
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
    val_macro = summary.get("splits", {}).get("val", {}).get("macro", {})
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

    box = slide.shapes.add_textbox(Inches(0.9), Inches(5.0), Inches(11.5), Inches(0.6))
    frame = box.text_frame
    frame.text = "Medical AI — Course Project"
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

    # 3 — dataset and labels (merged)
    n_records_total = int(build_report.get("n_records", 0))
    n_with_superclass = int(build_report.get("n_with_diagnostic", 0))
    n_without_superclass = int(build_report.get("n_without_diagnostic", 0))
    share_with = 100.0 * n_with_superclass / n_records_total if n_records_total else 0.0
    slide = _new_slide(prs, "PTB-XL v1.0.3: dataset and labels in one view")
    _bullets(
        slide,
        [
            f"{n_records_total:,} records · 18,869 patients · 12 leads · 100 Hz · 10 s · mV",
            "SCP statements with diagnostic = 1 → five superclasses (binary OR within a class)",
            "One fixed label order everywhere: NORM · MI · STTC · CD · HYP",
            f"{n_with_superclass:,} records carry a diagnostic superclass ({share_with:.1f} %)",
            f"{n_without_superclass} records without one ({100.0 - share_with:.2f} %) — excluded and documented",
            "Official folds: 1–8 train, 9 validation, 10 test · no patient spans splits",
        ],
        width=6.0,
    )
    _picture(slide, figures / "label_distribution.png", 6.9, 1.6, 5.8)

    # 4 — distribution and co-occurrence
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

    # 5 — preprocessing and split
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

    # 6 — model
    slide = _new_slide(prs, "Model: compact 1D residual network")
    _bullets(
        slide,
        [
            f"{int(train.get('parameters', 0)):,} parameters, trained from scratch",
            "Stem: conv k=7, stride 2 + max-pool",
            "4 residual stages: 32 → 64 → 128 → 128 channels",
            "Global average pooling → dropout → linear(5)",
            "Logits + BCEWithLogits (no sigmoid in the model)",
        ],
    )

    # 7 — training and evaluation protocol
    slide = _new_slide(prs, "Training and evaluation protocol")
    _bullets(
        slide,
        [
            f"Chosen for CPU: up to {int(hyper.get('epochs', 40))} epochs · early stopping → "
            f"{int(train.get('epochs_run', 12))} epochs in practice "
            f"(~{round(int(train.get('epochs_run', 12)) * float(train.get('seconds_per_epoch', 0)) / 60)} min CPU)",
            "Checkpoint on validation macro AUROC",
            "Thresholds: per class, F1-maximising, validation only",
            "Thresholds frozen, then applied once to test",
            "Also reported: fixed 0.5 as a reference",
        ],
    )

    # 8 — hyperparameters
    raw_optimizer = str(hyper.get("optimizer", "adamw"))
    optimizer_label = {"adamw": "AdamW", "adam": "Adam", "sgd": "SGD"}.get(
        raw_optimizer.lower(), raw_optimizer
    )
    loss = train.get("loss", {}) or {}
    loss_label = f"{str(loss.get('type', 'bce')).upper()}WithLogits"
    thresholds_label = " · ".join(
        f"{label} {value:.2f}" for label, value in zip(LABELS, thresholds)
    )
    slide = _new_slide(prs, "Training hyperparameters")
    _bullets(
        slide,
        [
            f"{optimizer_label} · learning rate {hyper.get('lr', 0.001)} · "
            f"weight decay {hyper.get('weight_decay', 0.0001)}",
            f"Batch {hyper.get('batch_size', 64)} · up to {hyper.get('epochs', 40)} epochs · "
            f"cosine decay · patience {hyper.get('patience', 8)}",
            f"Loss: {loss_label} (pos_weight: "
            f"{'none' if loss.get('pos_weight') is None else 'per class'})",
            f"Best epoch {int(train.get('best_epoch', 0))} · "
            f"val AUROC {_f(val_macro.get('auroc', train.get('best_val_auroc_macro')), 4)} → "
            f"test AUROC {_f(test_macro.get('auroc'), 4)}",
            f"Class thresholds (val, F1-max): {thresholds_label}",
        ],
    )

    # 9 — results: per-class metrics table
    slide = _new_slide(prs, "Results on the held-out test fold")
    rows = [
        [
            row["label"],
            _f(row["auroc"], 4),
            _f(row["auprc"], 4),
            _f(row["f1"], 4),
        ]
        for row in payload.get("metrics_test", [])
    ]
    _table(slide, ["Label", "AUROC", "AUPRC", "F1"], rows, 0.7, 1.6, 7.2, 4.0)
    _bullets(
        slide,
        [
            f"Macro AUROC {_f(test_macro.get('auroc'), 4)} · "
            f"Macro F1 {_f(test_macro.get('f1'), 4)} at val-tuned thresholds",
            "Threshold tuning moves the operating point, not the ranking (AUROC unchanged)",
        ],
        left=8.3,
        width=4.5,
        top=1.9,
        size=16,
    )

    # 10 — statistical rigor and ablations
    slide = _new_slide(prs, "Statistical rigor and ablations")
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
        6.4,
        4.0,
    )
    _bullets(
        slide,
        [
            "All pairwise 95% CIs overlap (patient-level bootstrap) → "
            "no run is significantly different",
            f"Focal: best macro F1 ({_f(_macro_f1.get('resnet1d_focal'), 4)}); "
            f"weighted still best HYP F1 ({_f(_hyp_f1.get('resnet1d_weighted'), 4)})",
            f"Base macro AUROC {_f(base_ci.get('point'), 4)} "
            f"[{_f(base_ci.get('ci_lower'), 4)}, {_f(base_ci.get('ci_upper'), 4)}], "
            "1000 patient-level resamples",
        ],
        left=7.3,
        width=5.4,
        top=1.7,
        size=16,
    )

    # 11 — calibration (dedicated)
    slide = _new_slide(prs, "Calibration: probabilities you can read as risk")
    _bullets(
        slide,
        [
            "Per-class temperature scaling, fitted on validation only",
            f"Brier {_f(cal_before.get('brier'), 4)} → {_f(cal_after.get('brier'), 4)} · "
            f"ECE {_f(cal_before.get('ece'), 4)} → {_f(cal_after.get('ece'), 4)}",
            "Temperatures are monotone per class → ranking unchanged",
            f"Weighted run counter-example: Brier improves, ECE "
            f"{_f(weighted_cal_after.get('ece'), 4)} — reported as-is",
        ],
        size=17,
    )
    _picture(slide, figures / "reliability_test_before.png", 0.7, 4.3, 5.9)
    _picture(slide, figures / "reliability_test_after.png", 6.8, 4.3, 5.9)

    # 12 — error analysis and conclusions
    slide = _new_slide(prs, "Error analysis and conclusions")
    gradcam_path = figures / "saliency" / "gradcam_case_01901_fn_MI.png"
    _picture(slide, gradcam_path, 0.6, 1.4, 5.2)
    caption = slide.shapes.add_textbox(Inches(0.6), Inches(3.85), Inches(5.4), Inches(0.6))
    caption_frame = caption.text_frame
    caption_frame.word_wrap = True
    caption_frame.text = "Case 1901: MI missed — model attended elsewhere (suggestive, not causal)"
    for paragraph in caption_frame.paragraphs:
        paragraph.font.size = Pt(12)
        paragraph.font.color.rgb = TEXT
    error_rate_pct = 100.0 * float(errors.get("error_rate", 0))
    _bullets(
        slide,
        [
            f"{int(errors.get('n_records_with_error', 0)):,} / "
            f"{int(errors.get('n_test_records', 0)):,} test records with ≥1 error "
            f"({error_rate_pct:.2f} %)",
            "F1-tuned thresholds (lowered for rare classes) make this expected — "
            "per-class F1 and AUROC are the relevant lens",
            "Documented hypothesis (case 1901): confident miss — "
            "pattern not represented or label ambiguity "
            "(suggestive, not causal)",
        ],
        left=6.3,
        width=6.4,
        top=1.4,
        size=16,
    )
    quality_rows_all = payload.get("error_by_quality", [])
    quality_selected = [
        row
        for row in quality_rows_all
        if row.get("flag") in ("extra_beats", "second_opinion", "static_noise", "burst_noise")
    ]
    quality_rows = [
        [
            str(row["flag"]),
            str(int(row["n_records"])),
            _f(row["error_rate_with"], 3),
            _f(row["error_rate_without"], 3),
        ]
        for row in quality_selected
    ]
    _table(slide, ["Flag", "Records", "Rate with", "Rate without"], quality_rows, 0.6, 4.5, 5.6, 2.0)
    _bullets(
        slide,
        [
            "Verified labels · patient-safe splits · val-only threshold protocol",
            f"Macro AUROC {_f(test_macro.get('auroc'), 4)} · macro F1 "
            f"{_f(test_macro.get('f1'), 4)} on test — all runs statistically equivalent",
            "Next: 500 Hz waveforms, subclass labels, external validation",
            "Academic exercise — not a medical device",
        ],
        left=6.3,
        width=6.4,
        top=4.3,
        size=16,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(out_path)
    return out_path
