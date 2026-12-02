"""Evaluation: predictions, thresholds on validation, metrics and figures.

Contract: test is evaluated once, with thresholds that were selected on
validation. The 0.5 threshold is reported alongside as a reference.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from ..core.config import Config
from ..core.logging import setup_logging
from ..core.paths import ProjectPaths
from ..data.cache import load_norm_stats, load_split
from ..data.dataset import ECGDataset
from ..domain.labels import LABELS
from ..domain.metrics import compute_metrics, summarize, tune_thresholds
from ..inference import predict_probs
from ..models.registry import build_model
from . import figures

log = setup_logging()


def _load_model(run_dir: Path, cfg: Config, device: torch.device) -> torch.nn.Module:
    checkpoint_path = run_dir / "best.pt"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"{checkpoint_path} missing; train the run first")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = build_model(cfg).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model


def _prediction_frame(meta: pd.DataFrame, y_true: np.ndarray, y_prob: np.ndarray, thresholds) -> pd.DataFrame:
    y_pred = (y_prob >= np.asarray(thresholds)[None, :]).astype(np.uint8)
    frame = pd.DataFrame({"ecg_id": meta["ecg_id"].to_numpy()})
    for index, label in enumerate(LABELS):
        frame[f"y_true_{label}"] = y_true[:, index]
        frame[f"y_prob_{label}"] = np.round(y_prob[:, index], 6)
        frame[f"y_pred_{label}"] = y_pred[:, index]
    return frame


def evaluate_run(
    run_dir: str | Path,
    limit: int | None = None,
) -> dict[str, object]:
    """Evaluate the best checkpoint of a run on validation and test."""
    run_dir = Path(run_dir)
    cfg = Config.load(run_dir / "config.yaml")
    paths = ProjectPaths.from_config(cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _load_model(run_dir, cfg, device)

    mean, std = load_norm_stats(paths.data_processed)
    batch_size = max(int(cfg.get("train.batch_size")), 128)
    num_workers = int(cfg.get("train.num_workers"))

    data: dict[str, tuple[np.ndarray, np.ndarray, pd.DataFrame]] = {}
    for split in ("val", "test"):
        x, y, meta = load_split(paths.data_processed, split)
        if limit is not None:
            x, y, meta = x[:limit], y[:limit], meta.head(limit)
        dataset = ECGDataset(x, y, mean, std, augment=None)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
        y_true, y_prob = predict_probs(model, loader, device)
        data[split] = (y_true, y_prob, meta)
        log.info("%s: %d records, mean predicted probability %.3f", split, len(y_true), y_prob.mean())

    y_val_true, y_val_prob, _ = data["val"]
    threshold_cfg = cfg.get("eval.threshold")
    tuned = tune_thresholds(
        y_val_true,
        y_val_prob,
        low=float(threshold_cfg["low"]),
        high=float(threshold_cfg["high"]),
        step=float(threshold_cfg["step"]),
    )
    thresholds = tuned["thresholds"]
    (run_dir / "thresholds.json").write_text(json.dumps(tuned, indent=2), encoding="utf-8")
    log.info("thresholds from validation: %s", dict(zip(LABELS, thresholds)))

    arrays: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    summary: dict[str, object] = {"threshold": tuned, "splits": {}}

    for split in ("val", "test"):
        y_true, y_prob, meta = data[split]
        arrays[split] = (y_true, y_prob)

        metrics = compute_metrics(y_true, y_prob, thresholds)
        metrics.to_csv(run_dir / f"metrics_{split}.csv", index=False)
        metrics_at_half = compute_metrics(y_true, y_prob, [0.5] * len(LABELS))
        metrics_at_half.to_csv(run_dir / f"metrics_{split}_at_0.5.csv", index=False)

        _prediction_frame(meta, y_true, y_prob, thresholds).to_csv(
            run_dir / f"preds_{split}.csv", index=False
        )

        split_summary = {
            "n_records": int(len(y_true)),
            "macro": summarize(metrics)["macro"],
            "micro": summarize(metrics)["micro"],
            "macro_at_0.5": summarize(metrics_at_half)["macro"],
            "micro_at_0.5": summarize(metrics_at_half)["micro"],
        }
        summary["splits"][split] = split_summary  # type: ignore[index]
        log.info(
            "%s macro: AUROC=%.4f AUPRC=%.4f F1=%.4f | micro F1=%.4f",
            split,
            split_summary["macro"]["auroc"],
            split_summary["macro"]["auprc"],
            split_summary["macro"]["f1"],
            split_summary["micro"]["f1"],
        )

    (run_dir / "metrics_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    from .calibration import write_calibration

    calibration = write_calibration(
        run_dir, y_val_true, y_val_prob, *data["test"][:2]
    )
    log.info(
        "calibration (val-fitted): shared T=%.3f | per-class T=%s",
        calibration["shared"]["temperature"],  # type: ignore[index]
        calibration["per_class"]["temperatures"],  # type: ignore[index]
    )

    _write_figures(run_dir, arrays, paths)
    return summary


def _write_figures(
    run_dir: Path,
    arrays: dict[str, tuple[np.ndarray, np.ndarray]],
    paths: ProjectPaths,
) -> None:
    y_true, y_prob = arrays["test"]
    thresholds = json.loads((run_dir / "thresholds.json").read_text(encoding="utf-8"))["thresholds"]
    y_pred = (y_prob >= np.asarray(thresholds)[None, :]).astype(np.uint8)

    figures.roc_curves(y_true, y_prob, run_dir / "figures" / "roc_test.png")
    figures.pr_curves(y_true, y_prob, run_dir / "figures" / "pr_test.png")
    figures.confusion_matrices(y_true, y_pred, run_dir / "figures" / "confusion_test.png")

    history_path = run_dir / "history.csv"
    if history_path.is_file():
        figures.training_curves(history_path, run_dir / "figures" / "training_curves.png")

    stats_dir = paths.data_processed / "stats"
    if (stats_dir / "label_stats.csv").is_file():
        figures.label_distribution(
            stats_dir / "label_stats.csv", run_dir / "figures" / "label_distribution.png"
        )
    if (stats_dir / "cooccurrence_counts.csv").is_file():
        figures.cooccurrence_heatmap(
            stats_dir / "cooccurrence_counts.csv",
            run_dir / "figures" / "cooccurrence.png",
        )

    log.info("figures written to %s", run_dir / "figures")
