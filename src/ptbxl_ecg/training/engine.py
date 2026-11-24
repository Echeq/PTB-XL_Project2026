"""Training loop with early stopping, checkpointing and run provenance."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from ..core.config import Config
from ..core.logging import setup_logging
from ..core.paths import ProjectPaths
from ..core.seeding import seed_everything
from ..data.cache import load_norm_stats, load_split
from ..data.dataset import ECGDataset
from ..domain.labels import LABELS
from ..domain.metrics import compute_metrics, summarize
from ..inference import predict_probs
from ..models.registry import build_model, count_parameters
from .losses import build_loss

log = setup_logging()


@dataclass
class TrainResult:
    run_dir: Path
    best_epoch: int
    best_score: float
    parameters: int
    seconds_per_epoch: float
    history: pd.DataFrame


def _write_env(run_dir: Path) -> None:
    lines = [
        f"python={sys.version.split()[0]}",
        f"torch={torch.__version__}",
        f"cuda={torch.cuda.is_available()}",
        f"platform={platform.platform()}",
        f"cpu_count={os.cpu_count()}",
        f"torch_threads={torch.get_num_threads()}",
        f"numpy={np.__version__}",
        f"pandas={pd.__version__}",
    ]
    (run_dir / "env.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=run_dir,
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        commit = "no-git"
    (run_dir / "git_commit.txt").write_text(commit + "\n", encoding="utf-8")


def _subsample(array: np.ndarray, limit: int | None) -> np.ndarray:
    return array if limit is None else array[: min(limit, len(array))]


def train(
    cfg: Config,
    run_name: str,
    limit: int | None = None,
    epochs: int | None = None,
) -> TrainResult:
    """Train one run and write every artifact under ``runs/<run_name>``."""
    seed = int(cfg.get("project.seed"))
    seed_everything(seed)

    threads = int(cfg.get("train.num_threads", 8))
    torch.set_num_threads(max(1, threads))

    paths = ProjectPaths.from_config(cfg).ensure()
    run_dir = paths.run_dir(run_name)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "figures").mkdir(exist_ok=True)

    cfg.dump(run_dir / "config.yaml")
    _write_env(run_dir)

    x_train, y_train, meta_train = load_split(paths.data_processed, "train")
    x_val, y_val, _ = load_split(paths.data_processed, "val")
    x_train, y_train = _subsample(x_train, limit), _subsample(y_train, limit)
    x_val, y_val = _subsample(x_val, limit), _subsample(y_val, limit)

    mean, std = load_norm_stats(paths.data_processed)
    augment = cfg.get("train.augment", {}) or {}
    train_dataset = ECGDataset(x_train, y_train, mean, std, augment=augment, seed=seed)
    val_dataset = ECGDataset(x_val, y_val, mean, std, augment=None, seed=seed)

    batch_size = int(cfg.get("train.batch_size"))
    num_workers = int(cfg.get("train.num_workers"))
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        drop_last=False,
        generator=generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=max(batch_size, 128),
        shuffle=False,
        num_workers=num_workers,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg).to(device)
    parameters = count_parameters(model)

    criterion, loss_info = build_loss(cfg, y_train)
    criterion = criterion.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg.get("train.lr")),
        weight_decay=float(cfg.get("train.weight_decay")),
    )
    max_epochs = int(epochs if epochs is not None else cfg.get("train.epochs"))
    scheduler_name = str(cfg.get("train.scheduler", "cosine"))
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)
        if scheduler_name == "cosine"
        else None
    )

    patience = int(cfg.get("train.early_stopping_patience"))
    best_score = -np.inf
    best_epoch = -1
    epochs_without_improvement = 0
    history: list[dict[str, float]] = []
    seconds_per_epoch = 0.0

    log.info(
        "run=%s params=%s train=%d val=%d device=%s weights=%s",
        run_name,
        f"{parameters:,}",
        len(y_train),
        len(y_val),
        device,
        loss_info["type"],
    )

    pd.DataFrame(
        {
            "label": list(LABELS),
            "train_positives": np.asarray(y_train).sum(axis=0),
            "val_positives": np.asarray(y_val).sum(axis=0),
        }
    ).to_csv(run_dir / "label_counts.csv", index=False)

    history_path = run_dir / "history.csv"
    for epoch in range(1, max_epochs + 1):
        started = time.perf_counter()
        model.train()
        running_loss = 0.0
        seen = 0
        for signals, labels in train_loader:
            signals = signals.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(signals)
            loss = criterion(logits, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            running_loss += float(loss.item()) * len(labels)
            seen += len(labels)

        train_loss = running_loss / max(seen, 1)
        y_val_true, y_val_prob = predict_probs(model, val_loader, device)
        val_metrics = compute_metrics(y_val_true, y_val_prob)
        macro = summarize(val_metrics)["macro"]
        val_loss = float(
            nn.functional.binary_cross_entropy(
                torch.from_numpy(y_val_prob), torch.from_numpy(y_val_true).float()
            ).item()
        )
        if scheduler is not None:
            scheduler.step()

        seconds_per_epoch = time.perf_counter() - started
        score = float(macro["auroc"])
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "val_loss": round(val_loss, 6),
                "val_auroc_macro": round(score, 6),
                "val_auprc_macro": round(float(macro["auprc"]), 6),
                "val_f1_macro_at_0.5": round(float(macro["f1"]), 6),
                "lr": optimizer.param_groups[0]["lr"],
                "seconds": round(seconds_per_epoch, 2),
            }
        )
        pd.DataFrame(history).to_csv(history_path, index=False)
        log.info(
            "epoch %d/%d loss=%.4f val_auroc=%.4f val_auprc=%.4f (%.1f s)",
            epoch,
            max_epochs,
            train_loss,
            score,
            macro["auprc"],
            seconds_per_epoch,
        )

        if score > best_score + 1e-4:
            best_score = score
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "epoch": epoch,
                    "score": score,
                    "config": cfg.to_dict(),
                },
                run_dir / "best.pt",
            )
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                log.info("early stopping at epoch %d (patience %d)", epoch, patience)
                break

    torch.save(
        {
            "model_state": model.state_dict(),
            "epoch": max_epochs,
            "config": cfg.to_dict(),
        },
        run_dir / "last.pt",
    )

    (run_dir / "train_summary.json").write_text(
        json.dumps(
            {
                "run": run_name,
                "parameters": parameters,
                "best_epoch": best_epoch,
                "best_val_auroc_macro": best_score,
                "epochs_run": len(history),
                "epochs_max": max_epochs,
                "seconds_per_epoch": round(seconds_per_epoch, 2),
                "batch_size": batch_size,
                "lr": float(cfg.get("train.lr")),
                "weight_decay": float(cfg.get("train.weight_decay")),
                "patience": patience,
                "monitor": str(cfg.get("train.monitor")),
                "scheduler": scheduler_name,
                "loss": loss_info,
                "limit": limit,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    return TrainResult(
        run_dir=run_dir,
        best_epoch=best_epoch,
        best_score=best_score,
        parameters=parameters,
        seconds_per_epoch=seconds_per_epoch,
        history=pd.DataFrame(history),
    )
