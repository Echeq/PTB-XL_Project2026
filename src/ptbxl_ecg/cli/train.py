"""``train``: fit one run and write its artifacts."""

from __future__ import annotations

import json

from ..core.config import Config
from ..core.logging import setup_logging
from ..training.engine import train

log = setup_logging()


def run(
    cfg: Config,
    run_name: str,
    limit: int | None = None,
    epochs: int | None = None,
) -> dict[str, object]:
    result = train(cfg, run_name=run_name, limit=limit, epochs=epochs)
    return {
        "run_dir": str(result.run_dir),
        "best_epoch": result.best_epoch,
        "best_val_auroc_macro": round(result.best_score, 6),
        "parameters": result.parameters,
        "seconds_per_epoch": round(result.seconds_per_epoch, 2),
        "epochs_run": int(len(result.history)),
    }
