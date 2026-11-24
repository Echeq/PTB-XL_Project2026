"""Configuration: YAML file merged over built-in defaults, dotted-path access.

Usage::

    cfg = Config.load("configs/base.yaml")
    batch = cfg.get("train.batch_size")      # 64
    data_root = cfg.path("paths.data_root")  # resolved against the repo root
"""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

_MISSING = object()


DEFAULTS: dict[str, Any] = {
    "project": {"name": "run", "seed": 42},
    "paths": {
        "data_root": "data/raw/ptb-xl/1.0.3",
        "processed_dir": "data/processed",
        "runs_dir": "runs",
        "reports_dir": "reports",
    },
    "data": {
        "sampling_rate": 100,
        "duration_s": 10,
        "n_leads": 12,
        "bandpass": [0.5, 40.0],
        "filter_order": 3,
        "exclude_without_diagnostic": True,
        "cache_dtype": "float32",
    },
    "model": {
        "name": "resnet1d",
        "base_channels": 32,
        "blocks": [1, 1, 1, 1],
        "kernel_size": 7,
        "dropout": 0.3,
    },
    "train": {
        "batch_size": 64,
        "epochs": 40,
        "lr": 0.001,
        "weight_decay": 0.0001,
        "optimizer": "adamw",
        "scheduler": "cosine",
        "early_stopping_patience": 8,
        "monitor": "val_auroc_macro",
        "num_workers": 2,
        "loss": {"pos_weight": None},
        "augment": {"gaussian_sigma": 0.0, "max_shift": 0, "lead_dropout": 0.0},
    },
    "eval": {
        "threshold": {
            "method": "per_class_f1",
            "low": 0.05,
            "high": 0.95,
            "step": 0.01,
        }
    },
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into a copy of ``base``."""
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def repo_root() -> Path:
    """Repository root, i.e. the directory containing ``src/``.

    ``pathlib`` is used instead of ``os.getcwd`` so commands behave the same
    from any working directory.
    """
    return Path(__file__).resolve().parents[3]


class Config:
    """An immutable-ish nested mapping with dotted-path access."""

    def __init__(self, data: dict[str, Any], source: Path | None = None) -> None:
        self._data = data
        self.source = source

    @classmethod
    def load(cls, path: str | Path | None = None) -> "Config":
        """Load a YAML file on top of ``DEFAULTS``.

        ``path=None`` returns the defaults, which is what tests use.
        """
        if path is None:
            return cls(copy.deepcopy(DEFAULTS))
        file_path = Path(path)
        with file_path.open("r", encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle) or {}
        if not isinstance(loaded, dict):
            raise TypeError(f"{file_path} must contain a YAML mapping")
        return cls(_deep_merge(DEFAULTS, loaded), source=file_path)

    def get(self, dotted: str, default: Any = _MISSING) -> Any:
        node: Any = self._data
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                if default is _MISSING:
                    raise KeyError(f"missing config key: {dotted}")
                return default
            node = node[part]
        return node

    def __getitem__(self, dotted: str) -> Any:
        return self.get(dotted)

    def path(self, dotted: str) -> Path:
        """Return a filesystem path resolved against the repository root."""
        raw = Path(os.path.expandvars(str(self.get(dotted)))).expanduser()
        return raw if raw.is_absolute() else (repo_root() / raw).resolve()

    def to_dict(self) -> dict[str, Any]:
        return copy.deepcopy(self._data)

    def dump(self, path: str | Path) -> None:
        """Write the effective configuration next to the run artifacts."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(self._data, handle, sort_keys=False, allow_unicode=True)

    def override(self, dotted: str, value: Any) -> "Config":
        """Return a new config with one key replaced (used by CLI flags)."""
        parts = dotted.split(".")
        patch: dict[str, Any] = {}
        node = patch
        for part in parts[:-1]:
            node[part] = {}
            node = node[part]
        node[parts[-1]] = value
        return Config(_deep_merge(self._data, patch), source=self.source)
