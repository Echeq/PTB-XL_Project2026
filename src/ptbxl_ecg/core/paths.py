"""Filesystem layout of the project, resolved once from the config."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .config import Config, repo_root


@dataclass(frozen=True)
class ProjectPaths:
    root: Path
    data_raw: Path
    data_processed: Path
    runs: Path
    reports: Path

    @classmethod
    def from_config(cls, cfg: Config) -> "ProjectPaths":
        root = repo_root()
        return cls(
            root=root,
            data_raw=cfg.path("paths.data_root"),
            data_processed=cfg.path("paths.processed_dir"),
            runs=cfg.path("paths.runs_dir"),
            reports=cfg.path("paths.reports_dir"),
        )

    def run_dir(self, name: str) -> Path:
        return self.runs / name

    def ensure(self) -> "ProjectPaths":
        """Create the writable directories (never the raw-data one)."""
        for path in (self.data_processed, self.runs, self.reports):
            path.mkdir(parents=True, exist_ok=True)
        return self

    def processed(self, *parts: str) -> Path:
        return self.data_processed.joinpath(*parts)
