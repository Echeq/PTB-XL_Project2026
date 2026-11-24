"""Shared kernel: configuration, paths, logging, seeding.

Modules here must not import from `data`, `domain`, `training` or `cli`.
"""

from .config import Config
from .paths import ProjectPaths

__all__ = ["Config", "ProjectPaths"]
