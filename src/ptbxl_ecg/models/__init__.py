"""Model zoo: one registry, one place to add architectures."""

from .registry import build_model, count_parameters

__all__ = ["build_model", "count_parameters"]
