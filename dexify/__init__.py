"""Dexify: modular differentiable world-model & BPTT framework for dexterous manipulation."""

from __future__ import annotations

__version__ = "0.1.0"

from .config import TrainConfig, load_config, resolve_data_dir, resolve_log_dir
from .registry import REGISTRY

__all__ = [
    "__version__",
    "REGISTRY",
    "TrainConfig",
    "load_config",
    "resolve_data_dir",
    "resolve_log_dir",
]
