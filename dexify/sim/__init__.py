"""Engine-agnostic simulation backend protocol, shared helpers, and lazy backend dispatch."""

from __future__ import annotations

from typing import Any

from .base import BaseTrackingBackend, SimBackend, SimBackendAdapter, get_sim_backend, step_outcome

__all__ = [
    "BaseTrackingBackend",
    "SimBackend",
    "SimBackendAdapter",
    "get_sim_backend",
    "step_outcome",
]


def __getattr__(name: str) -> Any:
    if name in ("MJWarpBackend", "make_sim_cfg", "hand_articulation_cfg"):
        from . import isaaclab_mjwarp

        return getattr(isaaclab_mjwarp, name)
    if name == "UniLabMJWarpBackend":
        from . import unilab_mjwarp

        return getattr(unilab_mjwarp, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
