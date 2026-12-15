"""Composable reward protocol and core Dexify v1 reward / termination evaluators."""

from __future__ import annotations

from typing import Any, Protocol

import torch

from ..config import RewardConfig


class RewardTerm(Protocol):
    """Extension hook for custom reward terms (e.g., FR3 velocity limit, DAgger anchor)."""

    name: str
    weight: float

    def __call__(self, state: Any, f: torch.Tensor, action_ctx: Any, kc: Any) -> torch.Tensor: ...


def max_step_reward_per_dt(c: RewardConfig) -> float:
    return (
        c.obj_pcd
        + c.tip_dist_bound
        + c.wrist_pos
        + c.wrist_rot
        + c.tip_pos
        + c.joint_bc
        + 2.0 * c.obj_vel
        + c.obj_rot
        + 2.0 * c.wrist_vel
    )
