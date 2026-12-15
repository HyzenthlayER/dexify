"""Privileged value function (Critic) with RunningNorm input normalization."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn

from ..core.nn import RunningNorm, mlp, run_mlp
from ..registry import REGISTRY


@REGISTRY.register("critic", "mlp")
class PrivilegedCritic(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden: Sequence[int] = (256, 128),
        amp_dtype: torch.dtype | None = None,
        ddp_sync: bool = False,
    ) -> None:
        super().__init__()
        self.amp_dtype = amp_dtype
        self.net = mlp(in_dim, list(hidden), 1)
        self.norm = RunningNorm(in_dim, ddp_sync=ddp_sync)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return run_mlp(self.net, self.norm(x), self.amp_dtype).squeeze(-1)
