"""Exponential Moving Average (EMA) for policy weights and multi-seed weight averaging (soup)."""

from __future__ import annotations

import copy
from collections.abc import Sequence

import torch
import torch.nn as nn


class PolicyEMA:
    """Fast foreach-lerp EMA shadow copy (tracks both parameters and RunningNorm buffers)."""

    def __init__(self, model: nn.Module, decay: float = 0.9995) -> None:
        self.decay = float(decay)
        self.shadow = copy.deepcopy(model)
        self.shadow.eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)
        self._dst = list(self.shadow.parameters())
        self._src = list(model.parameters())
        self._dst_bufs = list(self.shadow.buffers())
        self._src_bufs = list(model.buffers())

    @torch.no_grad()
    def update(self) -> None:
        torch._foreach_lerp_(self._dst, self._src, 1.0 - self.decay)
        for db, sb in zip(self._dst_bufs, self._src_bufs):
            db.copy_(sb)


def weight_soup(state_dicts: Sequence[dict[str, torch.Tensor]], weights: Sequence[float] | None = None) -> dict[str, torch.Tensor]:
    """Compute (weighted) parameter average across multiple policy checkpoints (model soup)."""
    assert len(state_dicts) > 0, "weight_soup requires at least one state_dict"
    ws = [1.0 / len(state_dicts)] * len(state_dicts) if weights is None else [float(w) for w in weights]
    s = sum(ws)
    ws = [w / s for w in ws]
    out: dict[str, torch.Tensor] = {}
    for k, v0 in state_dicts[0].items():
        if torch.is_floating_point(v0):
            acc = sum(w * sd[k].float() for w, sd in zip(ws, state_dicts))
            out[k] = acc.to(v0.dtype)
        else:
            out[k] = v0.clone()
    return out
