"""Shared neural building blocks with explicit AMP / DDP configuration (no global state)."""

from __future__ import annotations

import copy
from collections.abc import Sequence

import torch
import torch.nn as nn


def mlp(
    inp: int,
    hidden: Sequence[int],
    out: int,
    act: type[nn.Module] = nn.ELU,
    layer_norm: bool = False,
) -> nn.Sequential:
    layers: list[nn.Module] = []
    d = inp
    for h in hidden:
        layers.append(nn.Linear(d, h))
        if layer_norm:
            layers.append(nn.LayerNorm(h))
        layers.append(act())
        d = h
    layers.append(nn.Linear(d, out))
    return nn.Sequential(*layers)


def run_mlp(net: nn.Module, x: torch.Tensor, amp_dtype: torch.dtype | None = None) -> torch.Tensor:
    """Execute MLP under optional CUDA autocast while returning fp32 for state integration."""
    if amp_dtype is None or x.device.type != "cuda":
        return net(x)
    with torch.autocast("cuda", dtype=amp_dtype):
        return net(x).float()


class RunningNorm(nn.Module):
    """Running mean/std normalizer updated in-place so frozen_view shares live statistics."""

    def __init__(self, dim: int, max_count: float = 2e8, eps: float = 1e-2, ddp_sync: bool = False):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.zeros(()))
        self.max_count = max_count
        self.eps = eps
        self.ddp_sync = ddp_sync

    @torch.no_grad()
    def update(self, x: torch.Tensor, w: torch.Tensor | None = None) -> None:
        x = x.reshape(-1, x.shape[-1]).float()
        n = x.shape[0]
        if w is None:
            m, v = x.mean(0), x.var(0, unbiased=False)
            nd = torch.full_like(m, float(n))
            n_eff: float | torch.Tensor = float(n)
        else:
            w = w.reshape(-1, w.shape[-1]).float()
            if w.shape[-1] == 1:
                w = w.expand_as(x)
            xs = torch.where(w > 0, x, torch.zeros_like(x))
            nd = w.sum(0)
            denom = nd.clamp_min(1.0)
            m = (w * xs).sum(0) / denom
            v = (w * (xs - m) ** 2).sum(0) / denom
            n_eff = nd.mean()
        if self.ddp_sync and torch.distributed.is_initialized():
            d = m.shape[0]
            n_t = n_eff.reshape(1) if torch.is_tensor(n_eff) else m.new_tensor([n_eff])
            st = torch.cat((nd, nd * m, nd * (v + m * m), n_t))
            torch.distributed.all_reduce(st)
            nd = st[:d]
            denom = nd.clamp_min(1.0)
            m = st[d : 2 * d] / denom
            v = (st[2 * d : 3 * d] / denom - m * m).clamp_min(0.0)
            n_eff = st[-1]
        tot = (self.count + nd).clamp_min(1.0)
        delta = m - self.mean
        # Once the count saturates the statistics freeze; the test stays on the device so that an update
        # never reads the count on the host (a CUDA graph cannot, and a read drains the stream).
        under_cap = self.count < self.max_count
        live = under_cap & (nd > 0)
        self.mean.copy_(torch.where(live, self.mean + delta * nd / tot, self.mean))
        self.var.copy_(torch.where(live, (self.var * self.count + v * nd + delta**2 * self.count * nd / tot) / tot, self.var))
        self.count.copy_(torch.where(under_cap, self.count + n_eff, self.count))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / torch.sqrt(self.var + self.eps**2)

    def std(self) -> torch.Tensor:
        return torch.sqrt(self.var + self.eps**2)


class GroupedNorm(nn.Module):
    """RunningNorm over groups of homogeneous rows (useful for Entity / PointSet WMs)."""

    def __init__(self, groups: Sequence[tuple[int, int]], eps: float = 1e-2, ddp_sync: bool = False):
        super().__init__()
        self.groups = [(int(n), int(d)) for n, d in groups]
        self.norms = nn.ModuleList(RunningNorm(d, eps=eps, ddp_sync=ddp_sync) for _, d in self.groups)

    def _split(self, x: torch.Tensor) -> list[torch.Tensor]:
        out, o = [], 0
        for n, d in self.groups:
            out.append(x[..., o : o + n * d].unflatten(-1, (n, d)))
            o += n * d
        return out

    @torch.no_grad()
    def update(self, x: torch.Tensor, w: torch.Tensor | None = None) -> None:
        if w is not None:
            raise NotImplementedError("GroupedNorm does not support element masks")
        for nm, part in zip(self.norms, self._split(x)):
            nm.update(part.reshape(-1, part.shape[-1]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([nm(p).flatten(-2) for nm, p in zip(self.norms, self._split(x))], -1)

    def std(self) -> torch.Tensor:
        return torch.cat([nm.std().repeat(n) for nm, (n, _) in zip(self.norms, self.groups)])

    @property
    def mean(self) -> torch.Tensor:
        return torch.cat([nm.mean.repeat(n) for nm, (n, _) in zip(self.norms, self.groups)])

    @property
    def count(self) -> torch.Tensor:
        return self.norms[0].count


def frozen_view(module: nn.Module) -> nn.Module:
    """Create a shallow view sharing parameter/buffer storage with requires_grad=False.

    Avoids toggling requires_grad on live parameters inside compiled regions (which triggers
    CUDA-graph re-recording under torch.compile). Non-module dexify objects attached to submodules
    (e.g. DexMDP, MotionDataset, HandKinematics, HandSpec) are shared via deepcopy's memo rather
    than copied, preventing multi-GiB GPU table duplication and keeping lazy SDF updates live.
    """
    memo: dict[int, object] = {}
    for mod in module.modules():
        for obj in vars(mod).values():
            if not isinstance(obj, (nn.Module, torch.Tensor)) and type(obj).__module__.startswith("dexify"):
                memo[id(obj)] = obj
    view = copy.deepcopy(module, memo)
    src_params = dict(module.named_parameters())
    src_bufs = dict(module.named_buffers())
    for name, _ in list(view.named_parameters()):
        parts = name.split(".")
        parent = view
        for p in parts[:-1]:
            parent = getattr(parent, p)
        detached = src_params[name].detach()
        detached.requires_grad_(False)
        parent._parameters[parts[-1]] = nn.Parameter(detached, requires_grad=False)
    for name, _ in list(view.named_buffers()):
        parts = name.split(".")
        parent = view
        for p in parts[:-1]:
            parent = getattr(parent, p)
        parent._buffers[parts[-1]] = src_bufs[name]
    return view
