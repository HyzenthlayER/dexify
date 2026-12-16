"""Per-environment object & clip-type allocation and online resampling for large-scale training.

Supports:
- Single-hand vs two-hand environment split (`bi_env_frac`) with independent weighting (`single_alloc` / `bi_alloc`)
- Per-source-prefix environment shares (`src_share`, e.g. `{"rk": 0.5, "ZY": 0.12}` or scoped `{"bi:rk": 0.5, "single:ZY": 0.12}`)
- Fixed allocation (`resample_every == 0`, with `min_envs_per_object`) or unbiased fractional resampling (`resample_every > 0`)
"""

from __future__ import annotations

import torch

from ..config import DataConfig
from .motion import MotionDataset


def _parse_src_share_key(key: str) -> tuple[int | None, str]:
    """Parse optional pool scope from a ``src_share`` key (``"bi:<prefix>"`` or ``"single:<prefix>"``)."""
    if key.startswith("bi:"):
        return 1, key[3:]
    if key.startswith("single:"):
        return 0, key[7:]
    return None, key


def _weights_for(counts: torch.Tensor, alloc: str) -> torch.Tensor:
    if alloc == "sqrt":
        return counts.clamp_min(1.0).sqrt()
    if alloc == "uniform":
        return torch.ones_like(counts)
    return counts.clamp_min(1.0)


class EnvSampler:
    """Builds allocation pools from `MotionDataset` + `DataConfig` and draws `(obj_slot, env_clip_type)`."""

    def __init__(
        self,
        motion: MotionDataset,
        data_cfg: DataConfig,
        num_envs: int,
        device: str | torch.device,
    ) -> None:
        self.motion = motion
        self.cfg = data_cfg
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self.use_resample = int(data_cfg.resample_every) > 0
        self.pool: list[tuple[int | None, int, torch.Tensor, torch.Tensor]] = self._build_pool()
        self.all_slots = torch.unique(torch.cat([o for _, _, o, _ in self.pool]))

    def _build_pool(self) -> list[tuple[int | None, int, torch.Tensor, torch.Tensor]]:
        m = self.motion
        dev = self.device
        nobj = len(m.obj_ids)
        slots = torch.tensor(m.object_slots(self.cfg.objects), dtype=torch.long, device=dev)

        # Determine whether to split envs by clip type (single-hand t=0 vs two-hand t=1)
        can_split = (
            self.cfg.bi_env_frac is not None
            and m.frame_active is not None
            and m.frame_active.shape[-1] > 1
        )
        parts: list[tuple[int | None, int, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        if can_split:
            assert m.frame_active is not None
            two_clip = m.frame_active[m.clip_start].all(-1)
            has = [
                torch.zeros(nobj, dtype=torch.bool, device=dev).index_fill_(0, m.obj_slot[two_clip == bool(t)], True)
                for t in (0, 1)
            ]
            has0 = has[0][slots].any()
            has1 = has[1][slots].any()
            if has0 and has1:
                two_f = m.frame_active.all(-1)
                n_bi = int(round(float(self.cfg.bi_env_frac) * self.num_envs))
                for t, n_t in ((1, n_bi), (0, self.num_envs - n_bi)):
                    if n_t <= 0:
                        continue
                    objs = slots[has[t][slots]]
                    fmask = two_f if t == 1 else ~two_f
                    counts = torch.bincount(m.frame_slot[fmask], minlength=nobj).float()[objs]
                    alloc = self.cfg.single_alloc if t == 0 else self.cfg.bi_alloc
                    parts.append((t, n_t, objs, _weights_for(counts, alloc), fmask))

        if not parts:
            fmask = torch.ones(m.total_frames, dtype=torch.bool, device=dev)
            alloc = self.cfg.single_alloc
            counts = (
                torch.bincount(m.obj_slot, minlength=nobj).float()[slots]
                if alloc == "sqrt"
                else torch.bincount(m.frame_slot, minlength=nobj).float()[slots]
            )
            parts.append((None, self.num_envs, slots, _weights_for(counts, alloc), fmask))

        # Apply optional per-source-prefix shares within each clip type
        pool: list[tuple[int | None, int, torch.Tensor, torch.Tensor]] = []
        src_share = self.cfg.src_share or {}
        for t, n_t, objs, w, fmask in parts:
            if not src_share:
                pool.append((t, n_t, objs, w))
                continue
            rest = torch.ones(len(objs), dtype=torch.bool, device=dev)
            groups: list[tuple[torch.Tensor, torch.Tensor, int]] = []
            left = n_t
            f_all = torch.bincount(m.frame_slot[fmask], minlength=nobj).float()[objs].clamp_min(1.0)
            for raw_prefix, frac in src_share.items():
                scope, prefix = _parse_src_share_key(raw_prefix)
                if t is not None and scope is not None and scope != t:
                    continue
                clip_is = torch.tensor([name.startswith(prefix) for name in m.names], dtype=torch.bool, device=dev)
                if t is None and scope is not None:
                    if m.frame_active is not None and m.frame_active.shape[-1] > 1:
                        two_c = m.frame_active[m.clip_start].all(-1)
                        clip_is = clip_is & (two_c if scope == 1 else ~two_c)
                    elif scope == 1:
                        continue
                if not clip_is.any():
                    continue
                f_src = torch.bincount(m.frame_slot[fmask & clip_is[m.clip_id]], minlength=nobj).float()[objs]
                mine = rest & (f_src > 0.5 * f_all)
                if mine.any():
                    k = max(1, int(round(float(frac) * n_t)))
                    if k < left:
                        groups.append((objs[mine], w[mine], k))
                        rest &= ~mine
                        left -= k
            if rest.any() and left > 0:
                groups.append((objs[rest], w[rest], left))
            elif groups and left > 0:
                o0, w0, k0 = groups[0]
                groups[0] = (o0, w0, k0 + left)
            if not groups:
                groups = [(objs, w, n_t)]
            for o, ww, k in groups:
                pool.append((t, k, o, ww))
        return pool

    def sample(self, generator: torch.Generator | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return `(env_slots (N,), env_clip_type (N,) | None)`."""
        dev = self.device
        out_s: list[torch.Tensor] = []
        out_t: list[torch.Tensor] = []
        has_types = any(t is not None for t, _, _, _ in self.pool)

        for t, n_t, objs, w in self.pool:
            if len(objs) == 1:
                s_t = objs.expand(n_t).clone()
            elif not self.use_resample and n_t >= len(objs):
                # Fixed allocation with per-object minimum (clamped to feasible budget)
                min_k = min(max(1, int(self.cfg.min_envs_per_object)), n_t // len(objs))
                k = (w / w.sum() * (n_t - min_k * len(objs))).floor().long() + min_k
                k[w.argmax()] += n_t - int(k.sum())
                s_t = torch.repeat_interleave(objs, k)
            else:
                # Unbiased fractional allocation without replacement (handles len(objs) > n_t cleanly)
                e = w / w.sum() * n_t
                k = e.floor().long()
                rem = n_t - int(k.sum())
                if rem > 0:
                    frac = (e - k).clamp_min(0.0)
                    if float(frac.sum()) <= 0.0:
                        frac = torch.ones_like(e)
                    pick = torch.multinomial(frac, rem, replacement=False, generator=generator)
                    k[pick] += 1
                s_t = torch.repeat_interleave(objs, k)
                s_t = s_t[torch.randperm(len(s_t), device=dev, generator=generator)]
            out_s.append(s_t)
            out_t.append(torch.full((n_t,), -1 if t is None else t, dtype=torch.long, device=dev))

        return torch.cat(out_s), (torch.cat(out_t) if has_types else None)
