"""Engine-agnostic SimBackend protocol, shared tracking logic, and lazy backend dispatch.

Front-end code (algo, eval, mdp, models, scripts) interacts ONLY with this module and never
imports any concrete simulator (IsaacLab, UniLab, CPU MuJoCo, PhysX).
"""

from __future__ import annotations

import argparse
import importlib
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import Any, Protocol

import torch

from ..config import SimConfig
from ..core.rotations import mat_to_quat
from ..data.motion import MotionDataset
from ..mdp.features import xi_dim
from ..mdp.obs import DexMDP
from ..mdp.rewards import max_step_reward_per_dt
from ..registry import REGISTRY

EPISODE_STEPS = 1200  # 20 s @ 60 Hz
CONTACT_FORCE = 1e-3  # N
DISK_RADII = (0.08, 0.15, 0.25, 0.4)
DISK_HEIGHT = 0.01
DISK_FRICTION = 1.0


class SimBackend(Protocol):
    """Runtime simulation backend interface consumed by DynaBPTTTrainer and evaluate_policy."""

    num_envs: int
    device: torch.device
    f: torch.Tensor
    ep_step: torch.Tensor
    a_prev: torch.Tensor
    xi: torch.Tensor
    outcome_fn: Any

    def state(self) -> tuple[torch.Tensor, ...]: ...
    def reset(self, env_ids: torch.Tensor, frames: torch.Tensor | None = None) -> None: ...
    def refresh(self) -> None: ...
    def step(self, action: torch.Tensor) -> dict[str, Any]: ...
    def randomize_physics(self) -> None: ...
    def reassign_objects(self, obj_slot: torch.Tensor, env_clip_type: torch.Tensor | None = None) -> None: ...
    def close(self) -> None: ...


class SimBackendAdapter(Protocol):
    """Lifecycle + factory interface implemented by each registered backend plugin."""

    @classmethod
    def add_cli_args(cls, parser: argparse.ArgumentParser) -> None: ...

    @classmethod
    def launch(
        cls,
        sim_cfg: SimConfig,
        cli_args: Any = None,
        *,
        use_obj_assets: bool = True,
        device: str = "cuda:0",
    ) -> AbstractContextManager[Any]: ...

    @classmethod
    def create(
        cls,
        launch_ctx: Any,
        sim_cfg: SimConfig,
        num_envs: int,
        motion: MotionDataset,
        mdp: DexMDP,
        obj_slot: int | torch.Tensor,
        *,
        use_obj_assets: bool = True,
        gamma: float = 0.99,
        eval_mode: bool = False,
        env_clip_type: torch.Tensor | None = None,
        data_dir: Path | None = None,
    ) -> SimBackend: ...


def step_outcome(mdp: DexMDP, motion: MotionDataset, S1, f, a_used, first, a_prev, a_prev2, ep_step1):
    """Pure-torch step reward, termination, and timeout (compiled when algo.compile=True)."""
    fm = first.unsqueeze(1)
    ap = torch.where(fm, a_used, a_prev)
    ap2 = torch.where(fm, a_used, a_prev2)
    r, terms = mdp.reward(S1, f, a_used, ap, a_prev2=ap2, ep_step=ep_step1, terms=True)
    term = mdp.termination(S1, f, episode_step=ep_step1)
    pcd_check = (ep_step1 % mdp.rcfg.pcd_early_reset_interval) == 0
    pcd = mdp.obj_pcd_match(S1[2], S1[3], f, topk=0, squared=False)
    term = term | (pcd_check & (pcd < mdp.rcfg.pcd_early_reset))
    clip_end = motion.clip_end[motion.clip_id[f]]
    timeout = (f + 1 >= clip_end - 1) | (ep_step1 >= EPISODE_STEPS)
    done = term | timeout
    return r, terms, term, clip_end, timeout, done


class BaseTrackingBackend:
    """Shared pure-torch tracking buffers, action pipeline, bin sampling, and step finalization.

    Concrete physics backends (IsaacLab MJWarp, UniLab MJWarp, CPU MuJoCo, PhysX) inherit this
    class and implement only physics-engine state reading, reset writing, and substepping.
    """

    def _init_tracking_state(
        self,
        sim_cfg: SimConfig,
        num_envs: int,
        motion: MotionDataset,
        mdp: DexMDP,
        obj_slot: int | torch.Tensor,
        *,
        device: str | torch.device,
        gamma: float = 0.99,
        eval_mode: bool = False,
        env_clip_type: torch.Tensor | None = None,
    ) -> None:
        self.cfg = sim_cfg
        self.hand = mdp.hand
        self.motion = motion
        self.mdp = mdp
        self.gamma = gamma
        self.eval_mode = eval_mode
        self.num_envs = num_envs
        self.N = num_envs
        self.device = torch.device(device)
        self.hands = motion.hands
        self.H = len(self.hands)
        self.nj_hand = self.hand.num_joints
        self.nj = self.nj_hand * self.H
        self.outcome_fn = step_outcome

        self.env_slot = torch.as_tensor(obj_slot, dtype=torch.long, device=self.device).expand(num_envs).clone()
        alpha = self.hand.lpf_alpha(sim_cfg.finger.lpf_hz, sim_cfg.wrist.lpf_hz)
        self.lpf_alpha = torch.tensor(alpha * self.H, device=self.device)
        self.a_filt = torch.zeros(num_envs, self.nj, device=self.device)
        self.lpf_pending = torch.ones(num_envs, dtype=torch.bool, device=self.device)
        self.xi = torch.zeros(num_envs, xi_dim(self.hand), device=self.device)
        self.f = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self.ep_step = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self.a_prev = torch.zeros(num_envs, self.nj, device=self.device)
        self.a_prev2 = torch.zeros(num_envs, self.nj, device=self.device)
        self.last_target = torch.zeros(num_envs, self.nj, device=self.device)
        self.start_bin = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self.ep_disc_ret = torch.zeros(num_envs, device=self.device)
        self.ep_ret = torch.zeros(num_envs, device=self.device)
        self.max_step_reward = max_step_reward_per_dt(mdp.rcfg) * motion.dt
        self.G_max = self.max_step_reward / (1.0 - gamma)
        self.bin_G = torch.zeros(motion.num_bins, device=self.device)
        self.bin_w_avg = torch.full((motion.num_bins,), 1.0 / motion.num_bins, device=self.device)
        self.bin_slot = motion.obj_slot[motion.bin_clip]
        self._set_groups(env_clip_type)

    def _set_groups(self, env_clip_type: torch.Tensor | None) -> None:
        if env_clip_type is None:
            self.bin_group, self.env_group = self.bin_slot, self.env_slot
        else:
            assert self.motion.frame_active is not None
            bin_type = self.motion.frame_active[self.motion.bin_start][:, 1].long()
            ect = torch.as_tensor(env_clip_type, dtype=torch.long, device=self.device)
            self.bin_group = 2 * self.bin_slot + bin_type
            self.env_group = 2 * self.env_slot + ect
        self.slots = torch.unique(self.env_group)

    def sample_frames(self, env_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        m = self.motion
        mask = self.bin_group.unsqueeze(0) == self.env_group[env_ids].unsqueeze(1)
        own = self.bin_group.unsqueeze(0) == self.slots.unsqueeze(1)
        soft = torch.softmax((-25.0 * self.bin_G / self.G_max).masked_fill(~own, -torch.inf), 1).sum(0)
        self.bin_w_avg.mul_(0.999).add_(0.001 * soft)
        trained = own.any(0)
        per_slot = lambda x: trained * x / (own * x).sum(1).matmul(own.float()).clamp_min(1e-30)
        uniform = per_slot(torch.ones_like(soft))
        rest = 0.8 * soft + 0.2 * per_slot(self.bin_w_avg)
        u_draw = torch.rand(len(env_ids), device=self.device) < 0.5
        probs = torch.where(u_draw.unsqueeze(1), uniform.unsqueeze(0), rest.unsqueeze(0))
        bins = torch.multinomial(probs * mask, 1).squeeze(1)
        start = m.bin_start[bins]
        bin_end = torch.cat((m.bin_start[1:], torch.tensor([m.total_frames], device=self.device)))[bins]
        end = torch.minimum(bin_end, m.clip_end[m.bin_clip[bins]] - 1)
        f = start + (torch.rand(len(env_ids), device=self.device) * (end - start).clamp_min(1).float()).long()
        return f, bins

    def _reset_tracking_buffers(self, env_ids: torch.Tensor, frames: torch.Tensor, bins: torch.Tensor) -> None:
        self.f[env_ids] = frames
        self.ep_step[env_ids] = 0
        self.a_prev[env_ids] = 0.0
        self.a_prev2[env_ids] = 0.0
        self.lpf_pending[env_ids] = True
        self.start_bin[env_ids] = bins
        self.ep_disc_ret[env_ids] = 0.0
        self.ep_ret[env_ids] = 0.0

    def _apply_action_filter(
        self, a: torch.Tensor, a_prev: torch.Tensor, a_prev2: torch.Tensor, f: torch.Tensor, ep_step: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        a = a.clamp(-1.0, 1.0)
        first = self.lpf_pending.clone()
        self.a_filt = torch.where(first.unsqueeze(1), a, self.a_filt)
        self.lpf_pending.fill_(False)
        self.a_filt = self.lpf_alpha * a + (1.0 - self.lpf_alpha) * self.a_filt
        self.a_filt = self.mdp.wrist_limit(self.a_filt, a_prev, a_prev2, f, ep_step)
        a_used = self.a_filt.clone()
        target = self.mdp.pd_target(a_used, f)
        self.last_target = target
        return a_used, target, first

    def _finalize_step(
        self,
        S: tuple[torch.Tensor, ...],
        S1: tuple[torch.Tensor, ...],
        a_used: torch.Tensor,
        first: torch.Tensor,
        a_prev: torch.Tensor,
        a_prev2: torch.Tensor,
        f: torch.Tensor,
        xi: torch.Tensor,
        ep_step: torch.Tensor,
        contact: torch.Tensor,
    ) -> dict[str, Any]:
        ep_step1 = ep_step + 1
        r, terms, term, clip_end, timeout, done = self.outcome_fn(
            self.mdp, self.motion, S1, f, a_used, first, a_prev, a_prev2, ep_step1
        )
        out: dict[str, Any] = {
            "s": self._flatten(S),
            "a": a_used,
            "a_prev": a_prev,
            "f": f,
            "s1": self._flatten(S1),
            "r": r,
            "term": term,
            "done": done,
            "ep_step": ep_step,
            "xi": xi,
            "terms": terms,
            "contact": contact,
        }
        self.ep_disc_ret += (self.gamma ** ep_step.float()) * r
        self.ep_ret += r
        self.f = torch.minimum(f + 1, clip_end - 1) if self.eval_mode else f + 1
        self.ep_step = ep_step1
        self.a_prev2 = torch.where(first.unsqueeze(1), a_used, a_prev)
        self.a_prev = a_used
        if self.eval_mode:
            return out

        ids = done.nonzero(as_tuple=False).squeeze(-1)
        if len(ids) > 0:
            T = self.ep_step[ids].float()
            boot = torch.where(term[ids], 0.0, (self.gamma**T) * (self.ep_ret[ids] / T) / (1.0 - self.gamma))
            G = self.ep_disc_ret[ids] + boot
            b = self.start_bin[ids]
            self.bin_G.index_put_((b,), 0.8 * self.bin_G[b] + 0.2 * G)
            out["ep_len"] = T
            out["ep_ret_norm"] = self.ep_ret[ids] / (T * self.max_step_reward)
            self.reset(ids)
        return out

    @staticmethod
    def _flatten(S: tuple[torch.Tensor, ...]) -> torch.Tensor:
        q, qd, p, R, v, w = S
        return torch.cat((q, qd, p, mat_to_quat(R), v, w), dim=-1)

    @classmethod
    def add_cli_args(cls, parser: argparse.ArgumentParser) -> None:
        return None

    @classmethod
    def launch(
        cls,
        sim_cfg: SimConfig,
        cli_args: Any = None,
        *,
        use_obj_assets: bool = True,
        device: str = "cuda:0",
    ) -> AbstractContextManager[Any]:
        return nullcontext(None)

    def close(self) -> None:
        return None


_BUILTIN_BACKENDS: dict[str, str] = {
    "mjwarp": "dexify.sim.isaaclab_mjwarp",
    "isaaclab": "dexify.sim.isaaclab_mjwarp",
    "isaaclab_mjwarp": "dexify.sim.isaaclab_mjwarp",
    "unilab": "dexify.sim.unilab_mjwarp",
    "unilab_mjwarp": "dexify.sim.unilab_mjwarp",
}


def get_sim_backend(name: str) -> type[SimBackendAdapter]:
    """Lazily load and return the registered SimBackend adapter class for `name`."""
    key = name.lower().strip()
    if key in _BUILTIN_BACKENDS:
        importlib.import_module(_BUILTIN_BACKENDS[key])
    return REGISTRY.get("sim", key)
