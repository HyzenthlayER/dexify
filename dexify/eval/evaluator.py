"""Backend-agnostic policy evaluator computing paper SR_MT, SR@1.0 obj, and SPIDER."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from ..data.motion import MotionDataset
from ..mdp.features import rotation_error
from ..mdp.obs import DexMDP
from ..mdp.rewards import max_step_reward_per_dt
from ..sim.base import SimBackend


@dataclass
class EvalResult:
    num_clips: int
    sr_mt: float
    sr_obj: float
    sr_spider: float
    mean_pos_cm: float
    median_pos_cm: float
    mean_rot_deg: float
    mean_tip_cm: float
    mean_key_cm: float
    mean_return_norm: float
    per_clip_ok: torch.Tensor
    per_clip_ok_mt: torch.Tensor
    per_clip_pos_m: torch.Tensor
    per_clip_rot_deg: torch.Tensor
    per_clip_tip_m: torch.Tensor
    per_clip_key_m: torch.Tensor
    per_clip_return_norm: torch.Tensor | None = None


@torch.no_grad()
def evaluate_policy(
    env: SimBackend,
    mdp: DexMDP,
    motion: MotionDataset,
    policy: torch.nn.Module,
    clips: torch.Tensor,
    hist: int = 10,
    goal_frames: int = 10,
    grace: int = 15,
    pos_thresh: float = 0.03,
    rot_thresh_deg: float = 30.0,
    tip_thresh: float = 0.06,
    key_thresh: float = 0.08,
    record_path: str | Path | None = None,
) -> EvalResult:
    """Evaluate a deterministic policy across `clips` from frame 0 with no early resets.

    Computes:
    - SR@1.0 obj: mean obj pos <= 3 cm & mean obj rot <= 30 deg (after 15-step grace)
    - SR_MT (paper main metric): SR@1.0 obj & worst active hand tip <= 6 cm & keypoint <= 8 cm
    - SPIDER: whole-clip demeaned obj pos <= 10 cm & mean rot <= 0.5 rad (no grace)
    """
    dev = env.device
    N = len(clips)
    assert env.num_envs == N, f"env.num_envs ({env.num_envs}) must match len(clips) ({N})"
    policy.eval()
    env.reset(torch.arange(N, device=dev), motion.clip_start[clips])
    env.refresh()

    last = motion.clip_end[clips] - 1
    n_steps = int((last - motion.clip_start[clips]).max().item())
    obs_hist: torch.Tensor | None = None

    H = mdp.H
    nj = mdp.nj_hand
    hand = mdp.hand
    lv_ids = [
        {lv: torch.tensor([k.body_names.index(b) for b in hand.level_bodies(lv, side)], dtype=torch.long, device=dev) for lv in ("l1", "l2")}
        for k, side in zip(mdp.kins, motion.hands)
    ]
    hand_on = (
        motion.frame_active[motion.clip_start[clips]]
        if motion.frame_active is not None
        else torch.ones(N, H, dtype=torch.bool, device=dev)
    )
    has_mano_levels = all(("mano_l1_p" in motion.hand_ref[h] and "mano_l2_p" in motion.hand_ref[h]) for h in range(H))

    pos_sum = torch.zeros(N, device=dev)
    rot_sum = torch.zeros(N, device=dev)
    tip_sum = torch.zeros(N, H, device=dev)
    key_sum = torch.zeros(N, H, device=dev)
    cnt = torch.zeros(N, device=dev)
    ret = torch.zeros(N, device=dev)
    steps = torch.zeros(N, device=dev)

    # For SPIDER (demean object position error over whole clip, no grace)
    dp_all: list[torch.Tensor] = []
    rot_all: list[torch.Tensor] = []
    val_all: list[torch.Tensor] = []

    rec = {k: [] for k in ("q", "obj_p", "obj_R", "f", "e_p", "e_r")} if record_path else None

    for t in range(n_steps):
        S = env.state()
        o = mdp.obs(S, env.a_prev, env.xi, env.f)
        obs_hist = o.unsqueeze(1).repeat(1, hist, 1) if obs_hist is None else torch.cat((obs_hist[:, 1:], o.unsqueeze(1)), 1)
        a = policy(obs_hist, mdp.goal(S, env.f, goal_frames), mdp.ref_action(env.f), mdp.pi_shape(S, env.f))
        out = env.step(a)
        f = out["f"]
        valid = f < last
        S1 = env.state()
        q1, p1, R1 = S1[0], S1[2], S1[3]
        dp = p1 - motion.obj_p[f]
        e_p = dp.norm(dim=-1).clamp(max=1.0)
        e_r_rad = rotation_error(R1, motion.obj_R[f])
        e_r = e_r_rad.rad2deg()

        dp_all.append(dp)
        rot_all.append(e_r_rad)
        val_all.append(valid)

        if rec is not None:
            for k, v in zip(rec, (q1, p1, R1, f, e_p, e_r)):
                rec[k].append(v.cpu())

        scored = (valid & (t >= grace)).float()
        pos_sum += e_p * scored
        rot_sum += e_r * scored
        for h, kin in enumerate(mdp.kins):
            body_p, _, _, tip_p = kin.forward(q1[:, nj * h : nj * (h + 1)])
            ref = motion.hand_ref[h]
            tip_sum[:, h] += (tip_p - ref["mano_tip_p"][f]).norm(dim=-1).mean(-1) * scored
            if has_mano_levels:
                key = sum((body_p[:, lv_ids[h][lv]] - ref[f"mano_{lv}_p"][f]).norm(dim=-1).mean(-1) for lv in ("l1", "l2")) * 0.5
            else:
                ref_bp, _, _, _ = kin.forward(ref["q"][f])
                key = sum((body_p[:, lv_ids[h][lv]] - ref_bp[:, lv_ids[h][lv]]).norm(dim=-1).mean(-1) for lv in ("l1", "l2")) * 0.5
            key_sum[:, h] += key * scored
        cnt += scored
        ret += out["r"] * valid.float()
        steps += valid.float()

    c1 = cnt.clamp(min=1.0)
    mean_p = pos_sum / c1
    mean_r = rot_sum / c1
    tip_m = torch.where(hand_on, tip_sum / c1.unsqueeze(-1), torch.zeros_like(tip_sum)).amax(-1)
    key_m = torch.where(hand_on, key_sum / c1.unsqueeze(-1), torch.zeros_like(key_sum)).amax(-1)
    ok_obj = (mean_p <= pos_thresh) & (mean_r <= rot_thresh_deg)
    ok_mt = ok_obj & (tip_m <= tip_thresh) & (key_m <= key_thresh)
    ret_norm = ret / (steps.clamp(min=1.0) * max_step_reward_per_dt(mdp.rcfg) * motion.dt)

    # SPIDER metric: whole clip, demeaned object pos <= 10 cm, rot <= 0.5 rad
    dp_t = torch.stack(dp_all, 1)  # (N, T, 3)
    rot_t = torch.stack(rot_all, 1)  # (N, T)
    vm = torch.stack(val_all, 1).float()  # (N, T)
    vc = vm.sum(1, keepdim=True).clamp(min=1.0)
    dp_mean = (dp_t * vm.unsqueeze(-1)).sum(1, keepdim=True) / vc.unsqueeze(-1)
    sp_p = ((dp_t - dp_mean).norm(dim=-1) * vm).sum(1) / vc.squeeze(1)
    sp_r = (rot_t * vm).sum(1) / vc.squeeze(1)
    ok_spider = (sp_p <= 0.10) & (sp_r <= 0.5)

    if rec is not None and record_path is not None:
        out_p = Path(record_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_p,
            **{k: torch.stack(v, 1).numpy() for k, v in rec.items()},
            names=np.array([motion.names[c] for c in clips.tolist()]),
            mean_p=mean_p.cpu().numpy(),
            mean_r=mean_r.cpu().numpy(),
            mean_tip=tip_m.cpu().numpy(),
            mean_key=key_m.cpu().numpy(),
            ok=ok_obj.cpu().numpy(),
            ok_mt=ok_mt.cpu().numpy(),
        )

    return EvalResult(
        num_clips=N,
        sr_mt=float(ok_mt.float().mean().item() * 100.0),
        sr_obj=float(ok_obj.float().mean().item() * 100.0),
        sr_spider=float(ok_spider.float().mean().item() * 100.0),
        mean_pos_cm=float(mean_p.mean().item() * 100.0),
        median_pos_cm=float(mean_p.median().item() * 100.0),
        mean_rot_deg=float(mean_r.mean().item()),
        mean_tip_cm=float(tip_m.mean().item() * 100.0),
        mean_key_cm=float(key_m.mean().item() * 100.0),
        mean_return_norm=float(ret_norm.mean().item()),
        per_clip_ok=ok_obj.cpu(),
        per_clip_ok_mt=ok_mt.cpu(),
        per_clip_pos_m=mean_p.cpu(),
        per_clip_rot_deg=mean_r.cpu(),
        per_clip_tip_m=tip_m.cpu(),
        per_clip_key_m=key_m.cpu(),
        per_clip_return_norm=ret_norm.cpu(),
    )
