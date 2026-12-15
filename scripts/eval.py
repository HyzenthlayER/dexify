"""Engine-agnostic Dexify evaluation entry point (auto-restores full config from --ckpt)."""

from __future__ import annotations

import argparse

import torch

from dexify.algo import load_checkpoint
from dexify.core.kinematics import HandKinematics
from dexify.data.motion import MotionDataset
from dexify.eval import evaluate_policy
from dexify.mdp.obs import DexMDP
from dexify.models import PointNetPolicy
from dexify.robots import load_hand_spec
from dexify.sim import get_sim_backend


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate a Dexify checkpoint")
    ap.add_argument("--ckpt", required=True, help="Path to checkpoint (.pt)")
    ap.add_argument("--motion", default=None, help="Optional eval manifest or motion.pt (defaults to ckpt config)")
    ap.add_argument("--objects", default="all", help="Object ids spec ('all' or comma-separated)")
    ap.add_argument("--policy", choices=("ema", "raw"), default="ema")
    ap.add_argument("--backend", default=None, help="Sim backend override ('isaaclab' | 'unilab' | registered name)")
    ap.add_argument("--record", default=None, help="Optional .npz rollout output path")
    pre, _ = ap.parse_known_args()

    cfg, ck = load_checkpoint(pre.ckpt, map_location="cpu")
    backend_name = pre.backend or cfg.sim.backend
    backend_cls = get_sim_backend(backend_name)
    backend_cls.add_cli_args(ap)
    cli = ap.parse_args()

    dev = getattr(cli, "device", None) or "cuda:0"
    hand = load_hand_spec(cfg.hand)
    hands = ("right",) if cfg.data.hands == "right" else ("right", "left")
    motion_path = cli.motion or cfg.data.manifest

    kins = [HandKinematics(hand, side=s, device=dev) for s in hands]
    motion = MotionDataset(motion_path, hand, device=dev, hands=hands, sdf_margin=cfg.data.sdf_margin, mano_levels=True)
    mdp = DexMDP(
        hand,
        kins,
        motion,
        obs_cfg=cfg.obs,
        reward_cfg=cfg.rewards,
        wrist_cfg=cfg.sim.wrist,
        wm_geom=cfg.models.world_model.geom,
        wm_links=cfg.models.world_model.links,
        wm_scene=cfg.models.world_model.scene,
        wm_no_assist=cfg.models.world_model.no_assist,
        critic_trim=cfg.models.critic.trim,
        critic_scene=cfg.models.critic.scene,
    )

    f0 = torch.zeros(1, dtype=torch.long, device=dev)
    S0 = (motion.q[f0], motion.qd[f0], motion.obj_p[f0], motion.obj_R[f0], motion.obj_v[f0], motion.obj_w[f0])
    goal_dim = mdp.goal(S0, f0, cfg.obs.goal_frames).shape[-1]
    pi = PointNetPolicy(
        obs_dim=mdp.obs_dim,
        goal_dim=goal_dim,
        shape_dim=mdp.shape_dim,
        num_joints_per_hand=hand.num_joints,
        hands=mdp.H,
        hist=cfg.obs.hist,
        z_dim=cfg.models.policy.z_dim,
        enc_hidden=cfg.models.policy.enc_hidden,
        dec_hidden=cfg.models.policy.dec_hidden,
        share_hands=cfg.models.policy.share_hands,
        pnet_ckpt=False,
    ).to(dev)
    state_dict = ck["pi_raw"] if (cli.policy == "raw" and "pi_raw" in ck) else ck["pi"]
    pi.load_state_dict({k: v.to(dev) for k, v in state_dict.items()})
    pi.eval()

    slots = torch.tensor(motion.object_slots(cli.objects), device=dev)
    clips = torch.nonzero(torch.isin(motion.obj_slot, slots)).flatten()
    with backend_cls.launch(cfg.sim, cli, use_obj_assets=cfg.data.use_obj_assets, device=dev) as launch_ctx:
        env = backend_cls.create(
            launch_ctx,
            cfg.sim,
            len(clips),
            motion,
            mdp,
            obj_slot=motion.obj_slot[clips],
            use_obj_assets=cfg.data.use_obj_assets,
            eval_mode=True,
        )
        try:
            res = evaluate_policy(
                env,
                mdp,
                motion,
                pi,
                clips,
                hist=cfg.obs.hist,
                goal_frames=cfg.obs.goal_frames,
                record_path=cli.record,
            )
            print(
                f"[{backend_name}] it {ck['iteration']} | {res.num_clips} clips | SR_MT {res.sr_mt:.1f}% | "
                f"SR@1.0 obj {res.sr_obj:.1f}% | SPIDER {res.sr_spider:.1f}% | "
                f"pos {res.mean_pos_cm:.2f} cm (med {res.median_pos_cm:.2f}) | rot {res.mean_rot_deg:.1f} deg | "
                f"tip {res.mean_tip_cm:.2f} cm | key {res.mean_key_cm:.2f} cm | ret {res.mean_return_norm:.3f}",
                flush=True,
            )
        finally:
            env.close()


if __name__ == "__main__":
    main()
