"""Standalone end-to-end smoke tests: MotionDataset, DexMDP, WorldModel, Policy, DynaBPTTTrainer & Evaluator."""

from __future__ import annotations

import tempfile
import types
import unittest
from pathlib import Path

import torch

from dexify.algo import DynaBPTTTrainer, load_checkpoint, weight_soup
from dexify.config import DataConfig, load_config
from dexify.core.kinematics import HandKinematics
from dexify.core.rotations import mat_to_quat
from dexify.data.motion import MotionDataset
from dexify.data.sampling import EnvSampler
from dexify.eval import evaluate_policy
from dexify.mdp.features import normalize_xi, xi_dim
from dexify.mdp.obs import DexMDP
from dexify.models import ContactWorldModel, PointNetPolicy, PrivilegedCritic

from tests._synthetic import build_synthetic_workspace


class _MockSimBackend:
    """Lightweight kinematic SimBackend for fast CPU unit/integration testing without Isaac Lab."""

    def __init__(self, num_envs: int, motion: MotionDataset, mdp: DexMDP) -> None:
        self.num_envs = num_envs
        self.device = torch.device("cpu")
        self.motion = motion
        self.mdp = mdp
        self.f = torch.zeros(num_envs, dtype=torch.long)
        self.ep_step = torch.zeros(num_envs, dtype=torch.long)
        self.a_prev = torch.zeros(num_envs, mdp.nj)
        self.xi = torch.zeros(num_envs, xi_dim(mdp.hand))
        self.xi[:, 0] = 0.8
        self.reset(torch.arange(num_envs))

    def state(self):
        m, f = self.motion, self.f
        return (m.q[f].clone(), m.qd[f].clone(), m.obj_p[f].clone(), m.obj_R[f].clone(), m.obj_v[f].clone(), m.obj_w[f].clone())

    def reset(self, env_ids: torch.Tensor, frames: torch.Tensor | None = None) -> None:
        if frames is None:
            frames = torch.randint(0, self.motion.total_frames - 2, (len(env_ids),))
        self.f[env_ids] = frames
        self.ep_step[env_ids] = 0
        self.a_prev[env_ids] = 0.0

    def refresh(self) -> None:
        pass

    def randomize_physics(self) -> None:
        pass

    def reassign_objects(self, obj_slot: torch.Tensor, env_clip_type: torch.Tensor | None = None) -> None:
        self.env_slot = obj_slot.clone()
        self.reassign_count = getattr(self, "reassign_count", 0) + 1

    def step(self, action: torch.Tensor) -> dict:
        S = self.state()
        f = self.f.clone()
        a_prev = self.a_prev.clone()
        ep = self.ep_step.clone()
        last = self.motion.clip_end[self.motion.clip_id[f]] - 1
        f1 = torch.minimum(f + 1, last)
        self.f = f1
        self.ep_step = ep + 1
        self.a_prev = action.clamp(-1.0, 1.0)
        S1 = self.state()
        r = self.mdp.reward(S1, f, self.a_prev, a_prev)
        done = f1 >= last
        flat = lambda st: torch.cat((st[0], st[1], st[2], mat_to_quat(st[3]), st[4], st[5]), -1)
        out = {
            "s": flat(S),
            "s1": flat(S1),
            "a": self.a_prev.clone(),
            "a_prev": a_prev,
            "f": f,
            "r": r,
            "term": torch.zeros_like(done),
            "done": done,
            "ep_step": ep,
            "xi": self.xi.clone(),
        }
        if done.any():
            self.reset(done.nonzero(as_tuple=False).squeeze(-1))
        return out


class TestTrainerAndEvalSmoke(unittest.TestCase):
    def test_dyna_bptt_and_eval_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            spec, data_dir, motion_path = build_synthetic_workspace(root, hand_name="xhand")

            cfg = load_config(
                "configs/train/dexify_v1_xhand.yaml",
                overrides=[
                    "sim.num_envs=4",
                    "algo.compile=false",
                    "algo.amp=fp32",
                    "algo.buffer_steps=32",
                    "algo.warmup_steps=10",
                    "algo.wm_only_iters=1",
                    "algo.wm_window=4",
                    "algo.wm_batches=1",
                    "algo.wm_batch_size=4",
                    "algo.pi_batch_size=4",
                    "algo.horizon=4",
                    "algo.critic_real=4",
                    "algo.critic_real_len=4",
                    "algo.critic_epochs=1",
                    "algo.critic_minibatches=2",
                    "algo.ckpt_every=2",
                    "algo.log_every=1",
                ],
            )
            cfg.models.world_model.hidden = (64, 64)
            cfg.models.policy.enc_hidden = (64,)
            cfg.models.policy.dec_hidden = (64,)
            cfg.models.critic.hidden = (32, 16)

            kins = [HandKinematics(spec, side=s, device="cpu", data_dir=data_dir) for s in ("right", "left")]
            motion = MotionDataset(motion_path, spec, device="cpu", hands=("right", "left"), sdf_margin=0.1, mano_levels=True)
            mdp = DexMDP(spec, kins, motion, cfg.obs, cfg.rewards, cfg.sim.wrist)

            f0 = torch.zeros(1, dtype=torch.long)
            S0 = (motion.q[f0], motion.qd[f0], motion.obj_p[f0], motion.obj_R[f0], motion.obj_v[f0], motion.obj_w[f0])
            xi0 = torch.zeros(1, xi_dim(spec))
            goal_dim = mdp.goal(S0, f0, cfg.obs.goal_frames).shape[-1]
            crit_dim = mdp.critic_features(S0, f0, normalize_xi(xi0, spec)).shape[-1] + goal_dim

            wm = ContactWorldModel(mdp, hidden=cfg.models.world_model.hidden)
            pi = PointNetPolicy(
                obs_dim=mdp.obs_dim,
                goal_dim=goal_dim,
                shape_dim=mdp.shape_dim,
                num_joints_per_hand=spec.num_joints,
                hands=mdp.H,
                hist=cfg.obs.hist,
                enc_hidden=cfg.models.policy.enc_hidden,
                dec_hidden=cfg.models.policy.dec_hidden,
                pnet_ckpt=False,
            )
            critic = PrivilegedCritic(crit_dim, hidden=cfg.models.critic.hidden)
            env = _MockSimBackend(cfg.sim.num_envs, motion, mdp)

            log_dir = root / "logs"
            cfg.data.resample_every = 1
            sampler = EnvSampler(motion, cfg.data, cfg.sim.num_envs, "cpu")
            trainer = DynaBPTTTrainer(cfg, env, motion, mdp, wm, pi, critic, log_dir=log_dir, sampler=sampler)
            trainer.train(iterations=2)

            ckpt_path = log_dir / "ckpt_000002.pt"
            last_path = log_dir / "last.pt"
            self.assertTrue(ckpt_path.exists())
            self.assertTrue(last_path.exists())
            self.assertTrue((log_dir / "train_log.csv").exists())
            self.assertGreaterEqual(getattr(env, "reassign_count", 0), 2)

            cfg_loaded, ck = load_checkpoint(ckpt_path)
            self.assertEqual(ck["iteration"], 2)
            self.assertEqual(cfg_loaded.hand, cfg.hand)

            # Resume into a fresh trainer from last.pt and continue to iter 4
            trainer2 = DynaBPTTTrainer(cfg, env, motion, mdp, wm, pi, critic, log_dir=log_dir, sampler=sampler)
            resumed_it = trainer2.resume(last_path)
            self.assertEqual(resumed_it, 2)
            self.assertEqual(trainer2.sim_steps, trainer.sim_steps)
            trainer2.train(iterations=4)
            self.assertEqual(trainer2.iteration, 4)
            self.assertGreater(trainer2.sim_steps, trainer.sim_steps)

            # Test warm-start init_weights
            trainer3 = DynaBPTTTrainer(cfg, env, motion, mdp, wm, pi, critic, log_dir=root / "logs_ft", sampler=sampler)
            trainer3.init_weights(ckpt_path)
            self.assertEqual(trainer3.iteration, 0)

            soup_sd = weight_soup([ck["pi"], ck["pi_raw"]])
            pi.load_state_dict(soup_sd)

            # Evaluate on both clips (bimanual + right-hand only)
            eval_env = _MockSimBackend(2, motion, mdp)
            res = evaluate_policy(
                eval_env, mdp, motion, pi, torch.tensor([0, 1]), hist=cfg.obs.hist, goal_frames=cfg.obs.goal_frames
            )
            self.assertEqual(res.num_clips, 2)
            self.assertAlmostEqual(res.sr_obj, 100.0)
            self.assertAlmostEqual(res.sr_mt, 100.0)
            self.assertLess(res.mean_tip_cm, 1.0)
            self.assertLess(res.mean_key_cm, 1.0)

            # Tightening tip_thresh below actual error should fail SR_MT while keeping SR@1.0 obj at 100%
            res_strict = evaluate_policy(
                eval_env, mdp, motion, pi, torch.tensor([0, 1]), hist=cfg.obs.hist, goal_frames=cfg.obs.goal_frames, tip_thresh=-1.0
            )
            self.assertAlmostEqual(res_strict.sr_obj, 100.0)
            self.assertAlmostEqual(res_strict.sr_mt, 0.0)

            # Verify _sample_valid_starts never returns a frame within HZ of clip_end - 1
            s_val, _ = trainer2._sample_valid_starts(16)
            clip_ends = motion.clip_end[motion.clip_id[s_val["f"]]] - 1
            self.assertTrue((s_val["f"] + trainer2.HZ < clip_ends).all())

            # Verify noise_blocks are randomly permuted across both halves of num_envs
            cfg_nb = load_config("configs/train/dexify_v1_xhand.yaml", overrides=["sim.num_envs=64", "algo.compile=false", "algo.amp=fp32"])
            self.assertEqual(cfg_nb.sim.finger.effort, "real*4")
            self.assertAlmostEqual(cfg_nb.data.src_share["rk"], 0.5)
            self.assertAlmostEqual(cfg_nb.data.src_share["ZY"], 0.12)
            env64 = _MockSimBackend(64, motion, mdp)
            tr64 = DynaBPTTTrainer(cfg_nb, env64, motion, mdp, wm, pi, critic, log_dir=log_dir)
            low_first_half = (tr64.env_noise_std[:32, 0] <= 0.2).sum().item()
            low_second_half = (tr64.env_noise_std[32:, 0] <= 0.2).sum().item()
            self.assertGreater(low_first_half, 0)
            self.assertGreater(low_second_half, 0)

    def test_self_contained_sdf_baking(self) -> None:
        try:
            import warp  # noqa: F401
        except ImportError:
            self.skipTest("warp-lang not installed")
        from dexify.data.sdf_cache import _bake_object_sdf_grid
        import trimesh

        with tempfile.TemporaryDirectory() as td:
            mesh_p = Path(td) / "visual.obj"
            trimesh.creation.icosphere(subdivisions=2, radius=0.05).export(mesh_p)
            grid = _bake_object_sdf_grid(str(mesh_p), 1.0, 0.20, 32, device="cpu")
            self.assertEqual(tuple(grid.shape), (4, 32, 32, 32))
            # Center of sphere of radius 0.05 should have negative signed distance ~ -0.05
            center_sdf = float(grid[0, 16, 16, 16])
            self.assertLess(center_sdf, -0.03)
            self.assertGreater(center_sdf, -0.06)

    def test_env_sampler_bi_and_src_share(self) -> None:
        n_obj = 6
        clips_per_obj = 2
        frames_per_clip = 10
        n_clips = n_obj * clips_per_obj
        total_f = n_clips * frames_per_clip
        prefixes = ["rk_obj0", "ZY_obj1", "ot_obj2", "rk_obj3", "ZY_obj4", "ot_obj5"]
        names = [f"{prefixes[c // clips_per_obj]}_c{c}" for c in range(n_clips)]
        obj_slot = torch.tensor([c // clips_per_obj for c in range(n_clips)], dtype=torch.long)
        clip_start = torch.arange(0, total_f, frames_per_clip, dtype=torch.long)
        clip_id = torch.arange(n_clips, dtype=torch.long).repeat_interleave(frames_per_clip)
        frame_slot = obj_slot[clip_id]
        frame_active = torch.ones(total_f, 2, dtype=torch.bool)
        frame_active[frame_slot < 3, 1] = False

        mock_motion = types.SimpleNamespace(
            obj_ids=[f"o{i}" for i in range(n_obj)],
            names=names,
            obj_slot=obj_slot,
            clip_start=clip_start,
            clip_id=clip_id,
            frame_slot=frame_slot,
            frame_active=frame_active,
            total_frames=total_f,
            object_slots=lambda spec: list(range(n_obj)),
        )
        dcfg = DataConfig(
            bi_env_frac=0.5,
            single_alloc="sqrt",
            bi_alloc="sqrt",
            src_share={"rk": 0.5, "ZY": 0.25},
            resample_every=1000,
        )
        sampler = EnvSampler(mock_motion, dcfg, num_envs=40, device="cpu")
        slots, ctype = sampler.sample()
        self.assertEqual(slots.shape, (40,))
        self.assertIsNotNone(ctype)
        assert ctype is not None
        self.assertEqual(int((ctype == 1).sum()), 20)
        self.assertEqual(int((ctype == 0).sum()), 20)
        s0 = slots[ctype == 0]
        self.assertEqual(int((s0 == 0).sum()), 10)
        self.assertEqual(int((s0 == 1).sum()), 5)
        self.assertEqual(int((s0 == 2).sum()), 5)
        s1 = slots[ctype == 1]
        self.assertEqual(int((s1 == 3).sum()), 10)
        self.assertEqual(int((s1 == 4).sum()), 5)
        self.assertEqual(int((s1 == 5).sum()), 5)

        sampler_small = EnvSampler(mock_motion, DataConfig(bi_env_frac=None, src_share={}, resample_every=1000), num_envs=4, device="cpu")
        s_small, ct_small = sampler_small.sample()
        self.assertEqual(s_small.shape, (4,))
        self.assertIsNone(ct_small)
        self.assertEqual(len(torch.unique(s_small)), 4)


if __name__ == "__main__":
    unittest.main()
