"""Regression tests for core tracking, buffer, SDF, multi-hand, and physics-validity invariants."""

from __future__ import annotations

import builtins
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
import trimesh

from dexify.algo import DynaBPTTTrainer
from dexify.config import DataConfig, ObsConfig, RewardConfig, SimConfig, WristConfig, load_config
from dexify.core.buffer import ReplayBuffer
from dexify.core.kinematics import HandKinematics
from dexify.core.nn import RunningNorm
from dexify.data.motion import PCD_POINTS, MotionDataset
from dexify.data.sampling import EnvSampler
from dexify.data.sdf_cache import SDF_NC, _bake_object_sdf_grid, query_object_sdf
from dexify.mdp.features import SCENE_DISK_RADII, action_jerk, disk_radius_bucket, normalize_xi, scene_sdf, xi_dim
from dexify.mdp.obs import SHAPE2_DIM, DexMDP
from dexify.models import ContactWorldModel, PointNetPolicy, PrivilegedCritic
from dexify.sim.base import DISK_RADII, BaseTrackingBackend, step_outcome
from dexify.sim.unilab_mjwarp import UniLabMJWarpBackend
from tests._synthetic import build_synthetic_workspace
from tests.test_fast_step import _ToyBackend, _build


class TestCoreInvariants(unittest.TestCase):
    def test_01_terminal_action_preserved_eager_and_fast(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            _, motion, mdp = _build(Path(td))
            env = _ToyBackend(2, motion, mdp)
            env.reset(torch.tensor([0, 1]), torch.tensor([0, 0]))
            a_in = torch.zeros(2, env.nj)
            a_in[0] = 0.75
            a_in[1] = -0.25

            # Force env 0 to terminate via object drop while env 1 continues.
            S = env.state()
            S1 = tuple(x.clone() for x in S)
            S1[2][0, 2] -= 1.0  # obj_p z drop
            a_used = a_in.clone()
            first = torch.tensor([True, True])
            out = env._finalize_step(
                S, S1, a_used, first, env.a_prev.clone(), env.a_prev2.clone(), env.f.clone(), env.xi.clone(), env.ep_step.clone(), None
            )
            self.assertTrue(bool(out["done"][0]) and not bool(out["done"][1]))
            self.assertTrue(torch.allclose(out["a"][0], torch.full((env.nj,), 0.75)))
            self.assertTrue(torch.allclose(out["a"][1], torch.full((env.nj,), -0.25)))
            self.assertEqual(float(env.a_prev[0].abs().max()), 0.0)
            self.assertTrue(torch.allclose(env.a_prev[1], torch.full((env.nj,), -0.25)))

            # Fast path parity: _a_used returned in tr["a"] must preserve executed terminal action too.
            env2 = _ToyBackend(2, motion, mdp)
            env2.reset(torch.tensor([0, 1]), torch.tensor([0, 0]))
            env2._init_fast_step()
            env2.prepare_action(a_in.clone(), env2.state())
            a_exec = env2._a_used.clone()
            # Inject drop on env 0 in state() returned during assess().
            orig_state = env2.state

            def dropped_state():
                st = list(orig_state())
                st[2] = st[2].clone()
                st[2][0, 2] -= 1.0
                return tuple(st)

            env2.state = dropped_state
            tr = env2.assess()
            self.assertTrue(bool(tr["done"][0]) and not bool(tr["done"][1]))
            self.assertTrue(torch.allclose(tr["a"], a_exec))
            self.assertTrue(torch.allclose(tr["a"][0, 6:env2.nj_hand], torch.full((env2.nj_hand - 6,), 0.75)))
            self.assertEqual(float(env2.a_prev[0].abs().max()), 0.0)

    def test_02_disk_radius_bucketing_matches_sdf_and_unilab(self) -> None:
        radii = torch.tensor(DISK_RADII, dtype=torch.float32)
        req = torch.tensor([0.08, 0.15, 0.25, 0.40], dtype=torch.float32)
        buckets = disk_radius_bucket(req, radii)
        self.assertEqual(buckets.tolist(), [0, 1, 2, 3])
        self.assertEqual([round(float(radii[b]), 2) for b in buckets], [0.08, 0.15, 0.25, 0.40])

        # Verify UniLabMJWarpBackend._compute_disk_poses selects the exact matching bucket body.
        stub = object.__new__(UniLabMJWarpBackend)
        stub.device = torch.device("cpu")
        stub._disk_radii = radii
        stub._disk_bucket = torch.arange(len(DISK_RADII), dtype=torch.long)
        stub._disk_body_names = [f"disk_{i}" for i in range(len(DISK_RADII))]
        stub._disk_park = torch.tensor([0.0, 0.0, -10.0, 1.0, 0.0, 0.0, 0.0])
        disks = torch.zeros(4, 1, 4)
        disks[:, 0, 2] = 0.5
        disks[:, 0, 3] = req
        stub.motion = SimpleNamespace(support_disks=disks)
        poses = stub._compute_disk_poses(torch.arange(4))
        chosen_body = [int((poses[i, :, 2] > -5.0).nonzero().item()) for i in range(4)]
        self.assertEqual(chosen_body, [0, 1, 2, 3])

        # Verify scene_sdf agrees: point 11 cm from axis of 8 cm disk at mid-height has SDF +0.030 m.
        pt = torch.tensor([[[0.11, 0.0, 0.495]]])
        disk8 = torch.tensor([[[0.0, 0.0, 0.50, 0.08]]])
        self.assertAlmostEqual(float(scene_sdf(pt, disk8)[0, 0, 0]), 0.030, places=4)
        self.assertEqual(SCENE_DISK_RADII, DISK_RADII)

    def test_03_physics_validity_isolates_norms_buffer_and_outcome(self) -> None:
        # RunningNorm ignores invalid rows (finite outlier, Inf, NaN) and preserves count.
        rn = RunningNorm(4)
        x = torch.tensor([[1.0, 2.0, 3.0, 4.0], [1e9, float("nan"), float("inf"), -1e9]])
        w = torch.tensor([[1.0], [0.0]])
        rn.update(x, w)
        self.assertTrue(torch.allclose(rn.mean, torch.tensor([1.0, 2.0, 3.0, 4.0])))
        self.assertTrue(torch.allclose(rn.var, torch.zeros(4)))
        self.assertEqual(float(rn.count), 1.0)

        # All-invalid batch must leave stats and count untouched without NaN.
        rn.update(torch.full((3, 4), float("nan")), torch.zeros(3, 1))
        self.assertTrue(torch.allclose(rn.mean, torch.tensor([1.0, 2.0, 3.0, 4.0])))
        self.assertEqual(float(rn.count), 1.0)

        # Weighted RunningNorm.update must also capture cleanly into a CUDA graph (no H2D copy).
        if torch.cuda.is_available():
            dev = torch.device("cuda")
            rn_gpu = RunningNorm(4).to(dev)
            x_gpu = torch.tensor([[1.0, 2.0, 3.0, 4.0], [1e9, float("nan"), 0.0, -1e9]], device=dev)
            w_gpu = torch.tensor([[1.0], [0.0]], device=dev)
            g = torch.cuda.CUDAGraph()
            s = torch.cuda.Stream(device=dev)
            s.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(s):
                rn_gpu.update(x_gpu, w_gpu)
            with torch.cuda.graph(g, stream=s):
                rn_gpu.update(x_gpu, w_gpu)
            g.replay()
            torch.cuda.synchronize()
            self.assertEqual(float(rn_gpu.count.cpu()), 2.0)
            self.assertTrue(torch.allclose(rn_gpu.mean.cpu(), torch.tensor([1.0, 2.0, 3.0, 4.0])))

        # step_outcome distinguishes normal velocity termination (valid=True) from numerical blowup (valid=False).
        with tempfile.TemporaryDirectory() as td:
            _, motion, mdp = _build(Path(td))
            env = _ToyBackend(3, motion, mdp)
            env.reset(torch.tensor([0, 1, 2]), torch.tensor([0, 0, 0]))
            S1 = list(env.state())
            S1[1] = S1[1].clone()
            S1[1][1, 0] = 300.0   # > max_joint_vel (200) -> task term, still numerically valid
            S1[1][2, 0] = 1e7     # > physics_max_vel (1e4) -> numerical blowup
            r, _, term, _, _, done, valid = step_outcome(
                mdp, motion, tuple(S1), env.f, torch.zeros(3, env.nj), torch.ones(3, dtype=torch.bool),
                env.a_prev, env.a_prev2, torch.ones(3, dtype=torch.long), max_vel=1e4
            )
            self.assertEqual(valid.tolist(), [True, True, False])
            self.assertEqual(term.tolist(), [False, True, False])
            self.assertEqual(done.tolist(), [False, True, True])
            self.assertEqual(float(r[2]), 0.0)

        # ReplayBuffer propagates valid into windows mask, recent_windows, and starts.
        buf = ReplayBuffer(capacity=8, num_envs=2, state_dim=3, action_dim=2, xi_dim=1, device="cpu")
        for t in range(4):
            tr = {k: torch.zeros(buf.d[k].shape[1:], dtype=buf.d[k].dtype) for k in buf.fields}
            tr["done"] = torch.tensor([t == 2, False])
            tr["valid"] = torch.tensor([t != 2, True])
            buf.add(tr)
        win = buf.windows(200, 4)
        self.assertTrue(bool((win["mask"][~win["valid"]] == 0.0).all()))
        rw = buf.recent_windows(100, 4, 4)
        self.assertIn("valid", rw)
        s, h = buf.starts(100, 2)
        self.assertIn("valid", s)
        self.assertIn("valid", h)

    def test_04_query_object_sdf_nan_safe(self) -> None:
        fine_n = 8  # 2x2x2
        coarse_n = SDF_NC**3
        sdf_flat = torch.zeros(4, fine_n + coarse_n)
        sdf_lo = torch.tensor([[0, 0, 0]], dtype=torch.long)
        sdf_dim = torch.tensor([[2, 2, 2]], dtype=torch.long)
        sdf_off = torch.tensor([0], dtype=torch.long)
        sdf_coff = torch.tensor([fine_n], dtype=torch.long)
        obj_p = torch.zeros(1, 3)
        obj_R = torch.eye(3).unsqueeze(0)
        slot = torch.tensor([0], dtype=torch.long)

        pts = torch.tensor([[[0.0, 0.0, 0.0], [0.0, 0.0, float("nan")]]])
        out = query_object_sdf(pts, obj_p, obj_R, slot, sdf_flat, sdf_lo, sdf_dim, sdf_off, sdf_coff, channels=1)
        self.assertEqual(float(out[0, 0]), 0.0)
        self.assertTrue(bool(torch.isnan(out[0, 1])))

        if torch.cuda.is_available():
            dev = torch.device("cuda")
            out_gpu = query_object_sdf(
                pts.to(dev), obj_p.to(dev), obj_R.to(dev), slot.to(dev),
                sdf_flat.to(dev), sdf_lo.to(dev), sdf_dim.to(dev), sdf_off.to(dev), sdf_coff.to(dev), channels=4
            )
            torch.cuda.synchronize()
            self.assertTrue(torch.allclose(out_gpu[0, 0].cpu(), torch.zeros(4)))
            self.assertTrue(bool(torch.isnan(out_gpu[0, 1]).all()))

    def test_05_sdf_dependency_declared_and_helpful_error(self) -> None:
        pyproject = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
        sdf_deps = pyproject["project"]["optional-dependencies"]["sdf"]
        self.assertTrue(any(d.startswith("fast-simplification") for d in sdf_deps), sdf_deps)

        with tempfile.TemporaryDirectory() as td:
            mesh_path = Path(td) / "hi.obj"
            trimesh.creation.icosphere(subdivisions=5).export(mesh_path)  # 20,480 faces
            real_import = builtins.__import__

            def block_fast_simp(name, *args, **kwargs):
                if name == "fast_simplification" or name.startswith("fast_simplification."):
                    raise ModuleNotFoundError("No module named 'fast_simplification'", name="fast_simplification")
                return real_import(name, *args, **kwargs)

            saved = {k: sys.modules.pop(k) for k in list(sys.modules) if k == "fast_simplification" or k.startswith("fast_simplification.")}
            try:
                with mock.patch("builtins.__import__", side_effect=block_fast_simp):
                    with self.assertRaises(ModuleNotFoundError) as ctx:
                        _bake_object_sdf_grid(str(mesh_path), 1.0, 0.3, 8, device="cpu")
                self.assertIn("fast-simplification", str(ctx.exception))
            finally:
                sys.modules.update(saved)

    def test_06_left_only_symmetric_pool_termination_and_critic(self) -> None:
        # 1) Sampler & BaseTrackingBackend classify only [True, True] as bimanual.
        mock_motion = SimpleNamespace(
            obj_ids=["o_right", "o_left", "o_bi"],
            names=["c_right", "c_left", "c_bi"],
            clip_start=torch.tensor([0, 10, 20]),
            clip_end=torch.tensor([10, 20, 30]),
            clip_id=torch.repeat_interleave(torch.arange(3), 10),
            obj_slot=torch.tensor([0, 1, 2]),
            frame_slot=torch.repeat_interleave(torch.arange(3), 10),
            frame_active=torch.cat(
                [
                    torch.tensor([[True, False]]).expand(10, 2),
                    torch.tensor([[False, True]]).expand(10, 2),
                    torch.tensor([[True, True]]).expand(10, 2),
                ],
                0,
            ),
            total_frames=30,
            object_slots=lambda spec: [0, 1, 2],
        )
        sampler = EnvSampler(mock_motion, DataConfig(bi_env_frac=0.5, resample_every=1000), num_envs=20, device="cpu")
        bi_slots = sorted({int(x) for t, _, objs, _ in sampler.pool if t == 1 for x in objs.tolist()})
        single_slots = sorted({int(x) for t, _, objs, _ in sampler.pool if t == 0 for x in objs.tolist()})
        self.assertEqual(bi_slots, [2])
        self.assertEqual(single_slots, [0, 1])

        # 2) Symmetric termination & Critic shared point cloud block on left-only vs right-only clips.
        with tempfile.TemporaryDirectory() as td:
            spec, data_dir, motion_path = build_synthetic_workspace(Path(td))
            cfg = load_config("configs/train/dexify_v1_xhand.yaml")
            kins = [HandKinematics(spec, side=s, device="cpu", data_dir=data_dir) for s in ("right", "left")]
            motion = MotionDataset(motion_path, spec, device="cpu", hands=("right", "left"), sdf_margin=0.1)
            # Mark clip 0 right-only, clip 1 left-only.
            act = torch.zeros(motion.total_frames, 2, dtype=torch.bool)
            act[motion.clip_start[0] : motion.clip_end[0]] = torch.tensor([True, False])
            act[motion.clip_start[1] : motion.clip_end[1]] = torch.tensor([False, True])
            motion.frame_active = act
            mdp = DexMDP(spec, kins, motion, cfg.obs, cfg.rewards, cfg.sim.wrist, critic_trim=True)

            # Check BaseTrackingBackend._set_groups classifies both right-only and left-only as single-hand (0).
            env = _ToyBackend(2, motion, mdp)
            env._set_groups(torch.tensor([0, 0]))
            bin_types = (env.bin_group - 2 * env.bin_slot).tolist()
            self.assertEqual(bin_types, [0, 0])

            f = torch.tensor([int(motion.clip_start[0]), int(motion.clip_start[1])])  # [right-only, left-only]
            S = (
                motion.q[f].clone(),
                motion.qd[f].clone(),
                motion.obj_p[f].clone(),
                motion.obj_R[f].clone(),
                motion.obj_v[f].clone(),
                motion.obj_w[f].clone(),
            )
            # Local failure on IDLE hand only: hand 1 fails for right-only, hand 0 fails for left-only.
            S_idle_fail = list(S)
            S_idle_fail[1] = S[1].clone()
            S_idle_fail[1][0, mdp.nj_hand] = 500.0  # idle left hand on right-only clip
            S_idle_fail[1][1, 0] = 500.0            # idle right hand on left-only clip
            self.assertEqual(mdp.termination(tuple(S_idle_fail), f, episode_step=torch.tensor([20, 20])).tolist(), [False, False])

            # Global object drop terminates both right-only and left-only clips.
            S_drop = list(S)
            S_drop[2] = S[2].clone()
            S_drop[2][:, 2] -= 1.0
            self.assertEqual(mdp.termination(tuple(S_drop), f, episode_step=torch.tensor([20, 20])).tolist(), [True, True])

            # Critic shared 768-dim point cloud block preserved for left-only clips when critic_trim & idle_mask_critic.
            xi_n = torch.zeros(2, 1 + mdp.nj_hand + 3)
            pcd_dim = 2 * PCD_POINTS * 3
            with mock.patch.object(
                mdp.hands[0], "critic_features",
                side_effect=lambda *a, **kw: torch.cat((torch.zeros(2, 10), torch.ones(2, pcd_dim), torch.zeros(2, SHAPE2_DIM - pcd_dim)), -1),
            ), mock.patch.object(
                mdp.hands[1], "critic_features",
                side_effect=lambda *a, **kw: torch.cat((torch.zeros(2, 10), torch.full((2, pcd_dim), 2.0), torch.zeros(2, SHAPE2_DIM - pcd_dim)), -1),
            ):
                cf = mdp.critic_features(S, f, xi_n)
            # Hand 0 slot has the shared 768-dim block at [10 : 10 + 768]: 1.0 for right-only, 2.0 for left-only.
            self.assertEqual(int((cf[0, 10 : 10 + pcd_dim] != 0).sum()), pcd_dim)
            self.assertEqual(int((cf[1, 10 : 10 + pcd_dim] != 0).sum()), pcd_dim)
            self.assertTrue(torch.allclose(cf[0, 10 : 10 + pcd_dim], torch.ones(pcd_dim)))
            self.assertTrue(torch.allclose(cf[1, 10 : 10 + pcd_dim], torch.full((pcd_dim,), 2.0)))

    def test_07_align_bins_61_frame_clip_never_samples_last_frame(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            _, motion, mdp = _build(Path(td))
            # Re-slice into a single 61-frame clip (indices 0..60; valid transition starts 0..59).
            n = 61
            motion.num_clips = 1
            motion.total_frames = n
            motion.names = ["clip61"]
            motion.clip_start = torch.tensor([0])
            motion.clip_end = torch.tensor([n])
            motion.clip_id = torch.zeros(n, dtype=torch.long)
            motion.obj_slot = torch.tensor([0])
            motion.frame_slot = torch.zeros(n, dtype=torch.long)
            motion.align_bins(60)
            self.assertEqual(motion.bin_start.tolist(), [0])
            self.assertEqual(len(motion.frame_bin), n)
            self.assertEqual(int(motion.frame_bin[-1]), 0)

            env = _ToyBackend(2048, motion, mdp)
            f_eager, _ = env.sample_frames(torch.arange(2048))
            self.assertTrue(bool((f_eager < n - 1).all()))
            env._init_fast_step()
            f_fast, _ = env._sample_frames_all(torch.zeros((), dtype=torch.bool))
            self.assertTrue(bool((f_fast < n - 1).all()))

            # Reject clips shorter than 2 frames.
            motion.clip_end = torch.tensor([1])
            with self.assertRaises(ValueError):
                motion.align_bins(60)

    def test_08_mark_truncated_last_and_recent_windows_bounds(self) -> None:
        buf = ReplayBuffer(capacity=1000, num_envs=2, state_dim=2, action_dim=1, xi_dim=1, device="cpu")
        for t in range(1000):
            tr = {k: torch.full(buf.d[k].shape[1:], float(t)).to(buf.d[k].dtype) for k in buf.fields}
            tr["done"] = torch.tensor([t == 999, False])
            buf.add(tr)
        buf.mark_truncated_last()
        last = (buf.ptr - 1) % buf.T
        self.assertEqual(buf.d["done"][last].tolist(), [True, True])
        self.assertEqual(buf.trunc[last].tolist(), [False, True])
        bootstrap = ~(buf.d["done"][last] & ~buf.trunc[last])
        self.assertEqual(bootstrap.tolist(), [False, True])

        rw = buf.recent_windows(8192, 16, 200)
        starts = rw["f"][:, 0].long()
        self.assertEqual(int(starts.min()), 800)
        self.assertEqual(int(starts.max()), 984)

    def test_09_second_step_and_wrapped_buffer_action_history_zero_jerk(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            spec, data_dir, motion_path = build_synthetic_workspace(Path(td))
            cfg = load_config("configs/train/dexify_v1_xhand.yaml")
            cfg.sim.wrist.limit = None  # disable wrist limiter so constant command 0.4 passes through unchanged
            kins = [HandKinematics(spec, side=s, device="cpu", data_dir=data_dir) for s in ("right", "left")]
            motion = MotionDataset(motion_path, spec, device="cpu", hands=("right", "left"), sdf_margin=0.1)
            mdp = DexMDP(spec, kins, motion, cfg.obs, cfg.rewards, cfg.sim.wrist)
            env = _ToyBackend(1, motion, mdp)
            env.reset(torch.tensor([0]), torch.tensor([0]))
            buf = ReplayBuffer(capacity=4, num_envs=1, state_dim=2 * env.nj + 13, action_dim=env.nj, xi_dim=env.xi.shape[-1], device="cpu")
            # Constant action 0.4 through step 0 and step 1.
            a_const = torch.full((1, env.nj), 0.4)
            tr0 = env.step(a_const)
            buf.add(tr0)
            tr1 = env.step(a_const)
            buf.add(tr1)
            # Row 1 (ep_step == 1) carries exact a_prev == a_prev2 == tr0["a"] == 0.4 -> jerk == 0.0.
            self.assertEqual(int(buf.d["ep_step"][1, 0]), 1)
            self.assertTrue(torch.allclose(buf.d["a_prev"][1, 0], buf.d["a_prev2"][1, 0]))
            jk = action_jerk(tr1["a"], buf.d["a_prev"][1], buf.d["a_prev2"][1], mdp.H)
            self.assertAlmostEqual(float(jk.item()), 0.0, places=6)
            self.assertAlmostEqual(float(tr1["terms"]["action_jerk"].item()), 0.0, places=6)

            # Wrapped ring buffer: push 4 more varying actions so row age=0 is ep_step=2 with distinct a_prev / a_prev2.
            for val in (0.1, 0.2, 0.5, 0.9):
                buf.add(env.step(torch.full((1, env.nj), val)))
            age0_row = (buf.ptr - buf.size) % buf.T
            self.assertEqual(int(buf.d["ep_step"][age0_row, 0]), 2)
            # Even at the oldest ring row (age=0), a_prev2 is stored explicitly and equals step 0's action.
            self.assertTrue(torch.allclose(buf.d["a_prev2"][age0_row, 0], tr0["a"][0]))

    def test_10_scoped_src_share_respects_hand_type_pool(self) -> None:
        mock_motion = SimpleNamespace(
            obj_ids=["o0", "o1", "o2", "o3"],
            names=["rk_single", "other_single", "rk_bi", "other_bi"],
            clip_start=torch.tensor([0, 10, 20, 30]),
            clip_end=torch.tensor([10, 20, 30, 40]),
            clip_id=torch.repeat_interleave(torch.arange(4), 10),
            obj_slot=torch.tensor([0, 1, 2, 3]),
            frame_slot=torch.repeat_interleave(torch.arange(4), 10),
            frame_active=torch.cat(
                [
                    torch.tensor([[True, False]]).expand(20, 2),
                    torch.tensor([[True, True]]).expand(20, 2),
                ],
                0,
            ),
            total_frames=40,
            object_slots=lambda spec: [0, 1, 2, 3],
        )
        # Unscoped keeps backward-compatible behavior across both pools.
        s_unscoped = EnvSampler(
            mock_motion, DataConfig(bi_env_frac=0.5, src_share={"rk": 0.5}, resample_every=1000), num_envs=200, device="cpu"
        )
        single_rk = [n for t, n, objs, _ in s_unscoped.pool if t == 0 and objs.tolist() == [0]]
        bi_rk = [n for t, n, objs, _ in s_unscoped.pool if t == 1 and objs.tolist() == [2]]
        self.assertEqual(single_rk, [50])
        self.assertEqual(bi_rk, [50])

        # Scoped "bi:rk" reserves 50 only in bimanual pool, leaving single-hand pool unsplit.
        s_scoped = EnvSampler(
            mock_motion, DataConfig(bi_env_frac=0.5, src_share={"bi:rk": 0.5}, resample_every=1000), num_envs=200, device="cpu"
        )
        single_groups = [(n, objs.tolist()) for t, n, objs, _ in s_scoped.pool if t == 0]
        bi_rk_scoped = [n for t, n, objs, _ in s_scoped.pool if t == 1 and objs.tolist() == [2]]
        self.assertEqual(single_groups, [(100, [0, 1])])
        self.assertEqual(bi_rk_scoped, [50])

    def test_11_imagination_starts_scarce_and_zero_valid_no_oob(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            spec, data_dir, motion_path = build_synthetic_workspace(Path(td))
            cfg = load_config(
                "configs/train/dexify_v1_xhand.yaml",
                overrides=[
                    "sim.num_envs=2",
                    "algo.compile=false",
                    "algo.amp=fp32",
                    "algo.cuda_graphs=false",
                    "algo.buffer_steps=16",
                    "algo.horizon=24",
                    "algo.pi_batch_size=8",
                    "algo.critic_real=0",
                    "obs.hist=4",
                    "models.world_model.hidden=[32]",
                    "models.policy.enc_hidden=[32]",
                    "models.policy.dec_hidden=[32]",
                    "models.critic.hidden=[32]",
                ],
            )
            cfg.models.world_model.hidden = (32,)
            cfg.models.policy.enc_hidden = (32,)
            cfg.models.policy.dec_hidden = (32,)
            cfg.models.critic.hidden = (32,)
            kins = [HandKinematics(spec, side=s, device="cpu", data_dir=data_dir) for s in ("right", "left")]
            motion = MotionDataset(motion_path, spec, device="cpu", hands=("right", "left"), sdf_margin=0.1)
            mdp = DexMDP(spec, kins, motion, cfg.obs, cfg.rewards, cfg.sim.wrist)
            env = _ToyBackend(2, motion, mdp)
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
            trainer = DynaBPTTTrainer(cfg, env, motion, mdp, wm, pi, critic, log_dir=Path(td) / "logs")

            # Case 1: Zero valid starts (all buffer rows sit at the final frame of the last clip or carry NaN/invalid).
            last_frame = motion.total_frames - 1
            for _ in range(6):
                tr = {k: torch.zeros(trainer.buf.d[k].shape[1:], dtype=trainer.buf.d[k].dtype) for k in trainer.buf.fields}
                tr["f"] = torch.full((2,), last_frame, dtype=torch.long)
                tr["s"][0] = float("nan")
                tr["valid"] = torch.tensor([False, True])
                trainer.buf.add(tr)

            for sampler_fn in (trainer._sample_valid_starts, trainer._valid_starts):
                s, h = sampler_fn(8)
                self.assertFalse(bool(s["start_ok"].any()))
                count_before = float(trainer.critic.norm.count)
                gn, imag_ret, Xf, Yf, Wf = trainer._policy_core(s, h, lambda d: torch.cumprod(d, 0), set_to_none=True)
                self.assertEqual(float(gn), 0.0)
                self.assertEqual(float(imag_ret), 0.0)
                self.assertEqual(float(Wf.sum()), 0.0)
                self.assertEqual(float(trainer.critic.norm.count), count_before)
                self.assertTrue(bool(torch.isfinite(Xf).all() and torch.isfinite(Yf).all()))

            # Case 2: Scarce valid starts (only 1 valid row with clip_len > HZ; all other rows invalid/near-end).
            trainer.HZ = 4
            tr_ok = {k: torch.zeros(trainer.buf.d[k].shape[1:], dtype=trainer.buf.d[k].dtype) for k in trainer.buf.fields}
            tr_ok["f"] = torch.tensor([0, last_frame], dtype=torch.long)
            tr_ok["ep_step"] = torch.tensor([0, 0], dtype=torch.long)
            tr_ok["valid"] = torch.tensor([True, False])
            trainer.buf.add(tr_ok)

            for sampler_fn in (trainer._sample_valid_starts, trainer._valid_starts):
                s, h = sampler_fn(8)
                self.assertTrue(bool(s["start_ok"].all()))
                self.assertTrue(bool((s["f"] == 0).all()))
                self.assertTrue(bool(s["valid"].all()))


if __name__ == "__main__":
    unittest.main()
