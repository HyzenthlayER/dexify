"""Isaac Lab 3 + Newton / MuJoCo-Warp simulation backend adapter (HandSpec-aware).

All IsaacLab / Newton / Warp imports are confined to this module so the rest of `dexify`
runs seamlessly in UniLab, CPU MuJoCo, or pure PyTorch environments.
"""

from __future__ import annotations

import argparse
import functools
import math
import re
import types
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import torch

from ..config import SimConfig
from ..core.rotations import mat_to_quat, quat_to_mat
from ..data.inertial import object_inertial
from ..data.manifest import ensure_assets
from ..data.motion import MotionDataset
from ..mdp.obs import DexMDP
from ..registry import REGISTRY
from ..robots.spec import HandSpec
from .base import CONTACT_FORCE, DISK_FRICTION, DISK_HEIGHT, DISK_RADII, BaseTrackingBackend, step_outcome

DISK_PARK = (0.0, 2.0, 0.5)
PARK_OFFSET = (50.0, 0.0, 0.0)
ACTIVE_RE = r"/Object/a(\d+)_collision(/|$)"
ASSET_NAME = "dexasset_s{}_p{}"

_ASSETS: dict[str, Any] = {"parts": None, "scratch": None}
_HULL_FIELDS = (
    "mesh_graphadr", "mesh_graph", "mesh_polynum", "mesh_polyadr", "mesh_polynormal",
    "mesh_polyvertadr", "mesh_polyvertnum", "mesh_polyvert", "mesh_polymapadr", "mesh_polymapnum", "mesh_polymap",
)
_HULL_SIZES = {
    "mesh_graph": "nmeshgraph", "mesh_polynormal": "nmeshpoly",
    "mesh_polyvert": "nmeshpolyvert", "mesh_polymap": "nmeshpolymap",
}


def disk_park(k: int, j: int) -> tuple[float, float, float]:
    return (DISK_PARK[0] + 0.6 * j, DISK_PARK[1] + 0.6 * k, DISK_PARK[2])


def union_usd(motion: MotionDataset, assets: bool = True) -> str:
    if motion.manifest_assets is not None:
        assert assets, "Manifest datasets require use_obj_assets=True"
        return f"{ensure_assets(motion)}/object_body_assets.usda"
    return f"{motion.root}/object_union/object_body{'_assets' if assets else ''}.usda"


def assets_path(motion: MotionDataset) -> str:
    if motion.manifest_assets is not None:
        return f"{ensure_assets(motion)}/assets.pt"
    return f"{motion.root}/object_union/assets.pt"


def hand_articulation_cfg(hand: HandSpec, side: str = "right", data_dir: Path | None = None) -> Any:
    """Build Isaac Lab ArticulationCfg for a HandSpec (handles mimic followers with zero drive)."""
    import isaaclab.sim as sim_utils
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import ArticulationCfg

    m = mujoco.MjModel.from_xml_path(str(hand.env_xml_path(side, data_dir)))
    kp, kv = hand.pd_gains(side, data_dir)
    acts = {}
    for j, name in enumerate(hand.joint_names(side)):
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
        aid = [a for a in range(m.nu) if m.actuator_trnid[a, 0] == jid][0]
        dof = m.jnt_dofadr[jid]
        is_follower = j in hand.mimic
        acts[name] = ImplicitActuatorCfg(
            joint_names_expr=[name],
            stiffness=0.0 if is_follower else kp[j],
            damping=0.0 if is_follower else kv[j],
            effort_limit_sim=float(m.actuator_forcerange[aid, 1]),
            armature=float(m.dof_armature[dof]),
            friction=float(m.dof_frictionloss[dof]),
        )
    return ArticulationCfg(
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(hand.env_usd_path(side, data_dir)),
            variants={"Physics": "mujoco"},
            activate_contact_sensors=False,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False, linear_damping=0.0, angular_damping=0.0
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(enabled_self_collisions=True),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.0), joint_pos={".*": 0.0}, joint_vel={".*": 0.0}
        ),
        soft_joint_pos_limit_factor=1.0,
        actuators=acts,
    )


def _asset_spec_cls(mj):
    class _AssetSpec(mj.MjSpec):
        def compile(self):
            parts = _ASSETS["parts"]
            if parts is None:
                return super().compile()
            for p in parts:
                self.add_mesh(
                    name=ASSET_NAME.format(p["slot"], p["part"]),
                    uservert=p["vert"],
                    userface=p["face"],
                    maxhullvert=p["maxhullvert"],
                    inertia=mj.mjtMeshInertia(p["inertia"]),
                )
            scratch = self.copy()
            holder = scratch.worldbody.add_body(name="dexasset_holder", pos=[0.0, 0.0, -100.0])
            for p in parts:
                name = ASSET_NAME.format(p["slot"], p["part"])
                holder.add_geom(name=name, type=mj.mjtGeom.mjGEOM_MESH, meshname=name, contype=1, conaffinity=1)
            _ASSETS["scratch"] = scratch.compile()
            return super().compile()

    return _AssetSpec


def _patch_asset_hulls(solver) -> None:
    import warp as wp

    full, mjm, mjw = _ASSETS["scratch"], solver.mj_model, solver.mjw_model
    assert full is not None and full.nmesh == mjm.nmesh, "obj_assets scratch compile mismatch"
    dev = mjw.mesh_vert.device
    for f in _HULL_FIELDS:
        old = getattr(mjw, f)
        a = getattr(full, f)
        setattr(mjw, f, wp.array(a.reshape(-1, 3) if old.dtype == wp.vec3 else a.reshape(-1), dtype=old.dtype, device=dev))
        if f in _HULL_SIZES:
            setattr(mjw, _HULL_SIZES[f], int(getattr(full, _HULL_SIZES[f])))
    parts = _ASSETS["parts"]
    gid = np.array([full.geom(ASSET_NAME.format(p["slot"], p["part"])).id for p in parts])
    solver._dex_assets = {
        "slot": np.array([p["slot"] for p in parts]),
        "part": np.array([p["part"] for p in parts]),
        "mesh": full.geom_dataid[gid].copy(),
        "aabb": full.geom_aabb[gid].reshape(-1, 2, 3).copy(),
        "rbound": full.geom_rbound[gid].copy(),
    }


def _install_solver_hook(condim: int, obj_assets: bool, quiet_iterations: bool) -> None:
    import warp as wp
    from isaaclab_newton.physics.mjwarp_manager import NewtonMJWarpManager
    from newton._src.solvers.mujoco import solver_mujoco as smj

    orig = getattr(NewtonMJWarpManager, "_dex_orig_create_solver", None) or NewtonMJWarpManager.__dict__["_create_solver"].__func__
    NewtonMJWarpManager._dex_orig_create_solver = orig
    if obj_assets:
        smj._MJW_BATCHED_MODEL_FIELDS = smj._MJW_BATCHED_MODEL_FIELDS + tuple(
            f for f in ("geom_dataid", "geom_aabb") if f not in smj._MJW_BATCHED_MODEL_FIELDS
        )

    def _create_solver(cls, model, solver_cfg, deterministic_mode=wp.DeterministicMode.NOT_GUARANTEED):
        if condim != 3:
            if getattr(model, "mujoco", None) is None:
                model.mujoco = types.SimpleNamespace()
            model.mujoco.condim = wp.array(np.full(model.shape_count, condim, np.int32), dtype=wp.int32, device=model.device)
        if obj_assets:
            mj = smj.SolverMuJoCo.import_mujoco()[0]
            spec_cls = mj.MjSpec
            mj.MjSpec = _asset_spec_cls(mj)
            try:
                solver = orig(cls, model, solver_cfg, deterministic_mode)
            finally:
                mj.MjSpec = spec_cls
            _patch_asset_hulls(solver)
        else:
            solver = orig(cls, model, solver_cfg, deterministic_mode)
        if quiet_iterations:
            from mujoco_warp._src.types import OverflowType

            solver.mjw_model.opt.warn_overflow = int(solver.mjw_model.opt.warn_overflow) & ~int(
                OverflowType.ITERATIONS | OverflowType.LS_ITERATIONS
            )
        return solver

    NewtonMJWarpManager._create_solver = classmethod(_create_solver)


def _apply_solref_tc(solver) -> None:
    import warp as wp

    tc = getattr(solver, "_dex_tc", None)
    if tc is not None:
        wp.to_torch(solver.mjw_model.geom_solref)[..., 0] = tc.view(-1, 1)


def _install_solref_dr() -> None:
    from newton._src.solvers.mujoco import solver_mujoco as smj

    if getattr(smj.SolverMuJoCo, "_dex_tc_hook", False):
        return
    smj.SolverMuJoCo._dex_tc_hook = True
    orig_upd = smj.SolverMuJoCo._update_geom_properties

    @functools.wraps(orig_upd)
    def upd(self, *args, **kw):
        out = orig_upd(self, *args, **kw)
        _apply_solref_tc(self)
        return out

    smj.SolverMuJoCo._update_geom_properties = upd


def _install_contact_stiffness(solref: tuple[float, float]) -> None:
    """Override MuJoCo geom_solref=(timeconst, dampratio) on solver init and geom refreshes."""
    from newton._src.solvers.mujoco import solver_mujoco as smj

    vals = (float(solref[0]), float(solref[1]))
    if getattr(smj.SolverMuJoCo, "_dex_solref", None) is not None:
        smj.SolverMuJoCo._dex_solref = vals
        return
    smj.SolverMuJoCo._dex_solref = vals

    def _apply(m) -> None:
        arr = m.geom_solref
        arr.fill_(arr.dtype(*smj.SolverMuJoCo._dex_solref))

    orig_init = smj.SolverMuJoCo.__init__

    @functools.wraps(orig_init)
    def init(self, *args, **kw):
        orig_init(self, *args, **kw)
        _apply(self.mjw_model)
        print(f"[contact] geom_solref set to {smj.SolverMuJoCo._dex_solref} on {tuple(self.mjw_model.geom_solref.shape)}", flush=True)

    orig_upd = smj.SolverMuJoCo._update_geom_properties

    @functools.wraps(orig_upd)
    def upd(self, *args, **kw):
        out = orig_upd(self, *args, **kw)
        _apply(self.mjw_model)
        return out

    smj.SolverMuJoCo.__init__ = init
    smj.SolverMuJoCo._update_geom_properties = upd


def make_sim_cfg(sim_cfg: SimConfig, use_obj_assets: bool, device: str):
    """Build Isaac Lab SimulationCfg for MJWarp with required hooks."""
    import isaaclab.sim as sim_utils
    from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

    if sim_cfg.condim != 3 or use_obj_assets or sim_cfg.cone != "pyramidal":
        _install_solver_hook(sim_cfg.condim, use_obj_assets, quiet_iterations=(sim_cfg.cone != "pyramidal"))
    if sim_cfg.solref is not None:
        _install_contact_stiffness(sim_cfg.solref)
    njmax = sim_cfg.njmax * max(1, 2 * (sim_cfg.condim - 1)) // 4
    physics = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(
            njmax=njmax,
            nconmax=200,
            cone=sim_cfg.cone,
            integrator="implicitfast",
            use_mujoco_contacts=True,
            iterations=sim_cfg.solver_iterations,
            ls_iterations=sim_cfg.ls_iterations,
            impratio=float(sim_cfg.impratio),
        ),
        num_substeps=1,
    )
    return sim_utils.SimulationCfg(dt=sim_cfg.sim_dt, device=device, physics=physics)


class MJWarpBackend(BaseTrackingBackend):
    """Batched HandSpec + rigid-object simulator on Isaac Lab 3 (Newton / MuJoCo-Warp)."""

    @classmethod
    def add_cli_args(cls, parser: argparse.ArgumentParser) -> None:
        from isaaclab.app import add_launcher_args

        add_launcher_args(parser)

    @classmethod
    @contextmanager
    def launch(
        cls,
        sim_cfg: SimConfig,
        cli_args: Any = None,
        *,
        use_obj_assets: bool = True,
        device: str = "cuda:0",
    ) -> AbstractContextManager[Any]:
        from isaaclab.app import launch_simulation

        isaac_cfg = make_sim_cfg(sim_cfg, use_obj_assets=use_obj_assets, device=device)
        if cli_args is None:
            cli_args = argparse.Namespace(device=device)
        with launch_simulation(isaac_cfg, cli_args):
            yield isaac_cfg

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
    ) -> MJWarpBackend:
        return cls(
            launch_ctx,
            sim_cfg,
            num_envs,
            motion,
            mdp,
            obj_slot=obj_slot,
            use_obj_assets=use_obj_assets,
            gamma=gamma,
            eval_mode=eval_mode,
            env_clip_type=env_clip_type,
            data_dir=data_dir,
        )

    def __init__(
        self,
        isaac_sim_cfg,
        sim_cfg: SimConfig,
        num_envs: int,
        motion: MotionDataset,
        mdp: DexMDP,
        obj_slot: int | torch.Tensor,
        use_obj_assets: bool = True,
        gamma: float = 0.99,
        eval_mode: bool = False,
        env_clip_type: torch.Tensor | None = None,
        data_dir: Path | None = None,
    ) -> None:
        import isaaclab.sim as sim_utils
        from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
        from isaaclab.scene import InteractiveSceneCfg
        from isaaclab.sensors import ContactSensorCfg
        from isaaclab.sim import SimulationContext
        from isaaclab.utils import configclass, instantiate

        self._init_tracking_state(
            sim_cfg,
            num_envs,
            motion,
            mdp,
            obj_slot,
            device=isaac_sim_cfg.device,
            gamma=gamma,
            eval_mode=eval_mode,
            env_clip_type=env_clip_type,
        )
        self.use_obj_assets = use_obj_assets
        self.disk_static = bool(sim_cfg.disk_static)
        self._data_dir = data_dir
        self._finger_nom: list[tuple[torch.Tensor, torch.Tensor]] | None = None
        self.wrist_gc: list[torch.Tensor] | None = None

        if use_obj_assets:
            _ASSETS["parts"] = torch.load(assets_path(motion), weights_only=False)["parts"]

        hand = self.hand
        hands = self.hands

        @configclass
        class SceneCfg(InteractiveSceneCfg):
            robot = hand_articulation_cfg(hand, "right", data_dir).replace(prim_path="{ENV_REGEX_NS}/Robot")
            object = RigidObjectCfg(
                prim_path="{ENV_REGEX_NS}/Object",
                spawn=sim_utils.UsdFileCfg(usd_path=union_usd(motion, assets=use_obj_assets)),
                init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 1.0)),
            )
            hand_contact = ContactSensorCfg(
                prim_path="{ENV_REGEX_NS}/Object",
                filter_prim_paths_expr=["{ENV_REGEX_NS}/Robot/.*"]
                + (["{ENV_REGEX_NS}/RobotL/.*"] if "left" in hands else []),
            )

        scene_cfg = SceneCfg(num_envs=num_envs, env_spacing=0.0, replicate_physics=True)
        if self.H > 1:
            scene_cfg.robot_left = hand_articulation_cfg(hand, "left", data_dir).replace(prim_path="{ENV_REGEX_NS}/RobotL")

        used = (motion.support_disks[..., 3] > 0).any(0)
        self.n_disks = int(used.nonzero().max()) + 1 if used.any() else 0
        self._disk_radii = DISK_RADII
        for k in range(self.n_disks):
            for j, r in enumerate(self._disk_radii):
                if self.disk_static:
                    setattr(
                        scene_cfg,
                        f"disk_{k}_{j}",
                        AssetBaseCfg(
                            prim_path=f"{{ENV_REGEX_NS}}/Disk_{k}_{j}",
                            spawn=sim_utils.CylinderCfg(
                                radius=r,
                                height=DISK_HEIGHT,
                                axis="Z",
                                collision_props=sim_utils.CollisionPropertiesCfg(),
                                physics_material=sim_utils.RigidBodyMaterialCfg(
                                    static_friction=DISK_FRICTION, dynamic_friction=DISK_FRICTION
                                ),
                            ),
                            init_state=AssetBaseCfg.InitialStateCfg(pos=disk_park(k, j)),
                        ),
                    )
                    continue
                setattr(
                    scene_cfg,
                    f"disk_{k}_{j}",
                    RigidObjectCfg(
                        prim_path=f"{{ENV_REGEX_NS}}/Disk_{k}_{j}",
                        spawn=sim_utils.CylinderCfg(
                            radius=r,
                            height=DISK_HEIGHT,
                            axis="Z",
                            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
                            mass_props=sim_utils.MassPropertiesCfg(mass=1.0),
                            collision_props=sim_utils.CollisionPropertiesCfg(),
                            physics_material=sim_utils.RigidBodyMaterialCfg(
                                static_friction=DISK_FRICTION, dynamic_friction=DISK_FRICTION
                            ),
                        ),
                        init_state=RigidObjectCfg.InitialStateCfg(pos=disk_park(k, j)),
                    ),
                )

        self.sim = SimulationContext(isaac_sim_cfg)
        self.scene = instantiate(scene_cfg)
        self.sim.reset()
        _ASSETS["parts"] = _ASSETS["scratch"] = None

        self.robot = self.scene["robot"]
        self.obj = self.scene["object"]
        self.robots = [self.robot] + ([self.scene["robot_left"]] if self.H > 1 else [])
        if self.disk_static:
            self.disks = None
            self._disk_static_init()
        else:
            self.disks = [[self.scene[f"disk_{k}_{j}"] for j in range(len(self._disk_radii))] for k in range(self.n_disks)]
        self.contact = self.scene["hand_contact"]
        self._activate_objects()
        self._check_broadphase()

        self.sim_idxs = [
            torch.tensor([list(r.joint_names).index(n) for n in hand.joint_names(side)], device=self.device)
            for r, side in zip(self.robots, self.hands)
        ]

        self._configure_physics()
        self.reset(torch.arange(num_envs, device=self.device))
        self.refresh()

    def _configure_physics(self) -> None:
        w = self.cfg.wrist
        if w.gravcomp > 0 or w.bw_hz > 0 or w.effort > 0 or w.torque > 0:
            self._set_wrist_physics(w.gravcomp, w.bw_hz, w.zeta, w.effort, w.torque)
        if self.cfg.finger.effort and self.cfg.finger.effort != "mjcf":
            self._set_finger_effort(self.cfg.finger.effort)
        if self.cfg.finger.dyn and self.cfg.finger.dyn != "mjcf":
            self._set_finger_dynamics(self.cfg.finger.dyn)
        dr = self.cfg.dr
        if self.eval_mode:
            if dr.fric_abs is not None:
                self._set_nominal_friction(dr.fric_abs)
        else:
            if dr.solref_range is not None:
                _install_solref_dr()
            self.randomize_physics()

    def _set_wrist_physics(self, gravcomp: float, bw_hz: float, zeta: float, effort: float, torque: float) -> None:
        if gravcomp > 0:
            self.wrist_gc = []
            for r in self.robots:
                m = r.data.body_mass.torch.clone().reshape(self.N, -1)
                F = torch.zeros(*m.shape, 3, device=self.device)
                F[..., 2] = gravcomp * 9.81 * m
                self.wrist_gc.append(F)
            self._write_wrist_gc(torch.arange(self.N, device=self.device))
        for h, (r, idx) in enumerate(zip(self.robots, self.sim_idxs)):
            wid = idx[:6]
            if bw_hz > 0:
                mj = mujoco.MjModel.from_xml_path(str(self.hand.env_xml_path(self.hands[h], self._data_dir)))
                dj = mujoco.MjData(mj)
                mujoco.mj_forward(mj, dj)
                M = np.zeros((mj.nv, mj.nv))
                mujoco.mj_fullM(mj, dj, M)
                inert = np.diag(M)[:6]
                passive = mj.dof_damping[:6]
                c = 1.0 - 2.0 * zeta**2
                wn = 2.0 * math.pi * bw_hz / math.sqrt(c + math.sqrt(c * c + 1.0))
                kp = inert * wn**2
                kv = np.maximum(2.0 * zeta * np.sqrt(kp * inert) - passive, 0.0)
                ks = r.data.joint_stiffness.torch.clone()
                kd = r.data.joint_damping.torch.clone()
                ks[:, wid] = torch.tensor(kp, device=self.device, dtype=ks.dtype)
                kd[:, wid] = torch.tensor(kv, device=self.device, dtype=kd.dtype)
                r.write_joint_stiffness_to_sim_index(stiffness=ks)
                r.write_joint_damping_to_sim_index(damping=kd)
            if effort > 0 or torque > 0:
                el = r.data.joint_effort_limits.torch.clone()
                if effort > 0:
                    el[:, wid] = effort
                if torque > 0:
                    el[:, wid[3:]] = torque
                r.write_joint_effort_limit_to_sim_index(limits=el)

    def _set_finger_effort(self, spec: str) -> None:
        nf = self.hand.num_finger
        if spec == "real" or spec.startswith("real*"):
            k = float(spec.split("*")[1]) if "*" in spec else 1.0
            lim = tuple(k * x for x in self.hand.finger_effort_real)
        else:
            lim = (float(spec),) * nf
        for r, idx in zip(self.robots, self.sim_idxs):
            el = r.data.joint_effort_limits.torch.clone()
            el[:, idx[6:]] = torch.tensor(lim, device=self.device, dtype=el.dtype)
            r.write_joint_effort_limit_to_sim_index(limits=el)

    def _set_finger_dynamics(self, spec: str) -> None:
        eff = self.hand.finger_effort_real
        if spec == "spec" or spec.startswith("spec:"):
            kp = float(spec.split(":")[1]) if ":" in spec else 3.0
            kv, arm = 0.01, 0.001
            vmax = tuple(8.63 if e > 1.0 else 14.38 for e in eff)
            damp = [e / v for e, v in zip(eff, vmax)]
        else:
            kp, kv, arm, d = (float(x) for x in spec.split(","))
            damp = [d] * self.hand.num_finger
        self._finger_nom = []
        for r, idx in zip(self.robots, self.sim_idxs):
            fi = idx[6:]
            ks, kd = r.data.joint_stiffness.torch.clone(), r.data.joint_damping.torch.clone()
            ar, vf = r.data.joint_armature.torch.clone(), r.data.joint_viscous_friction_coeff.torch.clone()
            ks[:, fi], kd[:, fi], ar[:, fi] = kp, kv, arm
            vf[:, fi] = torch.tensor(damp, device=self.device, dtype=vf.dtype)
            r.write_joint_stiffness_to_sim_index(stiffness=ks)
            r.write_joint_damping_to_sim_index(damping=kd)
            r.write_joint_armature_to_sim_index(armature=ar)
            r.write_joint_viscous_friction_coefficient_to_sim_index(joint_viscous_friction_coeff=vf)
            self._finger_nom.append((ks.clone(), vf.clone()))

    def _friction_classes(self):
        import warp as wp

        if not hasattr(self, "_fric_cls"):
            model = self.obj._backend_manager.get_model()
            lab = model.shape_label
            robot = torch.tensor(["/Robot" in s for s in lab], device=self.device)
            pad = torch.tensor([bool(re.search(r"/collision_hand_\w+_tip/", s)) for s in lab], device=self.device) & robot
            disk = torch.tensor(["/Disk" in s for s in lab], device=self.device)
            obj = torch.tensor(["/Object" in s for s in lab], device=self.device)
            world = wp.to_torch(model.shape_world).long()
            ok = world >= 0
            self._fric_cls = (pad & ok, robot & ~pad & ok, disk & ok, obj & ok, world)
        return self._fric_cls

    def _write_friction(self, f_pad, f_link, f_disk, f_obj: float) -> None:
        import warp as wp
        from newton import ModelFlags

        mgr = self.obj._backend_manager
        mu = wp.to_torch(mgr.get_model().shape_material_mu)
        pad, link, disk, obj, world = self._friction_classes()
        mu[pad], mu[link], mu[disk] = f_pad[world[pad]], f_link[world[link]], f_disk[world[disk]]
        mu[obj] = f_obj
        mgr.add_model_change(ModelFlags.SHAPE_PROPERTIES)
        self.xi[:, 0] = f_pad

    def _set_nominal_friction(self, fric_abs: tuple[float, ...]) -> None:
        one = torch.ones(self.N, device=self.device)
        self._write_friction(
            0.5 * (fric_abs[0] + fric_abs[1]) * one,
            0.5 * (fric_abs[2] + fric_abs[3]) * one,
            0.5 * (fric_abs[4] + fric_abs[5]) * one,
            fric_abs[6],
        )

    def randomize_physics(self) -> None:
        if self.eval_mode:
            return
        dr = self.cfg.dr
        nj = self.nj_hand
        if self.cfg.finger.dr_scale > 1.0 and self._finger_nom is not None:
            u_kp = torch.rand(self.N, device=self.device) * 2.0 - 1.0
            u_d = torch.rand(self.N, device=self.device) * 2.0 - 1.0
            lk = math.log(self.cfg.finger.dr_scale)
            for r, idx, (ks0, vf0) in zip(self.robots, self.sim_idxs, self._finger_nom):
                fi = idx[6:]
                ks, vf = ks0.clone(), vf0.clone()
                ks[:, fi] *= (u_kp * lk).exp().unsqueeze(-1)
                vf[:, fi] *= (u_d * lk).exp().unsqueeze(-1)
                r.write_joint_stiffness_to_sim_index(stiffness=ks)
                r.write_joint_viscous_friction_coefficient_to_sim_index(joint_viscous_friction_coeff=vf)
            self.xi[:, 2 + nj] = 0.05 * u_kp
        if dr.fric_abs is not None:
            a = dr.fric_abs
            U = lambda lo, hi: lo + (hi - lo) * torch.rand(self.N, device=self.device)
            self._write_friction(U(a[0], a[1]), U(a[2], a[3]), U(a[4], a[5]), a[6])
        if dr.solref_range is not None:
            l0, l1 = math.log(dr.solref_range[0]), math.log(dr.solref_range[1])
            u = torch.rand(self.N, device=self.device)
            solver = self.obj._backend_manager._solver
            solver._dex_tc = (l0 + (l1 - l0) * u).exp()
            _apply_solref_tc(solver)
            self.xi[:, 3 + nj] = 0.05 * (2.0 * u - 1.0)
        if dr.mass_scale > 1.0:
            lm = (torch.rand(self.N, device=self.device) * 2.0 - 1.0) * math.log(dr.mass_scale)
            self._scale_masses(lm.exp())
            self.xi[:, 1 + nj] = lm

    def _scale_masses(self, k: torch.Tensor) -> None:
        self.obj_mass = self.obj_mass0 * k
        self.obj_inertia_b = self.obj_inertia0 * k[:, None, None]
        self.obj.set_masses_index(masses=self.obj_mass.unsqueeze(-1))
        self.obj.set_inertias_index(inertias=self.obj_inertia_b.reshape(self.N, 1, 9))

    def _check_broadphase(self) -> None:
        import mujoco_warp as mjw

        m = self.obj._backend_manager._solver.mjw_model
        if int(m.opt.broadphase) != int(mjw.BroadphaseType.NXN):
            raise RuntimeError("MJWarp fell back to SAP broadphase (>=250k pairs); use use_obj_assets=True")

    def _activate_objects(self) -> None:
        import warp as wp
        from newton import ModelFlags

        mgr = self.obj._backend_manager
        model = mgr.get_model()
        if self.use_obj_assets:
            self._point_active_slots(mgr, model)
        else:
            slot_of = torch.tensor(
                [int(m.group(1)) if (m := re.search(r"/Object/s(\d+)_collision_\d+", lab)) else -1 for lab in model.shape_label],
                device=self.device,
            )
            world = wp.to_torch(model.shape_world).long()
            is_obj = slot_of >= 0
            X = wp.to_torch(model.shape_transform)
            if not hasattr(self, "_part_p0"):
                self._part_p0 = X[is_obj, :3].clone()
            park = (slot_of[is_obj] != self.env_slot[world[is_obj]]).unsqueeze(-1)
            X[is_obj, :3] = self._part_p0 + park * torch.tensor(PARK_OFFSET, device=self.device)
            mgr.add_model_change(ModelFlags.SHAPE_PROPERTIES)

        if not hasattr(self, "_props"):
            props = [object_inertial(d) for d in self.motion.obj_dirs]
            self._props = tuple(torch.tensor([p[i] for p in props], device=self.device) for i in range(3))
        mass, com, inertia = (t[self.env_slot] for t in self._props)
        self.obj.set_masses_index(masses=mass.unsqueeze(-1))
        self.obj.set_coms_index(coms=com.unsqueeze(1))
        self.obj.set_inertias_index(inertias=inertia.reshape(self.N, 1, 9))
        self.obj_mass, self.obj_inertia_b = mass, inertia
        self.obj_mass0, self.obj_inertia0 = mass.clone(), inertia.clone()

    def _point_active_slots(self, mgr, model) -> None:
        import warp as wp
        from newton import ModelFlags

        solver = mgr._solver
        mjw = solver.mjw_model
        labels = model.shape_label
        g2s = solver.mjc_geom_to_newton_shape.numpy()
        K = int(sum(1 for sh in g2s[0] if sh >= 0 and re.search(ACTIVE_RE, labels[sh])))
        n_slots = len(self.motion.obj_dirs)
        act = torch.full((K,), -1, dtype=torch.long)
        for gi, sh in enumerate(g2s[0]):
            if sh >= 0 and (m := re.search(ACTIVE_RE, labels[sh])):
                act[int(m.group(1))] = gi
        assert (act >= 0).all(), f"Active geoms missing: {act.tolist()}"

        if not hasattr(self, "_part_tab"):
            A = solver._dex_assets
            T_mesh = torch.zeros((n_slots, K), dtype=torch.long)
            T_aabb = torch.zeros((n_slots, K, 2, 3))
            T_rb = torch.zeros((n_slots, K))
            T_ok = torch.zeros((n_slots, K), dtype=torch.bool)
            s_, p_ = torch.as_tensor(A["slot"]).long(), torch.as_tensor(A["part"]).long()
            T_mesh[s_, p_] = torch.as_tensor(A["mesh"]).long()
            T_aabb[s_, p_] = torch.as_tensor(A["aabb"]).float()
            T_rb[s_, p_] = torch.as_tensor(A["rbound"]).float()
            T_ok[s_, p_] = True
            T_mesh, T_aabb, T_rb = (
                torch.where(T_ok.view(n_slots, K, *[1] * (t.dim() - 2)), t, t[:, :1]) for t in (T_mesh, T_aabb, T_rb)
            )
            self._part_tab = tuple(t.to(self.device) for t in (T_mesh, T_aabb, T_rb, T_ok))

        T_mesh, T_aabb, T_rb, T_ok = self._part_tab
        act = act.to(self.device)
        dataid = wp.to_torch(mjw.geom_dataid)
        aabb = wp.to_torch(mjw.geom_aabb)
        rbound = wp.to_torch(mjw.geom_rbound)
        use = T_ok[self.env_slot]
        w_idx = torch.arange(self.N, device=self.device).unsqueeze(1).expand_as(use)
        a_idx = act.unsqueeze(0).expand_as(use)
        dataid[w_idx, a_idx] = T_mesh[self.env_slot].to(dataid.dtype)
        aabb[w_idx, a_idx] = T_aabb[self.env_slot].to(aabb.dtype)
        rbound[w_idx, a_idx] = T_rb[self.env_slot].to(rbound.dtype)

        X = wp.to_torch(model.shape_transform)
        act_shape = torch.as_tensor(g2s, device=self.device)[:, act]
        if not hasattr(self, "_act_p0"):
            self._act_p0 = X[act_shape.flatten(), :3].clone().view(self.N, K, 3)
        park = torch.tensor(PARK_OFFSET, device=self.device)
        X[act_shape.flatten(), :3] = (self._act_p0 + (~use).unsqueeze(-1) * park).flatten(0, 1)
        mgr.add_model_change(ModelFlags.SHAPE_PROPERTIES)

    def reassign_objects(self, obj_slot: torch.Tensor, env_clip_type: torch.Tensor | None = None) -> None:
        self.env_slot = torch.as_tensor(obj_slot, dtype=torch.long, device=self.device).expand(self.N).clone()
        self._set_groups(env_clip_type)
        self._activate_objects()
        if self.cfg.dr.mass_scale > 1.0 and not self.eval_mode:
            self._scale_masses(self.xi[:, 1 + self.nj_hand].exp())
        self.reset(torch.arange(self.N, device=self.device))
        self.refresh()

    def _write_wrist_gc(self, env_ids: torch.Tensor) -> None:
        assert self.wrist_gc is not None
        for r, F in zip(self.robots, self.wrist_gc):
            r.permanent_wrench_composer.set_forces_and_torques_index(
                forces=F[env_ids], torques=torch.zeros_like(F[env_ids]), env_ids=env_ids, is_global=True
            )

    def _to_sim(self, x: torch.Tensor, h: int) -> torch.Tensor:
        j = self.nj_hand
        out = torch.empty_like(x[:, :j])
        out[:, self.sim_idxs[h]] = x[:, j * h : j * (h + 1)]
        return out

    def state(self) -> tuple[torch.Tensor, ...]:
        o = self.obj.data
        pose, vel = o.root_link_pose_w.torch, o.root_link_vel_w.torch
        R = quat_to_mat(torch.cat((pose[:, 6:7], pose[:, 3:6]), -1))
        q = torch.cat([r.data.joint_pos.torch[:, i] for r, i in zip(self.robots, self.sim_idxs)], -1)
        qd = torch.cat([r.data.joint_vel.torch[:, i] for r, i in zip(self.robots, self.sim_idxs)], -1)
        return (q, qd, pose[:, :3] - self.scene.env_origins, R, vel[:, :3].clone(), vel[:, 3:6].clone())

    def reset(self, env_ids: torch.Tensor, frames: torch.Tensor | None = None) -> None:
        if len(env_ids) == 0:
            return
        m = self.motion
        if frames is None:
            frames, bins = self.sample_frames(env_ids)
        else:
            bins = m.frame_bin[frames]
        q = torch.clamp(m.q[frames].clone(), self.mdp.q_lo, self.mdp.q_hi)
        qd = m.qd[frames].clone()
        for h, r in enumerate(self.robots):
            r.write_joint_position_to_sim_index(position=self._to_sim(q, h), env_ids=env_ids)
            r.write_joint_velocity_to_sim_index(velocity=self._to_sim(qd, h), env_ids=env_ids)
            r.set_joint_position_target_index(target=self._to_sim(q, h), env_ids=env_ids)
        quat = mat_to_quat(m.obj_R[frames])
        pose = torch.cat((m.obj_p[frames] + self.scene.env_origins[env_ids], quat[:, 1:4], quat[:, 0:1]), -1)
        self.obj.write_root_link_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
        self.obj.write_root_link_velocity_to_sim_index(
            root_velocity=torch.cat((m.obj_v[frames], m.obj_w[frames]), -1), env_ids=env_ids
        )
        self._write_disks(env_ids, m.support_disks[m.clip_id[frames]])
        self._reset_tracking_buffers(env_ids, frames, bins)
        self.scene.reset(env_ids)
        if self.wrist_gc is not None:
            self._write_wrist_gc(env_ids)

    def _disk_static_init(self) -> None:
        import warp as wp

        solver = self.obj._backend_manager._solver
        nm, m, d = solver.model, solver.mjw_model, solver.mjw_data
        m2s = solver.mjc_geom_to_newton_shape.numpy()
        lab = nm.shape_label
        rx = re.compile(r"/Disk_(\d+)_(\d+)(/|$)")
        K, J = self.n_disks, len(self._disk_radii)
        gid = np.full((K, J), -1, np.int64)
        for g, s in enumerate(m2s[0]):
            mt = rx.search(str(lab[int(s)])) if s >= 0 else None
            if mt is not None:
                gid[int(mt.group(1)), int(mt.group(2))] = g
        assert (gid >= 0).all(), f"disk_static: disk geoms not found ({gid.tolist()})"
        assert (m.geom_bodyid.numpy()[gid.ravel()] == 0).all(), "disk_static: disk geoms must live on world body"
        assert m.geom_pos.shape[0] == self.N and d.geom_xpos.shape[0] == self.N, (m.geom_pos.shape, d.geom_xpos.shape)
        shp = m2s[:, gid.ravel()].reshape(self.N, K, J)
        assert (shp >= 0).all()
        self._ds = {
            "gid": torch.tensor(gid, device=self.device),
            "shp": torch.tensor(shp, dtype=torch.long, device=self.device),
            "tf": wp.to_torch(nm.shape_transform),
            "gpos": wp.to_torch(m.geom_pos),
            "gxpos": wp.to_torch(d.geom_xpos),
        }

    def _write_disks(self, env_ids: torch.Tensor, disks: torch.Tensor) -> None:
        radii = torch.tensor(self._disk_radii, device=self.device)
        r = disks[..., 3]
        bucket = (radii < r.unsqueeze(-1) - 1e-6).sum(-1).clamp(max=len(self._disk_radii) - 1)
        centre = disks[..., :3] - torch.tensor([0.0, 0.0, DISK_HEIGHT / 2], device=self.device)
        quat = torch.tensor([0.0, 0.0, 0.0, 1.0], device=self.device).expand(len(env_ids), 4)
        origins = self.scene.env_origins[env_ids]
        if self.disk_static:
            D = self._ds
            for k in range(self.n_disks):
                for j in range(len(self._disk_radii)):
                    use = ((r[:, k] > 0) & (bucket[:, k] == j)).unsqueeze(-1)
                    pos = torch.where(use, centre[:, k], torch.tensor(disk_park(k, j), device=self.device)) + origins
                    g = int(D["gid"][k, j])
                    D["tf"][D["shp"][env_ids, k, j], :3] = pos
                    D["gpos"][env_ids, g] = pos
                    D["gxpos"][env_ids, g] = pos
            return
        assert self.disks is not None
        for k, row in enumerate(self.disks):
            for j, disk in enumerate(row):
                use = ((r[:, k] > 0) & (bucket[:, k] == j)).unsqueeze(-1)
                pos = torch.where(use, centre[:, k], torch.tensor(disk_park(k, j), device=self.device)) + origins
                disk.write_root_link_pose_to_sim_index(root_pose=torch.cat((pos, quat), -1), env_ids=env_ids)
                disk.write_root_link_velocity_to_sim_index(
                    root_velocity=torch.zeros(len(env_ids), 6, device=self.device), env_ids=env_ids
                )

    def refresh(self) -> None:
        if hasattr(self.sim, "forward"):
            self.sim.forward()
        self.scene.update(0.0)

    def _trim_warp_pool(self) -> None:
        import warp as wp

        thr = wp.get_mempool_release_threshold(str(self.device))
        wp.set_mempool_release_threshold(str(self.device), 0)
        wp.synchronize_device(str(self.device))
        wp.set_mempool_release_threshold(str(self.device), thr)
        self._pool_trimmed = True

    def step(self, a: torch.Tensor) -> dict[str, Any]:
        if getattr(self, "_steps_done", 0) == 1 and not getattr(self, "_pool_trimmed", False):
            self._trim_warp_pool()
        self._steps_done = getattr(self, "_steps_done", 0) + 1

        S = self.state()
        f, xi, a_prev, a_prev2, ep_step = (
            self.f.clone(),
            self.xi.clone(),
            self.a_prev.clone(),
            self.a_prev2.clone(),
            self.ep_step.clone(),
        )
        a_used, target, first = self._apply_action_filter(a, a_prev, a_prev2, f, ep_step)
        for h, r in enumerate(self.robots):
            r.set_joint_position_target_index(target=self._to_sim(target, h))

        contact = torch.zeros(self.N, dtype=torch.bool, device=self.device)
        for _ in range(self.cfg.decimation):
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            self.scene.update(self.cfg.sim_dt)
            fm = self.contact.data.force_matrix_w.torch
            contact |= fm.reshape(self.N, -1, 3).norm(dim=-1).sum(-1) > CONTACT_FORCE

        S1 = self.state()
        return self._finalize_step(S, S1, a_used, first, a_prev, a_prev2, f, xi, ep_step, contact)


for _alias in ("mjwarp", "isaaclab", "isaaclab_mjwarp"):
    REGISTRY.register("sim", _alias)(MJWarpBackend)

__all__ = ["MJWarpBackend", "hand_articulation_cfg", "make_sim_cfg", "step_outcome"]
