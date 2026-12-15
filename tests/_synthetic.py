"""Self-contained synthetic MJCF hand, object mesh, and motion fixtures for standalone tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import trimesh

from dexify.core.kinematics import HandKinematics
from dexify.core.rotations import so3_exp
from dexify.robots import HandSpec, load_hand_spec

FINGERS = ("thumb", "index", "middle", "ring", "pinky")


def _write_synthetic_hand_xml(spec: HandSpec, side: str, xml_path: Path) -> None:
    """Write a minimal valid MuJoCo MJCF matching `spec` joint, body, and site names."""
    xml_path.parent.mkdir(parents=True, exist_ok=True)
    sign = 1.0 if side == "right" else -1.0
    jnames = spec.joint_names(side)
    bnames = spec.tracked_bodies(side)
    palm_site = spec.palm_site(side)
    tip_sites = spec.tip_sites(side)

    # 6-DoF floating wrist chain matching HandSpec's 6 wrist joints (3 slide + 3 hinge)
    wrist_axes = [
        ("slide", "1 0 0", "-2 2"),
        ("slide", "0 1 0", "-2 2"),
        ("slide", "0 0 1", "-2 2"),
        ("hinge", "0 0 1", "-3.14 3.14"),
        ("hinge", "1 0 0", "-3.14 3.14"),
        ("hinge", "0 1 0", "-3.14 3.14"),
    ]
    lines = ['<mujoco model="synthetic_hand">', '  <compiler angle="radian"/>', "  <worldbody>"]
    indent = "    "
    for i in range(6):
        jtype, axis, rng = wrist_axes[i]
        lines.append(f'{indent}<body name="{side}_wrist_{i}" pos="0 0 0">')
        indent += "  "
        lines.append(f'{indent}<inertial pos="0 0 0" mass="0.05" diaginertia="1e-4 1e-4 1e-4"/>')
        lines.append(f'{indent}<joint name="{jnames[i]}" type="{jtype}" axis="{axis}" range="{rng}"/>')

    # Palm site on the 6th wrist body (body index 6 in MuJoCo: world=0, wrist_0..5=1..6 -> palm_body=5+1)
    lines.append(f'{indent}<site name="{palm_site}" pos="0.02 {0.01 * sign:.3f} 0.005"/>')

    # Five finger chains attached directly to the palm body, symmetric across Y=0 for mirror parity
    y_offsets = [-0.04, -0.02, 0.0, 0.02, 0.04]
    for fi, fjoints in enumerate(spec.finger_joints):
        f_indent = indent
        for li, jidx in enumerate(fjoints):
            bidx = jidx - 6
            bname = bnames[bidx]
            jname = jnames[jidx]
            pos = f"0.03 {y_offsets[fi] * sign:.3f} 0.0" if li == 0 else "0.025 0 0"
            ax = "0 0 1" if jidx in spec.mirror_q_flip else "0 1 0"
            lines.append(f'{f_indent}<body name="{bname}" pos="{pos}">')
            f_indent += "  "
            lines.append(f'{f_indent}<inertial pos="0.01 0 0" mass="0.01" diaginertia="1e-5 1e-5 1e-5"/>')
            lines.append(f'{f_indent}<joint name="{jname}" type="hinge" axis="{ax}" range="-0.5 1.5"/>')
            if li == len(fjoints) - 1:
                lines.append(f'{f_indent}<site name="{tip_sites[fi]}" pos="0.02 0 0"/>')
        for _ in fjoints:
            f_indent = f_indent[:-2]
            lines.append(f"{f_indent}</body>")

    for _ in range(6):
        indent = indent[:-2]
        lines.append(f"{indent}</body>")

    lines.append("  </worldbody>")
    lines.append("  <actuator>")
    for jn in jnames:
        lines.append(f'    <position name="act_{jn}" joint="{jn}" kp="10.0" kv="0.5"/>')
    lines.append("  </actuator>")
    lines.append("</mujoco>")
    xml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_synthetic_workspace(root: Path, hand_name: str = "xhand") -> tuple[HandSpec, Path, Path]:
    """Create a complete isolated data_dir with hand MJCFs, object mesh/XML, and 2-clip motion.pt.

    Returns (spec, data_dir, motion_pt_path).
    """
    spec = load_hand_spec(hand_name)
    data_dir = root / "data"
    for side in ("right", "left"):
        _write_synthetic_hand_xml(spec, side, spec.xml_path(side, data_dir))

    # Build a synthetic rigid object (sphere mesh + MuJoCo XML)
    obj_rel = "objects/sphere_01"
    obj_dir = data_dir / obj_rel
    (obj_dir / "mjcf" / "meshes").mkdir(parents=True, exist_ok=True)
    sphere = trimesh.creation.icosphere(subdivisions=2, radius=0.04)
    sphere.export(obj_dir / "visual.obj")
    sphere.export(obj_dir / "mjcf" / "meshes" / "part_0.obj")
    (obj_dir / "mjcf" / "object.xml").write_text(
        """<mujoco model="sphere_01">
  <worldbody>
    <body name="object" pos="0 0 0">
      <inertial pos="0 0 0" mass="0.15" diaginertia="1e-4 1e-4 1e-4"/>
      <geom type="sphere" size="0.04"/>
    </body>
  </worldbody>
</mujoco>
""",
        encoding="utf-8",
    )

    # Pre-populate a small valid SDF chunk so CPU-only tests without warp still work,
    # while warp-enabled environments can also test live SDF baking separately.
    from dexify.data.sdf_cache import SDF_EXTENT, SDF_N, SDF_NC, sdf_chunk_path

    n = SDF_N
    xs = torch.linspace(-SDF_EXTENT, SDF_EXTENT, n)
    gx, gy, gz = torch.meshgrid(xs, xs, xs, indexing="ij")
    pts = torch.stack([gx, gy, gz], dim=-1)
    r = pts.norm(dim=-1)
    sdf = r - 0.04
    grad = pts / r.clamp_min(1e-6).unsqueeze(-1)
    g = torch.cat([sdf.unsqueeze(0), grad.permute(3, 0, 1, 2)], dim=0)
    near = (g[0] <= 0.1).nonzero()
    a = (near.amin(0) - 1).clamp(min=0)
    b = torch.maximum((near.amax(0) + 1).clamp(max=n - 1), a + 1)
    blk = g[:, a[0] : b[0] + 1, a[1] : b[1] + 1, a[2] : b[2] + 1].reshape(4, -1).half()
    # Coarse grid at SDF_NC
    xs_c = torch.linspace(-SDF_EXTENT, SDF_EXTENT, SDF_NC)
    cx, cy, cz = torch.meshgrid(xs_c, xs_c, xs_c, indexing="ij")
    cpts = torch.stack([cx, cy, cz], dim=-1)
    cr = cpts.norm(dim=-1)
    cg = torch.cat([(cr - 0.04).unsqueeze(0), (cpts / cr.clamp_min(1e-6).unsqueeze(-1)).permute(3, 0, 1, 2)], dim=0)
    c_p = Path(sdf_chunk_path(str(obj_dir), 0.1))
    c_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"blk": blk, "c": cg.reshape(4, -1).half(), "lo": a, "dim": b - a + 1}, c_p)

    # Generate 2 smooth 40-frame clips (clip 0: bimanual, clip 1: right-hand only)
    torch.manual_seed(0)
    kr = HandKinematics(spec, side="right", device="cpu", data_dir=data_dir)
    kl = HandKinematics(spec, side="left", device="cpu", data_dir=data_dir)
    nj = spec.num_joints
    clip_len = 40
    n_clips = 2
    T = clip_len * n_clips
    t = torch.linspace(0.0, 1.0, clip_len)
    dt = spec.control_dt

    q_r = torch.zeros(T, nj)
    q_l = torch.zeros(T, nj)
    for c in range(n_clips):
        s, e = c * clip_len, (c + 1) * clip_len
        q_r[s:e, 0] = 0.05 * torch.sin(2.0 * np.pi * t)
        q_r[s:e, 2] = 0.15 + 0.03 * t
        q_r[s:e, 6:] = 0.25 + 0.1 * torch.sin(np.pi * t).unsqueeze(-1)
        if c == 0:
            q_l[s:e, 0] = 0.05 * torch.sin(2.0 * np.pi * t)
            q_l[s:e, 1] = 0.10
            q_l[s:e, 2] = 0.15 + 0.03 * t
            q_l[s:e, 6:] = 0.25 + 0.1 * torch.sin(np.pi * t).unsqueeze(-1)
        else:
            q_l[s:e, 1] = 0.40
            q_l[s:e, 2] = 0.20

    qd_r = torch.zeros_like(q_r)
    qd_l = torch.zeros_like(q_l)
    for c in range(n_clips):
        s, e = c * clip_len, (c + 1) * clip_len
        qd_r[s : e - 1] = (q_r[s + 1 : e] - q_r[s : e - 1]) / dt
        qd_l[s : e - 1] = (q_l[s + 1 : e] - q_l[s : e - 1]) / dt

    # Compute consistent reference kinematics so mock-sim evaluation achieves 100% SR
    mano_names = []
    for f in FINGERS:
        mano_names.extend([f"{f}_proximal", f"{f}_distal", f"{f}_tip"])

    packed: dict = {
        "joint_pos": torch.cat([q_r, q_l], dim=-1),
        "joint_vel": torch.cat([qd_r, qd_l], dim=-1),
        "motion_num_frames": torch.tensor([clip_len, clip_len], dtype=torch.long),
        "length_starts": torch.tensor([0, clip_len], dtype=torch.long),
        "motion_filename": ["rk_clip0", "ZY_clip1"],
        "hand_active": torch.tensor([[True, True], [True, False]], dtype=torch.bool),
        "motion_object_slot_right": torch.tensor([0, 0], dtype=torch.long),
        "right_object_mesh_dirs": [obj_rel],
        "right_object_mesh_scales": [1.0],
        "support_disks": torch.tensor([[[0.0, 0.0, 0.05, 0.15, 0.0]], [[0.0, 0.0, 0.05, 0.15, 0.0]]], dtype=torch.float32),
    }

    obj_p = torch.zeros(T, 3)
    obj_p[:, 0] = q_r[:, 0] + 0.04
    obj_p[:, 2] = q_r[:, 2]
    obj_R = so3_exp(torch.stack([torch.zeros(T), torch.zeros(T), 0.1 * torch.linspace(0, 1, T)], dim=-1))
    obj_v = torch.zeros(T, 3)
    obj_w = torch.zeros(T, 3)
    packed["obj_right_pos"] = obj_p
    packed["obj_right_rotmat"] = obj_R
    packed["obj_right_vel"] = obj_v
    packed["obj_right_angvel"] = obj_w

    for side, kin, q_s, qd_s in (("right", kr, q_r, qd_r), ("left", kl, q_l, qd_l)):
        bp, _, _, _ = kin.forward(q_s)
        wp, wR, wv, ww, _, tp, _ = kin.full(q_s, qd_s, all_vel=True)
        l1_idx = [kin.body_names.index(f"{side}_{b}") for b in spec.robot_levels["l1"]]
        l2_idx = [kin.body_names.index(f"{side}_{b}") for b in spec.robot_levels["l2"]]
        joints = torch.zeros(T, len(mano_names), 3)
        for fi in range(5):
            joints[:, 3 * fi + 0] = bp[:, l1_idx[fi]]
            joints[:, 3 * fi + 1] = bp[:, l2_idx[fi]]
            joints[:, 3 * fi + 2] = tp[:, fi]
        packed[f"mano_{side}_joint_names"] = list(mano_names)
        packed[f"mano_{side}_joints"] = joints
        packed[f"mano_{side}_wrist_pos"] = wp
        packed[f"mano_{side}_wrist_rot"] = wR
        packed[f"mano_{side}_wrist_vel"] = wv
        packed[f"mano_{side}_wrist_angvel"] = ww
        packed[f"tips_distance_{side}"] = (tp - obj_p.unsqueeze(1)).norm(dim=-1) - 0.04

    motion_path = data_dir / "motion.pt"
    torch.save(packed, motion_path)
    return spec, data_dir, motion_path
