"""Differentiable forward kinematics for any HandSpec, compiled from its MJCF.

Uses the component-wise scalar chain path by default so torch.compile folds zero constants
and fuses each kinematic chain into minimal Triton kernels (~3x faster than 3x3 matmuls).
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
import torch

from ..robots.spec import HandSpec
from .rotations import quat_to_mat
from .state import KinCache

SLIDE, HINGE = 0, 1


def _mul(a, b):
    if isinstance(a, float) and isinstance(b, float):
        return a * b
    if (isinstance(a, float) and a == 0.0) or (isinstance(b, float) and b == 0.0):
        return 0.0
    if isinstance(a, float) and a == 1.0:
        return b
    if isinstance(b, float) and b == 1.0:
        return a
    return a * b


def _sum(xs):
    out = 0.0
    for x in xs:
        if isinstance(x, float) and x == 0.0:
            continue
        out = x if (isinstance(out, float) and out == 0.0) else out + x
    return out


def _mm(A, B):
    return [_sum(_mul(A[3 * i + k], B[3 * k + j]) for k in range(3)) for i in range(3) for j in range(3)]


def _mv(A, v):
    return [_sum(_mul(A[3 * i + k], v[k]) for k in range(3)) for i in range(3)]


def _add(a, b):
    return [_sum((x, y)) for x, y in zip(a, b)]


def _sub(a, b):
    return [_sum((x, _mul(-1.0, y))) for x, y in zip(a, b)]


def _scale(a, s):
    return [_mul(x, s) for x in a]


def _cross(a, b):
    return [
        _sum((_mul(a[1], b[2]), _mul(-1.0, _mul(a[2], b[1])))),
        _sum((_mul(a[2], b[0]), _mul(-1.0, _mul(a[0], b[2])))),
        _sum((_mul(a[0], b[1]), _mul(-1.0, _mul(a[1], b[0])))),
    ]


def _rodrigues(axis, ang):
    x, y, z = axis
    c, s = torch.cos(ang), torch.sin(ang)
    C = 1.0 - c
    return [
        _sum((c, _mul(x * x, C))), _sum((_mul(x * y, C), _mul(-z, s))), _sum((_mul(x * z, C), _mul(y, s))),
        _sum((_mul(y * x, C), _mul(z, s))), _sum((c, _mul(y * y, C))), _sum((_mul(y * z, C), _mul(-x, s))),
        _sum((_mul(z * x, C), _mul(-y, s))), _sum((_mul(z * y, C), _mul(x, s))), _sum((c, _mul(z * z, C))),
    ]


def _vec(a, ref: torch.Tensor) -> torch.Tensor:
    return torch.stack([x if torch.is_tensor(x) else torch.full_like(ref, x) for x in a], -1)


class HandKinematics:
    """Differentiable per-hand FK built from a HandSpec's MJCF (slide + hinge tree)."""

    def __init__(
        self,
        hand: HandSpec,
        side: str = "right",
        device: str | torch.device = "cpu",
        data_dir: Path | None = None,
        mjcf_path: str | Path | None = None,
    ) -> None:
        self.hand = hand
        self.side = side
        self.device = torch.device(device)
        xml = str(mjcf_path or hand.xml_path(side, data_dir))
        m = mujoco.MjModel.from_xml_path(xml)

        names = hand.joint_names(side)
        jname_to_idx = {n: i for i, n in enumerate(names)}
        bodies, parent, joint_idx, joint_type, axes, offs_p, offs_R = [], [], [], [], [], [], []
        mj_to_local = {0: -1}
        for b in range(1, m.nbody):
            name = m.body(b).name
            if m.body_jntnum[b] != 1:
                raise RuntimeError(f"{name}: expected 1 joint, got {m.body_jntnum[b]}")
            jid = m.body_jntadr[b]
            if np.any(m.jnt_pos[jid] != 0):
                raise RuntimeError(f"{name}: joint not at body origin")
            jt = int(m.jnt_type[jid])
            if jt not in (int(mujoco.mjtJoint.mjJNT_SLIDE), int(mujoco.mjtJoint.mjJNT_HINGE)):
                raise RuntimeError(f"{name}: unsupported joint type {jt}")
            mj_to_local[b] = len(bodies)
            bodies.append(name)
            parent.append(mj_to_local[m.body_parentid[b]])
            joint_idx.append(jname_to_idx[m.joint(jid).name])
            joint_type.append(SLIDE if jt == int(mujoco.mjtJoint.mjJNT_SLIDE) else HINGE)
            axes.append(m.jnt_axis[jid].copy())
            offs_p.append(m.body_pos[b].copy())
            offs_R.append(m.body_quat[b].copy())

        self.body_names = bodies
        self.parent = parent
        self.joint_idx = joint_idx
        self.joint_type = joint_type
        self.num_bodies = len(bodies)
        self.axes = torch.tensor(np.array(axes), dtype=torch.float32, device=self.device)
        self.off_p = torch.tensor(np.array(offs_p), dtype=torch.float32, device=self.device)
        self.off_R = quat_to_mat(torch.tensor(np.array(offs_R), dtype=torch.float32, device=self.device))

        site_body, site_pos = [], []
        for s in [hand.palm_site(side)] + hand.tip_sites(side):
            sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, s)
            if sid < 0:
                raise RuntimeError(f"site {s!r} not in {xml}")
            site_body.append(mj_to_local[m.site_bodyid[sid]])
            site_pos.append(m.site_pos[sid].copy())
        self.site_body = site_body
        self.site_pos = torch.tensor(np.array(site_pos), dtype=torch.float32, device=self.device)

        palm_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, hand.palm_site(side))
        self.palm_R = quat_to_mat(torch.tensor(m.site_quat[palm_sid].copy(), dtype=torch.float32, device=self.device))

        lo, hi = np.zeros(len(names)), np.zeros(len(names))
        for j in range(m.njnt):
            n = m.joint(j).name
            if n in jname_to_idx:
                lo[jname_to_idx[n]], hi[jname_to_idx[n]] = m.jnt_range[j]
        self.q_lo = torch.tensor(lo, dtype=torch.float32, device=self.device)
        self.q_hi = torch.tensor(hi, dtype=torch.float32, device=self.device)

        # Python float constants for component-wise compile-friendly chain folding
        self._c_off_p = [[float(v) for v in r] for r in self.off_p.tolist()]
        self._c_off_R = [[float(v) for v in R.flatten().tolist()] for R in self.off_R]
        self._c_axes = [[float(v) for v in r] for r in self.axes.tolist()]
        self._c_site_pos = [[float(v) for v in r] for r in self.site_pos.tolist()]
        self._c_palm_R = [float(v) for v in self.palm_R.flatten().tolist()]

    def _chain(self, q: torch.Tensor, qd: torch.Tensor | None, n: int, vel_upto: int):
        qs = q.unbind(-1)
        qds = qd.unbind(-1) if qd is not None else None
        P, Rs, V, W = [None] * n, [None] * n, [None] * n, [None] * n
        for i in range(n):
            par, j = self.parent[i], self.joint_idx[i]
            vel = i <= vel_upto
            if par < 0:
                pi, R_off = list(self._c_off_p[i]), list(self._c_off_R[i])
                vi, wi = [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
            else:
                Rp = Rs[par]
                pi = _add(P[par], _mv(Rp, self._c_off_p[i]))
                R_off = _mm(Rp, self._c_off_R[i])
                if vel:
                    vi = _add(V[par], _cross(W[par], _sub(pi, P[par])))
                    wi = W[par]
            if self.joint_type[i] == HINGE:
                Ri = _mm(R_off, _rodrigues(self._c_axes[i], qs[j]))
                if vel:
                    wi = _add(wi, _scale(_mv(R_off, self._c_axes[i]), qds[j]))
            else:
                axis_w = _mv(R_off, self._c_axes[i])
                pi = _add(pi, _scale(axis_w, qs[j]))
                if vel:
                    vi = _add(vi, _scale(axis_w, qds[j]))
                Ri = R_off
            P[i], Rs[i] = pi, Ri
            if vel:
                V[i], W[i] = vi, wi
        return P, Rs, V, W, qs[0]

    def _wrist_from_chain(self, P, Rs, V, W, b: int, ref: torch.Tensor):
        r = _mv(Rs[b], self._c_site_pos[0])
        return (
            _vec(_add(P[b], r), ref),
            _vec(_mm(Rs[b], self._c_palm_R), ref).unflatten(-1, (3, 3)),
            _vec(_add(V[b], _cross(W[b], r)), ref),
            _vec(W[b], ref),
        )

    def forward(self, q: torch.Tensor):
        """Return (body_p (..., N, 3), body_R (..., N, 3, 3), palm_p (..., 3), tip_p (..., 5, 3))."""
        P, Rs, _, _, ref = self._chain(q, None, self.num_bodies, -1)
        site_p = [_vec(_add(P[b], _mv(Rs[b], self._c_site_pos[k])), ref) for k, b in enumerate(self.site_body)]
        body_p = torch.stack([_vec(p, ref) for p in P], -2)
        body_R = torch.stack([_vec(R, ref).unflatten(-1, (3, 3)) for R in Rs], -3)
        return body_p, body_R, site_p[0], torch.stack(site_p[1:], -2)

    def wrist_pose_vel(self, q: torch.Tensor, qd: torch.Tensor):
        """Return palm-site (p, R, v, w)."""
        b = self.site_body[0]
        P, Rs, V, W, ref = self._chain(q, qd, b + 1, b)
        return self._wrist_from_chain(P, Rs, V, W, b, ref)

    def full(self, q: torch.Tensor, qd: torch.Tensor, all_vel: bool = False):
        """Single-pass wrist pose/vel + palm/tip sites (and optional site_v when all_vel=True)."""
        b = self.site_body[0]
        P, Rs, V, W, ref = self._chain(q, qd, self.num_bodies, self.num_bodies if all_vel else b)
        sites = [_add(P[k], _mv(Rs[k], self._c_site_pos[n])) for n, k in enumerate(self.site_body)]
        site_p = [_vec(x, ref) for x in sites]
        out = self._wrist_from_chain(P, Rs, V, W, b, ref) + (site_p[0], torch.stack(site_p[1:], -2))
        if all_vel:
            site_v = [_vec(_add(V[k], _cross(W[k], _sub(sites[n], P[k]))), ref) for n, k in enumerate(self.site_body)]
            return out + (torch.stack(site_v, -2),)
        return out

    def compute_cache(self, q: torch.Tensor, qd: torch.Tensor) -> KinCache:
        """Compute full body poses + wrist pose/vel + sites in one pass for downstream reuse."""
        b = self.site_body[0]
        P, Rs, V, W, ref = self._chain(q, qd, self.num_bodies, b)
        sites = [_add(P[k], _mv(Rs[k], self._c_site_pos[n])) for n, k in enumerate(self.site_body)]
        site_p = [_vec(x, ref) for x in sites]
        wp, wR, wv, ww = self._wrist_from_chain(P, Rs, V, W, b, ref)
        body_p = torch.stack([_vec(p, ref) for p in P], -2)
        body_R = torch.stack([_vec(R, ref).unflatten(-1, (3, 3)) for R in Rs], -3)
        return KinCache(body_p, body_R, wp, wR, wv, ww, site_p[0], torch.stack(site_p[1:], -2))
