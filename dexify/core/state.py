"""Compile-safe structured tensor containers (NamedTuples) shared across A, B, and Next.

Using NamedTuples of pure tensors lets torch.compile trace through all hot loops without
Python dict overhead or graph breaks, while cleanly scaling across H hands and K objects.
"""

from __future__ import annotations

from typing import NamedTuple

import torch

from .rotations import mat_to_quat, quat_to_mat


class SimState(NamedTuple):
    """Canonical physical state for H hands (1 or 2) and K rigid/articulated objects.

    Shapes (with arbitrary leading batch dimensions ``...``):
      q, qd:             (..., H, J)
      obj_pos:           (..., K, 3)
      obj_rot:           (..., K, 3, 3)
      obj_vel:           (..., K, 3)
      obj_angvel:        (..., K, 3)
      artic_q, artic_qd: optional (..., K, A) for articulated objects (None for rigid scenes)
    """

    q: torch.Tensor
    qd: torch.Tensor
    obj_pos: torch.Tensor
    obj_rot: torch.Tensor
    obj_vel: torch.Tensor
    obj_angvel: torch.Tensor
    artic_q: torch.Tensor | None = None
    artic_qd: torch.Tensor | None = None

    @property
    def num_hands(self) -> int:
        return self.q.shape[-2]

    @property
    def num_joints(self) -> int:
        return self.q.shape[-1]

    @property
    def num_objects(self) -> int:
        return self.obj_pos.shape[-2]

    @property
    def batch_shape(self) -> torch.Size:
        return self.q.shape[:-2]

    def flatten(self) -> torch.Tensor:
        """Pack into a flat buffer vector (..., 2*H*J + 13*K [+ 2*K*A]) using wxyz quaternions."""
        lead = self.batch_shape
        parts = [
            self.q.reshape(*lead, -1),
            self.qd.reshape(*lead, -1),
            self.obj_pos.reshape(*lead, -1),
            mat_to_quat(self.obj_rot).reshape(*lead, -1),
            self.obj_vel.reshape(*lead, -1),
            self.obj_angvel.reshape(*lead, -1),
        ]
        if self.artic_q is not None and self.artic_qd is not None:
            parts.append(self.artic_q.reshape(*lead, -1))
            parts.append(self.artic_qd.reshape(*lead, -1))
        return torch.cat(parts, dim=-1)

    @classmethod
    def unflatten(
        cls,
        flat: torch.Tensor,
        num_hands: int,
        num_joints: int,
        num_objects: int = 1,
        num_artic: int = 0,
    ) -> SimState:
        lead = flat.shape[:-1]
        hj = num_hands * num_joints
        sizes = [hj, hj, 3 * num_objects, 4 * num_objects, 3 * num_objects, 3 * num_objects]
        if num_artic > 0:
            sizes.extend([num_objects * num_artic, num_objects * num_artic])
        chunks = flat.split(sizes, dim=-1)
        q = chunks[0].reshape(*lead, num_hands, num_joints)
        qd = chunks[1].reshape(*lead, num_hands, num_joints)
        obj_pos = chunks[2].reshape(*lead, num_objects, 3)
        obj_rot = quat_to_mat(chunks[3].reshape(*lead, num_objects, 4))
        obj_vel = chunks[4].reshape(*lead, num_objects, 3)
        obj_angvel = chunks[5].reshape(*lead, num_objects, 3)
        artic_q = chunks[6].reshape(*lead, num_objects, num_artic) if num_artic > 0 else None
        artic_qd = chunks[7].reshape(*lead, num_objects, num_artic) if num_artic > 0 else None
        return cls(q, qd, obj_pos, obj_rot, obj_vel, obj_angvel, artic_q, artic_qd)


class KinCache(NamedTuple):
    """Per-hand forward kinematics outputs reused across obs, WM features, and rewards."""

    body_p: torch.Tensor  # (..., B, 3)
    body_R: torch.Tensor  # (..., B, 3, 3)
    wrist_p: torch.Tensor  # (..., 3)
    wrist_R: torch.Tensor  # (..., 3, 3)
    wrist_v: torch.Tensor  # (..., 3)
    wrist_w: torch.Tensor  # (..., 3)
    palm_p: torch.Tensor  # (..., 3)
    tip_p: torch.Tensor  # (..., 5, 3)


class ActionCtx(NamedTuple):
    """Action history passed into reward terms (rate, wrist_rate, jerk)."""

    a_used: torch.Tensor
    a_prev: torch.Tensor
    a_prev2: torch.Tensor | None = None
    first: torch.Tensor | None = None
    ep_step: torch.Tensor | None = None


class StepOutcome(NamedTuple):
    """Unified simulation / imagination transition metrics."""

    reward: torch.Tensor
    terminated: torch.Tensor
    soft_term: torch.Tensor
    obj_pos_err: torch.Tensor
    obj_rot_err: torch.Tensor
