"""Per-object inertial properties and lightweight on-disk cache (.obj_cache/)."""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

import mujoco
import numpy as np
import torch

OBJ_CACHE = ".obj_cache"


def obj_cached(obj_dir: str, name: str, deps: tuple[str, ...], fn: Callable[[], Any]) -> Any:
    p = os.path.join(obj_dir, OBJ_CACHE, name + ".pt")
    try:
        dep_t = [os.path.getmtime(os.path.join(obj_dir, x)) for x in deps if os.path.exists(os.path.join(obj_dir, x))]
        if os.path.getmtime(p) >= max(dep_t or [0.0]):
            return torch.load(p, map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, ValueError, EOFError):
        pass
    v = fn()
    try:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        tmp = f"{p}.{os.getpid()}.tmp"
        torch.save(v, tmp)
        os.replace(tmp, p)
    except OSError:
        pass
    return v


def object_inertial(obj_dir: str) -> tuple[float, list[float], list[list[float]]]:
    """(mass, CoM, 3x3 inertia in mesh frame) compiled from <obj_dir>/mjcf/object.xml."""

    def _compute():
        m = mujoco.MjModel.from_xml_path(f"{obj_dir}/mjcf/object.xml")
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, m.body_iquat[1])
        R = R.reshape(3, 3)
        return float(m.body_mass[1]), m.body_ipos[1].tolist(), (R @ np.diag(m.body_inertia[1]) @ R.T).tolist()

    return tuple(obj_cached(obj_dir, "object_inertial", ("mjcf/object.xml", "mjcf/meshes"), _compute))
