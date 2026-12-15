"""Multi-source JSON manifest and motion.pt loader."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
from pathlib import Path

import torch

from ..config import resolve_data_dir, resolve_path
from ..core.kinematics import HandKinematics
from ..robots.spec import HandSpec


def is_manifest(path: str | Path) -> bool:
    return str(path).endswith(".json")


def _resolve_source_path(raw_path: str, man_path: Path) -> Path:
    p = Path(raw_path)
    if p.is_absolute():
        return p
    # Prefer resolving relative paths against ancestor directories of the manifest
    for anc in man_path.parents:
        cand = anc / p
        if cand.exists():
            return cand.resolve()
    return resolve_path(p).resolve()


def cache_root(man_path: Path) -> Path:
    data_dir = resolve_data_dir()
    key = str(man_path.resolve())
    return data_dir / "manifest_cache" / f"{man_path.stem}_{hashlib.sha1(key.encode()).hexdigest()[:8]}"


def _assets_dir(src: dict, mdir: Path, man_path: Path) -> Path:
    if src.get("assets"):
        return _resolve_source_path(src["assets"], man_path)
    return mdir / "object_union"


def _keep_clips(mdir: Path, m: dict, drop: set[str], frac: float | None, drop_clips: set[str], prefix: str | None) -> dict:
    side = [("right", m["motion_object_slot_right"])]
    if "motion_object_slot_left" in m:
        side.append(("left", m["motion_object_slot_left"]))
    bad = torch.zeros(len(m["motion_filename"]), dtype=torch.bool)
    for h, sl in side:
        ids = [(mdir / d).resolve().name in drop or str((mdir / d).resolve()) in drop for d in m[f"{h}_object_mesh_dirs"]]
        bad |= torch.tensor(ids)[sl]
    if drop_clips:
        bad |= torch.tensor([(f"{prefix}_{n}" if prefix else n) in drop_clips for n in m["motion_filename"]])
    if frac is not None:
        g = torch.Generator().manual_seed(0)
        sl = m["motion_object_slot_right"]
        for o in sl[~bad].unique().tolist():
            idx = ((sl == o) & ~bad).nonzero()[:, 0]
            k = max(1, round(frac * len(idx)))
            bad[idx[torch.randperm(len(idx), generator=g)[k:]]] = True
    if not bad.any():
        return m
    keep = (~bad).nonzero()[:, 0]
    T = m["joint_pos"].shape[0]
    st, n = m["length_starts"][keep].long(), m["motion_num_frames"][keep].long()
    fr = torch.cat([torch.arange(a, a + b) for a, b in zip(st.tolist(), n.tolist())])
    r = {k: (v[fr] if torch.is_tensor(v) and v.shape[0] == T else v) for k, v in m.items()}
    for k, v in m.items():
        if torch.is_tensor(v) and v.shape[0] == len(bad) and v.shape[0] != T:
            r[k] = v[keep]
    r["motion_filename"] = [m["motion_filename"][i] for i in keep.tolist()]
    r["motion_num_frames"] = n
    r["length_starts"] = torch.cumsum(n, 0) - n
    return r


def to_bi(m: dict, park_path: Path, hand: HandSpec) -> dict:
    """Convert right-hand motion.pt to two-hand layout using parked left-hand joint poses."""
    nj = hand.num_joints
    if m["joint_pos"].shape[1] != nj or "left_object_mesh_dirs" in m:
        raise ValueError(f"single_to_bi expects a right-hand motion.pt with {nj} joints")
    if not park_path.exists():
        raise FileNotFoundError(f"{park_path} missing")
    park = torch.load(park_path, map_location="cpu", weights_only=False)
    if list(park["clip"]) != list(m["motion_filename"]):
        raise RuntimeError(f"{park_path} clip list mismatch")
    T = m["joint_pos"].shape[0]
    lens = m["motion_num_frames"].long()
    ql = torch.repeat_interleave(park["q"], lens, 0)
    kl = HandKinematics(hand, side="left", device="cpu")
    tip_cols = [m["mano_right_joint_names"].index(f"{f}_tip") for f in ("thumb", "index", "middle", "ring", "pinky")]
    wp, wR, _, _ = kl.wrist_pose_vel(ql, torch.zeros_like(ql))
    _, _, _, tips = kl.forward(ql)
    joints = wp[:, None].repeat(1, len(m["mano_right_joint_names"]), 1)
    joints[:, tip_cols] = tips
    z3 = torch.zeros(T, 3)
    res = dict(m)
    res.update(
        joint_pos=torch.cat((m["joint_pos"], ql), -1),
        joint_vel=torch.cat((m["joint_vel"], torch.zeros(T, nj)), -1),
        mano_left_wrist_pos=wp,
        mano_left_wrist_rot=wR,
        mano_left_wrist_vel=z3,
        mano_left_wrist_angvel=z3.clone(),
        mano_left_joints=joints,
        mano_left_joints_vel=torch.zeros_like(joints),
        obj_left_pos=m["obj_right_pos"],
        obj_left_rotmat=m["obj_right_rotmat"],
        obj_left_vel=m["obj_right_vel"],
        obj_left_angvel=m["obj_right_angvel"],
        tips_distance_left=torch.full((T, 5), 1.0),
        contact_contact_left=torch.zeros_like(m["contact_contact_right"]),
        contact_contact_pos_full_left=torch.zeros_like(m["contact_contact_pos_full_right"]),
        mano_left_joint_names=list(m["mano_right_joint_names"]),
        left_object_mesh_dirs=list(m["right_object_mesh_dirs"]),
        left_object_mesh_scales=list(m["right_object_mesh_scales"]),
        motion_object_slot_left=m["motion_object_slot_right"].clone(),
        hand_active=torch.tensor([[True, False]]).repeat(len(lens), 1),
    )
    return {k: v.float() if torch.is_tensor(v) and v.dtype == torch.float64 else v for k, v in res.items()}


def load_motion(path: str | Path, hand: HandSpec) -> tuple[dict, str]:
    """Load a plain motion.pt or merge a JSON data manifest on the fly."""
    resolved = resolve_path(path)
    if not is_manifest(resolved):
        return torch.load(resolved, map_location="cpu", weights_only=False), str(resolved.parent.resolve())
    man_path = resolved.resolve()
    man = json.loads(man_path.read_text())
    root = cache_root(man_path)
    (root / "objects").mkdir(parents=True, exist_ok=True)
    drop = set(man.get("drop_objects", []))
    dc = man.get("drop_clips")
    if isinstance(dc, str):
        drop_clips = set(_resolve_source_path(dc, man_path).read_text().split())
    else:
        drop_clips = set(dc or [])

    packs = []
    for src in man["sources"]:
        f = _resolve_source_path(src["path"], man_path)
        m = torch.load(f, map_location="cpu", weights_only=False)
        if src.get("single_to_bi"):
            m = to_bi(m, f.parent / "park_left.pt", hand)
        pre = src.get("prefix")
        m = _keep_clips(f.parent, m, drop, src.get("clip_frac"), drop_clips, pre)
        packs.append((src, f, m))

    assert len({m["ik_lag_shift"] for _, _, m in packs}) == 1, "sources have different ik_lag_shift"
    two = all("left_object_mesh_dirs" in m for _, _, m in packs)
    assert two or not any("left_object_mesh_dirs" in m for _, _, m in packs), "mix of 1-hand and 2-hand without single_to_bi"

    T0 = packs[0][2]["joint_pos"].shape[0]
    frame_keys = [k for k, v in packs[0][2].items() if torch.is_tensor(v) and v.shape[0] == T0]
    slot_of: dict[Path, int] = {}
    ids: list[str] = []
    dirs: list[str] = []
    scales: list[float] = []
    assets: list[tuple[str, int]] = []
    merged: dict[str, list[torch.Tensor]] = {k: [] for k in frame_keys}
    nf, ls, names, slots, slots_l, active, disks = [], [], [], [], [], [], []
    off = 0

    def get_slot(src, mdir, d, s, sslot):
        r = (mdir / d).resolve()
        if r not in slot_of:
            oid = f"{src['prefix']}_{r.name}" if src.get("prefix") else os.path.basename(os.path.normpath(d))
            assert oid not in ids, f"duplicate object id {oid}"
            link = root / "objects" / oid
            try:
                os.symlink(r, link)
            except FileExistsError:
                assert link.resolve() == r, f"{link} -> {link.resolve()} != {r}"
            slot_of[r] = len(dirs)
            ids.append(oid)
            dirs.append(f"objects/{oid}")
            scales.append(s)
            assets.append((str(_assets_dir(src, mdir, man_path)), sslot))
        return slot_of[r]

    for src, f, m in packs:
        mdir = f.parent
        used = set(m["motion_object_slot_right"].tolist())
        remap = [
            get_slot(src, mdir, d, s, i) if i in used else -1
            for i, (d, s) in enumerate(zip(m["right_object_mesh_dirs"], m["right_object_mesh_scales"]))
        ]
        for k in frame_keys:
            merged[k].append(m[k])
        nf.append(m["motion_num_frames"])
        ls.append(m["length_starts"] + off)
        off += m["joint_pos"].shape[0]
        pre = src.get("prefix")
        names += [f"{pre}_{n}" if pre else n for n in m["motion_filename"]]
        slots.append(torch.tensor(remap)[m["motion_object_slot_right"]])
        if two:
            used_l = set(m["motion_object_slot_left"].tolist())
            remap_l = [
                get_slot(src, mdir, d, s, i) if i in used_l else -1
                for i, (d, s) in enumerate(zip(m["left_object_mesh_dirs"], m["left_object_mesh_scales"]))
            ]
            slots_l.append(torch.tensor(remap_l)[m["motion_object_slot_left"]])
            active.append(m.get("hand_active", torch.ones(len(m["motion_filename"]), 2, dtype=torch.bool)))
        disks.append(m["support_disks"])

    assert len(set(names)) == len(names), "duplicate clip names across manifest sources"
    D = max(d.shape[1] for d in disks)
    res = {k: torch.cat(v) for k, v in merged.items()}
    res.update(
        motion_num_frames=torch.cat(nf),
        length_starts=torch.cat(ls),
        motion_filename=names,
        mano_right_joint_names=packs[0][2]["mano_right_joint_names"],
        right_object_mesh_dirs=dirs,
        right_object_mesh_scales=scales,
        motion_object_slot_right=torch.cat(slots),
        support_disks=torch.cat([torch.cat((d, torch.zeros(d.shape[0], D - d.shape[1], 5)), 1) for d in disks]),
        ik_lag_shift=packs[0][2]["ik_lag_shift"],
        manifest=str(man_path),
        manifest_assets=assets,
    )
    if man.get("sdf_pack_pool"):
        res["sdf_pack_pool"] = [
            str(cache_root(_resolve_source_path(p, man_path)) / ".sdf_pack") for p in man["sdf_pack_pool"]
        ]
    if two:
        res.update(
            mano_left_joint_names=packs[0][2]["mano_left_joint_names"],
            left_object_mesh_dirs=list(dirs),
            left_object_mesh_scales=list(scales),
            motion_object_slot_left=torch.cat(slots_l),
        )
        if any("hand_active" in m for _, _, m in packs):
            res["hand_active"] = torch.cat(active)
    return res, str(root)


def ensure_assets(motion) -> str:
    """Build or reuse merged object_union/{assets.pt, object_body_assets.usda} for a manifest."""
    out = Path(motion.root) / "object_union"
    out.mkdir(parents=True, exist_ok=True)
    stamp = json.dumps(
        {
            "assets": motion.manifest_assets,
            "mtimes": {a: os.path.getmtime(Path(a) / "assets.pt") for a, _ in motion.manifest_assets},
        },
        sort_keys=True,
    )
    with open(out / ".lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        if (out / "stamp.json").exists() and (out / "stamp.json").read_text() == stamp and (out / "assets.pt").exists():
            return str(out)
        cache: dict[str, list] = {}
        parts: list[dict] = []
        kmax: dict[str, int] = {}
        for s, (adir, sslot) in enumerate(motion.manifest_assets):
            if adir not in cache:
                cache[adir] = torch.load(Path(adir) / "assets.pt", map_location="cpu", weights_only=False)["parts"]
            mine = [dict(p, slot=s) for p in cache[adir] if int(p["slot"]) == sslot]
            assert mine, f"{adir}/assets.pt missing slot {sslot}"
            parts += mine
            kmax[adir] = max(kmax.get(adir, 0), max(int(p["part"]) for p in mine) + 1)
        usd_src = max(kmax, key=kmax.get)
        tmp = out / "assets.pt.tmp"
        torch.save({"parts": parts}, tmp)
        os.replace(tmp, out / "assets.pt")
        shutil.copyfile(Path(usd_src) / "object_body_assets.usda", out / "object_body_assets.usda")
        (out / "stamp.json").write_text(stamp)
    return str(out)
