"""Self-contained checkpoint I/O (embeds full TrainConfig alongside model weights)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from ..config import TrainConfig


def save_checkpoint(
    path: str | Path,
    cfg: TrainConfig,
    iteration: int,
    sim_steps: int,
    wm: torch.nn.Module,
    pi: torch.nn.Module,
    critic: torch.nn.Module,
    pi_ema: torch.nn.Module | None = None,
    opt_wm: torch.optim.Optimizer | None = None,
    opt_pi: torch.optim.Optimizer | None = None,
    opt_critic: torch.optim.Optimizer | None = None,
) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "format": "dexify_v1",
        "cfg": cfg.to_dict(),
        "iteration": int(iteration),
        "sim_steps": int(sim_steps),
        "wm": wm.state_dict(),
        "pi": (pi_ema if pi_ema is not None else pi).state_dict(),
        "critic": critic.state_dict(),
    }
    if pi_ema is not None:
        payload["pi_raw"] = pi.state_dict()
    if opt_wm is not None:
        payload["opt_wm"] = opt_wm.state_dict()
    if opt_pi is not None:
        payload["opt_pi"] = opt_pi.state_dict()
    if opt_critic is not None:
        payload["opt_critic"] = opt_critic.state_dict()
    tmp = p.with_suffix(p.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(p)
    return p


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> tuple[TrainConfig, dict[str, Any]]:
    raw = torch.load(path, map_location=map_location, weights_only=False)
    if raw.get("format") != "dexify_v1":
        raise ValueError(f"Unsupported checkpoint format {raw.get('format')!r} in {path}; expected 'dexify_v1'")
    cfg = TrainConfig.from_dict(raw["cfg"])
    return cfg, raw
