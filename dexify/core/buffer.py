"""(time, env) GPU ring replay buffer for Dyna world-model windows, real critic windows, and BPTT starts."""

from __future__ import annotations

import torch


class ReplayBuffer:
    def __init__(
        self,
        capacity: int,
        num_envs: int,
        state_dim: int,
        action_dim: int,
        xi_dim: int,
        device: str | torch.device,
    ) -> None:
        self.T = int(capacity)
        self.N = int(num_envs)
        self.device = torch.device(device)
        self.ptr = 0
        self.size = 0
        self.fields = {
            "s": (state_dim, torch.float32),
            "s1": (state_dim, torch.float32),
            "a": (action_dim, torch.float32),
            "a_prev": (action_dim, torch.float32),
            "xi": (xi_dim, torch.float32),
            "f": ((), torch.long),
            "ep_step": ((), torch.long),
            "done": ((), torch.bool),
            "r": ((), torch.float32),
        }
        self.d: dict[str, torch.Tensor] = {}
        for k, (dim, dt) in self.fields.items():
            shape = (self.T, self.N) + ((dim,) if isinstance(dim, int) else dim)
            self.d[k] = torch.zeros(shape, dtype=dt, device=self.device)
        self.trunc = torch.zeros((self.T, self.N), dtype=torch.bool, device=self.device)
        self.real_envs: torch.Tensor | None = None

    def add(self, tr: dict[str, torch.Tensor]) -> None:
        for k in self.fields:
            self.d[k][self.ptr] = tr[k]
        self.trunc[self.ptr] = False
        self.ptr = (self.ptr + 1) % self.T
        self.size = min(self.size + 1, self.T)

    def mark_truncated_last(self) -> None:
        if self.size > 0:
            last = (self.ptr - 1) % self.T
            self.d["done"][last] = True
            self.trunc[last] = True

    def _row(self, age: torch.Tensor) -> torch.Tensor:
        return (self.ptr - self.size + age) % self.T

    def windows(self, batch_size: int, k: int) -> dict[str, torch.Tensor]:
        t0 = torch.randint(0, self.size - k + 1, (batch_size,), device=self.device)
        env = torch.randint(0, self.N, (batch_size,), device=self.device)
        rows = self._row(t0.unsqueeze(-1) + torch.arange(k, device=self.device))
        e = env.unsqueeze(-1).expand_as(rows)
        out = {key: self.d[key][rows, e] for key in ("s", "s1", "a", "xi", "f", "done")}
        d = out["done"].float()
        out["mask"] = torch.cumprod(torch.cat((torch.ones(batch_size, 1, device=self.device), 1.0 - d[:, :-1]), -1), -1)
        return out

    def recent_windows(self, batch_size: int, k: int, recent: int) -> dict[str, torch.Tensor]:
        lo = max(0, self.size - recent - k)
        t0 = torch.randint(lo, self.size - k + 1, (batch_size,), device=self.device)
        if self.real_envs is None:
            env = torch.randint(0, self.N, (batch_size,), device=self.device)
        else:
            env = self.real_envs[torch.randint(0, len(self.real_envs), (batch_size,), device=self.device)]
        rows = self._row(t0.unsqueeze(-1) + torch.arange(k, device=self.device))
        e = env.unsqueeze(-1).expand_as(rows)
        out = {key: self.d[key][rows, e] for key in ("s", "s1", "xi", "f", "done", "r")}
        out["trunc"] = self.trunc[rows, e]
        return out

    def starts(self, batch_size: int, hist: int) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        age = torch.randint(0, self.size, (batch_size,), device=self.device)
        env = torch.randint(0, self.N, (batch_size,), device=self.device)
        row = self._row(age)
        ep_step = self.d["ep_step"][row, env]
        back = torch.arange(hist - 1, -1, -1, device=self.device)
        back = torch.minimum(torch.minimum(back.unsqueeze(0), ep_step.unsqueeze(-1)), age.unsqueeze(-1))
        hrows = self._row(age.unsqueeze(-1) - back)
        henv = env.unsqueeze(-1).expand_as(hrows)
        start = {k: self.d[k][row, env] for k in ("s", "a_prev", "xi", "f", "ep_step")}
        hist_d = {k: self.d[k][hrows, henv] for k in ("s", "a_prev", "xi", "f")}
        return start, hist_d
