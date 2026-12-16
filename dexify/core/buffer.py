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
            "a_prev2": (action_dim, torch.float32),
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
        self.valid = torch.ones((self.T, self.N), dtype=torch.bool, device=self.device)
        self.real_envs: torch.Tensor | None = None
        # Device mirrors of the ring extent. The samplers read them instead of the Python ints, so a
        # sampler recorded in a CUDA graph draws from the live extent at every replay.
        self.ptr_dev = torch.zeros((), dtype=torch.long, device=self.device)
        self.size_dev = torch.zeros((), dtype=torch.long, device=self.device)

    def _sync_extent(self) -> None:
        self.ptr_dev.fill_(self.ptr)
        self.size_dev.fill_(self.size)

    def add(self, tr: dict[str, torch.Tensor]) -> None:
        for k in self.fields:
            val = tr[k] if k in tr else tr["a_prev"]
            self.d[k][self.ptr] = val
        self.trunc[self.ptr] = False
        self.valid[self.ptr] = tr["valid"] if "valid" in tr else True
        self.advance()

    def add_at(self, tr: dict[str, torch.Tensor], row: torch.Tensor) -> None:
        """``add`` into the row ``row``, a device scalar: for a collect step recorded in a CUDA graph.
        Indexing with a scalar tensor synchronizes, so the row goes in as a one-element index."""
        row = row.unsqueeze(0)
        for k in self.fields:
            val = tr[k] if k in tr else tr["a_prev"]
            self.d[k].index_copy_(0, row, val.unsqueeze(0))
        self.trunc.index_copy_(0, row, torch.zeros_like(tr["f"], dtype=torch.bool).unsqueeze(0))
        valid = tr["valid"] if "valid" in tr else torch.ones_like(tr["f"], dtype=torch.bool)
        self.valid.index_copy_(0, row, valid.unsqueeze(0))

    def advance(self) -> None:
        """Move past the row written last: the host half of ``add_at``."""
        self.ptr = (self.ptr + 1) % self.T
        self.size = min(self.size + 1, self.T)
        self._sync_extent()

    def mark_truncated_last(self) -> None:
        if self.size > 0:
            last = (self.ptr - 1) % self.T
            self.trunc[last] |= ~self.d["done"][last]
            self.d["done"][last] = True

    def _uniform(self, n: int, high) -> torch.Tensor:
        """``n`` uniform integers in [0, high). ``high`` may be a device scalar, so this replays in a CUDA graph."""
        return torch.floor(torch.rand(n, device=self.device) * high).long()

    def _row(self, age: torch.Tensor) -> torch.Tensor:
        return (self.ptr_dev - self.size_dev + age) % self.T

    def windows(self, batch_size: int, k: int) -> dict[str, torch.Tensor]:
        t0 = self._uniform(batch_size, self.size_dev - k + 1)
        env = self._uniform(batch_size, self.N)
        rows = self._row(t0.unsqueeze(-1) + torch.arange(k, device=self.device))
        e = env.unsqueeze(-1).expand_as(rows)
        out = {key: self.d[key][rows, e] for key in ("s", "s1", "a", "xi", "f", "done")}
        out["valid"] = self.valid[rows, e]
        d = out["done"].float()
        alive = torch.cumprod(torch.cat((torch.ones(batch_size, 1, device=self.device), 1.0 - d[:, :-1]), -1), -1)
        out["mask"] = alive * out["valid"].float()
        return out

    def recent_windows(self, batch_size: int, k: int, recent: int) -> dict[str, torch.Tensor]:
        max_t0 = (self.size_dev - k).clamp_min(0)
        lo = torch.minimum((self.size_dev - recent).clamp_min(0), max_t0)
        t0 = lo + self._uniform(batch_size, max_t0 - lo + 1)
        if self.real_envs is None:
            env = self._uniform(batch_size, self.N)
        else:
            env = self.real_envs[self._uniform(batch_size, len(self.real_envs))]
        rows = self._row(t0.unsqueeze(-1) + torch.arange(k, device=self.device))
        e = env.unsqueeze(-1).expand_as(rows)
        out = {key: self.d[key][rows, e] for key in ("s", "s1", "xi", "f", "done", "r")}
        out["trunc"] = self.trunc[rows, e]
        out["valid"] = self.valid[rows, e]
        return out

    def starts(self, batch_size: int, hist: int) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        age = self._uniform(batch_size, self.size_dev)
        env = self._uniform(batch_size, self.N)
        row = self._row(age)
        ep_step = self.d["ep_step"][row, env]
        back = torch.arange(hist - 1, -1, -1, device=self.device)
        back = torch.minimum(torch.minimum(back.unsqueeze(0), ep_step.unsqueeze(-1)), age.unsqueeze(-1))
        hrows = self._row(age.unsqueeze(-1) - back)
        henv = env.unsqueeze(-1).expand_as(hrows)
        start = {k: self.d[k][row, env] for k in ("s", "a_prev", "a_prev2", "xi", "f", "ep_step")}
        start["valid"] = self.valid[row, env]
        hist_d = {k: self.d[k][hrows, henv] for k in ("s", "a_prev", "xi", "f")}
        hist_d["valid"] = self.valid[hrows, henv]
        return start, hist_d
