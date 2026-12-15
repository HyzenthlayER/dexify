"""Protocols for WorldModel, Policy, and Critic modules."""

from __future__ import annotations

from typing import Any, Protocol

import torch


class WorldModelProtocol(Protocol):
    def prepare_context(self) -> Any: ...
    def step(
        self,
        S: Any,
        a: torch.Tensor,
        f: torch.Tensor,
        xi: torch.Tensor,
        kc: Any = None,
        sg: Any = None,
        obj_table: torch.Tensor | None = None,
    ) -> Any: ...
    def state_error(self, S_hat: Any, S: Any) -> torch.Tensor: ...


class PolicyProtocol(Protocol):
    action_chunk: int
    def forward(self, obs_hist: torch.Tensor, goal: torch.Tensor, a_ref: torch.Tensor, shape: torch.Tensor | None = None) -> torch.Tensor: ...


class CriticProtocol(Protocol):
    def forward(self, x: torch.Tensor) -> torch.Tensor: ...
