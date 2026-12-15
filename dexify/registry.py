"""Lightweight component registry for pluggable Dexify modules."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any


class Registry:
    """Named registry of factories grouped by component kind."""

    KINDS = ("hand", "sim", "obs", "policy", "world_model", "critic", "reward", "trainer")

    def __init__(self) -> None:
        self._store: dict[str, dict[str, Any]] = {k: {} for k in self.KINDS}

    def register(self, kind: str, name: str, obj: Any | None = None) -> Callable | Any:
        if kind not in self._store:
            raise KeyError(f"Unknown registry kind {kind!r}; expected one of {self.KINDS}")

        def _decorator(target: Any) -> Any:
            self._store[kind][name] = target
            return target

        return _decorator(obj) if obj is not None else _decorator

    def get(self, kind: str, name: str) -> Any:
        if kind not in self._store:
            raise KeyError(f"Unknown registry kind {kind!r}")
        if name not in self._store[kind]:
            avail = sorted(self._store[kind].keys())
            raise KeyError(f"{kind!r} entry {name!r} not registered; available: {avail}")
        return self._store[kind][name]

    def list(self, kind: str) -> list[str]:
        return sorted(self._store[kind].keys())


REGISTRY = Registry()
