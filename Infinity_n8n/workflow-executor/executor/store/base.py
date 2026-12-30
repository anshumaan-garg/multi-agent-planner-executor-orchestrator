"""Where run state lives.

An interface for something with exactly one implementation, which needs
justifying. The reason is that v1 keeps runs in memory -- fine for a local tool,
and it loses everything on restart -- and the moment that becomes annoying the
fix should be one new class and one config line, not surgery on the scheduler.

So everything the API and the UI read goes through here. Nothing reaches into a
dictionary directly.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from infinity_shared.run.models import NodeState, RunState

__all__ = ["RunStore"]


class RunStore(ABC):
    @abstractmethod
    async def create(self, run: RunState) -> RunState:
        """Record a new run."""

    @abstractmethod
    async def get(self, run_id: str) -> RunState | None:
        """The current state, or None if this store has never seen it."""

    @abstractmethod
    async def list(self, limit: int = 50) -> list[RunState]:
        """Most recent first."""

    @abstractmethod
    async def update_run(self, run_id: str, **fields: Any) -> RunState | None:
        """Patch top-level run fields and bump the revision."""

    @abstractmethod
    async def put_node(self, run_id: str, state: NodeState) -> None:
        """Replace one node's state and bump the revision."""

    @abstractmethod
    async def mutate_node(self, run_id: str, node_id: str, **fields: Any) -> None:
        """Patch fields on one node, creating it if absent, and bump the revision."""

    @abstractmethod
    async def append_log(self, run_id: str, node_id: str, level: str, message: str) -> None:
        """Add a line to a node's log tail."""

    @abstractmethod
    async def set_progress(
        self, run_id: str, node_id: str, done: int, total: int | None
    ) -> None:
        """Update a node's progress counter."""
