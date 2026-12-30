"""Run state held in memory.

Everything is lost on restart. That is the accepted trade for v1: within a single
process the "store the output and pass it forward" behaviour works exactly as it
should, and the UI polling this gets a complete picture -- there is just no
history once the process ends.

Two details matter more than they look:

``revision`` is bumped on every mutation. It is what makes polling cheap: a UI
holding revision 41 can skip re-rendering when the poll returns 41 again, which
is most polls during a slow model call.

Log tails are capped. A ``while`` loop running two hundred iterations of a
chatty agent would otherwise grow without limit in a process that never restarts.
"""

from __future__ import annotations

import asyncio
import time
from collections import OrderedDict
from typing import Any

from infinity_shared.run.models import LogLevel, LogLine, NodeState, Progress, RunState

from executor.store.base import RunStore

__all__ = ["InMemoryRunStore"]

#: Per node. Old lines are dropped from the front.
MAX_LOG_LINES = 500

#: Runs kept before the oldest is evicted.
MAX_RUNS = 200


class InMemoryRunStore(RunStore):
    def __init__(self, max_runs: int = MAX_RUNS, max_log_lines: int = MAX_LOG_LINES) -> None:
        self._runs: OrderedDict[str, RunState] = OrderedDict()
        self._lock = asyncio.Lock()
        self._max_runs = max_runs
        self._max_log_lines = max_log_lines

    async def create(self, run: RunState) -> RunState:
        async with self._lock:
            self._runs[run.run_id] = run
            self._runs.move_to_end(run.run_id)
            while len(self._runs) > self._max_runs:
                self._runs.popitem(last=False)
            return run

    async def get(self, run_id: str) -> RunState | None:
        async with self._lock:
            run = self._runs.get(run_id)
            # A copy, so a caller iterating a run cannot observe it changing
            # underneath as the scheduler writes.
            return run.model_copy(deep=True) if run else None

    async def list(self, limit: int = 50) -> list[RunState]:
        async with self._lock:
            runs = list(self._runs.values())[-limit:]
            return [run.model_copy(deep=True) for run in reversed(runs)]

    async def update_run(self, run_id: str, **fields: Any) -> RunState | None:
        async with self._lock:
            run = self._runs.get(run_id)
            if run is None:
                return None
            for key, value in fields.items():
                setattr(run, key, value)
            run.revision += 1
            return run.model_copy(deep=True)

    async def put_node(self, run_id: str, state: NodeState) -> None:
        async with self._lock:
            run = self._runs.get(run_id)
            if run is None:
                return
            run.nodes[state.node_id] = state
            run.revision += 1

    async def mutate_node(self, run_id: str, node_id: str, **fields: Any) -> None:
        async with self._lock:
            run = self._runs.get(run_id)
            if run is None:
                return
            node = run.nodes.get(node_id)
            if node is None:
                node = NodeState(node_id=node_id)
                run.nodes[node_id] = node
            for key, value in fields.items():
                setattr(node, key, value)
            run.revision += 1

    async def append_log(self, run_id: str, node_id: str, level: str, message: str) -> None:
        async with self._lock:
            run = self._runs.get(run_id)
            if run is None:
                return
            node = run.nodes.setdefault(node_id, NodeState(node_id=node_id))
            node.logs.append(LogLine(ts=time.time(), level=LogLevel(level), message=message))
            if len(node.logs) > self._max_log_lines:
                del node.logs[: -self._max_log_lines]
            run.revision += 1

    async def set_progress(
        self, run_id: str, node_id: str, done: int, total: int | None
    ) -> None:
        async with self._lock:
            run = self._runs.get(run_id)
            if run is None:
                return
            node = run.nodes.setdefault(node_id, NodeState(node_id=node_id))
            node.progress = Progress(done=done, total=total)
            run.revision += 1
