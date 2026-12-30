"""Run state -- everything the executor knows about an execution in flight.

This is the whole payload of ``GET /runs/{id}``. Because the executor has no
socket layer, this object *is* the transport: the UI polls it and re-renders. So
it has to carry enough that a poll snapshot is genuinely informative, not just a
status word.

``revision`` is what makes polling cheap. It increments on every mutation, so a
client that already has revision 41 can skip re-rendering when the poll returns 41
again -- which is most polls during a slow LLM call.

``logs`` and ``progress`` are what make polling *feel* live. A node that reports
nothing for ninety seconds looks frozen no matter how often you ask; a node that
appends "fetched 12/50" looks like it is working. That distinction is a property
of the agents, not the transport.
"""

from __future__ import annotations

import time
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

__all__ = [
    "LogLevel",
    "LogLine",
    "NodeState",
    "NodeStatus",
    "Progress",
    "RunState",
    "RunStatus",
    "WebhookPayload",
    "TERMINAL_NODE_STATUSES",
    "TERMINAL_RUN_STATUSES",
]


class NodeStatus(str, Enum):
    pending = "pending"
    running = "running"
    succeeded = "succeeded"
    failed = "failed"
    skipped = "skipped"  # a branch was not taken
    cancelled = "cancelled"


class RunStatus(str, Enum):
    queued = "queued"
    running = "running"
    succeeded = "succeeded"
    failed = "failed"
    cancelled = "cancelled"


TERMINAL_NODE_STATUSES = frozenset(
    {NodeStatus.succeeded, NodeStatus.failed, NodeStatus.skipped, NodeStatus.cancelled}
)
TERMINAL_RUN_STATUSES = frozenset(
    {RunStatus.succeeded, RunStatus.failed, RunStatus.cancelled}
)


class LogLevel(str, Enum):
    debug = "debug"
    info = "info"
    warning = "warning"
    error = "error"


class LogLine(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ts: float = Field(default_factory=time.time)
    level: LogLevel = LogLevel.info
    message: str


class Progress(BaseModel):
    """Optional counter an agent can report while it works."""

    model_config = ConfigDict(extra="forbid")

    done: int = Field(ge=0)
    total: int | None = Field(None, ge=0)

    @property
    def fraction(self) -> float | None:
        if not self.total:
            return None
        return min(1.0, self.done / self.total)


class NodeState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    node_id: str
    agent: str | None = Field(None, description="None for control nodes")
    status: NodeStatus = NodeStatus.pending
    attempt: int = Field(0, description="0 on the first try, 1 after one retry")
    iteration: int | None = Field(
        None, description="Which foreach item / while pass this state belongs to"
    )
    started_at: float | None = None
    ended_at: float | None = None
    resolved_inputs: dict[str, Any] | None = Field(
        None, description="What the bindings actually evaluated to -- the key debugging view"
    )
    output: Any | None = None
    error: str | None = None
    logs: list[LogLine] = Field(default_factory=list)
    progress: Progress | None = None

    @property
    def duration_ms(self) -> float | None:
        if self.started_at is None:
            return None
        end = self.ended_at if self.ended_at is not None else time.time()
        return (end - self.started_at) * 1000.0

    @property
    def is_terminal(self) -> bool:
        return self.status in TERMINAL_NODE_STATUSES


class RunState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str
    workflow_id: str
    workflow_name: str
    status: RunStatus = RunStatus.queued
    revision: int = Field(0, description="Bumped on every mutation, so pollers can skip no-ops")
    started_at: float | None = None
    ended_at: float | None = None
    nodes: dict[str, NodeState] = Field(default_factory=dict)
    error: str | None = None

    @property
    def duration_ms(self) -> float | None:
        if self.started_at is None:
            return None
        end = self.ended_at if self.ended_at is not None else time.time()
        return (end - self.started_at) * 1000.0

    @property
    def is_terminal(self) -> bool:
        return self.status in TERMINAL_RUN_STATUSES

    def counts(self) -> dict[str, int]:
        """Status tally, for a progress bar over the whole run."""
        tally = {status.value: 0 for status in NodeStatus}
        for node in self.nodes.values():
            tally[node.status.value] += 1
        return tally

    def outputs(self) -> dict[str, Any]:
        return {
            node_id: state.output
            for node_id, state in self.nodes.items()
            if state.status is NodeStatus.succeeded
        }

    def failures(self) -> list[NodeState]:
        return [n for n in self.nodes.values() if n.status is NodeStatus.failed]


class WebhookPayload(BaseModel):
    """Fired outward on node completion when RUN_WEBHOOK_URL is configured.

    Carries a summary rather than the full output: a node can return megabytes,
    and this is a notification, not a data channel. Anything that wants the real
    output can fetch the run.
    """

    model_config = ConfigDict(extra="forbid")

    run_id: str
    workflow_id: str
    node_id: str
    agent: str | None = None
    status: NodeStatus
    duration_ms: float | None = None
    output_summary: str | None = Field(None, description="Truncated preview of the output")
    error: str | None = None
    ts: float = Field(default_factory=time.time)
