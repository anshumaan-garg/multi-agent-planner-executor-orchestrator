"""Executor exceptions.

Split by who is at fault, because that determines what happens next: a
``RegistryError`` means the code is wrong and should fail at import; a
``GraphInvalid`` means the submitted workflow is wrong and should come back as a
structured 400; an ``AgentFailed`` means this attempt failed and the scheduler
should decide whether to retry, route, or give up.
"""

from __future__ import annotations

from infinity_shared.graph.issues import ValidationIssue
from infinity_shared.graph.expressions import ExpressionError

__all__ = [
    "AgentFailed",
    "CredentialMissing",
    "ExecutorError",
    "ExpressionError",
    "GraphInvalid",
    "NodeTimeout",
    "RegistryError",
    "RunCancelled",
]


class ExecutorError(Exception):
    """Base class for everything this project raises."""


class RegistryError(ExecutorError):
    """An agent is declared wrongly, or the one asked for does not exist."""


class GraphInvalid(ExecutorError):
    """A submitted workflow did not validate against this executor's registry.

    Carries the individual issues so the caller gets a list it can act on rather
    than one flattened sentence.
    """

    def __init__(self, issues: list[ValidationIssue]) -> None:
        self.issues = issues
        errors = [i for i in issues if i.severity == "error"]
        summary = "; ".join(i.render() for i in errors[:5])
        if len(errors) > 5:
            summary += f" (and {len(errors) - 5} more)"
        super().__init__(summary or "workflow failed validation")


class AgentFailed(ExecutorError):
    """An agent raised while running. The scheduler decides what happens next."""

    def __init__(self, message: str, *, node_id: str | None = None, agent: str | None = None):
        self.node_id = node_id
        self.agent = agent
        super().__init__(message)


class NodeTimeout(AgentFailed):
    """A node exceeded its timeout."""


class CredentialMissing(ExecutorError):
    """A graph referenced a credential this executor has no value for."""


class RunCancelled(ExecutorError):
    """The run was cancelled while this node was in flight."""
