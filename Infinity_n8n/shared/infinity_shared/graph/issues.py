"""What a validator found.

Lives with the graph rather than with the socket events, even though the planner
sends these over a socket. The dependency runs one way: validation is a property
of a graph, and the event layer is one of several things that happen to carry the
result. Putting it the other way round makes the graph package depend on the
transport, which is both wrong and a circular import.

The rendering is one terse line on purpose. These are fed back to the planning
model so it can correct itself, and a model does better with fifteen short errors
naming the alternative than with three paragraphs of prose.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict

__all__ = ["ValidationIssue"]


class ValidationIssue(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str
    message: str
    node_id: str | None = None
    field: str | None = None
    severity: Literal["error", "warning"] = "error"

    def render(self) -> str:
        where = f" at node {self.node_id}" if self.node_id else ""
        field = f" (field {self.field})" if self.field else ""
        return f"[{self.code}]{where}{field}: {self.message}"
