"""Planner socket events -- the wire format between the planner and its UI.

Only the planner has a socket layer. It needs one for two reasons the executor
does not have: thinking arrives as a continuous token stream, and clarification
answers travel back the other way mid-reasoning. The executor's UI polls instead.

These models exist so the event names and payloads are declared once and exported
to JSON Schema for the frontend's TypeScript types, rather than being string
literals scattered across two codebases.
"""

from __future__ import annotations

import time
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from infinity_shared.graph.issues import ValidationIssue
from infinity_shared.graph.models import Workflow

__all__ = [
    "CLIENT_EVENTS",
    "SERVER_EVENTS",
    "Phase",
    "ClarificationQuestion",
    "QuestionOption",
    "SearchResult",
    "ValidationIssue",
    # client -> server
    "SessionStart",
    "SessionAnswer",
    "SessionRevise",
    "SessionCancel",
    # server -> client
    "SessionReady",
    "PhaseChanged",
    "ThinkingDelta",
    "ThinkingEnd",
    "AssistantDelta",
    "SearchStarted",
    "SearchResults",
    "ClarificationRequest",
    "GraphFinal",
    "GraphDraft",
    "ValidationFailed",
    "ErrorEvent",
    "SessionDone",
]

NAMESPACE = "/planner"


class Phase(str, Enum):
    """Coarse stage badge for the UI. Finer detail goes in the thinking stream."""

    understanding = "understanding"
    researching = "researching"
    clarifying = "clarifying"
    designing = "designing"
    validating = "validating"
    done = "done"


class _Event(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ts: float = Field(default_factory=time.time)


# --------------------------------------------------------------------------- #
# Client -> server
# --------------------------------------------------------------------------- #

#: Each connection has at most one session, so the server finds it by the
#: connection the event arrived on. The page sends no id at all.
_SESSION_ID_NOTE = "Optional and not used: the server keys sessions by connection"


class SessionStart(_Event):
    goal: str = Field(min_length=1, description="What the user wants the workflow to do")
    model: str | None = Field(None, description="Override the configured planning model")
    allow_web_search: bool = True
    max_clarification_rounds: int = Field(2, ge=0, le=5)


class SessionAnswer(_Event):
    """The user's reply to a clarification request."""

    session_id: str | None = Field(None, description=_SESSION_ID_NOTE)
    question_id: str
    answers: dict[str, Any] = Field(
        description="Keyed by question id; a value is a string or a list of strings"
    )


class SessionRevise(_Event):
    """Change an already-emitted graph without re-planning from scratch."""

    session_id: str | None = Field(None, description=_SESSION_ID_NOTE)
    instruction: str = Field(min_length=1)
    workflow: dict[str, Any] | None = Field(
        None,
        description="The workflow as edited by hand on the page; when given, the revise starts from it",
    )
    edits: list[str] | None = Field(
        None, description="Short notes of the hand edits, recorded in the change log"
    )


class SessionCancel(_Event):
    session_id: str | None = Field(None, description=_SESSION_ID_NOTE)


# --------------------------------------------------------------------------- #
# Server -> client
# --------------------------------------------------------------------------- #


class SessionReady(_Event):
    session_id: str
    model: str
    thinking_supported: bool = Field(
        description="False when the chosen model exposes no reasoning stream"
    )
    agent_count: int
    search_provider: str | None = None


class PhaseChanged(_Event):
    session_id: str
    phase: Phase


class ThinkingDelta(_Event):
    """A frame of reasoning text.

    Batched server-side into roughly 50ms frames. Emitting per token melts the
    browser on a twenty-thousand-token reasoning trace.
    """

    session_id: str
    text: str


class ThinkingEnd(_Event):
    session_id: str
    tokens: int | None = None


class AssistantDelta(_Event):
    """User-facing narration, as opposed to internal reasoning."""

    session_id: str
    text: str


class SearchStarted(_Event):
    session_id: str
    query: str
    provider: str


class SearchResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str
    url: str
    snippet: str | None = None
    content: str | None = Field(None, description="Extracted page text, when the provider returns it")


class SearchResults(_Event):
    session_id: str
    query: str
    provider: str
    results: list[SearchResult] = Field(default_factory=list)


class QuestionOption(BaseModel):
    model_config = ConfigDict(extra="forbid")

    value: str
    label: str
    description: str | None = None


class ClarificationQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    text: str
    kind: Literal["choice", "text"] = "choice"
    options: list[QuestionOption] = Field(default_factory=list)
    multi: bool = False
    optional: bool = False


class ClarificationRequest(_Event):
    """Questions are batched into one round so the user is not interrogated."""

    session_id: str
    question_id: str
    questions: list[ClarificationQuestion] = Field(min_length=1)
    round: int = Field(1, ge=1)


class GraphFinal(_Event):
    session_id: str
    workflow: Workflow
    warnings: list[ValidationIssue] = Field(default_factory=list)
    revision: int = Field(1, ge=1, description="Bumped by each accepted revise")


class GraphDraft(_Event):
    """The last try, when it still has problems after every correction attempt.

    Sent just before ``validation.failed``, so the page can draw the workflow with
    its problems marked instead of showing only a list of errors, and a revise can
    fix it. Never sent as ``graph.final``: it cannot run as it is.
    """

    session_id: str
    workflow: Workflow
    errors: list[ValidationIssue] = Field(default_factory=list)
    warnings: list[ValidationIssue] = Field(default_factory=list)


class ValidationFailed(_Event):
    """Emitted instead of a graph when self-correction runs out of attempts."""

    session_id: str
    errors: list[ValidationIssue] = Field(min_length=1)
    attempt: int
    max_attempts: int


class ErrorEvent(_Event):
    session_id: str | None = None
    code: str
    message: str


class SessionDone(_Event):
    session_id: str
    reason: Literal["completed", "cancelled", "failed", "timeout"]


CLIENT_EVENTS: dict[str, type[BaseModel]] = {
    "session.start": SessionStart,
    "session.answer": SessionAnswer,
    "session.revise": SessionRevise,
    "session.cancel": SessionCancel,
}

SERVER_EVENTS: dict[str, type[BaseModel]] = {
    "session.ready": SessionReady,
    "phase": PhaseChanged,
    "thinking.delta": ThinkingDelta,
    "thinking.end": ThinkingEnd,
    "assistant.delta": AssistantDelta,
    "search.started": SearchStarted,
    "search.results": SearchResults,
    "clarification.request": ClarificationRequest,
    "graph.final": GraphFinal,
    "graph.draft": GraphDraft,
    "validation.failed": ValidationFailed,
    "error": ErrorEvent,
    "session.done": SessionDone,
}
