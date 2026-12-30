"""Test doubles for the planner.

The model is scripted rather than real. That is not a compromise -- what needs
testing here is the machinery around the model: that reasoning is forwarded in
batched frames, that a clarification suspends the loop and resumes on an answer,
that a validation failure is fed back and retried, that cancelling actually
stops. None of that becomes more true for having consulted a real 8B model, and
all of it becomes untestable and slow.

Named uniquely rather than living in conftest, because both projects have a
``tests`` directory and ``tests.conftest`` resolves to whichever one pytest saw
first when the suites run together.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from typing import Any

from infinity_shared.llm import (
    BaseProvider,
    Chunk,
    ContentDelta,
    Message,
    StreamDone,
    ThinkingDelta,
    ToolCall,
)
from infinity_shared.search import SearchProvider, SearchResult

MANIFEST_PATH = (
    Path(__file__).resolve().parent.parent.parent
    / "shared"
    / "contracts"
    / "agents.manifest.json"
)


class Turn:
    """One scripted model response."""

    def __init__(
        self,
        *,
        thinking: str = "",
        content: str = "",
        tool: tuple[str, dict[str, Any]] | None = None,
        json_body: Any = None,
    ) -> None:
        self.thinking = thinking
        self.content = content if json_body is None else json.dumps(json_body)
        self.tool = tool


def _chunks(text: str, size: int = 12) -> list[str]:
    return [text[i : i + size] for i in range(0, len(text), size)] if text else []


class ScriptedProvider(BaseProvider):
    """A model that says exactly what the test tells it to."""

    name = "scripted"

    def __init__(self, turns: Sequence[Turn]) -> None:
        self.turns = list(turns)
        self.calls: list[dict[str, Any]] = []
        self._index = 0

    async def list_models(self) -> list[str]:
        return ["scripted-model"]

    async def aclose(self) -> None:
        return None

    async def stream(  # type: ignore[override]
        self,
        messages: Sequence[Message],
        *,
        model: str,
        tools: Sequence[Any] | None = None,
        json_schema: dict[str, Any] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        think: bool | None = None,
    ) -> AsyncIterator[Chunk]:
        self.calls.append(
            {
                "messages": [m.model_dump() for m in messages],
                "model": model,
                "tools": [t.name for t in (tools or [])],
                "json_schema": json_schema,
                "max_tokens": max_tokens,
                "think": think,
            }
        )

        turn = (
            self.turns[self._index]
            if self._index < len(self.turns)
            else Turn(content="(nothing more to say)")
        )
        self._index += 1

        # Emitted in small pieces, because the frame batching and the tag parser
        # only misbehave when text arrives split up.
        for piece in _chunks(turn.thinking):
            yield ThinkingDelta(piece)
        for piece in _chunks(turn.content):
            yield ContentDelta(piece)
        if turn.tool:
            yield ToolCall(name=turn.tool[0], arguments=turn.tool[1], id="call_1")
        yield StreamDone(finish_reason="stop")


class ScriptedSearch(SearchProvider):
    name = "scripted-search"
    returns_content = True

    def __init__(
        self, results: list[SearchResult] | None = None, error: Exception | None = None
    ) -> None:
        self.results = results or []
        self.error = error
        self.queries: list[str] = []

    @property
    def configured(self) -> bool:
        return True

    async def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
        self.queries.append(query)
        if self.error:
            raise self.error
        return self.results[:max_results]

    async def aclose(self) -> None:
        return None


class Recorder:
    """Collects what the session would have sent over the socket."""

    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []

    async def __call__(self, event: str, payload: dict[str, Any]) -> None:
        self.events.append((event, payload))

    def names(self) -> list[str]:
        return [name for name, _ in self.events]

    def of(self, name: str) -> list[dict[str, Any]]:
        return [payload for event, payload in self.events if event == name]

    def first(self, name: str) -> dict[str, Any] | None:
        found = self.of(name)
        return found[0] if found else None

    def text_of(self, name: str) -> str:
        return "".join(p.get("text", "") for p in self.of(name))


#: A small workflow that validates against the real shipped manifest, so the
#: tests exercise the actual validator rather than a permissive stand-in.
GOOD_GRAPH: dict[str, Any] = {
    "version": "1.0",
    "id": "wf_test",
    "name": "Fetch and shorten",
    "nodes": [
        {
            "id": "seed",
            "kind": "agent",
            "agent": "set_value",
            "label": "The URL",
            "inputs": {"value": {"value": "https://example.com"}},
        },
        {
            "id": "page",
            "kind": "agent",
            "agent": "fetch_page",
            "label": "Read it",
            "inputs": {"url": {"from": "seed", "path": "output.value"}},
        },
    ],
    "edges": [{"id": "e1", "source": "seed", "target": "page", "kind": "data"}],
}
