"""One interface over LM Studio and Ollama.

Both services use this, but they use different amounts of it. The planner needs
the whole thing -- streaming reasoning, tool calls, cancellation mid-generation.
The executor's ``llm_*`` agents only ever call :meth:`complete` or
:meth:`complete_json`, which is why those live here as concrete helpers over the
stream rather than being reimplemented per agent.

Cancellation is deliberately real. ``stream`` is an async generator wrapping an
open HTTP response, so cancelling the consuming task closes the connection and
the model server stops generating. Merely ignoring the output would leave a local
model burning the laptop's battery for another minute.
"""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict, Field

from infinity_shared.llm.profiles import ModelProfile, profile_for

__all__ = [
    "BaseProvider",
    "Chunk",
    "ContentDelta",
    "LLMError",
    "LLMTimeout",
    "LLMUnavailable",
    "Message",
    "StreamDone",
    "ThinkingDelta",
    "ToolCall",
    "ToolSpec",
    "Usage",
    "loads_lenient",
    "segments_to_chunks",
    "system",
    "user",
    "assistant",
]


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #


class LLMError(Exception):
    """The model server refused or failed a request."""


class LLMUnavailable(LLMError):
    """The model server could not be reached at all."""


class LLMTimeout(LLMError):
    """The model server accepted the request but stopped responding."""


# --------------------------------------------------------------------------- #
# Messages and tools
# --------------------------------------------------------------------------- #


class Message(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: str = Field(pattern=r"^(system|user|assistant|tool)$")
    content: str = ""
    name: str | None = None
    tool_call_id: str | None = None
    tool_calls: list[dict[str, Any]] | None = None

    def wire(self) -> dict[str, Any]:
        return self.model_dump(exclude_none=True)


def system(content: str) -> Message:
    return Message(role="system", content=content)


def user(content: str) -> Message:
    return Message(role="user", content=content)


def assistant(content: str) -> Message:
    return Message(role="assistant", content=content)


class ToolSpec(BaseModel):
    """A tool offered to the model, in JSON Schema form."""

    model_config = ConfigDict(extra="forbid")

    name: str
    description: str
    parameters: dict[str, Any] = Field(default_factory=lambda: {"type": "object", "properties": {}})

    def openai_wire(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


# --------------------------------------------------------------------------- #
# Stream chunks
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ThinkingDelta:
    """Reasoning text. Shown in the thinking panel, never in the answer."""

    text: str


@dataclass(frozen=True)
class ContentDelta:
    """Answer text."""

    text: str


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict[str, Any]
    id: str | None = None


@dataclass(frozen=True)
class Usage:
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    thinking_tokens: int | None = None


@dataclass(frozen=True)
class StreamDone:
    finish_reason: str | None = None
    usage: Usage = field(default_factory=Usage)


Chunk = ThinkingDelta | ContentDelta | ToolCall | StreamDone


def segments_to_chunks(segments: Iterable[Any], *, emit_thinking: bool) -> Iterator[Chunk]:
    """Turn tag-parser segments into stream chunks.

    ``emit_thinking=False`` drops the reasoning instead of forwarding it -- but
    the parser still has to have run. A model that uses ``<think>`` tags emits
    them whether or not anyone asked for reasoning, so skipping the parse would
    put the tags straight into the answer.
    """
    for segment in segments:
        if segment.channel == "thinking":
            if emit_thinking:
                yield ThinkingDelta(segment.text)
        else:
            yield ContentDelta(segment.text)


_FENCE = re.compile(r"```(?:json)?\s*\n?(.*?)```", re.DOTALL)


def loads_lenient(raw: str) -> Any:
    """``json.loads``, after unwrapping what a model wraps JSON in.

    With no grammar holding it to the schema, a model will often put the JSON
    in a code fence or after a sentence. Clean JSON parses on the first try, so
    this costs nothing then. Raises the first JSONDecodeError if nothing parses.
    """
    try:
        return json.loads(raw)
    except json.JSONDecodeError as first:
        candidates = [m.group(1).strip() for m in _FENCE.finditer(raw)]
        for opening, closing in ("{}", "[]"):
            start, end = raw.find(opening), raw.rfind(closing)
            if 0 <= start < end:
                candidates.append(raw[start : end + 1])
        for text in candidates:
            try:
                return json.loads(text)
            except json.JSONDecodeError:
                continue
        raise first


# --------------------------------------------------------------------------- #
# Provider
# --------------------------------------------------------------------------- #


class BaseProvider(ABC):
    """Shared plumbing for the local model servers."""

    #: Short name used in logs and shown in the UI.
    name: str = "base"

    def __init__(
        self,
        base_url: str,
        *,
        api_key: str | None = None,
        timeout: float = 600.0,
        connect_timeout: float = 5.0,
        client: httpx.AsyncClient | None = None,
        context_window: int | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        #: Tokens of context to ask the server for, on every request. Set once
        #: per provider rather than per call: a server that sizes its KV cache
        #: per request (Ollama) reloads the model whenever the size changes.
        #: Whether it can be sent at all depends on the server -- see each one.
        self.context_window = context_window
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            timeout=httpx.Timeout(timeout, connect=connect_timeout),
        )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def __aenter__(self) -> BaseProvider:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    def headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def profile(self, model: str) -> ModelProfile:
        return profile_for(model)

    def constrains(self, model: str) -> bool:
        """Whether a ``json_schema`` for ``model`` is enforced by the server.

        False means the schema is only written into the prompt (Ollama cloud),
        so the answer can come back in a code fence or after a sentence.
        """
        return True

    # -- to implement ------------------------------------------------------- #

    @abstractmethod
    async def list_models(self) -> list[str]:
        """Model ids the server currently has available."""

    @abstractmethod
    def stream(
        self,
        messages: Sequence[Message],
        *,
        model: str,
        tools: Sequence[ToolSpec] | None = None,
        json_schema: dict[str, Any] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        think: bool | None = None,
    ) -> AsyncIterator[Chunk]:
        """Stream a completion.

        ``json_schema`` switches on grammar-constrained decoding, which is what
        makes the planner's graph-emitting phase reliable on small local models.
        """

    # -- the thin path the executor's agents use ---------------------------- #

    async def complete(
        self,
        messages: Sequence[Message],
        *,
        model: str,
        temperature: float | None = None,
        max_tokens: int | None = None,
        **kwargs: Any,
    ) -> str:
        """Collect the answer, discarding any reasoning."""
        parts: list[str] = []
        async for chunk in self.stream(
            messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            think=False,
            **kwargs,
        ):
            if isinstance(chunk, ContentDelta):
                parts.append(chunk.text)
        return "".join(parts).strip()

    async def complete_json(
        self,
        messages: Sequence[Message],
        *,
        model: str,
        json_schema: dict[str, Any],
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> Any:
        """Constrained generation, parsed.

        Grammar constraint makes malformed JSON very unlikely, but a model that
        hits its token limit can still be cut off mid-object, so the parse error
        is reported with the raw text attached rather than bubbling up as a bare
        JSONDecodeError. A server that only puts the schema in the prompt can
        wrap the JSON in a code fence or a sentence, so those are unwrapped.
        """
        raw = await self.complete(
            messages,
            model=model,
            json_schema=json_schema,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        try:
            return loads_lenient(raw)
        except json.JSONDecodeError as exc:
            preview = raw[:400] + ("..." if len(raw) > 400 else "")
            raise LLMError(
                f"{self.name} returned text that is not valid JSON ({exc}); got: {preview}"
            ) from exc

    # -- helpers for subclasses --------------------------------------------- #

    async def _get_json(self, path: str) -> Any:
        try:
            response = await self._client.get(f"{self.base_url}{path}", headers=self.headers())
            response.raise_for_status()
            return response.json()
        except httpx.ConnectError as exc:
            raise LLMUnavailable(
                f"cannot reach {self.name} at {self.base_url} -- is it running?"
            ) from exc
        except httpx.TimeoutException as exc:
            raise LLMTimeout(f"{self.name} timed out on {path}") from exc
        except httpx.HTTPStatusError as exc:
            raise LLMError(
                f"{self.name} returned {exc.response.status_code} for {path}"
            ) from exc

    @staticmethod
    def _coerce_arguments(raw: Any) -> dict[str, Any]:
        """Tool arguments arrive as a JSON string from some servers, a dict from others."""
        if isinstance(raw, dict):
            return raw
        if isinstance(raw, str):
            try:
                parsed = json.loads(raw or "{}")
            except json.JSONDecodeError:
                return {"_raw": raw}
            return parsed if isinstance(parsed, dict) else {"_value": parsed}
        return {}
