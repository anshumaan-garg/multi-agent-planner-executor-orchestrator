"""LM Studio, via its OpenAI-compatible server.

LM Studio exposes ``/v1/chat/completions`` with SSE streaming. Reasoning models
served through it are inconsistent about where the reasoning goes: some populate
``delta.reasoning_content``, some ``delta.reasoning``, and some just emit
``<think>`` inside ``delta.content``. All three are handled at once, which is why
an unrecognised model still works without anyone editing a table.

The context window is the one setting this adapter cannot pass on. LM Studio
fixes a model's context length when the model is loaded (in the app, or with
``lms load --context-length``), and its OpenAI-style endpoint has no per-request
field for it. ``context_window`` is accepted so both servers are built the same
way, and deliberately not sent.

LM Studio's grammar engine also refuses ``oneOf`` in a JSON schema ("oneOf
constraints are not supported"). Pydantic writes discriminated unions as
``oneOf``, the workflow schema's node list among them, so every schema is sent
with ``oneOf`` written as ``anyOf``. See ``_without_one_of``.

Nor can a request turn thinking off. ``think=False`` used to only hide the
thinking, and Qwen3-8B, asked for the planner's JSON at temperature 0.1, thought
for over 8,000 tokens without writing any (on a Mac, 13 Dec 2026). So when
thinking is off and the model has a switch for it (Qwen3's "/no_think"), the
switch is added to the last user message.
"""

from __future__ import annotations

import copy
import json
from collections.abc import AsyncIterator, Sequence
from typing import Any

import httpx

from infinity_shared.llm.base import (
    BaseProvider,
    Chunk,
    ContentDelta,
    LLMError,
    LLMTimeout,
    LLMUnavailable,
    Message,
    StreamDone,
    ThinkingDelta,
    ToolCall,
    ToolSpec,
    Usage,
    segments_to_chunks,
)
from infinity_shared.llm.thinking import ThinkingTagParser

__all__ = ["LMStudioProvider"]

_REASONING_KEYS = ("reasoning_content", "reasoning", "thinking")

# Where a JSON schema holds more schemas. Everything else (enum, const, default,
# examples, required...) holds data, and is copied as it is.
_SCHEMA_MAPS = ("properties", "patternProperties", "$defs", "definitions", "dependentSchemas")
_SCHEMA_LISTS = ("anyOf", "allOf", "oneOf", "prefixItems")
_SCHEMA_ONE = (
    "items", "additionalProperties", "additionalItems", "not", "if", "then", "else",
    "contains", "propertyNames", "unevaluatedItems", "unevaluatedProperties",
)


def _without_one_of(schema: Any) -> Any:
    """A copy of ``schema`` with every ``oneOf`` written as ``anyOf``.

    LM Studio's grammar engine refuses ``oneOf`` ("oneOf constraints are not
    supported"), which cost the planner its JSON constraint on a Mac on
    13 Dec 2026: the workflow schema's node list is a ``oneOf`` of four node
    kinds. For a grammar the two mean the same when the choices can't overlap,
    and pydantic's discriminated unions can't: each of the planner's node kinds
    requires a field the other three forbid. The answer is validated afterwards
    anyway.

    Only keyword positions change. A property that happens to be called
    "oneOf", or an ``enum`` or ``default`` value containing one, is left alone.
    A schema with both ``anyOf`` and ``oneOf`` keeps both, under ``allOf``. The
    input is not modified.
    """
    if isinstance(schema, list):  # the old tuple form of "items"
        return [_without_one_of(sub) for sub in schema]
    if not isinstance(schema, dict):
        return schema  # a true/false schema
    out: dict[str, Any] = {}
    for key, value in schema.items():
        if key in _SCHEMA_MAPS and isinstance(value, dict):
            out[key] = {name: _without_one_of(sub) for name, sub in value.items()}
        elif key in _SCHEMA_LISTS and isinstance(value, list):
            out[key] = [_without_one_of(sub) for sub in value]
        elif key in _SCHEMA_ONE:
            out[key] = _without_one_of(value)
        else:
            out[key] = copy.deepcopy(value)
    if "oneOf" in out:
        choices = out.pop("oneOf")
        if "anyOf" in out:
            out["allOf"] = [*out.get("allOf", []), {"anyOf": out.pop("anyOf")}, {"anyOf": choices}]
        else:
            out["anyOf"] = choices
    return out


class LMStudioProvider(BaseProvider):
    name = "lmstudio"

    def __init__(self, base_url: str = "http://localhost:1234", **kwargs: Any) -> None:
        # Accept either form; people paste the /v1 URL out of the LM Studio UI.
        base = base_url.rstrip("/")
        if base.endswith("/v1"):
            base = base[: -len("/v1")]
        super().__init__(base, **kwargs)

    async def list_models(self) -> list[str]:
        payload = await self._get_json("/v1/models")
        return [m["id"] for m in payload.get("data", []) if "id" in m]

    def _body(
        self,
        messages: Sequence[Message],
        *,
        model: str,
        tools: Sequence[ToolSpec] | None,
        json_schema: dict[str, Any] | None,
        temperature: float | None,
        max_tokens: int | None,
        think: bool | None = None,
    ) -> dict[str, Any]:
        wired = [m.wire() for m in messages]  # copies: the caller's messages stay as they are
        switch = self.profile(model).no_think_switch
        if think is False and switch:
            _add_to_last_user_message(wired, switch)
        body: dict[str, Any] = {
            "model": model,
            "messages": wired,
            "stream": True,
        }
        if temperature is not None:
            body["temperature"] = temperature
        if max_tokens is not None:
            body["max_tokens"] = max_tokens
        if tools:
            body["tools"] = [t.openai_wire() for t in tools]
        if json_schema is not None:
            # Grammar-constrained decoding. This is what makes the planner's
            # emit phase reliable rather than hopeful.
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": json_schema.get("title", "response"),
                    "strict": True,
                    "schema": _without_one_of(json_schema),
                },
            }
        return body

    async def stream(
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
        profile = self.profile(model)
        # The parser runs whenever the model uses tags, even when reasoning was
        # not requested: LM Studio has no switch to suppress them, so the only
        # way to keep "<think>" out of the answer is to parse and drop it.
        emit_thinking = think is not False
        parser = (
            ThinkingTagParser(tag=profile.tag, starts_open=profile.thinking_starts_open)
            if profile.uses_tag_parser
            else None
        )
        pending_tools: dict[int, dict[str, Any]] = {}
        finish_reason: str | None = None
        usage = Usage()

        body = self._body(
            messages,
            model=model,
            tools=tools,
            json_schema=json_schema,
            temperature=temperature,
            max_tokens=max_tokens,
            think=think,
        )

        try:
            async with self._client.stream(
                "POST",
                f"{self.base_url}/v1/chat/completions",
                headers=self.headers(),
                json=body,
            ) as response:
                if response.status_code >= 400:
                    detail = (await response.aread()).decode("utf-8", "replace")[:500]
                    raise LLMError(f"lmstudio returned {response.status_code}: {detail}")

                async for line in response.aiter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    payload = line[len("data:") :].strip()
                    if payload == "[DONE]":
                        break
                    try:
                        event = json.loads(payload)
                    except json.JSONDecodeError:
                        continue

                    if isinstance(event.get("usage"), dict):
                        usage = _usage(event["usage"])

                    for choice in event.get("choices", []):
                        finish_reason = choice.get("finish_reason") or finish_reason
                        delta = choice.get("delta") or {}

                        if profile.uses_reasoning_field and emit_thinking:
                            for key in _REASONING_KEYS:
                                text = delta.get(key)
                                if text:
                                    yield ThinkingDelta(text)

                        content = delta.get("content")
                        if content:
                            if parser is not None:
                                for chunk in segments_to_chunks(
                                    parser.feed(content), emit_thinking=emit_thinking
                                ):
                                    yield chunk
                            else:
                                yield ContentDelta(content)

                        for call in delta.get("tool_calls") or []:
                            _accumulate_tool_call(pending_tools, call)

        except httpx.ConnectError as exc:
            raise LLMUnavailable(
                f"cannot reach LM Studio at {self.base_url} -- is the server started?"
            ) from exc
        except httpx.TimeoutException as exc:
            raise LLMTimeout("LM Studio stopped responding mid-generation") from exc

        if parser is not None:
            for chunk in segments_to_chunks(parser.flush(), emit_thinking=emit_thinking):
                yield chunk

        for call in pending_tools.values():
            name = (call.get("function") or {}).get("name")
            if name:
                yield ToolCall(
                    name=name,
                    arguments=self._coerce_arguments((call.get("function") or {}).get("arguments")),
                    id=call.get("id"),
                )

        yield StreamDone(finish_reason=finish_reason, usage=usage)


def _add_to_last_user_message(wired: list[dict[str, Any]], switch: str) -> None:
    """Put ``switch`` at the end of the last user message, once.

    Qwen3 follows the most recent switch, so on a retry, where the conversation
    has grown, it has to be on the newest user message.
    """
    for message in reversed(wired):
        if message.get("role") == "user" and isinstance(message.get("content"), str):
            if not message["content"].rstrip().endswith(switch):
                message["content"] = f"{message['content'].rstrip()}\n\n{switch}"
            return


def _usage(raw: dict[str, Any]) -> Usage:
    details = raw.get("completion_tokens_details") or {}
    return Usage(
        prompt_tokens=raw.get("prompt_tokens"),
        completion_tokens=raw.get("completion_tokens"),
        thinking_tokens=details.get("reasoning_tokens"),
    )


def _accumulate_tool_call(pending: dict[int, dict[str, Any]], call: dict[str, Any]) -> None:
    """Tool calls stream in fragments: the name once, then arguments piecewise."""
    index = call.get("index", 0)
    slot = pending.setdefault(index, {"function": {"name": "", "arguments": ""}})
    if call.get("id"):
        slot["id"] = call["id"]
    fragment = call.get("function") or {}
    if fragment.get("name"):
        slot["function"]["name"] = fragment["name"]
    if fragment.get("arguments"):
        slot["function"]["arguments"] += fragment["arguments"]
