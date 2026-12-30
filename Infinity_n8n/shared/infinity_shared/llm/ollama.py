"""Ollama, via its native ``/api/chat`` endpoint, on this machine or on ollama.com.

Ollama differs from LM Studio in three ways that matter here: the stream is
newline-delimited JSON rather than SSE, reasoning comes back in
``message.thinking`` when the request sets ``think: true``, and constrained output
uses a ``format`` field holding the schema directly instead of OpenAI's
``response_format`` wrapper.

The native endpoint is used rather than Ollama's OpenAI-compatible shim because
the shim drops the thinking field, which is the one thing the planner most needs.

The same API runs on ollama.com ("Ollama cloud"), for models too big for a
laptop. :class:`OllamaCloudProvider` handles what is different there: it needs
an API key, it sizes each model's context itself, and its docs say cloud models
do not support structured outputs. So the schema goes into the prompt instead,
and the answer is parsed leniently. A cloud model run through a signed-in local
Ollama (a name ending in ``cloud``) gets the same treatment.

Ollama docs: https://docs.ollama.com/cloud
"""

from __future__ import annotations

import json
import os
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

__all__ = [
    "CLOUD_URL",
    "KEYS_URL",
    "OllamaCloudProvider",
    "OllamaProvider",
    "is_cloud_model",
    "schema_instruction",
]

CLOUD_URL = "https://ollama.com"
KEYS_URL = "https://ollama.com/settings/keys"
CLOUD_MODELS_URL = "https://ollama.com/api/tags"


def is_cloud_model(model: str) -> bool:
    """Whether a local Ollama name is for a model that runs on ollama.com.

    Such names end in ``cloud``: ``gpt-oss:120b-cloud``, ``gemma4:cloud``.
    """
    name = model.strip().lower()
    return name.endswith(":cloud") or name.endswith("-cloud")


def schema_instruction(schema: dict[str, Any]) -> str:
    """The prompt text that stands in for a schema the server cannot apply."""
    return (
        "Answer with one JSON object and nothing else: no explanation, no code "
        "fence. It must match this JSON Schema:\n"
        + json.dumps(schema, separators=(",", ":"))
    )


def _add_to_prompt(wired: list[dict[str, Any]], text: str) -> None:
    """Put ``text`` at the end of the last user message, or add one."""
    for message in reversed(wired):
        if message.get("role") == "user" and isinstance(message.get("content"), str):
            message["content"] = f"{message['content'].rstrip()}\n\n{text}"
            return
    wired.append({"role": "user", "content": text})


def _cannot_think(detail: str) -> bool:
    # Ollama's words for a model with no thinking support, e.g.
    # '"qwen3-coder:30b" does not support thinking'. The profile goes by name,
    # and a name can say qwen3 about a model that cannot think.
    return "not support thinking" in detail.lower()


class OllamaProvider(BaseProvider):
    name = "ollama"
    #: How messages name this server.
    label = "Ollama"

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        *,
        structured_output: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(base_url, **kwargs)
        #: Whether this server takes a JSON schema in ``format``. When it does
        #: not, the schema is written into the prompt instead.
        self.structured_output = structured_output

    def constrains(self, model: str) -> bool:
        return self.structured_output and not is_cloud_model(model)

    async def list_models(self) -> list[str]:
        payload = await self._get_json("/api/tags")
        return [m["name"] for m in payload.get("models", []) if "name" in m]

    def _body(
        self,
        messages: Sequence[Message],
        *,
        model: str,
        tools: Sequence[ToolSpec] | None,
        json_schema: dict[str, Any] | None,
        temperature: float | None,
        max_tokens: int | None,
        think: bool | None,
        num_ctx: int | None,
    ) -> dict[str, Any]:
        wired = [m.wire() for m in messages]  # copies: the caller's messages stay as they are
        constrain = json_schema is not None and self.constrains(model)
        if json_schema is not None and not constrain:
            _add_to_prompt(wired, schema_instruction(json_schema))

        body: dict[str, Any] = {
            "model": model,
            "messages": wired,
            "stream": True,
        }

        options: dict[str, Any] = {}
        if temperature is not None:
            options["temperature"] = temperature
        if max_tokens is not None:
            options["num_predict"] = max_tokens
        if num_ctx is not None:
            options["num_ctx"] = num_ctx
        if options:
            body["options"] = options

        if tools:
            body["tools"] = [t.openai_wire() for t in tools]
        if constrain:
            body["format"] = json_schema
        if think is not None:
            body["think"] = think
        return body

    # -- messages a subclass can change ------------------------------------- #

    def _unreachable(self) -> str:
        return f"cannot reach Ollama at {self.base_url} -- is `ollama serve` running?"

    def _refused(self, status: int, detail: str) -> str:
        return f"ollama returned {status}: {detail}"

    def _check_ready(self) -> None:
        """Raise before a request that cannot work. Nothing to check locally."""

    # -- the request -------------------------------------------------------- #

    async def _open(self, body: dict[str, Any]) -> httpx.Response:
        """Start the streamed request and return the open response.

        A model that cannot think is asked once more without ``think``.
        """
        request = self._client.build_request(
            "POST", f"{self.base_url}/api/chat", headers=self.headers(), json=body
        )
        response = await self._client.send(request, stream=True)
        if response.status_code < 400:
            return response
        detail = (await response.aread()).decode("utf-8", "replace")[:500]
        await response.aclose()
        if "think" in body and _cannot_think(detail):
            return await self._open({k: v for k, v in body.items() if k != "think"})
        raise LLMError(self._refused(response.status_code, detail))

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
        num_ctx: int | None = None,
    ) -> AsyncIterator[Chunk]:
        self._check_ready()
        profile = self.profile(model)

        # Only ask for thinking when the model actually has it; sending
        # think: true to a model without reasoning support is an error in Ollama.
        want_think = think
        if want_think is None:
            want_think = True if profile.emits_thinking else None

        # Parse tags regardless of what was requested. Ollama's think:false
        # suppresses the thinking field, but a model can still wrap reasoning in
        # tags inside content, and that must never reach the answer.
        emit_thinking = think is not False
        parser = (
            ThinkingTagParser(tag=profile.tag, starts_open=profile.thinking_starts_open)
            if profile.uses_tag_parser
            else None
        )
        finish_reason: str | None = None
        usage = Usage()

        body = self._body(
            messages,
            model=model,
            tools=tools,
            json_schema=json_schema,
            temperature=temperature,
            max_tokens=max_tokens,
            think=want_think,
            # Ollama sizes the context per request and falls back to its own
            # small default when told nothing, so the configured window is sent
            # every time.
            num_ctx=num_ctx if num_ctx is not None else self.context_window,
        )

        try:
            response = await self._open(body)
            try:
                async for line in response.aiter_lines():
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        continue

                    if event.get("error"):
                        raise LLMError(f"{self.label}: {event['error']}")

                    message = event.get("message") or {}

                    thinking = message.get("thinking")
                    if thinking and emit_thinking:
                        yield ThinkingDelta(thinking)

                    content = message.get("content")
                    if content:
                        if parser is not None:
                            for chunk in segments_to_chunks(
                                parser.feed(content), emit_thinking=emit_thinking
                            ):
                                yield chunk
                        else:
                            yield ContentDelta(content)

                    for call in message.get("tool_calls") or []:
                        function = call.get("function") or {}
                        if function.get("name"):
                            yield ToolCall(
                                name=function["name"],
                                arguments=self._coerce_arguments(function.get("arguments")),
                                id=call.get("id"),
                            )

                    if event.get("done"):
                        finish_reason = event.get("done_reason") or "stop"
                        usage = Usage(
                            prompt_tokens=event.get("prompt_eval_count"),
                            completion_tokens=event.get("eval_count"),
                        )
            finally:
                await response.aclose()

        except httpx.ConnectError as exc:
            raise LLMUnavailable(self._unreachable()) from exc
        except httpx.TimeoutException as exc:
            raise LLMTimeout(f"{self.label} stopped responding mid-generation") from exc

        if parser is not None:
            for chunk in segments_to_chunks(parser.flush(), emit_thinking=emit_thinking):
                yield chunk

        yield StreamDone(finish_reason=finish_reason, usage=usage)


class OllamaCloudProvider(OllamaProvider):
    """Ollama's hosted models, called directly on ollama.com with an API key."""

    name = "ollama-cloud"
    label = "Ollama cloud"

    def __init__(
        self,
        base_url: str = CLOUD_URL,
        *,
        api_key: str | None = None,
        structured_output: bool = False,
        **kwargs: Any,
    ) -> None:
        # The cloud sizes each model's context itself; num_ctx is a setting for
        # a model loaded on this machine.
        kwargs.pop("context_window", None)
        super().__init__(
            base_url,
            api_key=api_key or os.environ.get("OLLAMA_API_KEY") or None,
            structured_output=structured_output,
            **kwargs,
        )

    def _check_ready(self) -> None:
        if not self.api_key:
            raise LLMUnavailable(
                f"Ollama cloud needs an API key. Make one at {KEYS_URL} and set "
                "OLLAMA_API_KEY."
            )

    def _unreachable(self) -> str:
        return f"cannot reach Ollama cloud at {self.base_url} -- is this machine online?"

    def _refused(self, status: int, detail: str) -> str:
        text = f"Ollama cloud returned {status}: {detail}"
        if status in (401, 403):
            return f"{text} -- the API key was refused. Check OLLAMA_API_KEY ({KEYS_URL})."
        if status == 404:
            return (
                f"{text} -- the cloud has no model by that name. Set "
                f"OLLAMA_CLOUD_MODEL to one listed at {CLOUD_MODELS_URL}."
            )
        if status == 429:
            return (
                f"{text} -- too many requests. Wait, or check your plan's usage "
                "limits at https://ollama.com/pricing."
            )
        return text
