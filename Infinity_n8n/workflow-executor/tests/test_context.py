"""Tests for what an agent is handed while it runs: the model gate and credentials.

The model server is faked at the HTTP layer, so what is checked is what would be
sent, not whether a model answers.
"""

from __future__ import annotations

import json

import httpx
import pytest
from infinity_shared.llm import user

from executor.context import LLMGate


# --------------------------------------------------------------------------- #
# The model gate
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_the_llm_gate_sends_the_configured_context_window(settings):
    # EXECUTOR_LLM_CONTEXT_WINDOW used to be read and never sent, so Ollama ran
    # the llm_* agents with its own default whatever it was set to.
    settings.llm_provider = "ollama"
    settings.llm_context_window = 16_384
    bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        lines = [{"message": {"content": "ok"}}, {"done": True}]
        return httpx.Response(200, content="".join(json.dumps(x) + "\n" for x in lines))

    gate = LLMGate(settings)
    try:
        async with gate.acquire() as provider:
            provider._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
            assert await provider.complete([user("hi")], model=gate.model) == "ok"
    finally:
        await gate.aclose()

    assert bodies[0]["options"]["num_ctx"] == 16_384


@pytest.mark.asyncio
async def test_llm_backend_moves_the_llm_gate_to_ollama_cloud(settings):
    # One shared switch for both services. The local model and context settings
    # stay as they are for when it is switched back.
    settings.llm_backend = "ollama-cloud"
    settings.ollama_api_key = "secret-key"
    settings.ollama_cloud_model = "glm-5.2"
    settings.llm_model = "qwen3:8b"
    settings.llm_context_window = 16_384
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        lines = [{"message": {"content": '```json\n{"n": 2}\n```'}}, {"done": True}]
        return httpx.Response(200, content="".join(json.dumps(x) + "\n" for x in lines))

    gate = LLMGate(settings)
    try:
        assert gate.model == "glm-5.2"
        async with gate.acquire() as provider:
            assert provider.name == "ollama-cloud"
            provider._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
            answer = await provider.complete_json(
                [user("n?")], model=gate.model, json_schema={"type": "object"}
            )
    finally:
        await gate.aclose()

    assert answer == {"n": 2}
    body = json.loads(requests[0].content)
    assert str(requests[0].url) == "https://ollama.com/api/chat"
    assert requests[0].headers["authorization"] == "Bearer secret-key"
    assert body["model"] == "glm-5.2"
    assert "format" not in body and "num_ctx" not in body.get("options", {})
