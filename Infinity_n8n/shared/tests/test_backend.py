"""LLM_BACKEND, Ollama cloud, and what changes when a server cannot apply a schema.

No server is involved: the HTTP layer is faked, as in test_llm.py.
"""

from __future__ import annotations

import json

import httpx
import pytest

from infinity_shared.llm import (
    DEFAULT_CLOUD_MODEL,
    LLMError,
    LLMUnavailable,
    OllamaCloudProvider,
    OllamaProvider,
    loads_lenient,
    make_provider,
    normalise_backend,
    resolve_backend,
    user,
)


def ndjson(*events: dict) -> bytes:
    return "".join(json.dumps(e) + "\n" for e in events).encode()


ANSWER = ndjson({"message": {"content": '{"a": 1}'}}, {"done": True})
SCHEMA = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}


def fake_http(provider, *replies: tuple[int, bytes]) -> list[httpx.Request]:
    """Answer each request with the next (status, body), the last one from then on."""
    queue = list(replies) or [(200, ANSWER)]
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        status, body = queue.pop(0) if len(queue) > 1 else queue[0]
        return httpx.Response(status, content=body)

    provider._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return seen


async def drain(provider, **kwargs) -> str:
    text = []
    async for chunk in provider.stream([user("hi")], **kwargs):
        text.append(getattr(chunk, "text", ""))
    return "".join(text)


def body_of(request: httpx.Request) -> dict:
    return json.loads(request.content)


# --------------------------------------------------------------------------- #
# LLM_BACKEND
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "backend,provider,base_url,cloud_model,expected",
    [
        # Not set: each service's own setting, as before.
        (None, "ollama", None, None, ("ollama", None, "qwen3:8b")),
        ("", "lmstudio", "http://box:1234", None, ("lmstudio", "http://box:1234", "qwen3:8b")),
        # Set: it wins, and a base URL meant for the other server is dropped.
        ("ollama-cloud", "ollama", "http://box:11434", None, ("ollama-cloud", None, DEFAULT_CLOUD_MODEL)),
        ("lmstudio", "ollama", "http://box:11434", None, ("lmstudio", None, "qwen3:8b")),
        # Same server: its base URL is kept.
        ("ollama", "ollama", "http://box:11434", None, ("ollama", "http://box:11434", "qwen3:8b")),
        # On the cloud, OLLAMA_CLOUD_MODEL names the model.
        (" Ollama-Cloud ", "ollama", None, "kimi-k2.6", ("ollama-cloud", None, "kimi-k2.6")),
        # A service set to ollama-cloud on its own works the same way.
        (None, "ollama-cloud", None, None, ("ollama-cloud", None, DEFAULT_CLOUD_MODEL)),
    ],
)
def test_llm_backend_picks_the_server_for_a_service(backend, provider, base_url, cloud_model, expected):
    chosen = resolve_backend(
        backend=backend,
        provider=provider,
        base_url=base_url,
        model="qwen3:8b",
        cloud_model=cloud_model,
        api_key="k",
    )
    assert (chosen.provider, chosen.base_url, chosen.model) == expected
    # The key only goes to the cloud.
    assert chosen.api_key == ("k" if chosen.cloud else None)


def test_an_unknown_llm_backend_is_refused_with_the_choices():
    with pytest.raises(ValueError, match="ollama, ollama-cloud, lmstudio"):
        normalise_backend("vllm")


def test_the_api_key_is_kept_out_of_the_backends_repr():
    chosen = resolve_backend(
        backend="ollama-cloud", provider="ollama", base_url=None, model="m", api_key="secret"
    )
    assert "secret" not in repr(chosen)


# --------------------------------------------------------------------------- #
# Ollama cloud
# --------------------------------------------------------------------------- #


def test_make_provider_builds_the_cloud_provider_at_ollama_com():
    provider = make_provider("ollama-cloud", api_key="k", context_window=32_768)
    assert isinstance(provider, OllamaCloudProvider)
    assert provider.base_url == "https://ollama.com"
    # The cloud sizes each model's context itself.
    assert provider.context_window is None
    assert not provider.constrains("gpt-oss:120b")


def test_the_cloud_key_can_come_from_the_environment(monkeypatch):
    monkeypatch.setenv("OLLAMA_API_KEY", "from-env")
    assert make_provider("ollama-cloud").api_key == "from-env"


@pytest.mark.asyncio
async def test_a_cloud_request_sends_the_key_and_puts_the_schema_in_the_prompt():
    provider = make_provider("ollama-cloud", api_key="secret-key", context_window=32_768)
    seen = fake_http(provider)
    messages = [user("Give me a.")]

    result = await provider.complete_json(messages, model="gpt-oss:120b", json_schema=SCHEMA)

    assert result == {"a": 1}
    request = seen[0]
    body = body_of(request)
    assert str(request.url) == "https://ollama.com/api/chat"
    assert request.headers["authorization"] == "Bearer secret-key"
    # Cloud models do not support structured outputs (Ollama's docs), so no
    # format; and no num_ctx, which is a local setting.
    assert "format" not in body
    assert "num_ctx" not in body.get("options", {})
    last = body["messages"][-1]
    assert last["role"] == "user"
    assert last["content"].startswith("Give me a.")
    assert json.dumps(SCHEMA, separators=(",", ":")) in last["content"]
    # Only the copy sent was changed.
    assert messages[0].content == "Give me a."


@pytest.mark.asyncio
async def test_complete_json_unwraps_a_fenced_answer_from_the_cloud():
    provider = make_provider("ollama-cloud", api_key="k")
    fenced = 'Here it is:\n```json\n{"a": 1}\n```'
    fake_http(provider, (200, ndjson({"message": {"content": fenced}}, {"done": True})))
    assert await provider.complete_json([user("a?")], model="m", json_schema=SCHEMA) == {"a": 1}


@pytest.mark.asyncio
async def test_the_cloud_without_a_key_says_where_to_get_one(monkeypatch):
    monkeypatch.delenv("OLLAMA_API_KEY", raising=False)
    provider = OllamaCloudProvider()
    seen = fake_http(provider)
    with pytest.raises(LLMUnavailable, match="OLLAMA_API_KEY") as caught:
        await drain(provider, model="gpt-oss:120b")
    assert "ollama.com/settings/keys" in str(caught.value)
    assert seen == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status,hint",
    [(401, "OLLAMA_API_KEY"), (404, "OLLAMA_CLOUD_MODEL"), (429, "usage limits")],
)
async def test_a_cloud_refusal_says_what_to_change(status, hint):
    provider = make_provider("ollama-cloud", api_key="k")
    fake_http(provider, (status, b'{"error": "no"}'))
    with pytest.raises(LLMError, match=hint):
        await drain(provider, model="gpt-oss:120b")


# --------------------------------------------------------------------------- #
# A cloud model through a signed-in local Ollama
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "model,constrains",
    [("qwen3:8b", True), ("gemma4:cloud", False), ("gpt-oss:120b-cloud", False)],
)
def test_a_local_ollama_constrains_only_its_own_models(model, constrains):
    assert OllamaProvider("http://fake:11434").constrains(model) is constrains


@pytest.mark.asyncio
async def test_a_cloud_model_on_a_local_ollama_gets_the_schema_in_the_prompt():
    provider = OllamaProvider("http://fake:11434")
    seen = fake_http(provider)
    await provider.complete_json([user("a?")], model="gemma4:cloud", json_schema=SCHEMA)
    body = body_of(seen[0])
    assert "format" not in body
    assert "JSON Schema" in body["messages"][-1]["content"]
    # Signed in locally, no key is sent.
    assert "authorization" not in seen[0].headers


# --------------------------------------------------------------------------- #
# A model that cannot think
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_a_model_that_cannot_think_is_asked_again_without_think():
    # The profile goes by name: qwen3-coder says qwen3, but cannot think, and
    # Ollama refuses think:true for it.
    provider = OllamaProvider("http://fake:11434")
    refusal = json.dumps({"error": '"qwen3-coder:30b" does not support thinking'}).encode()
    ok = ndjson({"message": {"content": "done"}}, {"done": True})
    seen = fake_http(provider, (400, refusal), (200, ok))

    assert await drain(provider, model="qwen3-coder:30b") == "done"
    assert body_of(seen[0])["think"] is True
    assert "think" not in body_of(seen[1])


@pytest.mark.asyncio
async def test_other_refusals_are_not_retried():
    provider = OllamaProvider("http://fake:11434")
    seen = fake_http(provider, (400, b'{"error": "bad request"}'))
    with pytest.raises(LLMError, match="ollama returned 400"):
        await drain(provider, model="qwen3:8b")
    assert len(seen) == 1


# --------------------------------------------------------------------------- #
# Lenient JSON
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "raw,expected",
    [
        ('{"a": 1}', {"a": 1}),
        ('```json\n{"a": 1}\n```', {"a": 1}),
        ('```\n[1, 2]\n```', [1, 2]),
        ('Sure. {"a": {"b": 2}} Hope that helps.', {"a": {"b": 2}}),
        ("Here: [1, 2]", [1, 2]),
    ],
)
def test_loads_lenient_unwraps_what_models_wrap_json_in(raw, expected):
    assert loads_lenient(raw) == expected


def test_loads_lenient_still_fails_on_text_with_no_json():
    with pytest.raises(json.JSONDecodeError):
        loads_lenient("I could not do that.")
