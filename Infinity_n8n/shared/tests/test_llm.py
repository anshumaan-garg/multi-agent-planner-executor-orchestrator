"""Tests for model adaptation and the two provider adapters.

No model server is involved -- the HTTP layer is faked -- because what is being
checked is the translation, not the inference: that an Ollama ``thinking`` field
and an LM Studio ``reasoning_content`` field and a bare ``<think>`` tag all come
out of this package as the same ThinkingDelta.
"""

from __future__ import annotations

import copy
import json

import httpx
import pytest

from infinity_shared.llm import (
    ContentDelta,
    LLMError,
    LMStudioProvider,
    OllamaProvider,
    StreamDone,
    ThinkingDelta,
    ToolCall,
    ToolSpec,
    make_provider,
    normalise_model_name,
    assistant,
    profile_for,
    system,
    user,
)


# --------------------------------------------------------------------------- #
# Profiles
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("qwen3:8b", "qwen3"),
        ("Qwen/Qwen3-14B", "qwen3"),
        ("lmstudio-community/Qwen3-8B-GGUF", "qwen3"),
        ("mlx-community/Qwen3-8B-4bit", "qwen3"),
        ("openai/gpt-oss-20b", "gpt-oss"),
        ("deepseek-r1:14b", "deepseek-r1"),
        ("llama3.1:8b-instruct-q4_K_M", "llama3.1"),
    ],
)
def test_model_names_normalise_across_both_servers(raw, expected):
    # The same model has a different id depending on which server loaded it; both
    # have to land on one profile or the reasoning stream breaks on one of them.
    assert normalise_model_name(raw).startswith(expected)


def test_qwen3_is_recognised_as_a_tag_model():
    profile = profile_for("qwen3:8b")
    assert profile.thinking == "tag"
    assert profile.uses_tag_parser
    assert profile.supports_tools is True


def test_gpt_oss_is_recognised_as_a_reasoning_field_model():
    profile = profile_for("openai/gpt-oss-20b")
    assert profile.thinking == "field"
    assert profile.harmony is True


def test_deepseek_r1_is_flagged_as_unreliable_at_tool_calling():
    # The reasoning loop uses this to pick the constrained next-action fallback
    # instead of native tool calls.
    assert profile_for("deepseek-r1:14b").supports_tools is False


def test_a_non_reasoning_model_is_not_asked_for_thinking():
    profile = profile_for("mistral:7b")
    assert profile.thinking == "none"
    assert not profile.emits_thinking


def test_specific_patterns_beat_general_ones():
    assert profile_for("phi-4-reasoning:14b").emits_thinking
    assert not profile_for("phi-4:14b").emits_thinking


def test_an_unknown_model_falls_back_to_watching_for_both():
    # A model released after this was written must still work, so the fallback
    # reads a reasoning field if there is one and parses tags if there are any.
    profile = profile_for("some-brand-new-thinker-v9")
    assert profile.thinking == "auto"
    assert profile.uses_reasoning_field and profile.uses_tag_parser


def test_make_provider_rejects_an_unknown_backend():
    with pytest.raises(ValueError, match="unknown LLM provider"):
        make_provider("vllm")


# --------------------------------------------------------------------------- #
# Fake servers
# --------------------------------------------------------------------------- #


def sse(*events: dict) -> bytes:
    body = "".join(f"data: {json.dumps(e)}\n\n" for e in events)
    return (body + "data: [DONE]\n\n").encode()


def ndjson(*events: dict) -> bytes:
    return "".join(json.dumps(e) + "\n" for e in events).encode()


def lmstudio_with(body: bytes, capture: list | None = None, status: int = 200):
    def handler(request: httpx.Request) -> httpx.Response:
        if capture is not None:
            capture.append(json.loads(request.content))
        return httpx.Response(status, content=body)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return LMStudioProvider("http://fake:1234", client=client)


def ollama_with(body: bytes, capture: list | None = None, status: int = 200):
    def handler(request: httpx.Request) -> httpx.Response:
        if capture is not None:
            capture.append(json.loads(request.content))
        return httpx.Response(status, content=body)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return OllamaProvider("http://fake:11434", client=client)


async def collect(provider, **kwargs):
    thinking, content, calls, done = [], [], [], None
    async for chunk in provider.stream([user("hi")], **kwargs):
        if isinstance(chunk, ThinkingDelta):
            thinking.append(chunk.text)
        elif isinstance(chunk, ContentDelta):
            content.append(chunk.text)
        elif isinstance(chunk, ToolCall):
            calls.append(chunk)
        elif isinstance(chunk, StreamDone):
            done = chunk
    return "".join(thinking), "".join(content), calls, done


def delta(**fields) -> dict:
    return {"choices": [{"index": 0, "delta": fields}]}


# --------------------------------------------------------------------------- #
# LM Studio
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_lmstudio_reads_reasoning_from_its_own_field():
    provider = lmstudio_with(
        sse(
            delta(reasoning_content="weighing "),
            delta(reasoning_content="options"),
            delta(content="The answer."),
        )
    )
    thinking, content, _, _ = await collect(provider, model="openai/gpt-oss-20b")
    assert thinking == "weighing options"
    assert content == "The answer."


@pytest.mark.asyncio
async def test_lmstudio_splits_inline_think_tags():
    provider = lmstudio_with(
        sse(delta(content="<think>hmm</think>"), delta(content="The answer."))
    )
    thinking, content, _, _ = await collect(provider, model="qwen3:8b")
    assert thinking == "hmm"
    assert content == "The answer."


@pytest.mark.asyncio
async def test_lmstudio_handles_a_think_tag_split_across_sse_events():
    # Chunk boundaries are set by the network, not the model, so this is the
    # normal case rather than an edge case.
    provider = lmstudio_with(
        sse(
            delta(content="<thi"),
            delta(content="nk>deep</thi"),
            delta(content="nk>done"),
        )
    )
    thinking, content, _, _ = await collect(provider, model="qwen3:8b")
    assert thinking == "deep"
    assert content == "done"


@pytest.mark.asyncio
async def test_lmstudio_reassembles_tool_calls_from_fragments():
    # The name arrives once and the arguments in pieces; a naive reader ends up
    # with three separate half-formed calls.
    provider = lmstudio_with(
        sse(
            delta(tool_calls=[{"index": 0, "id": "c1", "function": {"name": "web_search", "arguments": ""}}]),
            delta(tool_calls=[{"index": 0, "function": {"arguments": '{"query"'}}]),
            delta(tool_calls=[{"index": 0, "function": {"arguments": ': "ev charging"}'}}]),
        )
    )
    _, _, calls, _ = await collect(provider, model="qwen3:8b")
    assert len(calls) == 1
    assert calls[0].name == "web_search"
    assert calls[0].arguments == {"query": "ev charging"}
    assert calls[0].id == "c1"


@pytest.mark.asyncio
async def test_lmstudio_sends_a_json_schema_as_a_grammar_constraint():
    captured: list[dict] = []
    provider = lmstudio_with(sse(delta(content="{}")), capture=captured)
    schema = {"title": "Workflow", "type": "object", "properties": {}}
    await collect(provider, model="qwen3:8b", json_schema=schema)

    fmt = captured[0]["response_format"]
    assert fmt["type"] == "json_schema"
    assert fmt["json_schema"]["schema"] == schema
    assert fmt["json_schema"]["strict"] is True


def _keys(node) -> set[str]:
    """Every key used anywhere in a JSON value."""
    found: set[str] = set()
    if isinstance(node, dict):
        for key, value in node.items():
            found.add(key)
            found |= _keys(value)
    elif isinstance(node, list):
        for value in node:
            found |= _keys(value)
    return found


@pytest.mark.asyncio
async def test_lmstudio_turns_one_of_into_any_of():
    # LM Studio's grammar engine refuses oneOf outright ("oneOf constraints are
    # not supported"), and the planner then loses its JSON constraint. Seen on a
    # Mac on 13 Dec 2026, with the workflow schema's list of node kinds.
    captured: list[dict] = []
    provider = lmstudio_with(sse(delta(content="{}")), capture=captured)
    schema = {
        "title": "Workflow",
        "type": "object",
        "properties": {
            "nodes": {
                "type": "array",
                "items": {"oneOf": [{"$ref": "#/$defs/A"}, {"$ref": "#/$defs/B"}]},
            },
        },
        "$defs": {
            "A": {
                "type": "object",
                "properties": {"pick": {"oneOf": [{"type": "string"}, {"type": "integer"}]}},
            },
            "B": {"type": "object", "properties": {}},
        },
    }
    original = copy.deepcopy(schema)
    await collect(provider, model="qwen3:8b", json_schema=schema)

    sent = captured[0]["response_format"]["json_schema"]["schema"]
    assert "oneOf" not in _keys(sent)
    assert sent["properties"]["nodes"]["items"] == {
        "anyOf": [{"$ref": "#/$defs/A"}, {"$ref": "#/$defs/B"}]
    }
    assert sent["$defs"]["A"]["properties"]["pick"] == {
        "anyOf": [{"type": "string"}, {"type": "integer"}]
    }
    assert schema == original  # the caller's schema is left as it was


@pytest.mark.asyncio
async def test_lmstudio_keeps_a_property_that_is_named_one_of():
    # Only the keyword changes. A field that happens to be called "oneOf", or a
    # default value that contains one, is data.
    captured: list[dict] = []
    provider = lmstudio_with(sse(delta(content="{}")), capture=captured)
    schema = {
        "type": "object",
        "properties": {"oneOf": {"type": "object", "default": {"oneOf": [1, 2]}}},
        "required": ["oneOf"],
    }
    await collect(provider, model="qwen3:8b", json_schema=schema)

    assert captured[0]["response_format"]["json_schema"]["schema"] == schema


@pytest.mark.asyncio
async def test_lmstudio_keeps_both_choices_when_a_schema_has_any_of_and_one_of():
    captured: list[dict] = []
    provider = lmstudio_with(sse(delta(content="{}")), capture=captured)
    schema = {
        "anyOf": [{"type": "string"}, {"type": "integer"}],
        "oneOf": [{"minimum": 1}, {"minLength": 1}],
    }
    await collect(provider, model="qwen3:8b", json_schema=schema)

    assert captured[0]["response_format"]["json_schema"]["schema"] == {
        "allOf": [
            {"anyOf": [{"type": "string"}, {"type": "integer"}]},
            {"anyOf": [{"minimum": 1}, {"minLength": 1}]},
        ]
    }


@pytest.mark.asyncio
async def test_lmstudio_turns_qwen3_thinking_off_with_its_switch():
    # think=False used to only hide the thinking. Qwen3-8B then thought for
    # 8,000+ tokens over the planner's JSON and wrote none (13 Dec 2026).
    captured: list[dict] = []
    provider = lmstudio_with(sse(delta(content="{}")), capture=captured)
    messages = [system("rules"), user("plan it"), assistant("{}"), user("fix the errors")]
    async for _ in provider.stream(messages, model="qwen/qwen3-8b", think=False):
        pass

    sent = captured[0]["messages"]
    assert sent[-1]["content"] == "fix the errors\n\n/no_think"  # the newest user message
    assert [m["content"] for m in sent[:3]] == ["rules", "plan it", "{}"]
    assert messages[-1].content == "fix the errors"  # the caller's copy is untouched


@pytest.mark.asyncio
async def test_lmstudio_does_not_add_the_thinking_switch_twice():
    captured: list[dict] = []
    provider = lmstudio_with(sse(delta(content="{}")), capture=captured)
    async for _ in provider.stream([user("go /no_think")], model="qwen/qwen3-8b", think=False):
        pass

    assert captured[0]["messages"][0]["content"] == "go /no_think"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "think"),
    [("qwen/qwen3-8b", None), ("qwen/qwen3-8b", True), ("llama-3.1-8b-instruct", False)],
)
async def test_lmstudio_leaves_the_prompt_alone_unless_qwen3_thinking_is_off(model, think):
    captured: list[dict] = []
    provider = lmstudio_with(sse(delta(content="ok")), capture=captured)
    await collect(provider, model=model, think=think)

    assert "/no_think" not in json.dumps(captured[0]["messages"])


@pytest.mark.asyncio
async def test_lmstudio_forwards_tool_specs_in_openai_shape():
    captured: list[dict] = []
    provider = lmstudio_with(sse(delta(content="ok")), capture=captured)
    tool = ToolSpec(name="web_search", description="Search the web")
    await collect(provider, model="qwen3:8b", tools=[tool])

    assert captured[0]["tools"][0]["function"]["name"] == "web_search"


@pytest.mark.asyncio
async def test_lmstudio_reports_a_failing_server_clearly():
    provider = lmstudio_with(b'{"error":"model not loaded"}', status=400)
    with pytest.raises(LLMError, match="400"):
        await collect(provider, model="qwen3:8b")


@pytest.mark.asyncio
async def test_a_v1_suffixed_base_url_is_not_doubled_up():
    # People paste the URL straight out of the LM Studio window, which includes
    # /v1; requesting /v1/v1/chat/completions would 404.
    provider = LMStudioProvider("http://fake:1234/v1")
    assert provider.base_url == "http://fake:1234"


# --------------------------------------------------------------------------- #
# Ollama
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_ollama_reads_its_thinking_field():
    provider = ollama_with(
        ndjson(
            {"message": {"thinking": "weighing ", "content": ""}},
            {"message": {"thinking": "options", "content": ""}},
            {"message": {"content": "The answer."}},
            {"done": True, "done_reason": "stop", "eval_count": 42},
        )
    )
    thinking, content, _, done = await collect(provider, model="qwen3:8b")
    assert thinking == "weighing options"
    assert content == "The answer."
    assert done.finish_reason == "stop"
    assert done.usage.completion_tokens == 42


@pytest.mark.asyncio
async def test_ollama_asks_for_thinking_only_when_the_model_has_it():
    captured: list[dict] = []
    provider = ollama_with(ndjson({"done": True}), capture=captured)
    await collect(provider, model="qwen3:8b")
    assert captured[0]["think"] is True

    captured.clear()
    provider = ollama_with(ndjson({"done": True}), capture=captured)
    await collect(provider, model="mistral:7b")
    # Sending think:true to a model without reasoning support is an error in
    # Ollama, so the key must be absent rather than false.
    assert "think" not in captured[0]


@pytest.mark.asyncio
async def test_ollama_takes_a_schema_directly_rather_than_wrapped():
    captured: list[dict] = []
    provider = ollama_with(ndjson({"done": True}), capture=captured)
    schema = {"type": "object", "properties": {"x": {"type": "string"}}}
    await collect(provider, model="qwen3:8b", json_schema=schema)
    assert captured[0]["format"] == schema


@pytest.mark.asyncio
async def test_ollama_sends_the_configured_context_window_on_every_request():
    # Ollama sizes the KV cache per request from options.num_ctx and otherwise
    # uses its own small default, so a context setting that is never sent does
    # nothing at all.
    captured: list[dict] = []
    provider = make_provider("ollama", "http://fake:11434", context_window=24_576)

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content))
        return httpx.Response(200, content=ndjson({"message": {"content": "ok"}}, {"done": True}))

    provider._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    await collect(provider, model="qwen3:8b")
    await provider.complete([user("hi")], model="qwen3:8b")
    assert [body["options"]["num_ctx"] for body in captured] == [24_576, 24_576]


@pytest.mark.asyncio
async def test_a_per_call_num_ctx_still_wins_over_the_configured_one():
    captured: list[dict] = []
    provider = ollama_with(ndjson({"done": True}), capture=captured)
    provider.context_window = 32_768
    await collect(provider, model="qwen3:8b", num_ctx=4_096)
    assert captured[0]["options"]["num_ctx"] == 4_096


@pytest.mark.asyncio
async def test_lmstudio_accepts_a_context_window_but_cannot_send_it():
    # LM Studio fixes the context length when the model is loaded; its
    # OpenAI-style endpoint has no per-request field for it. So the setting is
    # accepted, kept, and not put on the wire as something the server ignores.
    captured: list[dict] = []
    provider = lmstudio_with(sse(delta(content="ok")), capture=captured)
    provider.context_window = 24_576
    await collect(provider, model="qwen3:8b")
    assert not {"num_ctx", "context_length", "options"} & set(captured[0])
    assert make_provider("lmstudio", context_window=8_192).context_window == 8_192


@pytest.mark.asyncio
async def test_ollama_surfaces_an_error_in_the_stream_body():
    # Ollama answers 200 and puts the failure in the body, so a status check
    # alone would let this pass silently.
    provider = ollama_with(ndjson({"error": "model 'ghost' not found"}))
    with pytest.raises(LLMError, match="not found"):
        await collect(provider, model="ghost")


@pytest.mark.asyncio
async def test_ollama_emits_tool_calls():
    provider = ollama_with(
        ndjson(
            {
                "message": {
                    "tool_calls": [
                        {"function": {"name": "web_search", "arguments": {"query": "ev"}}}
                    ]
                }
            },
            {"done": True},
        )
    )
    _, _, calls, _ = await collect(provider, model="qwen3:8b")
    assert calls[0].name == "web_search"
    assert calls[0].arguments == {"query": "ev"}


# --------------------------------------------------------------------------- #
# The thin path the executor's agents use
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_complete_returns_the_answer_without_the_reasoning():
    # An llm_summarize agent must never have its summary contaminated with the
    # model's internal deliberation.
    provider = lmstudio_with(
        sse(delta(content="<think>deliberating</think>"), delta(content="A short summary."))
    )
    assert await provider.complete([user("hi")], model="qwen3:8b") == "A short summary."


@pytest.mark.asyncio
async def test_complete_json_parses_constrained_output():
    provider = lmstudio_with(sse(delta(content='{"summary": "ok", "n": 2}')))
    result = await provider.complete_json(
        [user("hi")], model="qwen3:8b", json_schema={"type": "object"}
    )
    assert result == {"summary": "ok", "n": 2}


@pytest.mark.asyncio
async def test_complete_json_explains_itself_when_generation_is_cut_off():
    provider = lmstudio_with(sse(delta(content='{"summary": "trunca')))
    with pytest.raises(LLMError, match="not valid JSON"):
        await provider.complete_json(
            [user("hi")], model="qwen3:8b", json_schema={"type": "object"}
        )


@pytest.mark.asyncio
async def test_list_models_reads_each_servers_own_shape():
    lms = lmstudio_with(json.dumps({"data": [{"id": "qwen3-8b"}]}).encode())
    assert await lms.list_models() == ["qwen3-8b"]

    olm = ollama_with(json.dumps({"models": [{"name": "qwen3:8b"}]}).encode())
    assert await olm.list_models() == ["qwen3:8b"]
