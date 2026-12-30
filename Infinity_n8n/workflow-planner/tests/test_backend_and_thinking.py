"""When the planning model thinks out loud, and which server it runs on.

Thinking: once at the start, once after the user answers, and not on the turns
in between, which only react to a tool result.

Server: LLM_BACKEND, shared with the executor, switches between a local Ollama,
Ollama cloud and LM Studio.
"""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest
from infinity_shared.llm import OllamaCloudProvider
from pydantic import ValidationError

from planner.config import Settings
from planner.session import PlanSession

from planner_testkit import GOOD_GRAPH, ScriptedProvider, ScriptedSearch, Turn


async def run_answering(session: PlanSession, recorder, answer: str = "the shared one") -> str:
    """Run a session, answering each question it asks."""
    task = asyncio.create_task(session.run())
    answered = 0
    while not task.done():
        await asyncio.sleep(0.01)
        asked = recorder.of("clarification.request")
        if len(asked) > answered:
            session.answer(asked[answered]["question_id"], {"q1": answer})
            answered += 1
    return await asyncio.wait_for(task, timeout=10)


def phase_a_thinking(provider: ScriptedProvider) -> list:
    """The think setting of each reasoning turn (the ones offered tools)."""
    return [call["think"] for call in provider.calls if call["tools"]]


def question(text: str = "Which mailbox?") -> tuple[str, dict]:
    return ("ask_user", {"questions": [{"text": text, "kind": "text"}]})


# --------------------------------------------------------------------------- #
# Thinking
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_the_model_thinks_before_the_question_and_after_the_answer_only(
    catalog, settings, recorder
):
    settings.max_rounds = 6
    provider = ScriptedProvider(
        [
            Turn(thinking="first look", tool=("search_agents", {"query": "invoice"})),
            Turn(tool=("search_agents", {"query": "email"})),
            Turn(tool=question()),
            Turn(thinking="with the answer", tool=("search_agents", {"query": "pdf"})),
            Turn(content="plan"),
            Turn(json_body=GOOD_GRAPH),
        ]
    )
    session = PlanSession(
        "goal", catalog=catalog, settings=settings, emit=recorder,
        provider=provider, search=ScriptedSearch(),
    )

    assert await run_answering(session, recorder) == "completed"

    # None lets the provider turn thinking on; False turns it off. Before this,
    # every turn was None, and Qwen3 re-argued the plan after each search.
    assert phase_a_thinking(provider) == [None, False, False, None, False]
    # The JSON phase never thinks.
    assert provider.calls[-1]["think"] is False


@pytest.mark.asyncio
async def test_think_every_round_brings_the_old_behaviour_back(catalog, settings, recorder):
    settings.max_rounds = 6
    settings.think_every_round = True
    provider = ScriptedProvider(
        [
            Turn(tool=("search_agents", {"query": "invoice"})),
            Turn(tool=question()),
            Turn(tool=("search_agents", {"query": "pdf"})),
            Turn(content="plan"),
            Turn(json_body=GOOD_GRAPH),
        ]
    )
    session = PlanSession(
        "goal", catalog=catalog, settings=settings, emit=recorder,
        provider=provider, search=ScriptedSearch(),
    )

    assert await run_answering(session, recorder) == "completed"
    assert phase_a_thinking(provider) == [None, None, None, None]


@pytest.mark.asyncio
async def test_a_refused_question_does_not_start_thinking_again(catalog, settings, recorder):
    # Over the question limit the tool answers "make an assumption". Nothing
    # new came from the user, so there is nothing new to think about.
    settings.max_clarification_rounds = 0
    provider = ScriptedProvider(
        [
            Turn(tool=question()),
            Turn(content="plan"),
            Turn(json_body=GOOD_GRAPH),
        ]
    )
    session = PlanSession(
        "goal", catalog=catalog, settings=settings, emit=recorder,
        provider=provider, search=ScriptedSearch(),
    )

    assert await session.run() == "completed"
    assert recorder.of("clarification.request") == []
    assert phase_a_thinking(provider) == [None, False]


# --------------------------------------------------------------------------- #
# LLM_BACKEND in the settings
# --------------------------------------------------------------------------- #


@pytest.fixture
def clean_env(monkeypatch):
    for name in ("LLM_BACKEND", "OLLAMA_API_KEY", "OLLAMA_CLOUD_MODEL", "PLANNER_LLM_PROVIDER"):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def test_llm_backend_is_read_without_the_planner_prefix(clean_env):
    clean_env.setenv("LLM_BACKEND", "ollama-cloud")
    clean_env.setenv("OLLAMA_API_KEY", "k")
    chosen = Settings(_env_file=None).backend()
    assert (chosen.provider, chosen.model, chosen.api_key) == ("ollama-cloud", "gpt-oss:120b", "k")

    clean_env.setenv("OLLAMA_CLOUD_MODEL", "glm-5.2")
    assert Settings(_env_file=None).backend().model == "glm-5.2"


def test_llm_backend_can_be_written_in_the_env_file(clean_env, tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("LLM_BACKEND=lmstudio\nPLANNER_MODEL=qwen/qwen3-8b\n", encoding="utf-8")
    chosen = Settings(_env_file=env_file).backend()
    assert (chosen.provider, chosen.model) == ("lmstudio", "qwen/qwen3-8b")


def test_an_unknown_llm_backend_stops_the_settings_loading(clean_env):
    clean_env.setenv("LLM_BACKEND", "vllm")
    with pytest.raises(ValidationError, match="LLM_BACKEND must be one of"):
        Settings(_env_file=None)


def test_the_api_key_is_kept_out_of_the_settings_repr(clean_env):
    assert "secret" not in repr(Settings(_env_file=None, ollama_api_key="secret"))


# --------------------------------------------------------------------------- #
# A whole session on Ollama cloud
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_a_session_on_ollama_cloud_uses_the_cloud_model_for_both_phases(
    catalog, settings, recorder
):
    settings.llm_backend = "ollama-cloud"
    settings.ollama_api_key = "secret-key"
    settings.emit_model = "qwen3:4b"  # a local name; not used on the cloud
    fenced = "```json\n" + json.dumps(GOOD_GRAPH) + "\n```"
    replies = iter(
        [
            {"message": {"thinking": "hmm", "content": "1. set_value 2. fetch_page"}},
            {"message": {"content": fenced}},
        ]
    )
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        lines = [next(replies), {"done": True}]
        return httpx.Response(200, content="".join(json.dumps(x) + "\n" for x in lines))

    session = PlanSession(
        "goal", catalog=catalog, settings=settings, emit=recorder, search=ScriptedSearch()
    )
    assert isinstance(session.provider, OllamaCloudProvider)
    assert session.model == session.emit_model == "gpt-oss:120b"
    session.provider._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        assert await session.run() == "completed"
    finally:
        await session.aclose()

    bodies = [json.loads(r.content) for r in requests]
    assert [b["model"] for b in bodies] == ["gpt-oss:120b", "gpt-oss:120b"]
    assert all(r.headers["authorization"] == "Bearer secret-key" for r in requests)
    assert all(str(r.url) == "https://ollama.com/api/chat" for r in requests)
    # No schema in "format" and no local context size; the JSON phase carries
    # the schema in its prompt instead.
    assert not any("format" in b or "num_ctx" in b.get("options", {}) for b in bodies)
    assert "JSON Schema" in bodies[1]["messages"][-1]["content"]
