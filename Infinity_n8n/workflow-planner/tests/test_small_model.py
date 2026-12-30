"""Tests for the things that decide whether an 8B model can do this at all.

A large catalogue plus long domain guidance plus a full schema is a prompt an 8B
model reads badly. Not incorrectly -- badly: it loses agents in the middle,
invents field names it half-remembers, and produces a graph that fails validation
for reasons the prompt already answered. So prompt size is a correctness concern
here, not an efficiency one, and it gets tests.

The other cases are the two ways a working setup silently degrades: a server that
returns reasoning in a field the profile did not expect (empty thinking panel),
and a server whose schema constraint does not apply (a failed session where a
plain retry would have worked).
"""

from __future__ import annotations

import json

import httpx
import pytest
from infinity_shared.llm import ContentDelta, StreamDone, ThinkingDelta, profile_for

from planner import prompts
from planner.catalog import Catalog
from planner.session import PlanSession

from planner_testkit import GOOD_GRAPH, Recorder, ScriptedProvider, ScriptedSearch, Turn


def tokens(text: str) -> int:
    """Rough token count. Consistent enough to compare prompts against each other."""
    return len(text) // 4


# --------------------------------------------------------------------------- #
# Prompt size
# --------------------------------------------------------------------------- #


def test_the_emit_prompt_carries_only_the_agents_the_plan_named(catalog):
    plan = (
        "1. set_value holds the input\n"
        "2. fetch_page reads the page\n"
        "3. llm_summarize condenses it\n"
    )
    mentioned = catalog.mentioned_in(plan)
    assert mentioned == {"set_value", "fetch_page", "llm_summarize"}

    scoped = catalog.text_for(mentioned)
    full = catalog.full_text()

    # The emit phase needs the exact fields of three agents, not the catalogue.
    # On a small model this is the difference between a prompt it reads and one
    # it skims.
    assert tokens(scoped) < tokens(full) / 3
    for name in mentioned:
        assert name in scoped


def test_a_vague_plan_still_gets_the_whole_catalogue(catalog):
    # A short prompt missing the agent the model needs is worse than a long one
    # that includes it, so too few mentions falls back rather than guessing.
    vague = catalog.text_for(catalog.mentioned_in("do the needful"))
    assert vague == catalog.full_text()


def test_the_reasoning_prompt_uses_summaries_for_a_large_catalogue(catalog):
    # Full detail for forty agents is thousands of tokens the reasoning phase
    # does not need -- it is choosing agents, not wiring them up yet.
    assert tokens(catalog.summary_text()) < tokens(catalog.full_text()) / 2


def test_the_whole_reasoning_prompt_leaves_room_for_thinking(catalog):
    prompt = prompts.REASONING_SYSTEM + prompts.reasoning_user_prompt(
        "Reconcile yesterday's settlements against the ledger",
        catalog.summary_text() if not catalog.inline else catalog.full_text(),
        inline=catalog.inline,
        can_search=True,
        domain_guidance=catalog.domain_guidance(),
        area_overview=catalog.area_overview(),
        vocabulary=catalog.vocabulary_text(),
    )
    # A reasoning model needs room to reason. With a 32k context and every
    # domain enabled this has to stay well under half of it, or a long trace
    # runs the context out mid-thought.
    assert tokens(prompt) < 12_000, (
        f"the reasoning prompt is ~{tokens(prompt)} tokens. Switch off unused "
        f"domains, or a 32k context leaves too little room to think."
    )


def test_switching_domains_off_shrinks_the_prompt_substantially():
    """The switches are the lever that makes this work on a small model."""
    from executor import manifest as executor_manifest
    from executor.config import Settings as ExecutorSettings
    from executor.registry import discover

    registry = discover()

    def prompt_for(settings) -> int:
        cat = Catalog(executor_manifest.build(registry, settings), inline_threshold=40)
        return tokens(
            prompts.REASONING_SYSTEM
            + prompts.reasoning_user_prompt(
                "goal",
                cat.summary_text() if not cat.inline else cat.full_text(),
                inline=cat.inline,
                can_search=True,
                domain_guidance=cat.domain_guidance(),
                area_overview=cat.area_overview(),
                vocabulary=cat.vocabulary_text(),
            )
        )

    everything = prompt_for(ExecutorSettings())
    one_domain = prompt_for(
        ExecutorSettings(
            domain_healthcare=False,
            domain_ecommerce=False,
            domain_logistics=False,
            domain_edtech=False,
            domain_erp=False,
        )
    )

    assert one_domain < everything * 0.7, (
        "turning domains off should meaningfully shrink the prompt -- it is the "
        "main thing that makes an 8B model workable here"
    )


# --------------------------------------------------------------------------- #
# Servers that behave slightly differently than expected
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("model", ["qwen3:8b", "qwen/qwen3-8b", "deepseek-r1:8b"])
def test_a_tag_model_still_reads_a_reasoning_field(model):
    # LM Studio parses qwen3's <think> tags server-side in recent versions and
    # returns them in reasoning_content, leaving the content stream with only the
    # answer. A profile that trusted "qwen3 means tags" would read nothing and
    # leave the thinking panel empty -- broken by a server upgrade, silently.
    profile = profile_for(model)
    assert profile.uses_tag_parser, "tags must still be parsed"
    assert profile.uses_reasoning_field, "a reasoning field must also be read"


def test_a_non_reasoning_model_is_not_asked_for_thinking():
    assert not profile_for("mistral:7b").uses_reasoning_field


@pytest.mark.asyncio
async def test_reasoning_arrives_whichever_way_the_server_sends_it(
    catalog, settings, recorder
):
    class FieldStyleProvider(ScriptedProvider):
        """A server that puts the reasoning in its own field, like LM Studio does."""

        async def stream(self, messages, **kwargs):  # type: ignore[override]
            self.calls.append({"messages": [m.model_dump() for m in messages], **kwargs})
            index = len(self.calls) - 1
            if index == 0:
                yield ThinkingDelta("weighing the options")
                yield ContentDelta("the plan is two steps")
            else:
                yield ContentDelta(json.dumps(GOOD_GRAPH))
            yield StreamDone(finish_reason="stop")

    session = PlanSession(
        "goal",
        catalog=catalog,
        settings=settings,
        emit=recorder,
        provider=FieldStyleProvider([]),
        search=ScriptedSearch(),
        model="qwen3:8b",
    )
    await session.run()

    assert recorder.text_of("thinking.delta") == "weighing the options"


@pytest.mark.asyncio
async def test_a_server_that_ignores_the_schema_still_produces_a_graph(
    catalog, settings, recorder
):
    # Schema support varies by server and engine version. A constrained call that
    # comes back wrapped in a code fence should not cost the whole session.
    fenced = "Here is your workflow:\n```json\n" + json.dumps(GOOD_GRAPH) + "\n```"
    session = PlanSession(
        "goal",
        catalog=catalog,
        settings=settings,
        emit=recorder,
        provider=ScriptedProvider([Turn(content="plan"), Turn(content=fenced)]),
        search=ScriptedSearch(),
    )
    assert await session.run() == "completed"
    assert recorder.first("graph.final") is not None


@pytest.mark.asyncio
async def test_prose_before_the_json_is_recovered(catalog, settings, recorder):
    chatty = "Sure! I have designed this for you.\n" + json.dumps(GOOD_GRAPH)
    session = PlanSession(
        "goal",
        catalog=catalog,
        settings=settings,
        emit=recorder,
        provider=ScriptedProvider([Turn(content="plan"), Turn(content=chatty)]),
        search=ScriptedSearch(),
    )
    assert await session.run() == "completed"


@pytest.mark.asyncio
async def test_output_that_is_no_json_at_all_retries_unconstrained_then_reports(
    catalog, settings, recorder
):
    provider = ScriptedProvider(
        [Turn(content="plan"), Turn(content="I cannot do that"), Turn(content="still no")]
    )
    session = PlanSession(
        "goal",
        catalog=catalog,
        settings=settings,
        emit=recorder,
        provider=provider,
        search=ScriptedSearch(),
    )
    assert await session.run() == "failed"

    # The constrained attempt, then a plain one, before reporting.
    schema_use = [call["json_schema"] is not None for call in provider.calls]
    assert True in schema_use and False in schema_use

    problem = recorder.first("error")
    assert problem["code"] == "emit_not_json"
    # The message has to name the likely cause: on a small model with a modest
    # context this is nearly always a truncated object.
    assert "context" in problem["message"].lower()


# --------------------------------------------------------------------------- #
# Memory: the context window has to reach the model server
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_the_context_window_setting_reaches_ollama(catalog, settings, recorder):
    # PLANNER_CONTEXT_WINDOW used to be read and then never sent, so Ollama ran
    # with its own default however it was set. This goes through the real Ollama
    # adapter; only the HTTP underneath is fake.
    settings.llm_provider = "ollama"
    settings.context_window = 24_576
    replies = iter(
        [
            {"message": {"content": "1. set_value 2. fetch_page"}},
            {"message": {"content": json.dumps(GOOD_GRAPH)}},
        ]
    )
    bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        lines = [next(replies), {"done": True}]
        return httpx.Response(200, content="".join(json.dumps(x) + "\n" for x in lines))

    session = PlanSession(
        "goal", catalog=catalog, settings=settings, emit=recorder, search=ScriptedSearch()
    )
    session.provider._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        assert await session.run() == "completed"
    finally:
        await session.aclose()

    # Both phases, the reasoning and the JSON, ask for the same size -- a
    # different num_ctx per call would make Ollama reload the model each time.
    assert [body["options"]["num_ctx"] for body in bodies] == [24_576, 24_576]
