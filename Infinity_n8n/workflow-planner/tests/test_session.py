"""Tests for the planning session.

The through-line is that the planner must never hand out a graph it has not
checked. Several tests here exist to prove that a model producing something
plausible-but-wrong results in a correction round or an honest failure, and never
in a workflow that references a field nobody has.
"""

from __future__ import annotations

import asyncio
import copy
import json

import pytest
from infinity_shared.graph.expressions import names_used
from infinity_shared.graph.models import BranchNode, Workflow
from infinity_shared.graph.validator import validate
from infinity_shared.llm import LMStudioProvider
from infinity_shared.search import SearchError, SearchResult

from planner import prompts
from planner.config import Settings
from planner.session import PlanSession, SessionOutcome, _drop_dangling_edges, _graph_schema

from planner_testkit import GOOD_GRAPH, Recorder, ScriptedProvider, ScriptedSearch, Turn


def build(catalog, settings, recorder, turns, **kwargs) -> PlanSession:
    return PlanSession(
        kwargs.pop("goal", "Read a web page and shorten it"),
        catalog=catalog,
        settings=settings,
        emit=recorder,
        provider=ScriptedProvider(turns),
        search=kwargs.pop("search", ScriptedSearch()),
        **kwargs,
    )


# --------------------------------------------------------------------------- #
# The happy path
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_a_plan_becomes_a_validated_workflow(catalog, settings, recorder):
    session = build(
        catalog,
        settings,
        recorder,
        [
            Turn(thinking="Two steps should do it.", content="1. set_value 2. fetch_page"),
            Turn(json_body=GOOD_GRAPH),
        ],
    )
    assert await session.run() == SessionOutcome.completed

    final = recorder.first("graph.final")
    assert final is not None
    assert [n["id"] for n in final["workflow"]["nodes"]] == ["seed", "page"]
    assert session.workflow is not None


@pytest.mark.asyncio
async def test_reasoning_is_streamed_separately_from_the_answer(catalog, settings, recorder):
    session = build(
        catalog,
        settings,
        recorder,
        [
            Turn(thinking="Let me consider the options.", content="The plan is..."),
            Turn(json_body=GOOD_GRAPH),
        ],
    )
    await session.run()

    # The thinking panel and the narration are different things; mixing them
    # would put the model's deliberation in front of the user as if it were the
    # answer.
    assert recorder.text_of("thinking.delta") == "Let me consider the options."
    assert "The plan is..." in recorder.text_of("assistant.delta")


@pytest.mark.asyncio
async def test_the_phases_are_announced_in_order(catalog, settings, recorder):
    session = build(
        catalog, settings, recorder, [Turn(content="plan"), Turn(json_body=GOOD_GRAPH)]
    )
    await session.run()

    phases = [p["phase"] for p in recorder.of("phase")]
    assert phases[0] == "understanding"
    assert "designing" in phases
    assert phases[-1] == "done"


@pytest.mark.asyncio
async def test_the_session_announces_what_it_can_do(catalog, settings, recorder):
    session = build(
        catalog, settings, recorder, [Turn(content="plan"), Turn(json_body=GOOD_GRAPH)]
    )
    await session.run()

    ready = recorder.first("session.ready")
    assert ready["agent_count"] == len(catalog)
    assert "thinking_supported" in ready


# --------------------------------------------------------------------------- #
# The model cannot invent blocks
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_a_graph_referencing_a_nonexistent_agent_is_sent_back(catalog, settings, recorder):
    bad = copy.deepcopy(GOOD_GRAPH)
    bad["nodes"][1]["agent"] = "fetch_pge"

    provider = ScriptedProvider(
        [
            Turn(content="plan"),
            Turn(json_body=bad),
            Turn(json_body=GOOD_GRAPH),  # after being told what was wrong
        ]
    )
    session = PlanSession(
        "goal", catalog=catalog, settings=settings, emit=recorder,
        provider=provider, search=ScriptedSearch(),
    )
    assert await session.run() == SessionOutcome.completed

    # The correction round carried the actual error, including the suggestion.
    retry = provider.calls[-1]["messages"][-1]["content"]
    assert "unknown_agent" in retry
    assert "fetch_page" in retry


@pytest.mark.asyncio
async def test_a_graph_reading_a_field_that_does_not_exist_is_sent_back(
    catalog, settings, recorder
):
    # Not a slip of "value" (the planner fixes those itself since 14 Dec 2026,
    # see test_guided.py), and "seed" holds a plain string written into the
    # plan, so there is nothing inside it to read "address" from.
    bad = copy.deepcopy(GOOD_GRAPH)
    bad["nodes"][1]["inputs"]["url"] = {"from": "seed", "path": "output.address"}

    provider = ScriptedProvider(
        [Turn(content="plan"), Turn(json_body=bad), Turn(json_body=GOOD_GRAPH)]
    )
    session = PlanSession(
        "goal", catalog=catalog, settings=settings, emit=recorder,
        provider=provider, search=ScriptedSearch(),
    )
    assert await session.run() == SessionOutcome.completed
    assert "unknown_output_field" in provider.calls[-1]["messages"][-1]["content"]


@pytest.mark.asyncio
async def test_each_retry_is_announced_on_the_page(catalog, settings, recorder):
    # Each try is a new request, so the model server's counter restarts at zero.
    # With nothing on the page, that looked like a model that would not stop
    # thinking (13 Dec 2026).
    bad = copy.deepcopy(GOOD_GRAPH)
    bad["nodes"][1]["agent"] = "fetch_pge"
    session = build(
        catalog, settings, recorder,
        [Turn(content="plan"), Turn(json_body=bad), Turn(json_body=GOOD_GRAPH)],
    )
    assert await session.run() == SessionOutcome.completed

    said = recorder.text_of("assistant.delta")
    assert "[try 1 of 2: the workflow had 1 problem(s); asking the model to fix them]" in said
    assert "try 2 of 2" not in said  # the second try passed


# --------------------------------------------------------------------------- #
# Lines on the canvas
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_a_line_to_a_node_that_does_not_exist_is_removed_not_fatal(
    catalog, settings, recorder
):
    # Qwen3-8B spent five tries on "edge 'n1' has source 'n1', which is not a
    # node in this graph" (13 Dec 2026). The run order comes from the data, so
    # such a line means nothing.
    graph = copy.deepcopy(GOOD_GRAPH)
    graph["edges"].append({"id": "n1", "source": "n1", "target": "page"})
    provider = ScriptedProvider([Turn(content="plan"), Turn(json_body=graph)])
    session = PlanSession(
        "goal", catalog=catalog, settings=settings, emit=recorder,
        provider=provider, search=ScriptedSearch(),
    )
    assert await session.run() == SessionOutcome.completed
    assert len(provider.calls) == 2  # no retry spent on it

    final = recorder.first("graph.final")
    assert [e["id"] for e in final["workflow"]["edges"]] == ["e1"]
    dropped = [w for w in final["warnings"] if w["code"] == "edge_dropped"]
    assert len(dropped) == 1
    assert "there is no node called 'n1'" in dropped[0]["message"]


@pytest.mark.asyncio
async def test_blocks_that_pass_data_are_joined_even_with_no_lines_drawn(
    catalog, settings, recorder
):
    graph = copy.deepcopy(GOOD_GRAPH)
    graph["edges"] = []
    session = build(catalog, settings, recorder, [Turn(content="plan"), Turn(json_body=graph)])
    assert await session.run() == SessionOutcome.completed

    drawn = recorder.first("graph.final")["workflow"]
    assert [(e["source"], e["target"], e["kind"]) for e in drawn["edges"]] == [
        ("seed", "page", "data")
    ]
    # Still a workflow the executor accepts.
    assert validate(Workflow.model_validate(drawn), catalog.manifest).ok


@pytest.mark.asyncio
async def test_a_line_already_drawn_is_not_drawn_twice(catalog, settings, recorder):
    session = build(
        catalog, settings, recorder, [Turn(content="plan"), Turn(json_body=GOOD_GRAPH)]
    )
    await session.run()

    assert [e["id"] for e in recorder.first("graph.final")["workflow"]["edges"]] == ["e1"]


def test_the_branch_example_in_the_json_prompt_is_itself_correct():
    # Added after Qwen3-8B wrote a branch whose condition used a name the branch
    # never declared (13 Dec 2026). Small models copy examples, mistakes included.
    text = prompts.EMIT_SYSTEM
    start = text.index('{"id": "check"')
    end = text.index('"default": "alert"}') + len('"default": "alert"}')
    example = json.loads(text[start:end])

    graph = Workflow.model_validate(
        {
            "id": "w",
            "name": "w",
            "nodes": [
                {"id": "pay", "agent": "x"},
                example,
                {"id": "record", "agent": "x"},
                {"id": "alert", "agent": "x"},
            ],
        }
    )
    branch = graph.nodes[1]
    assert isinstance(branch, BranchNode)
    assert names_used(branch.cases[0].when) <= set(branch.inputs)


def test_removing_lines_survives_odd_values():
    raw = {
        "nodes": [{"id": "a"}, {"id": ["not", "a", "name"]}],
        "edges": [{"id": "e", "source": ["a"], "target": "a"}, "junk"],
    }
    issues = _drop_dangling_edges(raw)

    assert raw["edges"] == ["junk"]  # left for the parse to report
    assert [i.code for i in issues] == ["edge_dropped"]


@pytest.mark.asyncio
async def test_a_graph_that_never_validates_fails_honestly(catalog, settings, recorder):
    bad = copy.deepcopy(GOOD_GRAPH)
    bad["nodes"][1]["agent"] = "does_not_exist"

    session = build(
        catalog,
        settings,
        recorder,
        [Turn(content="plan"), Turn(json_body=bad), Turn(json_body=bad)],
    )
    assert await session.run() == SessionOutcome.failed

    # A broken graph is never emitted. The errors are, so the user can see why.
    assert recorder.of("graph.final") == []
    failure = recorder.first("validation.failed")
    assert any(e["code"] == "unknown_agent" for e in failure["errors"])


@pytest.mark.asyncio
async def test_output_that_is_not_json_is_reported_not_crashed(catalog, settings, recorder):
    session = build(
        catalog,
        settings,
        recorder,
        [Turn(content="plan"), Turn(content="Sure! Here is your workflow:")],
    )
    assert await session.run() == SessionOutcome.failed
    assert recorder.first("error")["code"] == "emit_not_json"


@pytest.mark.asyncio
async def test_a_missing_id_is_filled_in_rather_than_rejected(catalog, settings, recorder):
    # An id and a version carry no meaning the model has an opinion about.
    # Burning a correction round on them would be waste.
    trimmed = copy.deepcopy(GOOD_GRAPH)
    del trimmed["id"]
    del trimmed["version"]

    session = build(
        catalog, settings, recorder, [Turn(content="plan"), Turn(json_body=trimmed)]
    )
    assert await session.run() == SessionOutcome.completed


# --------------------------------------------------------------------------- #
# Research
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_a_search_is_run_and_reported_to_the_ui(catalog, settings, recorder):
    search = ScriptedSearch(
        [SearchResult(title="A page", url="https://a.example", content="Real page text.")]
    )
    session = build(
        catalog,
        settings,
        recorder,
        [
            Turn(thinking="I need facts.", tool=("web_search", {"query": "ev charging"})),
            Turn(content="plan"),
            Turn(json_body=GOOD_GRAPH),
        ],
        search=search,
    )
    await session.run()

    assert search.queries == ["ev charging"]
    assert recorder.first("search.started")["query"] == "ev charging"
    assert recorder.first("search.results")["results"][0]["url"] == "https://a.example"


@pytest.mark.asyncio
async def test_a_failing_search_costs_a_round_not_the_session(catalog, settings, recorder):
    # Losing a whole planning session because a search API rate-limited would be
    # a poor trade, so the failure goes back as text the model can adapt to.
    search = ScriptedSearch(error=SearchError("rate limit reached"))
    provider = ScriptedProvider(
        [
            Turn(tool=("web_search", {"query": "anything"})),
            Turn(content="plan without research"),
            Turn(json_body=GOOD_GRAPH),
        ]
    )
    session = PlanSession(
        "goal", catalog=catalog, settings=settings, emit=recorder,
        provider=provider, search=search,
    )
    assert await session.run() == SessionOutcome.completed

    tool_reply = next(
        m for m in provider.calls[-2]["messages"] if m.get("role") == "tool"
    )
    assert "rate limit" in tool_reply["content"]


@pytest.mark.asyncio
async def test_the_search_budget_is_enforced(catalog, settings, recorder):
    settings.max_searches_per_session = 1
    search = ScriptedSearch([SearchResult(title="x", url="https://x.example")])
    session = build(
        catalog,
        settings,
        recorder,
        [
            Turn(tool=("web_search", {"query": "one"})),
            Turn(tool=("web_search", {"query": "two"})),
            Turn(content="plan"),
            Turn(json_body=GOOD_GRAPH),
        ],
        search=search,
    )
    await session.run()
    assert search.queries == ["one"]  # the second was refused


@pytest.mark.asyncio
async def test_snippet_only_results_are_labelled_as_such(catalog, settings, recorder):
    # A model handed snippets will otherwise describe pages nobody has read.
    search = ScriptedSearch(
        [SearchResult(title="A page", url="https://a.example", snippet="a teaser")]
    )
    provider = ScriptedProvider(
        [
            Turn(tool=("web_search", {"query": "q"})),
            Turn(content="plan"),
            Turn(json_body=GOOD_GRAPH),
        ]
    )
    session = PlanSession(
        "goal", catalog=catalog, settings=settings, emit=recorder,
        provider=provider, search=search,
    )
    await session.run()

    tool_reply = next(m for m in provider.calls[-2]["messages"] if m.get("role") == "tool")
    assert "snippets only" in tool_reply["content"]


@pytest.mark.asyncio
async def test_search_is_not_offered_when_it_is_switched_off(catalog, settings, recorder):
    provider = ScriptedProvider([Turn(content="plan"), Turn(json_body=GOOD_GRAPH)])
    session = PlanSession(
        "goal", catalog=catalog, settings=settings, emit=recorder,
        provider=provider, search=ScriptedSearch(), allow_web_search=False,
    )
    await session.run()
    # Offering a tool that cannot work costs the model a round to discover that.
    assert "web_search" not in provider.calls[0]["tools"]


# --------------------------------------------------------------------------- #
# Clarification
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_a_question_suspends_the_loop_until_it_is_answered(catalog, settings, recorder):
    session = build(
        catalog,
        settings,
        recorder,
        [
            Turn(
                tool=(
                    "ask_user",
                    {
                        "questions": [
                            {"text": "Which source?", "kind": "choice", "options": ["RSS", "API"]}
                        ]
                    },
                )
            ),
            Turn(content="plan"),
            Turn(json_body=GOOD_GRAPH),
        ],
    )

    task = asyncio.create_task(session.run())
    for _ in range(100):
        await asyncio.sleep(0.01)
        if recorder.of("clarification.request"):
            break

    request = recorder.first("clarification.request")
    assert request["questions"][0]["text"] == "Which source?"
    assert request["questions"][0]["kind"] == "choice"
    assert not task.done(), "the loop carried on without waiting for an answer"

    session.answer(request["question_id"], {"q1": "RSS"})
    assert await asyncio.wait_for(task, timeout=5) == SessionOutcome.completed


@pytest.mark.asyncio
async def test_an_answer_reaches_the_model(catalog, settings, recorder):
    provider = ScriptedProvider(
        [
            Turn(tool=("ask_user", {"questions": [{"text": "Which source?", "kind": "text"}]})),
            Turn(content="plan"),
            Turn(json_body=GOOD_GRAPH),
        ]
    )
    session = PlanSession(
        "goal", catalog=catalog, settings=settings, emit=recorder,
        provider=provider, search=ScriptedSearch(),
    )

    task = asyncio.create_task(session.run())
    for _ in range(100):
        await asyncio.sleep(0.01)
        if recorder.of("clarification.request"):
            break
    session.answer(recorder.first("clarification.request")["question_id"], {"q1": "an RSS feed"})
    await asyncio.wait_for(task, timeout=5)

    tool_reply = next(m for m in provider.calls[-2]["messages"] if m.get("role") == "tool")
    assert "an RSS feed" in tool_reply["content"]


@pytest.mark.asyncio
async def test_an_unanswered_question_times_out_and_the_plan_continues(
    catalog, settings, recorder
):
    settings.clarification_timeout_s = 0.2
    session = build(
        catalog,
        settings,
        recorder,
        [
            Turn(tool=("ask_user", {"questions": [{"text": "Which one?", "kind": "text"}]})),
            Turn(content="plan with an assumption"),
            Turn(json_body=GOOD_GRAPH),
        ],
    )
    # Waiting forever would strand the session; the model is told to assume and
    # say so instead.
    assert await asyncio.wait_for(session.run(), timeout=10) == SessionOutcome.completed


@pytest.mark.asyncio
async def test_the_clarification_budget_is_enforced(catalog, settings, recorder):
    settings.max_clarification_rounds = 1
    provider = ScriptedProvider(
        [
            Turn(tool=("ask_user", {"questions": [{"text": "First?", "kind": "text"}]})),
            Turn(tool=("ask_user", {"questions": [{"text": "Second?", "kind": "text"}]})),
            Turn(content="plan"),
            Turn(json_body=GOOD_GRAPH),
        ]
    )
    session = PlanSession(
        "goal", catalog=catalog, settings=settings, emit=recorder,
        provider=provider, search=ScriptedSearch(),
    )

    task = asyncio.create_task(session.run())
    for _ in range(100):
        await asyncio.sleep(0.01)
        if recorder.of("clarification.request"):
            break
    session.answer(recorder.first("clarification.request")["question_id"], {"q1": "yes"})
    await asyncio.wait_for(task, timeout=10)

    # Being interrogated one question at a time is a worse experience than being
    # asked everything at once, so the second round is refused.
    assert len(recorder.of("clarification.request")) == 1


@pytest.mark.asyncio
async def test_a_choice_with_no_options_becomes_a_text_box(catalog, settings, recorder):
    # Models do this. A modal with no buttons is worse than a text field.
    session = build(
        catalog,
        settings,
        recorder,
        [
            Turn(tool=("ask_user", {"questions": [{"text": "Which?", "kind": "choice"}]})),
            Turn(content="plan"),
            Turn(json_body=GOOD_GRAPH),
        ],
    )
    task = asyncio.create_task(session.run())
    for _ in range(100):
        await asyncio.sleep(0.01)
        if recorder.of("clarification.request"):
            break

    assert recorder.first("clarification.request")["questions"][0]["kind"] == "text"
    session.answer(recorder.first("clarification.request")["question_id"], {"q1": "a"})
    await asyncio.wait_for(task, timeout=5)


# --------------------------------------------------------------------------- #
# Cancellation and revision
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_cancelling_a_waiting_question_ends_the_session(catalog, settings, recorder):
    session = build(
        catalog,
        settings,
        recorder,
        [Turn(tool=("ask_user", {"questions": [{"text": "Which?", "kind": "text"}]}))],
    )
    task = asyncio.create_task(session.run())
    for _ in range(100):
        await asyncio.sleep(0.01)
        if recorder.of("clarification.request"):
            break

    session.cancel()
    assert await asyncio.wait_for(task, timeout=5) == SessionOutcome.cancelled


@pytest.mark.asyncio
async def test_a_cancelled_session_emits_no_graph(catalog, settings, recorder):
    session = build(
        catalog, settings, recorder, [Turn(content="plan"), Turn(json_body=GOOD_GRAPH)]
    )
    session.cancel()
    assert await session.run() == SessionOutcome.cancelled
    assert recorder.of("graph.final") == []


@pytest.mark.asyncio
async def test_a_revision_replaces_the_graph_and_bumps_the_revision(
    catalog, settings, recorder
):
    revised = copy.deepcopy(GOOD_GRAPH)
    revised["nodes"].append(
        {
            "id": "shorten",
            "kind": "agent",
            "agent": "llm_summarize",
            "label": "Shorten it",
            "inputs": {"text": {"from": "page", "path": "output.text"}},
        }
    )

    session = build(
        catalog,
        settings,
        recorder,
        [Turn(content="plan"), Turn(json_body=GOOD_GRAPH), Turn(json_body=revised)],
    )
    await session.run()
    assert session.revision == 1

    await session.revise("also summarise the page")
    assert session.revision == 2
    assert len(session.workflow.nodes) == 3
    assert recorder.of("graph.final")[-1]["revision"] == 2


def test_the_check_runs_a_block_once_per_item_of_a_list_it_reads(catalog, settings, recorder):
    # The error on the page (29 Dec 2026): "'reconcile_transactions' does not
    # produce 'output.matched.amount'". matched is a list of rows.
    raw = {
        "nodes": [
            {"id": "ledger", "kind": "agent", "agent": "set_value", "inputs": {"value": {"value": []}}},
            {"id": "bank", "kind": "agent", "agent": "set_value", "inputs": {"value": {"value": []}}},
            {"id": "reconcile_transactions", "kind": "agent", "agent": "reconcile_transactions",
             "inputs": {"left": {"from": "ledger", "path": "output.value"},
                        "right": {"from": "bank", "path": "output.value"}}},
            {"id": "fx_convert", "kind": "agent", "agent": "fx_convert",
             "inputs": {"amount": {"from": "reconcile_transactions", "path": "output.matched.amount"},
                        "rate": {"from": "reconcile_transactions", "path": "output.matched.rate"},
                        "from_currency": "EUR", "to_currency": "USD"}},
        ],
        "edges": [{"id": "e1", "source": "reconcile_transactions", "target": "fx_convert"}],
    }
    session = build(catalog, settings, recorder, [])
    workflow, issues = session._check(raw)

    assert workflow is not None, [i.render() for i in issues]
    assert workflow.get("fx_convert").parent == "each_matched"
    assert any(i.code == "loop_added" for i in issues)
    # The line into the loop was dropped; the loop's own line drawn from the data.
    assert ("reconcile_transactions", "fx_convert") not in {(e.source, e.target) for e in workflow.edges}
    assert ("reconcile_transactions", "each_matched") in {(e.source, e.target) for e in workflow.edges}


@pytest.mark.asyncio
async def test_revising_before_anything_exists_is_refused(catalog, settings, recorder):
    session = build(catalog, settings, recorder, [])
    assert await session.revise("change it") is None
    assert recorder.first("error")["code"] == "nothing_to_revise"


# --------------------------------------------------------------------------- #
# The thinking budget
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_running_out_of_thinking_budget_moves_on_to_the_graph(
    catalog, settings, recorder
):
    # The page is told "wrapping up" at this point, so the session has to wrap
    # up: stop the deliberation and still produce a graph, not end as cancelled
    # with nothing to show.
    settings.max_thinking_tokens = 10
    endless = "weighing the options once more. " * 40  # ~320 tokens
    provider = ScriptedProvider(
        [Turn(thinking=endless, content="never reached"), Turn(json_body=GOOD_GRAPH)]
    )
    session = PlanSession(
        "Read a web page and shorten it", catalog=catalog, settings=settings,
        emit=recorder, provider=provider, search=ScriptedSearch(),
    )

    assert await session.run() == SessionOutcome.completed
    assert recorder.first("graph.final") is not None
    assert "wrapping up" in recorder.text_of("assistant.delta")

    # The deliberation really stopped: the rest of the trace was never read...
    assert len(recorder.text_of("thinking.delta")) < len(endless)
    assert "never reached" not in recorder.text_of("assistant.delta")
    # ...and the next model call was the JSON step, not another round of thinking.
    assert len(provider.calls) == 2
    assert provider.calls[1]["json_schema"] is not None


@pytest.mark.asyncio
async def test_a_plan_written_before_the_budget_ran_out_is_kept(
    catalog, settings, recorder
):
    settings.max_thinking_tokens = 10
    provider = ScriptedProvider(
        [
            Turn(
                content="1. set_value holds the link 2. fetch_page reads it",
                tool=("search_agents", {"query": "fetch"}),
            ),
            Turn(thinking="and yet, on the other hand... " * 40),
            Turn(json_body=GOOD_GRAPH),
        ]
    )
    session = PlanSession(
        "Read a web page", catalog=catalog, settings=settings,
        emit=recorder, provider=provider, search=ScriptedSearch(),
    )

    assert await session.run() == SessionOutcome.completed
    emit_prompt = provider.calls[2]["messages"][1]["content"]
    assert "fetch_page reads it" in emit_prompt


# --------------------------------------------------------------------------- #
# The two phases
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_the_emit_phase_is_constrained_and_the_reasoning_phase_is_not(
    catalog, settings, recorder
):
    # This split is the whole reason the planner is reliable on a small local
    # model: reason freely, then generate under a grammar.
    provider = ScriptedProvider([Turn(content="plan"), Turn(json_body=GOOD_GRAPH)])
    session = PlanSession(
        "goal", catalog=catalog, settings=settings, emit=recorder,
        provider=provider, search=ScriptedSearch(),
    )
    await session.run()

    reasoning, emitting = provider.calls[0], provider.calls[-1]
    assert reasoning["json_schema"] is None
    assert emitting["json_schema"] is not None
    assert emitting["think"] is False  # the thinking already happened


@pytest.mark.asyncio
async def test_the_emit_phase_is_capped_so_a_model_that_keeps_thinking_stops(
    catalog, settings, recorder
):
    # Qwen3-8B in LM Studio thought for 8,000+ tokens over the JSON and wrote
    # none (13 Dec 2026). Nothing stopped it short of the full context.
    provider = ScriptedProvider([Turn(content="plan"), Turn(json_body=GOOD_GRAPH)])
    session = PlanSession(
        "goal", catalog=catalog, settings=settings, emit=recorder,
        provider=provider, search=ScriptedSearch(),
    )
    await session.run()

    reasoning, emitting = provider.calls[0], provider.calls[-1]
    assert emitting["max_tokens"] == settings.emit_max_tokens
    assert reasoning["max_tokens"] is None  # the thinking phase has its own limit
    assert Settings.model_fields["emit_max_tokens"].default == 8_000


@pytest.mark.asyncio
async def test_the_emit_schema_leaves_out_canvas_positions(catalog, settings, recorder):
    provider = ScriptedProvider([Turn(content="plan"), Turn(json_body=GOOD_GRAPH)])
    session = PlanSession(
        "goal", catalog=catalog, settings=settings, emit=recorder,
        provider=provider, search=ScriptedSearch(),
    )
    await session.run()

    # Positions are advisory and the canvas lays out the graph itself, so every
    # position field is one more thing a small model can spend tokens on.
    defs = provider.calls[-1]["json_schema"]["$defs"]
    assert "position" not in defs["AgentNode"]["properties"]


@pytest.mark.asyncio
async def test_the_workflow_schema_reaches_lm_studio_without_one_of():
    # LM Studio refuses "oneOf" outright, and the workflow schema's node list is
    # a oneOf of the four node kinds. Seen on a Mac on 13 Dec 2026: "oneOf
    # constraints are not supported", then "[constrained output failed; retrying
    # without it]". The LM Studio adapter now sends anyOf, which means the same
    # here: each node kind requires a field the other three forbid.
    schema = _graph_schema()
    assert "oneOf" in schema["properties"]["nodes"]["items"]  # still so at the source

    async with LMStudioProvider() as provider:
        body = provider._body(
            [], model="qwen/qwen3-8b", tools=None, json_schema=schema,
            temperature=None, max_tokens=None,
        )
    sent = body["response_format"]["json_schema"]["schema"]

    def keys(node) -> set[str]:
        if isinstance(node, dict):
            return set(node) | set().union(*(keys(v) for v in node.values()))
        if isinstance(node, list):
            return set().union(*(keys(v) for v in node))
        return set()

    assert "oneOf" not in keys(sent)
    kinds = sent["properties"]["nodes"]["items"]["anyOf"]
    assert [k["$ref"].rsplit("/", 1)[-1] for k in kinds] == [
        "AgentNode", "BranchNode", "ForeachNode", "WhileNode",
    ]


def test_the_check_takes_out_an_optional_input_given_the_wrong_type(catalog, settings, recorder):
    # The error on the page (29 Dec 2026): "update_payables: 'headers' wants
    # object but convert_currency.output.original_currency is string
    # (interpolating into a string produces a string)", the same for path_values.
    raw = {
        "nodes": [
            {"id": "convert_currency", "kind": "agent", "agent": "fx_convert",
             "inputs": {"amount": 10, "rate": 1.1, "from_currency": "EUR", "to_currency": "USD"}},
            {"id": "update_payables", "kind": "agent", "agent": "erp_query",
             "config": {"operation": "update"},
             "inputs": {"headers": "Currency: {{ convert_currency.output.original_currency }}",
                        "path_values": "{{ convert_currency.output.original_currency }} payables"}},
        ],
    }
    session = build(catalog, settings, recorder, [])
    workflow, issues = session._check(raw)

    assert workflow is not None, [i.render() for i in issues]
    assert workflow.get("update_payables").inputs == {}
    assert sorted(i.field for i in issues if i.code == "input_dropped") == ["headers", "path_values"]
