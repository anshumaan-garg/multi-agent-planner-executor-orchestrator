"""Workflows edited by hand on the planner page.

The page lets a person change a block's inputs, add a real or an imagined
block, delete one or move it. The server checks each edit with the planner's
own checker (``POST /workflows/check``), tells the editor what each agent takes
and gives (``GET /agents``), and starts a revise from the edited workflow when
the page sends it with ``session.revise``.
"""

from __future__ import annotations

import asyncio
import copy
import json
from typing import Any

import httpx
import pytest

from planner import editing
from planner.session import PlanSession, SessionOutcome

from planner_testkit import GOOD_GRAPH, ScriptedProvider, ScriptedSearch, Turn
from test_guided import CHOICES, ORDER, STEPS, WIRING
from test_server import Harness, scripted


@pytest.fixture
async def harness(catalog, settings):
    built = Harness(catalog, settings)
    yield built
    await built.aclose()


async def _post_check(app, body: Any) -> dict[str, Any]:
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8001"
    ) as http:
        response = await http.post("/workflows/check", json=body)
    assert response.status_code == 200, response.text
    return response.json()


def _with_imagined_approval(graph: dict[str, Any]) -> dict[str, Any]:
    """GOOD_GRAPH with a hand-added imagined block after the page is read."""
    edited = copy.deepcopy(graph)
    edited["nodes"].append(
        {
            "id": "request_approval",
            "kind": "agent",
            "agent": "request_approval",
            "label": "Request approval",
            "inputs": {
                "summary": {"from": "page", "path": "output.text"},
                "approver": {"value": "finance lead"},
            },
        }
    )
    edited["edges"].append(
        {"id": "page_to_request_approval", "source": "page", "target": "request_approval", "kind": "data"}
    )
    edited.setdefault("meta", {})["imagined"] = {
        "request_approval": "Ask a person to approve the summary before it is sent"
    }
    return edited


async def _settled(app) -> None:
    """Wait for the session's task to end: "session.done" is sent just before it does."""
    for task in list(app.namespace._tasks.values()):
        await asyncio.wait_for(asyncio.shield(task), timeout=5)


# --------------------------------------------------------------------------- #
# What the editor is told about each agent
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_the_agent_list_gives_each_agents_inputs_outputs_and_config(harness):
    app = harness.app()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8001"
    ) as http:
        agents = {a["name"]: a for a in (await http.get("/agents")).json()["agents"]}

    page = agents["fetch_page"]
    assert page["inputs"] == [
        {"name": "url", "type": "string", "required": True, "description": "Full URL including scheme"}
    ]
    outputs = {f["name"]: f for f in page["outputs"]}
    assert outputs["text"]["type"] == "string" and outputs["text"]["required"] is True
    assert outputs["truncated"]["type"] == "boolean"
    config = {f["name"]: f for f in page["config"]}
    assert config["max_chars"]["type"] == "integer" and config["max_chars"]["default"] == 200000

    http_config = {f["name"]: f for f in agents["http_request"]["config"]}
    assert http_config["method"]["enum"][:2] == ["GET", "POST"]
    # anyOf [number, null] reads as a number that may be left empty.
    assert http_config["timeout_s"]["type"] == "number"
    assert http_config["timeout_s"]["nullable"] is True


def test_an_input_described_elsewhere_in_the_schema_is_followed(catalog):
    # calculate_cart's input schema points at its own $defs for the line items.
    fields = {f["name"]: f for f in editing.agent_fields(catalog.get("calculate_cart"))["inputs"]}
    assert fields
    assert all(f["type"] in {"string", "number", "integer", "boolean", "array", "object", "any"} for f in fields.values())


# --------------------------------------------------------------------------- #
# POST /workflows/check
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_a_good_workflow_checks_out(harness):
    result = await _post_check(harness.app(), {"workflow": GOOD_GRAPH})
    assert result == {"ok": True, "parsed": True, "errors": [], "warnings": []}


@pytest.mark.asyncio
async def test_the_workflow_may_also_be_sent_on_its_own(harness):
    result = await _post_check(harness.app(), GOOD_GRAPH)
    assert result["ok"] is True


@pytest.mark.asyncio
async def test_a_wrong_output_field_is_an_error_on_the_block_that_reads_it(harness):
    edited = copy.deepcopy(GOOD_GRAPH)
    edited["nodes"][1]["inputs"]["url"] = {"from": "seed", "path": "output.nope"}

    result = await _post_check(harness.app(), {"workflow": edited})

    assert result["ok"] is False and result["parsed"] is True
    assert [e["node_id"] for e in result["errors"]] == ["page"]


@pytest.mark.asyncio
async def test_a_missing_required_input_is_an_error(harness):
    edited = copy.deepcopy(GOOD_GRAPH)
    edited["nodes"][1]["inputs"] = {}

    result = await _post_check(harness.app(), {"workflow": edited})

    assert not result["ok"]
    assert any(e["node_id"] == "page" and "url" in e["message"] for e in result["errors"])


@pytest.mark.asyncio
async def test_a_hand_added_imagined_block_is_a_warning_not_an_error(harness):
    result = await _post_check(harness.app(), {"workflow": _with_imagined_approval(GOOD_GRAPH)})

    assert result["ok"] is True
    assert result["errors"] == []
    assert [(w["code"], w["node_id"]) for w in result["warnings"]] == [
        ("imagined_block", "request_approval")
    ]


@pytest.mark.asyncio
async def test_a_real_block_reading_a_wrong_field_of_an_imagined_one_is_still_fine(harness):
    # An imagined block gives anything: nothing is claimed about a block nobody built.
    edited = _with_imagined_approval(GOOD_GRAPH)
    edited["nodes"].append(
        {
            "id": "tell",
            "kind": "agent",
            "agent": "llm_summarize",
            "inputs": {"text": "{{ request_approval.output.decision }}"},
        }
    )
    result = await _post_check(harness.app(), {"workflow": edited})
    assert result["errors"] == []


@pytest.mark.asyncio
async def test_an_unknown_agent_not_marked_imagined_is_an_error(harness):
    edited = _with_imagined_approval(GOOD_GRAPH)
    edited["meta"]["imagined"] = {}

    result = await _post_check(harness.app(), {"workflow": edited})

    assert [(e["code"], e["node_id"]) for e in result["errors"]] == [("unknown_agent", "request_approval")]


@pytest.mark.asyncio
async def test_an_imagined_block_with_an_unusable_name_says_so(harness):
    edited = _with_imagined_approval(GOOD_GRAPH)
    edited["nodes"][-1]["agent"] = "Request Approval!"

    result = await _post_check(harness.app(), {"workflow": edited})

    assert [(e["code"], e["node_id"]) for e in result["errors"]] == [("imagined_name", "request_approval")]


@pytest.mark.asyncio
async def test_a_workflow_that_does_not_parse_comes_back_with_the_reasons(harness):
    broken = copy.deepcopy(GOOD_GRAPH)
    broken["nodes"][1]["kind"] = "agent"
    broken["nodes"][1]["inputs"] = {"url": {"from": "seed"}}  # no path

    result = await _post_check(harness.app(), {"workflow": broken})

    assert result["parsed"] is False and result["ok"] is False
    assert result["errors"] and all(e["code"] == "schema" for e in result["errors"])
    # Marked on the block by its id, not its place in the list.
    assert {e["node_id"] for e in result["errors"]} == {"page"}


@pytest.mark.asyncio
async def test_a_line_to_a_deleted_block_does_not_parse(harness):
    broken = copy.deepcopy(GOOD_GRAPH)
    broken["nodes"] = broken["nodes"][1:]  # "seed" gone, the line to it kept

    result = await _post_check(harness.app(), {"workflow": broken})

    assert result["parsed"] is False
    assert "seed" in result["errors"][0]["message"]


# --------------------------------------------------------------------------- #
# A revise starts from the edited workflow
# --------------------------------------------------------------------------- #


def _guided_session(catalog, settings, recorder) -> PlanSession:
    return PlanSession(
        "Convert an invoice to dollars, categorise it, and tell finance",
        catalog=catalog,
        settings=settings.model_copy(update={"design_mode": "guided"}),
        emit=recorder,
        provider=ScriptedProvider(
            [Turn(content="plan"), Turn(json_body=STEPS), Turn(json_body=CHOICES), Turn(json_body=WIRING), Turn(json_body=ORDER)]
        ),
        search=ScriptedSearch(),
    )


@pytest.mark.asyncio
async def test_a_revise_starts_from_the_edited_workflow_and_keeps_a_hand_added_imagined_block(
    catalog, settings, recorder
):
    session = _guided_session(catalog, settings, recorder)
    assert await session.run() == SessionOutcome.completed

    # By hand: a fixed amount changed, and an imagined approval step added
    # after "categorize".
    edited = recorder.first("graph.final")["workflow"]
    edited["nodes"][0]["inputs"]["amount"] = {"value": 250}
    edited["nodes"].append(
        {
            "id": "request_approval",
            "kind": "agent",
            "agent": "request_approval",
            "label": "Request approval",
            "inputs": {"category": {"from": "categorize", "path": "output.category"}},
        }
    )
    edited["meta"]["imagined"]["request_approval"] = "Ask a manager to approve the spend"
    assert session.adopt(edited, ["added imagined block request_approval after categorize"]) == []
    assert session.workflow.get("convert").inputs["amount"].value == 250

    # The model keeps every step, the hand-added one included, and adds none.
    approval = {"id": "request_approval", "title": "Request approval", "does": "Ask a manager to approve the spend", "type": "action", "inside": ""}
    session.provider.turns += [
        Turn(json_body={"name": "Invoice check", "steps": [*STEPS["steps"], approval]}),
        # Every step kept its words: no block is picked again, so no pick question.
        Turn(json_body={**WIRING, "convert": {"inputs": {"amount": 250, "from_currency": "EUR", "to_currency": "USD", "rate": 1.08}},
                        "request_approval": {"inputs": {"category": {"from": "categorize", "path": "output.category"}}}}),
        Turn(json_body={"convert": 1, "categorize": 2, "request_approval": 3, "alert": 4}),
    ]
    revised = await session.revise("rename the workflow")

    assert revised is not None
    assert revised.meta.imagined == {
        "alert": "Send an alert to the finance team",
        "request_approval": "Ask a manager to approve the spend",
    }
    assert revised.get("request_approval").agent == "request_approval"
    # The step list the model was shown came from the edited workflow, and the
    # change log says it was edited by hand.
    steps_prompt = session.provider.calls[5]["messages"][1]["content"]
    assert '"id": "request_approval"' in steps_prompt
    assert "edited by hand on the page (added imagined block request_approval after categorize)" in steps_prompt
    # The kept step was shown with the amount set by hand.
    wiring_prompt = session.provider.calls[-2]["messages"][1]["content"]
    assert '"amount": {"value": 250}' in wiring_prompt or '"amount": 250' in wiring_prompt


@pytest.mark.asyncio
async def test_a_replaced_block_does_not_keep_the_old_steps_words(catalog, settings, recorder):
    session = _guided_session(catalog, settings, recorder)
    await session.run()
    assert {s.id for s in session._steps} == {"convert", "categorize", "alert"}

    edited = recorder.first("graph.final")["workflow"]
    node = next(n for n in edited["nodes"] if n["id"] == "categorize")
    node["agent"] = "llm_classify"
    session.adopt(edited)

    assert {s.id for s in session._steps} == {"convert", "alert"}


def test_adopting_an_edited_workflow_with_check_errors_keeps_them_for_the_revise(catalog, settings, recorder):
    session = PlanSession("g", catalog=catalog, settings=settings, emit=recorder, provider=ScriptedProvider([]))
    edited = copy.deepcopy(GOOD_GRAPH)
    edited["nodes"][1]["inputs"] = {}

    errors = session.adopt(edited)

    assert session.workflow is not None and session.workflow.get("page").inputs == {}
    assert errors and errors[0].node_id == "page"


def test_an_edited_workflow_that_does_not_parse_is_refused_and_nothing_changes(catalog, settings, recorder):
    session = PlanSession("g", catalog=catalog, settings=settings, emit=recorder, provider=ScriptedProvider([]))
    session.adopt(copy.deepcopy(GOOD_GRAPH))
    before = session.workflow

    with pytest.raises(editing.EditedWorkflowError, match="could not be read"):
        session.adopt({"version": "1.0", "id": "x", "name": "x", "nodes": []})

    assert session.workflow is before


@pytest.mark.asyncio
async def test_revise_over_the_socket_adopts_the_edited_workflow(harness, monkeypatch):
    providers = scripted(
        monkeypatch,
        [
            Turn(content="1. set_value 2. fetch_page"),
            Turn(json_body=GOOD_GRAPH),
            # The revise (one-go mode in these settings): the edited graph again.
            Turn(json_body=_with_imagined_approval(GOOD_GRAPH)),
        ],
    )
    app = harness.app()
    client = harness.client(app)
    await client.connect()
    await client.emit("session.start", {"goal": "Read a web page", "allow_web_search": False})
    await client.until("session.done")
    await _settled(app)

    await client.emit(
        "session.revise",
        {
            "instruction": "keep it as it is",
            "workflow": _with_imagined_approval(GOOD_GRAPH),
            "edits": ["added imagined block request_approval after page"],
        },
    )
    received = await client.until("session.done")

    final = next(p for n, p in received if n == "graph.final")
    assert final["revision"] == 2
    # A revise ends like a plan does, so the page stops showing it as running.
    assert received[-1] == ("session.done", {"session_id": final["session_id"], "reason": "completed"})
    assert final["workflow"]["meta"]["imagined"] == {
        "request_approval": "Ask a person to approve the summary before it is sent"
    }
    # The model was asked to change the edited workflow, not the planner's copy.
    revise_call = next(c for c in providers[0].calls if "keep it as it is" in json.dumps(c["messages"]))
    assert "request_approval" in json.dumps(revise_call["messages"])
    assert "error" not in [n for n, _ in received]


@pytest.mark.asyncio
async def test_revise_over_the_socket_refuses_an_edited_workflow_that_does_not_parse(harness, monkeypatch):
    providers = scripted(
        monkeypatch,
        [Turn(content="1. set_value 2. fetch_page"), Turn(json_body=GOOD_GRAPH)],
    )
    app = harness.app()
    client = harness.client(app)
    await client.connect()
    await client.emit("session.start", {"goal": "Read a web page", "allow_web_search": False})
    await client.until("session.done")
    await _settled(app)
    calls_before = len(providers[0].calls)

    broken = copy.deepcopy(GOOD_GRAPH)
    broken["nodes"][0]["kind"] = "nonsense"
    await client.emit("session.revise", {"instruction": "add a step", "workflow": broken})
    received = await client.until("error")

    problem = next(p for n, p in received if n == "error")
    assert problem["code"] == "edited_workflow_invalid"
    assert "could not be read" in problem["message"]
    assert "graph.final" not in [n for n, _ in received]
    assert len(providers[0].calls) == calls_before  # the model was never asked


@pytest.mark.asyncio
async def test_a_revise_with_an_edited_workflow_works_after_the_session_was_lost(harness, monkeypatch):
    # The planner restarted, or the page reconnected: the edited workflow is
    # all there is, and it is enough to start from.
    scripted(monkeypatch, [Turn(json_body=GOOD_GRAPH)])
    client = harness.client(harness.app())
    await client.connect()

    await client.emit("session.revise", {"instruction": "keep it", "workflow": GOOD_GRAPH})
    received = await client.until("graph.final")

    assert "error" not in [n for n, _ in received]


def test_the_revise_goal_does_not_bring_in_the_rules_of_retail_orders(catalog, settings, recorder):
    # "Changed since, in order:" made every revise's ordering step use the rules
    # of e-commerce orders, whatever the workflow was about.
    session = PlanSession(
        "Read a news page and summarise it", catalog=catalog, settings=settings, emit=recorder, provider=ScriptedProvider([])
    )
    goal = session._goal_with("rename the workflow")
    assert catalog.areas_of(["fetch_page", "llm_summarize"], goal) == set()
