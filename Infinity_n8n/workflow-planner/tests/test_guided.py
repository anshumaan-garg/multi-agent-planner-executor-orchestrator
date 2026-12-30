"""The guided design step: steps, a real block for each, the wiring, then the order.

The point of the guided design is that the model only ever picks from real
names. These tests check that the templates really do list only real names,
that a step with no real block becomes a marked, imagined block instead of an
error, and that a design that still fails is shown as a draft rather than lost.
"""

from __future__ import annotations

from fractions import Fraction

import pytest
from infinity_shared.events import GraphDraft
from infinity_shared.graph.deps import dependencies
from infinity_shared.graph.models import Workflow

from planner import guided
from planner.matching import shortlists
from planner.session import PlanSession, SessionOutcome

from planner_testkit import GOOD_GRAPH, ScriptedProvider, ScriptedSearch, Turn


@pytest.fixture
def guided_settings(settings):
    return settings.model_copy(update={"design_mode": "guided"})


def build(catalog, settings, recorder, turns) -> PlanSession:
    return PlanSession(
        "Convert an invoice to dollars, categorise it, and tell finance",
        catalog=catalog,
        settings=settings,
        emit=recorder,
        provider=ScriptedProvider(turns),
        search=ScriptedSearch(),
    )


STEPS = {
    "name": "Invoice check",
    "steps": [
        {"id": "convert", "title": "Convert to USD", "does": "Convert the invoice amount from euros to dollars", "type": "action", "inside": ""},
        {"id": "categorize", "title": "Categorise the spend", "does": "Categorize the expense", "type": "action", "inside": ""},
        {"id": "alert", "title": "Tell finance", "does": "Send an alert to the finance team", "type": "action", "inside": ""},
    ],
}
CHOICES = {"convert": "fx_convert", "categorize": "categorize_transaction", "alert": "none"}
WIRING = {
    "convert": {"inputs": {"amount": 100, "from_currency": "EUR", "to_currency": "USD", "rate": 1.08}},
    "categorize": {"inputs": {"description": "Office chairs", "amount": {"from": "convert", "path": "output.amount"}}},
    "alert": {"inputs": {"category": {"from": "categorize", "path": "output.category"}}},
}
ORDER = {"convert": 1, "categorize": 2, "alert": 3}


# --------------------------------------------------------------------------- #
# Matching a plain-language step to real blocks
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("step", "best"),
    [
        ("Get the payable record from the accounting system", "erp_query"),
        ("Pay the vendor", "payment_gateway_request"),
        ("Convert the amount to dollars", "fx_convert"),
        ("Categorize the expense", "categorize_transaction"),
        ("Send an alert to the finance team", "http_request"),
        ("Look for duplicate or suspicious transactions", "detect_transaction_anomalies"),
        ("Match bank statement lines to ledger entries", "reconcile_transactions"),
        ("Summarize the results", "llm_summarize"),
        ("Use fx_convert to change the currency", "fx_convert"),
    ],
)
def test_a_plain_step_lists_the_right_block_first(catalog, step, best):
    # Measured on 13 Dec 2026: plain word search had the ERP block 4th for the
    # payable record and nothing useful for the alert.
    found = shortlists(catalog, {"s": step})["s"]
    assert found[0].name == best
    assert len(found) <= 5


def test_a_step_nothing_matches_gets_no_list(catalog):
    assert shortlists(catalog, {"s": "Xyzzy frobnicate"})["s"] == []


def test_a_step_does_not_pull_in_its_own_area(catalog):
    # Found 13 Dec 2026: "short summary" scores the hospital-handover summariser
    # highest on the words alone, and it kept first place in a finance workflow.
    finance = {
        "convert": "Convert to dollars. Convert the invoice amount from euros to dollars",
        "categorize": "Sort into a category. Categorize the expense",
        "summary": "Write a short summary. Summarize the results",
    }
    assert shortlists(catalog, finance)["summary"][0].name == "llm_summarize"

    hospital = {
        "note": "Read the note. Extract fields from the patient's clinical note",
        "handover": "Write the handover. Summarize the clinical note for the next shift",
    }
    assert shortlists(catalog, hospital)["handover"][0].name == "summarize_clinical_note"


# --------------------------------------------------------------------------- #
# Reading the model's answers
# --------------------------------------------------------------------------- #


def test_step_ids_types_and_loops_are_made_safe():
    name, steps = guided.read_steps(
        {
            "name": "  Loop   test ",
            "steps": [
                {"id": "Fetch Invoices!", "title": "Fetch", "does": "fetch", "type": "action", "inside": ""},
                {"id": "fetch_invoices", "title": "Again", "does": "again", "type": "dance", "inside": "nowhere"},
                {"id": "each", "title": "Each", "does": "each invoice", "type": "for_each", "inside": "each"},
                {"id": "pay", "title": "Pay", "does": "pay it", "type": "action", "inside": "each"},
                "junk",
            ],
        }
    )
    assert name == "Loop test"
    assert [s.id for s in steps] == ["fetch_invoices", "fetch_invoices_2", "each", "pay"]
    assert steps[1].type == "action"  # unknown type
    assert steps[1].inside is None  # not a loop
    assert steps[2].inside is None  # a loop inside itself
    assert steps[3].inside == "each"


def test_an_unusable_steps_answer_gives_no_steps():
    assert guided.read_steps("not an object")[1] == []
    assert guided.read_steps({"name": "x", "steps": "nope"})[1] == []


def test_choices_take_none_at_its_word_and_fall_back_to_the_best_match():
    options = {"a": ["fx_convert", "set_value"], "b": ["http_request"], "c": ["llm_summarize"]}
    picked = guided.read_choices({"a": "set_value", "b": "none", "c": "made_up"}, options)
    assert picked == {"a": "set_value", "b": None, "c": "llm_summarize"}
    # No usable answer at all: every step gets its best match, not an imagined block.
    assert guided.read_choices(None, options) == {"a": "fx_convert", "b": "http_request", "c": "llm_summarize"}


# --------------------------------------------------------------------------- #
# The templates allow only real names
# --------------------------------------------------------------------------- #


def test_the_choice_template_lists_only_each_steps_own_blocks():
    schema = guided.choice_schema({"a": ["fx_convert"], "b": ["http_request", "llm_prompt"]})
    assert schema["properties"]["a"]["enum"] == ["fx_convert", "none"]
    assert schema["properties"]["b"]["enum"] == ["http_request", "llm_prompt", "none"]
    assert schema["additionalProperties"] is False


def test_the_wiring_template_allows_only_real_inputs_and_real_outputs(catalog):
    _, steps = guided.read_steps(STEPS)
    blocks = {
        "convert": catalog.get("fx_convert"),
        "categorize": catalog.get("categorize_transaction"),
        "alert": None,
    }
    schema = guided.wiring_schema(steps, blocks)

    convert = schema["properties"]["convert"]["properties"]["inputs"]
    assert set(convert["properties"]) == {"amount", "from_currency", "to_currency", "rate"}
    assert set(convert["required"]) == {"amount", "from_currency", "to_currency", "rate"}
    assert convert["additionalProperties"] is False

    # An imagined block has no list of inputs yet, so any name goes.
    alert = schema["properties"]["alert"]["properties"]["inputs"]
    assert "properties" not in alert and alert["additionalProperties"]

    # A value read from another step names a real step and one of its real outputs.
    defs = schema["$defs"]
    refs = {
        d["properties"]["from"]["enum"][0]: d["properties"]["path"]["pattern"]
        for key, d in defs.items()
        if key.startswith("from_")
    }
    assert set(refs) == {"convert", "categorize"}  # alert is last: no step reads it
    import re

    assert re.match(refs["categorize"], "output.category")
    assert not re.match(refs["categorize"], "output.made_up")


# --------------------------------------------------------------------------- #
# Values run down the list, and a block gets the config it needs
# --------------------------------------------------------------------------- #

#: The run of 16 Dec 2026, goal "End to end financial workflow without fraud
#: detection": every try failed on "'llm_extract' requires the config option
#: 'fields'" and "fetch_invoices -> process_invoices -> fetch_invoices".
INVOICE_STEPS = {
    "name": "Invoices",
    "steps": [
        {"id": "fetch_invoices", "title": "Fetch open invoices", "does": "Fetch the open invoices from the accounting system API", "type": "action", "inside": ""},
        {"id": "process_invoices", "title": "Process invoices", "does": "Extract the invoice number, vendor and amount from the invoices", "type": "action", "inside": ""},
        {"id": "big", "title": "Large amount?", "does": "Check whether the amount is large", "type": "decision", "inside": ""},
        {"id": "approve", "title": "Ask for approval", "does": "Send the invoice for approval", "type": "action", "inside": ""},
    ],
}
INVOICE_CHOICES = {"fetch_invoices": "http_request", "process_invoices": "llm_extract", "approve": "none"}
#: What that run's answer amounted to: the first step reads the second, and
#: llm_extract has no config.
INVOICE_LOOP = {
    "fetch_invoices": {"inputs": {"url": {"from": "process_invoices", "path": "output.data"}}},
    "process_invoices": {"inputs": {"text": {"from": "fetch_invoices", "path": "output.text"}}},
    "big": {"inputs": {"amount": {"from": "process_invoices", "path": "output.data.amount"}},
            "cases": [{"when": "amount > 1000", "target": "approve"}], "default": "none"},
    "approve": {"inputs": {"invoice": {"from": "process_invoices", "path": "output.data"}}},
}
INVOICE_FIXED = {
    **INVOICE_LOOP,
    "fetch_invoices": {"inputs": {"url": "https://erp.example/invoices?status=open"}},
    "process_invoices": {
        "inputs": {"text": {"from": "fetch_invoices", "path": "output.text"}},
        "config": {"fields": {"invoice_number": "the invoice number", "amount": "the total due"}},
    },
}


def _invoice_schema(catalog):
    _, steps = guided.read_steps(INVOICE_STEPS)
    blocks = {
        "fetch_invoices": catalog.get("http_request"),
        "process_invoices": catalog.get("llm_extract"),
        "approve": None,
    }
    return steps, blocks, guided.wiring_schema(steps, blocks)


def _readable(schema, step_id: str) -> set[str]:
    """Every step whose values ``step_id`` may read, following the template's $refs."""
    defs, found, seen = schema["$defs"], set(), set()

    def walk(node):
        if isinstance(node, dict):
            target = node.get("$ref", "").removeprefix("#/$defs/")
            if target and target not in seen:
                seen.add(target)
                walk(defs[target])
            source = node.get("properties", {}).get("from", {})
            if "enum" in source:
                found.update(source["enum"])
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(schema["properties"][step_id])
    return found


def test_a_step_can_read_only_steps_before_it_and_lead_only_to_steps_after_it(catalog):
    _, _, schema = _invoice_schema(catalog)

    assert _readable(schema, "fetch_invoices") == set()  # the first step: fixed values only
    assert _readable(schema, "process_invoices") == {"fetch_invoices"}
    assert _readable(schema, "big") == {"fetch_invoices", "process_invoices"}
    assert _readable(schema, "approve") == {"fetch_invoices", "process_invoices"}  # a decision gives no values

    big = schema["properties"]["big"]["properties"]
    assert big["cases"]["items"]["properties"]["target"]["enum"] == ["approve"]
    assert big["default"]["enum"] == ["approve", "none"]


def test_a_block_that_needs_a_config_option_must_be_given_it(catalog):
    _, _, schema = _invoice_schema(catalog)
    process = schema["properties"]["process_invoices"]
    assert "config" in process["required"]
    config = process["properties"]["config"]
    assert config["required"] == ["fields"]
    # In the shape the block reads it: names, each with a description.
    assert config["properties"]["fields"] == {"type": "object", "additionalProperties": {"type": "string"}}
    assert config["properties"]["temperature"] == {"type": "number"}

    # Options that are all optional can still be left out.
    assert "config" not in schema["properties"]["fetch_invoices"]["required"]

    # A list keeps its least length; a shape the engines may not read stays open.
    _, steps = guided.read_steps({"name": "x", "steps": [
        {"id": "sort", "title": "Sort", "does": "sort it", "type": "action", "inside": ""},
        {"id": "grade", "title": "Grade", "does": "grade it", "type": "action", "inside": ""},
    ]})
    options = guided.wiring_schema(steps, {"sort": catalog.get("llm_classify"), "grade": catalog.get("grade_against_rubric")})
    labels = options["properties"]["sort"]["properties"]["config"]["properties"]["labels"]
    assert labels == {"type": "array", "items": {"type": "string"}, "minItems": 2}
    criteria = options["properties"]["grade"]["properties"]["config"]["properties"]["criteria"]
    assert criteria == {"type": "array", "minItems": 1}


def test_the_template_refuses_the_answer_that_failed_and_takes_the_fixed_one(catalog):
    jsonschema = pytest.importorskip("jsonschema")
    _, _, schema = _invoice_schema(catalog)
    check = jsonschema.Draft202012Validator(schema)

    problems = {(tuple(e.absolute_path), e.validator) for e in check.iter_errors(INVOICE_LOOP)}
    # Exactly the two mistakes of that run, and nothing else.
    assert problems == {
        (("fetch_invoices", "inputs", "url"), "anyOf"),  # reads a later step
        (("process_invoices",), "required"),  # no config
    }
    assert list(check.iter_errors(INVOICE_FIXED)) == []

    # Reading a later step by reference is refused on its own, too.
    later = {**INVOICE_FIXED, "fetch_invoices": {"inputs": {"url": {"from": "approve", "path": "output"}}}}
    assert list(check.iter_errors(later))
    # And so is a decision path back up the list.
    back = {**INVOICE_FIXED, "big": {**INVOICE_FIXED["big"], "default": "fetch_invoices"}}
    assert list(check.iter_errors(back))


def test_a_for_each_listed_first_takes_its_list_from_outside(catalog):
    _, steps = guided.read_steps({"name": "x", "steps": [
        {"id": "each", "title": "Each", "does": "each invoice", "type": "for_each", "inside": ""},
        {"id": "pay", "title": "Pay", "does": "pay it", "type": "action", "inside": "each"},
    ]})
    schema = guided.wiring_schema(steps, {"pay": None})
    over = schema["properties"]["each"]["properties"]["over"]
    assert over["properties"]["from"]["pattern"] == guided.STEP_ID_PATTERN
    # The step inside reads the loop's item, the loop being listed first.
    given = schema["$defs"]["given_pay"]["anyOf"]
    assert {"$ref": "#/$defs/from_each"} in given


#: The second run of 16 Dec 2026 (an X-ray claims goal) failed every try on
#: "'left' wants array but submit_claim.output.elapsed_ms is number".
CLAIM_STEPS = {
    "name": "Claims",
    "steps": [
        {"id": "submit_claim", "title": "Submit the claim", "does": "Send the claim to the payer's API", "type": "action", "inside": ""},
        {"id": "process_denials", "title": "Process denials", "does": "Match denied claims against what was sent", "type": "action", "inside": ""},
        {"id": "each_denial", "title": "Each denial", "does": "For each denied claim", "type": "for_each", "inside": ""},
    ],
}


def _claim_schema(catalog):
    _, steps = guided.read_steps(CLAIM_STEPS)
    blocks = {"submit_claim": catalog.get("http_request"), "process_denials": catalog.get("reconcile_transactions")}
    return guided.wiring_schema(steps, blocks)


def _paths_offered(schema, binding) -> dict[str, str]:
    """Step id -> path pattern, for every step a binding may read."""
    defs = schema["$defs"]
    choices = defs[binding["$ref"].removeprefix("#/$defs/")].get("anyOf", [binding])
    found = {}
    for choice in choices:
        ref = defs.get(choice.get("$ref", "").removeprefix("#/$defs/"), choice)
        if "from" in ref.get("properties", {}) and "enum" in ref["properties"]["from"]:
            found[ref["properties"]["from"]["enum"][0]] = ref["properties"]["path"]["pattern"]
    return found


def test_an_input_is_offered_only_outputs_of_a_type_that_fits(catalog):
    import re

    schema = _claim_schema(catalog)
    left = schema["properties"]["process_denials"]["properties"]["inputs"]["properties"]["left"]
    pattern = _paths_offered(schema, left)["submit_claim"]

    assert not re.match(pattern, "output.elapsed_ms")  # a number: what that run wrote
    assert not re.match(pattern, "output.status") and not re.match(pattern, "output.text")
    assert re.match(pattern, "output.json_body")  # the reply's body can be a list
    assert re.match(pattern, "output.json_body.denied")  # and so can what is inside it
    assert not re.match(pattern, "output.elapsed_ms.x")  # a number has nothing inside

    # An input of no fixed type is still offered every real output.
    _, steps = guided.read_steps(CLAIM_STEPS)
    loose = guided.wiring_schema(steps, {"submit_claim": catalog.get("http_request"), "process_denials": None})
    anything = loose["properties"]["process_denials"]["properties"]["inputs"]["additionalProperties"]
    assert re.match(_paths_offered(loose, anything)["submit_claim"], "output.elapsed_ms")


def test_a_for_each_goes_only_over_outputs_that_can_be_lists(catalog):
    import re

    schema = _claim_schema(catalog)
    over = schema["properties"]["each_denial"]["properties"]["over"]
    offered = _paths_offered(schema, over) if "$ref" in over else {}
    if "anyOf" in over:
        offered = {k: v for c in over["anyOf"] for k, v in _paths_offered(schema, c).items()}
    assert re.match(offered["process_denials"], "output.only_left")  # a list
    assert not re.match(offered["process_denials"], "output.matched_count")  # a number
    assert not re.match(offered["submit_claim"], "output.elapsed_ms")


def test_the_template_refuses_a_wrong_type_and_takes_a_fitting_one(catalog):
    jsonschema = pytest.importorskip("jsonschema")
    check = jsonschema.Draft202012Validator(_claim_schema(catalog))
    answer = {
        "submit_claim": {"inputs": {"url": "https://payer.example/claims"}, "config": {"method": "POST"}},
        "process_denials": {"inputs": {
            "left": {"from": "submit_claim", "path": "output.elapsed_ms"},
            "right": {"value": []},
        }},
        "each_denial": {"over": {"from": "process_denials", "path": "output.only_left"}},
    }
    problems = {tuple(e.absolute_path) for e in check.iter_errors(answer)}
    assert problems == {("process_denials", "inputs", "left")}

    answer["process_denials"]["inputs"]["left"] = {"from": "submit_claim", "path": "output.json_body.denied"}
    assert list(check.iter_errors(answer)) == []


# --------------------------------------------------------------------------- #
# Loops that get through anyway are cut where they go against the plan
# --------------------------------------------------------------------------- #


def _graph(nodes, edges=()):
    from infinity_shared.graph.models import Workflow

    return Workflow.model_validate({"version": "1.0", "id": "wf", "name": "t", "nodes": nodes, "edges": list(edges)})


def test_a_read_from_a_later_step_that_makes_a_loop_is_cut():
    from infinity_shared.graph.deps import dependencies, find_cycle

    workflow = _graph([
        {"id": "fetch_invoices", "agent": "http_request", "inputs": {
            "url": "{{ process_invoices.output.data.next_page }}", "method": "GET"}},
        {"id": "process_invoices", "agent": "llm_extract", "inputs": {
            "text": {"from": "fetch_invoices", "path": "output.text"}}},
    ])
    fixed, issues = guided.break_loops(workflow)

    assert find_cycle(dependencies(fixed)) is None
    nodes = {n.id: n for n in fixed.nodes}
    assert set(nodes["fetch_invoices"].inputs) == {"method"}  # only the input that looped
    assert "text" in nodes["process_invoices"].inputs  # the read that runs the plan's way stays
    [issue] = issues
    assert issue.code == "loop_cut" and issue.severity == "warning" and issue.node_id == "fetch_invoices"
    assert "fetch_invoices -> process_invoices -> fetch_invoices" in issue.message
    assert "'url'" in issue.message


def test_a_read_from_a_later_step_with_no_loop_is_kept():
    # Listed out of order, but nothing waits for anything twice: it runs fine.
    workflow = _graph([
        {"id": "send", "agent": "http_request", "inputs": {"url": "https://x.example", "body": {"from": "make", "path": "output.text"}}},
        {"id": "make", "agent": "llm_summarize", "inputs": {"text": "notes"}},
    ])
    assert guided.break_loops(workflow) == (workflow, [])


def test_a_decision_path_back_up_the_list_is_cut_and_its_lines_renumbered():
    workflow = _graph(
        [
            {"id": "fetch", "agent": "http_request", "inputs": {"url": "https://x.example"}},
            {"id": "decide", "kind": "control", "control": "branch",
             "inputs": {"status": {"from": "fetch", "path": "output.status"}},
             "cases": [{"when": "status == 500", "target": "fetch"}, {"when": "status == 200", "target": "done"}]},
            {"id": "done", "agent": "llm_summarize", "inputs": {"text": "ok"}},
        ],
        [
            {"id": "e1", "source": "decide", "target": "fetch", "kind": "case", "case": 0},
            {"id": "e2", "source": "decide", "target": "done", "kind": "case", "case": 1},
        ],
    )
    fixed, issues = guided.break_loops(workflow)

    decide = next(n for n in fixed.nodes if n.id == "decide")
    assert [c.target for c in decide.cases] == ["done"]
    assert [(e.target, e.case) for e in fixed.edges] == [("done", 0)]
    assert issues[0].node_id == "decide" and "removed the path back to 'fetch'" in issues[0].message


def test_a_loop_with_nothing_to_cut_is_left_for_the_check():
    # The decision's only path leads back: cutting it would leave a decision
    # with nowhere to go, so the check reports the loop instead.
    workflow = _graph([
        {"id": "fetch", "agent": "http_request", "inputs": {"url": "https://x.example"}},
        {"id": "decide", "kind": "control", "control": "branch",
         "inputs": {"status": {"from": "fetch", "path": "output.status"}},
         "cases": [{"when": "status == 500", "target": "fetch"}]},
    ])
    assert guided.break_loops(workflow) == (workflow, [])


@pytest.mark.asyncio
async def test_the_failed_invoice_run_now_explains_itself_and_recovers(catalog, guided_settings, recorder):
    turns = [
        Turn(content="plan"),
        Turn(json_body=INVOICE_STEPS),
        Turn(json_body=INVOICE_CHOICES),
        # A server that ignored the template, as a safety net must expect.
        Turn(json_body=INVOICE_LOOP),
        Turn(json_body=INVOICE_FIXED),
        Turn(json_body={"fetch_invoices": 1, "process_invoices": 2, "big": 3, "approve": 4}),
    ]
    session = PlanSession(
        "End to end financial workflow without fraud detection",
        catalog=catalog, settings=guided_settings, emit=recorder,
        provider=ScriptedProvider(turns), search=ScriptedSearch(),
    )
    assert await session.run() == SessionOutcome.completed

    # The retry is told what to write and why the input went, not "a loop".
    asked = [call["messages"][-1]["content"] for call in session.provider.calls]
    retry = next(text for text in asked if "did not check out" in text)
    assert "requires the config option 'fields' (Field name to description" in retry
    assert "removed input 'url': it read 'process_invoices', a later step" in retry
    assert "depend on each other in a loop" not in retry

    final = recorder.first("graph.final")["workflow"]
    nodes = {n["id"]: n for n in final["nodes"]}
    assert nodes["process_invoices"]["config"]["fields"]["amount"] == "the total due"
    assert nodes["approve"]["agent"] == "approve"  # imagined: no real block asks for approval


# --------------------------------------------------------------------------- #
# A whole guided session
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_a_step_with_no_real_block_becomes_a_marked_imagined_block(
    catalog, guided_settings, recorder
):
    provider_turns = [
        Turn(content="plan"), Turn(json_body=STEPS), Turn(json_body=CHOICES), Turn(json_body=WIRING), Turn(json_body=ORDER),
    ]
    session = build(catalog, guided_settings, recorder, provider_turns)
    assert await session.run() == SessionOutcome.completed

    final = recorder.first("graph.final")
    nodes = {n["id"]: n for n in final["workflow"]["nodes"]}
    assert nodes["convert"]["agent"] == "fx_convert"
    assert nodes["categorize"]["agent"] == "categorize_transaction"
    assert nodes["alert"]["agent"] == "alert"
    assert nodes["convert"]["label"] == "Convert to USD"
    assert final["workflow"]["meta"]["imagined"] == {"alert": "Send an alert to the finance team"}
    assert [w["node_id"] for w in final["warnings"] if w["code"] == "imagined_block"] == ["alert"]

    # Lines follow the data, so the imagined block is joined in like any other,
    # and the data already runs in the order given: no line is added for it.
    assert {(e["source"], e["target"]) for e in final["workflow"]["edges"]} == {
        ("convert", "categorize"),
        ("categorize", "alert"),
    }
    narration = recorder.text_of("assistant.delta")
    assert "alert -> imagined (no real block)" in narration
    assert "convert -> fx_convert" in narration


@pytest.mark.asyncio
async def test_every_design_question_is_asked_under_a_template_without_thinking(
    catalog, guided_settings, recorder
):
    turns = [
        Turn(content="plan"), Turn(json_body=STEPS), Turn(json_body=CHOICES), Turn(json_body=WIRING), Turn(json_body=ORDER),
    ]
    session = build(catalog, guided_settings, recorder, turns)
    await session.run()

    steps_call, choose_call, wire_call, order_call = session.provider.calls[1:5]
    for call in (steps_call, choose_call, wire_call, order_call):
        assert call["json_schema"] is not None
        assert call["think"] is False
        assert call["max_tokens"] == guided_settings.emit_max_tokens
    assert "fx_convert" in choose_call["json_schema"]["properties"]["convert"]["enum"]
    assert set(wire_call["json_schema"]["properties"]) == {"convert", "categorize", "alert"}
    assert order_call["json_schema"]["properties"]["alert"] == {"enum": [1, 2, 3]}


@pytest.mark.asyncio
async def test_a_step_nothing_matches_is_imagined_without_asking(catalog, guided_settings, recorder):
    steps = {"name": "Odd", "steps": [{"id": "odd", "title": "Xyzzy", "does": "Xyzzy frobnicate", "type": "action", "inside": ""}]}
    turns = [
        Turn(content="plan"), Turn(json_body=steps), Turn(json_body={"odd": {"inputs": {"thing": "x"}}}),
        Turn(json_body={"odd": 1}),
    ]
    session = build(catalog, guided_settings, recorder, turns)
    assert await session.run() == SessionOutcome.completed

    # Four model calls: the plan, the steps, the wiring, the order. No list to choose from.
    assert len(session.provider.calls) == 4
    assert recorder.first("graph.final")["workflow"]["meta"]["imagined"] == {"odd": "Xyzzy frobnicate"}


@pytest.mark.asyncio
async def test_a_design_that_never_checks_out_is_shown_as_a_draft(catalog, guided_settings, recorder):
    broken = {**WIRING, "categorize": {"inputs": {"amount": {"from": "convert", "path": "output.amount"}}}}
    turns = [Turn(content="plan"), Turn(json_body=STEPS), Turn(json_body=CHOICES), Turn(json_body=broken), Turn(json_body=broken)]
    session = build(catalog, guided_settings, recorder, turns)
    assert await session.run() == SessionOutcome.failed

    # Never as a final graph: it cannot run. As a draft, with its problems.
    assert recorder.of("graph.final") == []
    draft = recorder.first("graph.draft")
    GraphDraft.model_validate(draft)
    assert any(e["code"] == "missing_input" and e["node_id"] == "categorize" for e in draft["errors"])
    assert recorder.names().index("graph.draft") < recorder.names().index("validation.failed")
    # Kept, so "revise" can fix it.
    assert session.workflow is not None and session.revision == 1


@pytest.mark.asyncio
async def test_unreadable_steps_fall_back_to_writing_the_workflow_in_one_go(
    catalog, guided_settings, recorder
):
    turns = [Turn(content="plan"), Turn(content="no json here"), Turn(content="still none"), Turn(json_body=GOOD_GRAPH)]
    session = build(catalog, guided_settings, recorder, turns)
    assert await session.run() == SessionOutcome.completed
    assert recorder.first("graph.final") is not None
    assert "writing the whole workflow in one go" in recorder.text_of("assistant.delta")


# --------------------------------------------------------------------------- #
# Values and paths that name a step the workflow does not have
# --------------------------------------------------------------------------- #

#: Like the run on the Mac on 13 Dec 2026, which failed three tries with
#: "refers to node 'user_input', which is not in this workflow" and the like:
#: the card, the payment and the bank feed come from outside the workflow.
OUTSIDE_DATA = {
    "version": "1.0",
    "id": "wf_pay",
    "name": "Card payment",
    "nodes": [
        {"id": "validate_card", "kind": "agent", "agent": "validate_card", "inputs": {
            "number": {"from": "user_input", "path": "output.card_number"},
            "expiry_month": {"from": "user_input", "path": "output.expiry_month"},
            "expiry_year": "{{ user_input.output.expiry_year }}"}},
        {"id": "convert", "kind": "agent", "agent": "fx_convert", "inputs": {
            "amount": {"from": "payment_details", "path": "output.amount"},
            "from_currency": {"from": "payment_details", "path": "output.currency"},
            "to_currency": "USD",
            "rate": {"from": "exchange_rate", "path": "output.rate"}}},
        {"id": "reconcile", "kind": "agent", "agent": "reconcile_transactions", "inputs": {
            "left": {"from": "ledger", "path": "output.entries"},
            "right": {"from": "bank_feed", "path": "output.lines"}}},
        # The step's block name rather than its id, and a typo of an id.
        {"id": "note", "kind": "agent", "agent": "llm_summarize", "inputs": {
            "text": {"from": "fx_convert", "path": "output.currency"}}},
        {"id": "summary", "kind": "agent", "agent": "llm_summarize", "inputs": {
            "text": "Paid {{ convrt.output.amount }} {{ convert.output.currency }}"}},
    ],
    "edges": [],
}


@pytest.mark.asyncio
async def test_data_from_outside_the_workflow_becomes_imagined_blocks(catalog, settings, recorder):
    # The one-go path (settings is "single"): it can name any step it likes.
    session = build(catalog, settings, recorder, [Turn(content="plan"), Turn(json_body=OUTSIDE_DATA)])
    assert await session.run() == SessionOutcome.completed

    final = recorder.first("graph.final")["workflow"]
    imagined = final["meta"]["imagined"]
    assert set(imagined) == {"user_input", "payment_details", "exchange_rate", "bank_feed", "ledger"}
    assert "card_number, expiry_month, expiry_year" in imagined["user_input"]
    assert "outside the workflow" in imagined["payment_details"]
    nodes = {n["id"]: n for n in final["nodes"]}
    assert nodes["user_input"]["label"] == "User input"
    assert nodes["bank_feed"]["inputs"] == {}

    # A block name and a typo are read from the step meant; nothing is added.
    assert nodes["note"]["inputs"]["text"] == {"from": "convert", "path": "output.currency"}
    assert nodes["summary"]["inputs"]["text"] == "Paid {{ convert.output.amount }} {{ convert.output.currency }}"
    repaired = [w["message"] for w in recorder.first("graph.final")["warnings"] if w["code"] == "ref_repaired"]
    assert len(repaired) == 2
    # The added blocks are joined by lines like any other.
    assert ("bank_feed", "reconcile") in {(e["source"], e["target"]) for e in final["edges"]}


@pytest.mark.asyncio
async def test_the_guided_wiring_can_name_outside_data_in_text(catalog, guided_settings, recorder):
    wiring = {**WIRING, "convert": {"inputs": {
        "amount": "{{ invoice.output.amount }}", "from_currency": "EUR", "to_currency": "USD", "rate": 1.08}}}
    turns = [
        Turn(content="plan"), Turn(json_body=STEPS), Turn(json_body=CHOICES), Turn(json_body=wiring),
        Turn(json_body={"invoice": 1, **{k: v + 1 for k, v in ORDER.items()}}),
    ]
    session = build(catalog, guided_settings, recorder, turns)
    assert await session.run() == SessionOutcome.completed
    final = recorder.first("graph.final")["workflow"]
    assert set(final["meta"]["imagined"]) == {"alert", "invoice"}
    assert [node["id"] for node in final["nodes"]] == ["invoice", "convert", "categorize", "alert"]


@pytest.mark.asyncio
async def test_an_output_a_block_does_not_list_is_read_from_its_reply(catalog, settings, recorder):
    # The run on the Mac, 14 Dec 2026: "'confirm_payment' (payment_gateway_request)
    # does not produce 'output.transaction_ref'; it has: data, ok, ...". The
    # gateway's reply is output.data, and the reference is inside it.
    graph = {
        "version": "1.0", "id": "wf_pay", "name": "Pay",
        "nodes": [
            {"id": "confirm_payment", "kind": "agent", "agent": "payment_gateway_request", "inputs": {}},
            {"id": "log_result", "kind": "agent", "agent": "set_value", "inputs": {
                "value": {"from": "confirm_payment", "path": "output.transaction_ref"}}},
            {"id": "note", "kind": "agent", "agent": "llm_summarize", "inputs": {
                "text": "Payment {{ confirm_payment.output.stauts }}: {{ confirm_payment.output.receipt.id }}"}},
        ],
        "edges": [],
    }
    session = build(catalog, settings, recorder, [Turn(content="plan"), Turn(json_body=graph)])
    assert await session.run() == SessionOutcome.completed

    final = recorder.first("graph.final")
    nodes = {n["id"]: n for n in final["workflow"]["nodes"]}
    assert nodes["log_result"]["inputs"]["value"] == {"from": "confirm_payment", "path": "output.data.transaction_ref"}
    # A slip of a real name is read as that name; the rest from inside the reply.
    assert nodes["note"]["inputs"]["text"] == (
        "Payment {{ confirm_payment.output.status }}: {{ confirm_payment.output.data.receipt.id }}"
    )
    guessed = [w for w in final["warnings"] if w["code"] == "output_path_guessed"]
    assert {w["node_id"] for w in guessed} == {"log_result", "note"}
    assert any("Check that name against a real reply" in w["message"] for w in guessed)


def test_an_output_with_no_clear_home_is_left_for_the_check(catalog):
    from infinity_shared.graph.models import Workflow

    workflow = Workflow.model_validate({
        "version": "1.0", "id": "wf", "name": "x",
        "nodes": [
            {"id": "card", "kind": "agent", "agent": "validate_card", "inputs": {"number": "4242"}},
            {"id": "keep", "kind": "agent", "agent": "set_value", "inputs": {
                "value": {"from": "card", "path": "output.cardholder_name"}}},
        ],
    })
    # validate_card has no output that can hold anything, so nothing is guessed.
    fixed, issues = guided.fix_output_paths(workflow, catalog.manifest)
    assert issues == []
    assert fixed is workflow


def _reads(nodes):
    """A workflow of ``nodes`` (id, agent, inputs), each read by a set_value."""
    from infinity_shared.graph.models import Workflow

    return Workflow.model_validate({
        "version": "1.0", "id": "wf", "name": "x",
        "nodes": [{"id": i, "kind": "agent", "agent": a, "inputs": inputs} for i, a, inputs in nodes],
    })


def _value_of(workflow, node_id):
    binding = next(n for n in workflow.nodes if n.id == node_id).inputs["value"]
    return binding.path if hasattr(binding, "path") else binding


def test_each_blocks_own_bundle_is_used_in_any_domain(catalog):
    # Not a list of names in the planner: each block marks its bundle where it
    # is written -- a patient record, a cleaned-up product, fields an AI pulled out.
    workflow = _reads([
        ("hl7", "parse_hl7_v2", {"message": "MSH|..."}),
        ("product", "normalize_product", {"raw": {"value": {}}}),
        ("fields", "llm_extract", {"text": "..."}),
        ("a", "set_value", {"value": {"from": "hl7", "path": "output.medical_record_number"}}),
        ("b", "set_value", {"value": {"from": "product", "path": "output.supplier_ref"}}),
        ("c", "set_value", {"value": {"from": "fields", "path": "output.policy_number"}}),
    ])
    fixed, issues = guided.fix_output_paths(workflow, catalog.manifest)
    assert _value_of(fixed, "a") == "output.patient.medical_record_number"
    assert _value_of(fixed, "b") == "output.normalized.supplier_ref"
    assert _value_of(fixed, "c") == "output.data.policy_number"
    assert [i.code for i in issues] == ["output_path_guessed"] * 3


def test_an_id_under_another_word_is_read_from_the_blocks_own_output(catalog):
    workflow = _reads([
        ("hl7", "parse_hl7_v2", {"message": "MSH|..."}),
        ("a", "set_value", {"value": {"from": "hl7", "path": "output.control_number"}}),
    ])
    fixed, issues = guided.fix_output_paths(workflow, catalog.manifest)
    assert _value_of(fixed, "a") == "output.control_id"  # its own, not inside the patient
    assert "the same thing under another id name" in issues[0].message


def test_a_value_written_into_the_plan_is_looked_up_not_guessed(catalog):
    workflow = _reads([
        ("order", "set_value", {"value": {"value": {"customer": {"id": "c1"}, "amount": 5}}}),
        ("url", "set_value", {"value": {"value": "https://example.com"}}),
        ("copied", "set_value", {"value": "{{ order.output.value }}"}),
        ("a", "set_value", {"value": {"from": "order", "path": "output.customer_id"}}),
        ("b", "set_value", {"value": {"from": "order", "path": "output.total"}}),
        ("c", "set_value", {"value": {"from": "url", "path": "output.address"}}),
        ("d", "set_value", {"value": {"from": "copied", "path": "output.amount"}}),
    ])
    fixed, issues = guided.fix_output_paths(workflow, catalog.manifest)
    assert _value_of(fixed, "a") == "output.value.customer.id"  # found in what was written
    assert _value_of(fixed, "b") == "output.total"  # not there: left for the check
    assert _value_of(fixed, "c") == "output.address"  # a plain string has nothing inside
    assert _value_of(fixed, "d") == "output.value.amount"  # another step's value: a guess
    assert {i.node_id for i in issues} == {"a", "d"}


def test_a_block_list_from_before_the_marks_still_finds_replies(catalog):
    manifest = catalog.manifest.model_copy(deep=True)
    for spec in manifest.agents:
        for schema in spec.output_schema.get("properties", {}).values():
            schema.pop("x-bundle", None)
    workflow = _reads([
        ("pay", "payment_gateway_request", {}),
        ("a", "set_value", {"value": {"from": "pay", "path": "output.transaction_ref"}}),
    ])
    fixed, _ = guided.fix_output_paths(workflow, manifest)
    assert _value_of(fixed, "a") == "output.data.transaction_ref"


def test_a_path_to_a_step_never_written_becomes_an_imagined_block():
    raw = {"nodes": [
        {"id": "check", "kind": "control", "control": "branch", "inputs": {},
         "cases": [{"when": "x > 1", "target": "send_alert"}, {"when": "x < 0", "target": "end"}],
         "default": "none"},
        {"id": "work", "kind": "agent", "agent": "set_value", "parent": "loop", "on_error": "route:fixer"},
    ]}
    issues = guided.settle_missing_targets(raw, {"set_value"})

    check, work, added = raw["nodes"]
    assert check["cases"] == [{"when": "x > 1", "target": "send_alert"}]
    assert "default" not in check
    assert added == {"id": "send_alert", "kind": "agent", "agent": "send_alert", "label": "Send alert", "inputs": {}}
    assert "check" in raw["meta"]["imagined"]["send_alert"]
    assert "parent" not in work
    assert work["on_error"] == "fail"
    assert len(issues) == 4  # the path to "end", the "none" default, the loop, the route


@pytest.mark.asyncio
async def test_a_revise_keeps_imagined_blocks_when_the_answer_leaves_meta_out(
    catalog, guided_settings, recorder
):
    turns = [
        Turn(content="plan"), Turn(json_body=STEPS), Turn(json_body=CHOICES), Turn(json_body=WIRING), Turn(json_body=ORDER),
    ]
    session = build(catalog, guided_settings, recorder, turns)
    await session.run()

    changed = recorder.first("graph.final")["workflow"]
    changed.pop("meta")
    changed["nodes"][1]["label"] = "Sort the spend"
    # A whole graph is no list of steps: the revise falls back to taking the
    # graph in one go, and that answer is the same graph again.
    session.provider.turns += [Turn(json_body=changed), Turn(json_body=changed)]

    revised = await session.revise("rename the second step")
    assert revised is not None
    assert revised.meta.imagined == {"alert": "Send an alert to the finance team"}
    assert "rewriting the whole workflow in one go" in recorder.text_of("assistant.delta")


@pytest.mark.asyncio
async def test_a_revise_changes_the_steps_and_puts_the_result_in_order(
    catalog, guided_settings, recorder
):
    turns = [
        Turn(content="plan"), Turn(json_body=STEPS), Turn(json_body=CHOICES), Turn(json_body=WIRING), Turn(json_body=ORDER),
    ]
    session = build(catalog, guided_settings, recorder, turns)
    await session.run()
    assert session.revision == 1

    summary = {"id": "summary", "title": "Summarise for finance", "does": "Summarize the spend category in a sentence", "type": "action", "inside": ""}
    session.provider.turns += [
        Turn(json_body={"name": "Invoice check", "steps": [*STEPS["steps"], summary]}),
        Turn(json_body={"summary": "llm_summarize"}),
        Turn(json_body={**WIRING, "summary": {"inputs": {"text": "Spent on {{ categorize.output.category }}"}}}),
        Turn(json_body={"convert": 1, "categorize": 2, "summary": 3, "alert": 4}),
    ]
    revised = await session.revise("also summarise the category for finance")

    assert revised is not None
    assert session.revision == 2
    assert recorder.of("graph.final")[-1]["revision"] == 2
    # Put in order, by the answer to the ordering step.
    assert [n.id for n in revised.nodes] == ["convert", "categorize", "summary", "alert"]
    assert revised.get("summary").agent == "llm_summarize"
    # The steps nobody changed kept their blocks, the imagined one included:
    # only the new step was offered a pick.
    pick = session.provider.calls[-3]["json_schema"]
    assert list(pick["properties"]) == ["summary"]
    assert revised.get("convert").agent == "fx_convert"
    assert revised.meta.imagined == {"alert": "Send an alert to the finance team"}
    # The wiring step was shown what each kept step is given now.
    wiring_prompt = session.provider.calls[-2]["messages"][1]["content"]
    assert 'given now (keep this unless the change needs otherwise): {"inputs": {"amount": 100' in wiring_prompt
    said = recorder.text_of("assistant.delta")
    assert "[change 1 of 4" in said and "[change 4 of 4" in said


@pytest.mark.asyncio
async def test_a_failed_revise_leaves_the_workflow_on_the_page(catalog, guided_settings, recorder):
    turns = [
        Turn(content="plan"), Turn(json_body=STEPS), Turn(json_body=CHOICES), Turn(json_body=WIRING), Turn(json_body=ORDER),
    ]
    session = build(catalog, guided_settings, recorder, turns)
    await session.run()
    before = session.workflow

    broken = {**WIRING, "convert": {"inputs": {"from_currency": "EUR"}}}  # amount, rate, to_currency missing
    session.provider.turns += [Turn(json_body=STEPS), Turn(json_body=broken), Turn(json_body=broken)]
    assert await session.revise("change nothing really") is None

    assert session.workflow is before
    assert session.revision == 1
    assert recorder.of("graph.draft") == []  # nothing drawn over the good version
    assert recorder.of("validation.failed")


# --------------------------------------------------------------------------- #
# A field of each item of a list
# --------------------------------------------------------------------------- #

#: The workflow of the failed revise (29 Dec 2026): fx_convert read the amount
#: and rate of "matched", which is a list of matched rows.
RECONCILE = [
    ("ledger", "set_value", {"value": {"value": [{"id": 1, "amount": 10, "rate": 1.1}]}}),
    ("bank", "set_value", {"value": {"value": [{"id": 1, "amount": 10}]}}),
    ("reconcile", "reconcile_transactions", {
        "left": {"from": "ledger", "path": "output.value"},
        "right": {"from": "bank", "path": "output.value"},
    }),
    ("convert", "fx_convert", {
        "amount": {"from": "reconcile", "path": "output.matched.amount"},
        "rate": {"from": "reconcile", "path": "output.matched.rate"},
        "from_currency": "EUR",
        "to_currency": "USD",
    }),
]


def test_a_field_of_each_item_of_a_list_becomes_a_loop(catalog):
    from infinity_shared.graph.models import ForeachNode
    from infinity_shared.graph.validator import validate

    workflow = _reads(RECONCILE)
    assert {i.code for i in validate(workflow, catalog.manifest).errors} == {"unknown_output_field"}

    fixed, issues = guided.loop_over_lists(workflow, catalog.manifest)

    assert validate(fixed, catalog.manifest).ok
    assert [n.id for n in fixed.nodes] == ["ledger", "bank", "reconcile", "each_matched", "convert"]
    loop = fixed.get("each_matched")
    assert isinstance(loop, ForeachNode)
    assert (loop.over.from_, loop.over.path) == ("reconcile", "output.matched")
    convert = fixed.get("convert")
    assert convert.parent == "each_matched"
    assert (convert.inputs["amount"].from_, convert.inputs["amount"].path) == ("each_matched", "item.amount")
    assert convert.inputs["rate"].path == "item.rate"
    assert [(i.code, i.node_id, i.severity) for i in issues] == [("loop_added", "convert", "warning")]


def test_blocks_after_the_loop_move_in_or_read_the_collected_list(catalog):
    from infinity_shared.graph.validator import validate

    workflow = _reads([
        *RECONCILE,
        # Text about one conversion: runs once per item, in the loop.
        ("note", "llm_summarize", {"text": "Converted {{ convert.output.amount }}"}),
        # Wants a list of transactions: reads every round's results.
        ("check", "detect_transaction_anomalies", {"transactions": {"from": "convert", "path": "output"}}),
    ])
    fixed, issues = guided.loop_over_lists(workflow, catalog.manifest)

    assert fixed.get("note").parent == "each_matched"
    assert fixed.get("check").parent is None
    reads = fixed.get("check").inputs["transactions"]
    assert (reads.from_, reads.path) == ("each_matched", "output.results")
    assert {i.node_id for i in issues} == {"convert", "note", "check"}
    assert validate(fixed, catalog.manifest).ok


def test_a_list_read_by_index_or_two_lists_at_once_is_left_alone(catalog):
    workflow = _reads([
        *RECONCILE[:3],
        ("first", "set_value", {"value": {"from": "reconcile", "path": "output.matched.0.amount"}}),
        ("both", "fx_convert", {
            "amount": {"from": "reconcile", "path": "output.matched.amount"},
            "rate": {"from": "reconcile", "path": "output.only_left.rate"},
            "from_currency": "EUR",
            "to_currency": "USD",
        }),
    ])
    fixed, issues = guided.loop_over_lists(workflow, catalog.manifest)
    assert fixed == workflow
    assert issues == []


def test_steps_of_a_workflow_keep_their_words_and_loops(catalog):
    workflow, _ = guided.loop_over_lists(_reads(RECONCILE), catalog.manifest)
    steps = guided.steps_of(workflow, {"convert": "Convert each matched amount to dollars"})

    assert [(s.id, s.type, s.inside) for s in steps] == [
        ("ledger", "action", None), ("bank", "action", None), ("reconcile", "action", None),
        ("each_matched", "for_each", None), ("convert", "action", "each_matched"),
    ]
    assert steps[-1].does == "Convert each matched amount to dollars"
    assert steps[0].does == "ledger"  # no label and no words: its id


def test_a_revise_keeps_the_block_only_of_a_step_left_as_it_was(catalog):
    workflow = _reads(RECONCILE)
    before = guided.steps_of(workflow, {"convert": "Convert to dollars", "bank": "Read the bank feed"})
    after = [
        before[0],                                             # ledger: as it was
        guided.Step("bank", "bank", "Read the card feed"),     # changed words: picked again
        before[2],                                             # reconcile: as it was
        guided.Step("convert", "convert", "convert to   DOLLARS"),  # same words, other spacing
        guided.Step("notify", "Tell finance", "Send an alert"),     # new
    ]
    kept = guided.kept_blocks(before, after, workflow, catalog.get)
    assert {step_id: spec.name for step_id, spec in kept.items()} == {
        "ledger": "set_value", "reconcile": "reconcile_transactions", "convert": "fx_convert",
    }


# --------------------------------------------------------------------------- #
# 4. Putting the blocks in order
# --------------------------------------------------------------------------- #


def _o_flow(*nodes, edges=()):
    return Workflow.model_validate(
        {"version": "1.0", "id": "wf_order", "name": "Order", "nodes": list(nodes), "edges": list(edges)}
    )


def _o_block(node_id, parent=None, **inputs):
    node = {"id": node_id, "kind": "agent", "agent": "set_value", "inputs": inputs}
    return {**node, "parent": parent} if parent else node


def _o_reads(node_id, field="value"):
    return {"from": node_id, "path": f"output.{field}"}


def _o_ids(workflow):
    return [node.id for node in workflow.nodes]


def test_the_order_template_asks_a_place_for_every_block():
    schema = guided.order_schema(_o_flow(_o_block("a"), _o_block("b"), _o_block("c")))
    assert schema["required"] == ["a", "b", "c"]
    assert schema["properties"]["b"] == {"enum": [1, 2, 3]}
    assert schema["additionalProperties"] is False


def test_blocks_with_nothing_between_them_run_in_the_order_given():
    # The x-ray claims run (16 Dec 2026): blocks given fixed values had nothing
    # between them, so they all ran at once and were drawn in one column.
    flow = _o_flow(_o_block("submit"), _o_block("validate"), _o_block("eligibility"), _o_block("record"))
    ordered = guided.apply_order(flow, {"validate": 1, "eligibility": 2, "submit": 3, "record": 4})

    assert _o_ids(ordered.workflow) == ["validate", "eligibility", "submit", "record"]
    assert ordered.added == [("validate", "eligibility"), ("eligibility", "submit"), ("submit", "record")]
    assert dependencies(ordered.workflow)["submit"] == {"eligibility"}
    lines = {edge.id: edge for edge in ordered.workflow.edges}
    assert lines["validate_then_eligibility"].kind == "data"
    assert guided.order_text(ordered) == "validate -> eligibility -> submit -> record"


def test_a_block_placed_before_what_it_reads_goes_just_after_it():
    flow = _o_flow(_o_block("convert"), _o_block("pay", value=_o_reads("convert")), _o_block("report"))
    ordered = guided.apply_order(flow, {"pay": 1, "convert": 2, "report": 3})

    assert _o_ids(ordered.workflow) == ["convert", "pay", "report"]
    assert ordered.places["convert"] < ordered.places["pay"] < ordered.places["report"]
    # pay already waits for convert, by the value it reads.
    assert ordered.added == [("pay", "report")]


def test_blocks_sharing_a_place_run_side_by_side():
    flow = _o_flow(_o_block("invoices"), _o_block("statement"), _o_block("match"))
    ordered = guided.apply_order(flow, {"invoices": 1, "statement": 1, "match": 2})
    assert ordered.added == [("invoices", "match"), ("statement", "match")]
    assert guided.order_text(ordered) == "invoices + statement -> match"


def test_no_line_is_added_where_the_data_already_gives_the_order():
    flow = _o_flow(_o_block("a"), _o_block("b", value=_o_reads("a")), _o_block("c", value=_o_reads("b")))
    assert guided.apply_order(flow, {"a": 1, "b": 2, "c": 3}).added == []


def test_a_block_on_one_path_of_a_decision_never_holds_up_one_that_runs_either_way():
    decision = {
        "id": "big", "kind": "control", "control": "branch", "inputs": {"amount": _o_reads("check")},
        "cases": [{"when": "amount > 1000", "target": "approve"}], "default": "pay",
    }
    flow = _o_flow(_o_block("check"), decision, _o_block("approve"), _o_block("pay"), _o_block("report"))
    ordered = guided.apply_order(flow, {"check": 1, "big": 2, "approve": 3, "pay": 4, "report": 5})

    # Waiting for approve would skip pay whenever no approval is needed, and the
    # report on either path. Nor does a line start at the decision, where it
    # would read as a third path: the report follows the block before it.
    assert ("approve", "pay") not in ordered.added
    assert ("pay", "report") not in ordered.added
    assert ordered.added == [("check", "report")]
    assert _o_ids(ordered.workflow) == ["check", "big", "approve", "pay", "report"]


def test_blocks_inside_a_loop_are_ordered_among_themselves():
    loop = {"id": "each", "kind": "control", "control": "foreach", "over": _o_reads("fetch", "items")}
    flow = _o_flow(_o_block("fetch"), loop, _o_block("record", parent="each"), _o_block("check", parent="each"), _o_block("done"))
    ordered = guided.apply_order(flow, {"fetch": 1, "each": 2, "check": 3, "record": 4, "done": 5})

    assert set(ordered.added) == {("each", "done"), ("check", "record")}
    assert _o_ids(ordered.workflow) == ["fetch", "each", "check", "record", "done"]
    assert guided.order_text(ordered) == "fetch -> each (check -> record) -> done"


def test_the_answer_is_read_as_places_and_a_block_left_out_keeps_its_place_in_the_list():
    flow = _o_flow(_o_block("a"), _o_block("b"), _o_block("c"))
    assert guided.read_order({"a": 2, "b": "1", "c": True}, flow) == {
        "a": Fraction(2), "b": Fraction(1), "c": Fraction(101, 100),  # c: just after b
    }
    assert guided.read_order("not an answer", flow) is None
    assert guided.read_order({"a": 0, "b": -1}, flow) is None
    assert guided.plan_order(flow) == {"a": 1, "b": 2, "c": 3}


def test_the_order_step_is_shown_each_block_and_what_it_waits_for():
    decision = {
        "id": "big", "kind": "control", "control": "branch", "inputs": {"amount": _o_reads("check")},
        "cases": [{"when": "amount > 1000", "target": "approve"}],
    }
    flow = _o_flow(_o_block("check"), decision, _o_block("approve"))
    lines = guided.order_lines(flow, {"check": "Check the amount"})
    assert lines[0] == '- check "check": Check the amount\n  block: set_value'
    assert "a decision; it leads to approve" in lines[1]
    assert "uses values from: check" in lines[1]
    assert "runs only when big leads to it" in lines[2]


def test_a_workflow_works_in_its_blocks_areas_and_any_area_its_goal_names(catalog):
    areas = catalog.areas_of(["validate_npi", "http_request"], "Send claims for x-ray scans to the payer")
    assert areas == {("healthcare", "clinical"), ("healthcare", "claims")}
    assert catalog.areas_of(["http_request"], "Reclaim the disk space") == set()  # a whole word only

    rules, names = catalog.rules_for({("fintech", "payments")})
    assert names == ["Fintech & Banking (Payments & Transfers)"]
    assert "## Fintech & Banking" in rules and "/ Payments & Transfers" in rules and "Lending" not in rules


XRAY_GOAL = "Send insurance claims for x-ray scans to the payer after checking the provider"
XRAY_STEPS = {
    "name": "X-ray claims",
    "steps": [
        {"id": "submit_claim", "title": "Submit the claim", "does": "Send the x-ray claim to the insurer's claims API", "type": "action", "inside": ""},
        {"id": "check_provider", "title": "Check the scan order's NPI", "does": "Check the referring provider's NPI number is valid", "type": "action", "inside": ""},
        {"id": "summary", "title": "Summarise the result", "does": "Summarise what the insurer replied", "type": "action", "inside": ""},
    ],
}
XRAY_CHOICES = {"submit_claim": "http_request", "check_provider": "validate_npi", "summary": "llm_summarize"}
XRAY_WIRING = {
    "submit_claim": {"inputs": {"url": "https://payer.example/claims"}},
    "check_provider": {"inputs": {"npi": "1234567893"}},
    "summary": {"inputs": {"text": {"from": "submit_claim", "path": "output.text"}}},
}


def _xray_session(catalog, settings, recorder, order_turn):
    turns = [
        Turn(content="plan"), Turn(json_body=XRAY_STEPS), Turn(json_body=XRAY_CHOICES),
        Turn(json_body=XRAY_WIRING), order_turn,
    ]
    return PlanSession(
        XRAY_GOAL, catalog=catalog, settings=settings, emit=recorder,
        provider=ScriptedProvider(turns), search=ScriptedSearch(),
    )


@pytest.mark.asyncio
async def test_the_order_step_follows_the_rules_of_the_workflows_own_areas(catalog, guided_settings, recorder):
    # The plan lists the claim being sent before the provider is checked; the
    # healthcare rules (and "validate before the block that sends it") put the
    # check first.
    order = Turn(json_body={"check_provider": 1, "submit_claim": 2, "summary": 3})
    session = _xray_session(catalog, guided_settings, recorder, order)
    assert await session.run() == SessionOutcome.completed

    asked = session.provider.calls[4]["messages"][-1]["content"]
    # Only the rules of the areas this workflow works in: its blocks' and the
    # goal's. A step title's "scan order" is not a retail order.
    assert "## Healthcare & HealthTech" in asked and "Claims & Billing" in asked
    assert "Logistics" not in asked and "E-Commerce" not in asked
    assert "- summary \"Summarise the result\"" in asked and "uses values from: submit_claim" in asked

    narration = recorder.text_of("assistant.delta")
    assert (
        "[design 4 of 4: putting the blocks in order, by the rules of "
        "Healthcare & HealthTech (Claims & Billing, Clinical Records)]"
    ) in narration
    assert "[order: check_provider -> submit_claim -> summary]" in narration

    final = recorder.first("graph.final")
    assert [node["id"] for node in final["workflow"]["nodes"]] == ["check_provider", "submit_claim", "summary"]
    assert ("check_provider", "submit_claim") in {(e["source"], e["target"]) for e in final["workflow"]["edges"]}
    # Before the order, nothing fed the check and nothing used it; now the claim waits for it.
    assert not [w for w in final["warnings"] if w["code"] == "orphan_node"]


@pytest.mark.asyncio
async def test_an_unusable_order_answer_keeps_the_order_the_plan_listed(catalog, guided_settings, recorder):
    session = _xray_session(catalog, guided_settings, recorder, Turn(content="I am not sure"))
    assert await session.run() == SessionOutcome.completed

    assert "[order: no usable answer; keeping the order the plan listed]" in recorder.text_of("assistant.delta")
    final = recorder.first("graph.final")["workflow"]
    assert [node["id"] for node in final["nodes"]] == ["submit_claim", "check_provider", "summary"]
    assert ("submit_claim", "check_provider") in {(e["source"], e["target"]) for e in final["edges"]}


# --------------------------------------------------------------------------- #
# An input given the wrong type of value
# --------------------------------------------------------------------------- #

#: The failed design of 29 Dec 2026: update_payables (erp_query) was given text
#: with a value in it for ``headers`` and ``path_values``, which take objects.
PAYABLES = [
    ("rates", "set_value", {"value": {"value": {"EUR": 1.1}}}),
    ("convert_currency", "fx_convert", {
        "amount": 10, "rate": 1.1, "from_currency": "EUR", "to_currency": "USD",
    }),
    ("update_payables", "erp_query", {
        "headers": "Currency: {{ convert_currency.output.original_currency }}",
        "path_values": "{{ convert_currency.output.original_currency }} payables",
        "id": "{{ convert_currency.output.original_currency }}",
    }),
]


def test_the_wiring_template_offers_bare_text_only_to_inputs_that_take_text(catalog):
    _, steps = guided.read_steps({"name": "Payables", "steps": [
        {"id": "convert_currency", "title": "Convert", "does": "Convert the invoice currency", "type": "action", "inside": ""},
        {"id": "update_payables", "title": "Update", "does": "Update the payables in the ERP", "type": "action", "inside": ""},
    ]})
    schema = guided.wiring_schema(
        steps, {"convert_currency": catalog.get("fx_convert"), "update_payables": catalog.get("erp_query")})
    inputs = schema["properties"]["update_payables"]["properties"]["inputs"]["properties"]

    def offered(name):
        return schema["$defs"][inputs[name]["$ref"].rsplit("/", 1)[1]]["anyOf"]

    # headers takes an object: a value written out in full, never bare text.
    assert {"type": "string"} not in offered("headers")
    assert {"type": "string"} not in offered("path_values")
    assert any(c.get("required") == ["value"] for c in offered("headers"))
    # id takes text, so text is still offered there.
    assert {"type": "string"} in offered("id")


def test_an_optional_input_of_the_wrong_type_is_taken_out(catalog):
    from infinity_shared.graph.validator import validate

    workflow = _reads(PAYABLES)
    before = validate(workflow, catalog.manifest).errors
    assert {(i.code, i.field) for i in before} == {("type_mismatch", "headers"), ("type_mismatch", "path_values")}

    fixed, issues = guided.drop_mistyped_inputs(workflow, catalog.manifest)

    assert validate(fixed, catalog.manifest).ok
    update = fixed.get("update_payables")
    assert set(update.inputs) == {"id"}  # id takes text, so it stays
    assert sorted((i.code, i.field, i.severity) for i in issues) == [
        ("input_dropped", "headers", "warning"), ("input_dropped", "path_values", "warning")]


def test_a_required_input_of_the_wrong_type_is_left_for_the_model_to_fix(catalog):
    from infinity_shared.graph.validator import validate

    workflow = _reads([
        ("ledger", "set_value", {"value": {"value": [{"id": 1}]}}),
        ("reconcile", "reconcile_transactions", {
            "left": "rows: {{ ledger.output.value }}",
            "right": {"from": "ledger", "path": "output.value"},
        }),
    ])
    fixed, issues = guided.drop_mistyped_inputs(workflow, catalog.manifest)

    assert issues == []
    assert fixed is workflow
    assert {(i.code, i.field) for i in validate(fixed, catalog.manifest).errors} == {("type_mismatch", "left")}
