"""Tests for graph validation against the live registry.

Two things are being protected. The obvious one: real mistakes are caught, with
messages specific enough that a model can correct itself from them.

The less obvious one, and the reason several tests here assert *silence*: the
validator must not report things it cannot actually prove. An agent that returns
a free-form dict, or takes an `Any` input, gives the walker nothing to check --
and a validator that guesses in that situation rejects working graphs, which
gets it switched off.
"""

from __future__ import annotations

from typing import Any

import pytest
from infinity_shared.graph.models import Workflow
from pydantic import BaseModel, Field

from executor.registry import Agent, agent
from executor.validator import validate

from executor_testkit import example

DESC = "Do the thing. Use this when the next block needs the thing done."


@pytest.fixture
def manifest(registry):
    """A small purpose-built catalogue, so tests do not depend on shipped agents."""

    @agent(name="producer", description=DESC, registry=registry)
    class Producer(Agent):
        class Output(BaseModel):
            text: str
            count: int
            items: list[str]
            meta: dict[str, Any] = {}

        async def run(self, i, cfg, ctx):
            return self.Output(text="", count=0, items=[])

    @agent(name="consumer", description=DESC, registry=registry)
    class Consumer(Agent):
        class Config(BaseModel):
            mode: str = "fast"
            threshold: int

        class Input(BaseModel):
            text: str
            optional_note: str = ""

        class Output(BaseModel):
            ok: bool

        async def run(self, i, cfg, ctx):
            return self.Output(ok=True)

    @agent(name="anything", description=DESC, registry=registry)
    class Anything(Agent):
        class Input(BaseModel):
            payload: Any = None

        class Output(BaseModel):
            payload: Any = None

        async def run(self, i, cfg, ctx):
            return self.Output()

    return registry.manifest()


def check(nodes, manifest, **extra):
    workflow = Workflow.model_validate(
        {"id": "wf", "name": "Test", "nodes": nodes, **extra}
    )
    return validate(workflow, manifest)


def codes(report) -> set[str]:
    return {issue.code for issue in report.issues}


def error_codes(report) -> set[str]:
    return {issue.code for issue in report.errors}


# --------------------------------------------------------------------------- #
# Agents and config
# --------------------------------------------------------------------------- #


def test_a_valid_graph_reports_nothing(manifest):
    report = check(
        [
            {"id": "a", "agent": "producer"},
            {
                "id": "b",
                "agent": "consumer",
                "config": {"threshold": 1},
                "inputs": {"text": {"from": "a", "path": "output.text"}},
            },
        ],
        manifest,
    )
    assert report.ok
    assert report.issues == []


def test_an_unknown_agent_suggests_the_nearest_real_one(manifest):
    report = check([{"id": "a", "agent": "prodcer"}], manifest)
    assert "unknown_agent" in error_codes(report)
    assert "'producer'" in report.issues[0].message


def test_an_imagined_block_cannot_run_and_says_why(manifest):
    # The planner draws a block it found no agent for and lists it in
    # meta.imagined. Running it is still refused, but not as a typo.
    report = check(
        [{"id": "alert", "agent": "alert"}],
        manifest,
        meta={"imagined": {"alert": "Send an alert to the finance team"}},
    )
    assert error_codes(report) == {"imagined_block"}
    message = report.errors[0].message
    assert "imagined block" in message and "Send an alert to the finance team" in message


def test_an_unknown_config_key_is_an_error(manifest):
    report = check(
        [{"id": "a", "agent": "consumer", "config": {"threshold": 1, "speed": 2}}],
        manifest,
    )
    assert "unknown_config_key" in error_codes(report)


def test_a_misspelled_config_key_suggests_the_right_one(manifest):
    report = check(
        [{"id": "a", "agent": "consumer", "config": {"threshold": 1, "mdoe": "x"}}],
        manifest,
    )
    issue = next(i for i in report.issues if i.code == "unknown_config_key")
    assert "'mode'" in issue.message


def test_an_unknown_config_key_with_no_near_name_lists_the_real_ones(manifest):
    report = check(
        [{"id": "a", "agent": "consumer", "config": {"threshold": 1, "gateway": "x"}}],
        manifest,
    )
    issue = next(i for i in report.issues if i.code == "unknown_config_key")
    assert issue.message.endswith("its config options are: mode, threshold")


def test_an_unknown_input_with_no_near_name_lists_the_real_ones(manifest):
    # "has no input called 'amount'" alone gave the planner's model nothing to
    # correct from, and it failed again (13 Dec 2026).
    report = check(
        [
            {
                "id": "a",
                "agent": "consumer",
                "config": {"threshold": 1},
                "inputs": {"text": "hi", "amount": 5},
            }
        ],
        manifest,
    )
    issue = next(i for i in report.issues if i.code == "unknown_input")
    assert issue.message == (
        "'consumer' has no input called 'amount'; its inputs are: optional_note, text"
    )


def test_a_misspelled_input_still_suggests_the_near_one(manifest):
    report = check(
        [{"id": "a", "agent": "consumer", "config": {"threshold": 1}, "inputs": {"txet": "hi"}}],
        manifest,
    )
    issue = next(i for i in report.issues if i.code == "unknown_input")
    assert issue.message.endswith("did you mean 'text'?")


def test_missing_required_config_is_an_error(manifest):
    report = check([{"id": "a", "agent": "consumer"}], manifest)
    assert "missing_config" in error_codes(report)


def _shipped_manifest():
    from pathlib import Path

    from infinity_shared.manifest import AgentManifest

    path = Path(__file__).resolve().parents[2] / "shared" / "contracts" / "agents.manifest.json"
    return AgentManifest.model_validate_json(path.read_text(encoding="utf-8"))


def test_missing_config_says_what_to_write():
    # Told only "requires the config option 'fields'", a model left it out
    # three tries running (16 Dec 2026). The option's own description says what
    # goes there.
    report = check([{"id": "x", "agent": "llm_extract", "inputs": {"text": "an invoice"}}], _shipped_manifest())
    issue = next(i for i in report.errors if i.code == "missing_config")
    assert issue.message.startswith("'llm_extract' requires the config option 'fields' (Field name to description")
    assert issue.message.endswith('add it to this node\'s "config"')


@pytest.mark.parametrize(
    ("agent", "config"),
    [
        ("llm_extract", {"fields": {}}),
        ("llm_classify", {"labels": ["only_one"]}),
        ("json_transform", {"expression": ""}),
    ],
)
def test_a_config_option_shorter_than_its_least_is_an_error(agent, config):
    inputs = {"text": "t"} if agent != "json_transform" else {"data": {"value": {}}}
    report = check([{"id": "x", "agent": agent, "config": config, "inputs": inputs}], _shipped_manifest())
    issue = next(i for i in report.errors if i.code == "config_too_short")
    assert issue.field == next(iter(config)) and "needs at least" in issue.message


def test_a_type_mismatch_lists_outputs_that_fit():
    # Told only "'left' wants array but submit_claim.output.elapsed_ms is
    # number", a model tried the same kind of field three times (16 Dec 2026).
    report = check(
        [
            {"id": "submit_claim", "agent": "http_request", "inputs": {"url": "https://payer.example"}},
            {"id": "process_denials", "agent": "reconcile_transactions", "inputs": {
                "left": {"from": "submit_claim", "path": "output.elapsed_ms"}, "right": {"value": []}}},
            # Waits for process_denials, so suggesting it would make a loop.
            {"id": "later", "agent": "reconcile_transactions", "inputs": {
                "left": {"from": "process_denials", "path": "output.only_left"}, "right": {"value": []}}},
        ],
        _shipped_manifest(),
    )
    issue = next(i for i in report.errors if i.code == "type_mismatch")
    assert issue.message.startswith("'left' wants array but submit_claim.output.elapsed_ms is number")
    assert "outputs that fit: submit_claim.output.json_body" in issue.message
    assert "later." not in issue.message


def test_a_config_option_long_enough_is_fine():
    report = check(
        [{"id": "x", "agent": "llm_classify", "config": {"labels": ["a", "b"]}, "inputs": {"text": "t"}}],
        _shipped_manifest(),
    )
    assert "config_too_short" not in codes(report)


def test_missing_required_input_is_an_error(manifest):
    report = check(
        [{"id": "a", "agent": "consumer", "config": {"threshold": 1}}], manifest
    )
    assert "missing_input" in error_codes(report)


def test_an_optional_input_may_be_omitted(manifest):
    report = check(
        [
            {"id": "a", "agent": "producer"},
            {
                "id": "b",
                "agent": "consumer",
                "config": {"threshold": 1},
                "inputs": {"text": {"from": "a", "path": "output.text"}},
            },
        ],
        manifest,
    )
    assert "missing_input" not in codes(report)


# --------------------------------------------------------------------------- #
# References
# --------------------------------------------------------------------------- #


def test_a_reference_to_a_field_the_source_does_not_produce_is_caught(manifest):
    report = check(
        [
            {"id": "a", "agent": "producer"},
            {
                "id": "b",
                "agent": "consumer",
                "config": {"threshold": 1},
                "inputs": {"text": {"from": "a", "path": "output.txet"}},
            },
        ],
        manifest,
    )
    issue = next(i for i in report.errors if i.code == "unknown_output_field")
    assert "text" in issue.message  # names what is actually available


def test_a_type_mismatch_is_caught(manifest):
    report = check(
        [
            {"id": "a", "agent": "producer"},
            {
                "id": "b",
                "agent": "consumer",
                "config": {"threshold": 1},
                "inputs": {"text": {"from": "a", "path": "output.items"}},
            },
        ],
        manifest,
    )
    issue = next(i for i in report.errors if i.code == "type_mismatch")
    assert "string" in issue.message and "array" in issue.message


def test_interpolating_into_a_string_is_understood_as_producing_a_string(manifest):
    # A template with surrounding text yields a string whatever went in, so
    # feeding a count into a string field this way is fine...
    report = check(
        [
            {"id": "a", "agent": "producer"},
            {
                "id": "b",
                "agent": "consumer",
                "config": {"threshold": 1},
                "inputs": {"text": "there are {{ a.output.count }} of them"},
            },
        ],
        manifest,
    )
    assert "type_mismatch" not in error_codes(report)


def test_a_lone_placeholder_keeps_its_type_for_checking(manifest):
    # ...but a bare placeholder passes the value through untouched, so an
    # integer into a string field is still wrong.
    report = check(
        [
            {"id": "a", "agent": "producer"},
            {
                "id": "b",
                "agent": "consumer",
                "config": {"threshold": 1},
                "inputs": {"text": "{{ a.output.count }}"},
            },
        ],
        manifest,
    )
    assert "type_mismatch" in error_codes(report)


def test_a_typo_inside_a_template_is_caught(manifest):
    # This is the case that justifies supporting both binding forms at all.
    report = check(
        [
            {"id": "a", "agent": "producer"},
            {
                "id": "b",
                "agent": "consumer",
                "config": {"threshold": 1},
                "inputs": {"text": "value is {{ a.output.txet }}"},
            },
        ],
        manifest,
    )
    assert "unknown_output_field" in error_codes(report)


def test_a_malformed_placeholder_is_caught(manifest):
    report = check(
        [
            {"id": "a", "agent": "producer"},
            {
                "id": "b",
                "agent": "consumer",
                "config": {"threshold": 1},
                "inputs": {"text": "value is {{ a.txet }}"},
            },
        ],
        manifest,
    )
    assert "bad_placeholder" in error_codes(report)


def test_a_reference_to_a_node_that_is_not_there_is_caught(manifest):
    report = check(
        [
            {
                "id": "b",
                "agent": "consumer",
                "config": {"threshold": 1},
                "inputs": {"text": {"from": "ghost", "path": "output.text"}},
            }
        ],
        manifest,
    )
    assert "unknown_ref_node" in error_codes(report)


def test_a_node_referring_to_its_own_output_is_caught(manifest):
    report = check(
        [
            {
                "id": "b",
                "agent": "consumer",
                "config": {"threshold": 1},
                "inputs": {"text": {"from": "b", "path": "output.text"}},
            }
        ],
        manifest,
    )
    assert "self_reference" in error_codes(report)


# --------------------------------------------------------------------------- #
# Staying quiet when it cannot know
# --------------------------------------------------------------------------- #


def test_an_unconstrained_input_accepts_anything(manifest):
    report = check(
        [
            {"id": "a", "agent": "producer"},
            {
                "id": "b",
                "agent": "anything",
                "inputs": {"payload": {"from": "a", "path": "output.items"}},
            },
        ],
        manifest,
    )
    assert report.ok


def test_a_free_form_dict_output_is_not_second_guessed(manifest):
    # `meta` is dict[str, Any], so `meta.whatever` may well exist at run time.
    # Reporting it would reject a graph that works.
    report = check(
        [
            {"id": "a", "agent": "producer"},
            {
                "id": "b",
                "agent": "anything",
                "inputs": {"payload": {"from": "a", "path": "output.meta.anything"}},
            },
        ],
        manifest,
    )
    assert report.ok


# --------------------------------------------------------------------------- #
# Ordering
# --------------------------------------------------------------------------- #


def test_a_dependency_cycle_is_caught_and_named(manifest):
    report = check(
        [
            {
                "id": "a",
                "agent": "anything",
                "inputs": {"payload": {"from": "b", "path": "output.payload"}},
            },
            {
                "id": "b",
                "agent": "anything",
                "inputs": {"payload": {"from": "a", "path": "output.payload"}},
            },
        ],
        manifest,
    )
    issue = next(i for i in report.errors if i.code == "cycle")
    assert "a" in issue.message and "b" in issue.message


def test_dependencies_come_from_data_not_only_from_drawn_edges(manifest):
    # No edges at all, but b reads a's output, so they are ordered and neither is
    # an orphan.
    report = check(
        [
            {"id": "a", "agent": "producer"},
            {
                "id": "b",
                "agent": "consumer",
                "config": {"threshold": 1},
                "inputs": {"text": {"from": "a", "path": "output.text"}},
            },
        ],
        manifest,
    )
    assert "orphan_node" not in codes(report)


def test_a_disconnected_node_is_only_a_warning(manifest):
    report = check(
        [
            {"id": "a", "agent": "producer"},
            {"id": "b", "agent": "anything"},
        ],
        manifest,
    )
    assert "orphan_node" in codes(report)
    assert report.ok  # a warning must not block the run


# --------------------------------------------------------------------------- #
# Loops and branches
# --------------------------------------------------------------------------- #


def test_iterating_over_something_that_is_not_a_list_is_caught(manifest):
    report = check(
        [
            {"id": "a", "agent": "producer"},
            {
                "id": "loop",
                "kind": "control",
                "control": "foreach",
                "over": {"from": "a", "path": "output.text"},
            },
            {"id": "inner", "agent": "anything", "parent": "loop"},
        ],
        manifest,
    )
    assert "foreach_not_a_list" in error_codes(report)


def test_iterating_over_a_list_is_accepted(manifest):
    report = check(
        [
            {"id": "a", "agent": "producer"},
            {
                "id": "loop",
                "kind": "control",
                "control": "foreach",
                "over": {"from": "a", "path": "output.items"},
            },
            {
                "id": "inner",
                "agent": "anything",
                "parent": "loop",
                "inputs": {"payload": {"from": "loop", "path": "item"}},
            },
        ],
        manifest,
    )
    assert report.ok


def test_reading_item_from_outside_the_loop_is_caught(manifest):
    report = check(
        [
            {"id": "a", "agent": "producer"},
            {
                "id": "loop",
                "kind": "control",
                "control": "foreach",
                "over": {"from": "a", "path": "output.items"},
            },
            {"id": "inner", "agent": "anything", "parent": "loop"},
            {
                "id": "outside",
                "agent": "anything",
                "inputs": {"payload": {"from": "loop", "path": "item"}},
            },
        ],
        manifest,
    )
    assert "outside_loop" in error_codes(report)


def test_reading_a_loop_bodys_output_from_outside_is_caught(manifest):
    # It only exists per iteration, so from outside there is no single value to
    # read -- the collected output is what the graph should use.
    report = check(
        [
            {"id": "a", "agent": "producer"},
            {
                "id": "loop",
                "kind": "control",
                "control": "foreach",
                "over": {"from": "a", "path": "output.items"},
            },
            {"id": "inner", "agent": "anything", "parent": "loop"},
            {
                "id": "outside",
                "agent": "anything",
                "inputs": {"payload": {"from": "inner", "path": "output.payload"}},
            },
        ],
        manifest,
    )
    assert "output_escapes_loop" in error_codes(report)


def test_an_empty_loop_is_a_warning(manifest):
    report = check(
        [
            {"id": "a", "agent": "producer"},
            {
                "id": "loop",
                "kind": "control",
                "control": "foreach",
                "over": {"from": "a", "path": "output.items"},
            },
        ],
        manifest,
    )
    assert "empty_loop" in codes(report)


def test_a_condition_naming_something_the_node_does_not_declare_is_caught(manifest):
    report = check(
        [
            {"id": "a", "agent": "producer"},
            {"id": "x", "agent": "anything"},
            {
                "id": "route",
                "kind": "control",
                "control": "branch",
                "inputs": {"count": {"from": "a", "path": "output.count"}},
                "cases": [{"when": "total > 0", "target": "x"}],
                "default": "x",
            },
        ],
        manifest,
    )
    issue = next(i for i in report.errors if i.code == "unknown_condition_name")
    assert "'total'" in issue.message
    # No near match to suggest, so the message lists what the node does declare.
    assert "count" in issue.message


def test_an_undeclared_condition_name_is_told_exactly_what_to_add(manifest):
    # Qwen3-8B got "does not declare as an input" for a branch two tries
    # running, changed nothing, and the session failed (13 Dec 2026).
    report = check(
        [
            {"id": "a", "agent": "producer"},  # a target of the branch: runs after it
            {"id": "z", "agent": "producer"},
            {
                "id": "route",
                "kind": "control",
                "control": "branch",
                "cases": [{"when": "item_count > 0", "target": "a"}],
                "default": "a",
            },
        ],
        manifest,
    )
    issue = next(i for i in report.errors if i.code == "unknown_condition_name")
    assert issue.message == (
        "the condition uses 'item_count', which this node does not declare as an "
        "input; this node declares no inputs at all. Add \"item_count\": "
        "{\"from\": \"z\", \"path\": \"output.count\"} to this node's \"inputs\", "
        "pointing at the value the condition should test"
    )


def test_an_undeclared_condition_name_with_no_near_output_gets_the_shape(manifest):
    report = check(
        [
            {"id": "x", "agent": "anything"},
            {
                "id": "route",
                "kind": "control",
                "control": "branch",
                "cases": [{"when": "zebra > 1", "target": "x"}],
                "default": "x",
            },
        ],
        manifest,
    )
    issue = next(i for i in report.errors if i.code == "unknown_condition_name")
    assert issue.message.endswith(
        'Add "zebra": {"from": "<node id>", "path": "output.<field>"} to this '
        "node's \"inputs\", pointing at the value the condition should test"
    )


def test_an_unparseable_condition_is_caught(manifest):
    report = check(
        [
            {"id": "x", "agent": "anything"},
            {
                "id": "route",
                "kind": "control",
                "control": "branch",
                "cases": [{"when": "open('/etc/passwd')", "target": "x"}],
                "default": "x",
            },
        ],
        manifest,
    )
    assert "bad_condition" in error_codes(report)


def test_a_branch_with_no_default_is_a_warning(manifest):
    report = check(
        [
            {"id": "a", "agent": "producer"},
            {"id": "x", "agent": "anything"},
            {
                "id": "route",
                "kind": "control",
                "control": "branch",
                "inputs": {"count": {"from": "a", "path": "output.count"}},
                "cases": [{"when": "count > 0", "target": "x"}],
            },
        ],
        manifest,
    )
    assert "branch_without_default" in codes(report)
    assert report.ok


# --------------------------------------------------------------------------- #
# Credentials
# --------------------------------------------------------------------------- #


def test_using_an_undeclared_credential_is_caught(manifest):
    report = check(
        [{"id": "a", "agent": "producer", "credential_id": "tavily"}], manifest
    )
    assert "undeclared_credential" in error_codes(report)


def test_a_declared_credential_is_accepted(manifest):
    report = check(
        [{"id": "a", "agent": "producer", "credential_id": "tavily"}],
        manifest,
        credentials=[{"id": "tavily", "type": "api_key"}],
    )
    assert report.ok


# --------------------------------------------------------------------------- #
# The shipped examples
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "name", ["linear.json", "parallel.json", "branch.json", "foreach.json", "while.json"]
)
def test_every_shipped_example_validates(name):
    from executor.registry import discover

    workflow = Workflow.model_validate_json(example(name))
    report = validate(workflow, discover().manifest())
    assert report.ok, report.render()


@pytest.mark.parametrize(
    "name,expected",
    [
        ("invalid_unknown_agent.json", "unknown_agent"),
        ("invalid_unknown_field.json", "unknown_output_field"),
        ("invalid_cycle.json", "cycle"),
        ("invalid_bad_placeholder.json", "bad_placeholder"),
        ("invalid_escapes_loop.json", "output_escapes_loop"),
    ],
)
def test_every_invalid_example_fires_the_error_it_demonstrates(name, expected):
    from executor.registry import discover

    workflow = Workflow.model_validate_json(example(name))
    report = validate(workflow, discover().manifest())
    assert expected in error_codes(report), report.render()
