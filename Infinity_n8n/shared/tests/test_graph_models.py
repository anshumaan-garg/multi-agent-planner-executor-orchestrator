"""Tests for the workflow graph model.

Two things are being pinned down here. First, that the two-level node
discriminator (`kind`, then `control`) actually routes each node to the right
class -- if it silently fell back to AgentNode, a foreach would parse as an agent
called nothing. Second, that the structural rules a graph can be checked against
*without* the agent manifest are enforced at parse time, so neither service can
ever hold a Workflow object that is internally inconsistent.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from infinity_shared.graph.models import (
    AgentNode,
    BranchNode,
    ForeachNode,
    Ref,
    WhileNode,
    Workflow,
    dump,
)


def wf(**overrides):
    """A minimal valid workflow, with room to break one thing at a time."""
    base = {
        "id": "wf_test",
        "name": "Test",
        "nodes": [{"id": "n1", "kind": "agent", "agent": "http_request"}],
    }
    base.update(overrides)
    return base


# --------------------------------------------------------------------------- #
# Discrimination
# --------------------------------------------------------------------------- #


def test_each_node_shape_parses_to_its_own_class():
    graph = Workflow.model_validate(
        wf(
            nodes=[
                {"id": "a", "kind": "agent", "agent": "web_search"},
                {
                    "id": "b",
                    "kind": "control",
                    "control": "foreach",
                    "over": {"from": "a", "path": "output.results"},
                },
                {
                    "id": "c",
                    "kind": "control",
                    "control": "branch",
                    "cases": [{"when": "x > 0", "target": "a"}],
                },
                {
                    "id": "d",
                    "kind": "control",
                    "control": "while",
                    "cond": "x < 3",
                    "max_iterations": 5,
                },
            ]
        )
    )
    kinds = [type(n).__name__ for n in graph.nodes]
    assert kinds == ["AgentNode", "ForeachNode", "BranchNode", "WhileNode"]


def test_kind_defaults_to_agent():
    graph = Workflow.model_validate(wf(nodes=[{"id": "n1", "agent": "http_request"}]))
    assert isinstance(graph.nodes[0], AgentNode)


def test_a_branch_without_kind_or_control_is_still_a_branch():
    # What LM Studio's Qwen3-8B wrote on 13 Dec 2026. The JSON schema allows it,
    # because "kind" and "control" have defaults. It used to be read as an agent
    # node: "agent: Field required", "cases: Extra inputs are not permitted".
    graph = Workflow.model_validate(
        wf(
            nodes=[
                {"id": "check", "cases": [{"when": "ok", "target": "pay"}], "default": "pay"},
                {"id": "pay", "agent": "http_request"},
            ]
        )
    )
    assert isinstance(graph.nodes[0], BranchNode)
    assert (graph.nodes[0].kind, graph.nodes[0].control) == ("control", "branch")
    assert dump(graph)["nodes"][0]["kind"] == "control"  # written out in full afterwards


def test_each_control_node_is_told_by_its_own_field_when_unlabelled():
    graph = Workflow.model_validate(
        wf(
            nodes=[
                {"id": "a", "agent": "web_search"},
                {"id": "b", "over": {"from": "a", "path": "output.results"}},
                {"id": "c", "cond": "x < 3", "max_iterations": 5},
                {"id": "d", "kind": "control", "cases": [{"when": "x > 0", "target": "a"}]},
                {"id": "e", "control": "while", "cond": "x < 3", "max_iterations": 5},
            ]
        )
    )
    kinds = [type(n).__name__ for n in graph.nodes]
    assert kinds == ["AgentNode", "ForeachNode", "WhileNode", "BranchNode", "WhileNode"]


def test_a_node_with_no_type_field_still_fails_as_an_agent():
    with pytest.raises(ValidationError, match="agent"):
        Workflow.model_validate(wf(nodes=[{"id": "n1"}]))


def test_kind_agent_is_not_overruled_by_other_fields():
    with pytest.raises(ValidationError, match="cases"):
        Workflow.model_validate(
            wf(nodes=[{"id": "n1", "kind": "agent", "agent": "x", "cases": []}])
        )


def test_an_unknown_control_type_is_rejected_rather_than_falling_back():
    with pytest.raises(ValidationError):
        Workflow.model_validate(
            wf(nodes=[{"id": "n1", "kind": "control", "control": "goto"}])
        )


# --------------------------------------------------------------------------- #
# Bindings inside nodes
# --------------------------------------------------------------------------- #


def test_the_three_binding_shapes_survive_a_round_trip():
    graph = Workflow.model_validate(
        wf(
            nodes=[
                {
                    "id": "n1",
                    "agent": "llm_prompt",
                    "inputs": {
                        "a": {"from": "n1", "path": "output.text"},
                        "b": {"value": [1, 2, 3]},
                        "c": "Summarize {{ n1.output.text }}",
                        "d": 42,
                        "e": True,
                    },
                }
            ]
        )
    )
    inputs = graph.nodes[0].inputs
    assert isinstance(inputs["a"], Ref)
    assert inputs["a"].from_ == "n1"
    assert inputs["b"].value == [1, 2, 3]
    assert inputs["c"] == "Summarize {{ n1.output.text }}"
    assert inputs["d"] == 42
    assert inputs["e"] is True


def test_from_survives_serialisation_as_from_not_from_underscore():
    # `from` is a Python keyword, so the field is `from_` internally. If it leaked
    # out that way the JSON would stop matching the published schema.
    graph = Workflow.model_validate(
        wf(
            nodes=[
                {
                    "id": "n1",
                    "agent": "x",
                    "inputs": {"a": {"from": "n1", "path": "output.text"}},
                }
            ]
        )
    )
    out = dump(graph)
    assert out["nodes"][0]["inputs"]["a"] == {"from": "n1", "path": "output.text"}


def test_a_dict_that_is_neither_ref_nor_literal_is_rejected():
    with pytest.raises(ValidationError):
        Workflow.model_validate(
            wf(nodes=[{"id": "n1", "agent": "x", "inputs": {"a": {"node": "n1"}}}])
        )


def test_a_ref_with_an_unrooted_path_is_rejected():
    # Paths must start at output / item / index. `results.0.url` has no scope.
    with pytest.raises(ValidationError):
        Workflow.model_validate(
            wf(
                nodes=[
                    {
                        "id": "n1",
                        "agent": "x",
                        "inputs": {"a": {"from": "n1", "path": "results.0.url"}},
                    }
                ]
            )
        )


def test_node_ids_may_not_contain_dots():
    # A dotted id would make `{{ a.b.output.x }}` ambiguous to parse.
    with pytest.raises(ValidationError):
        Workflow.model_validate(wf(nodes=[{"id": "a.b", "agent": "x"}]))


# --------------------------------------------------------------------------- #
# Structural rules
# --------------------------------------------------------------------------- #


def test_duplicate_node_ids_are_rejected():
    with pytest.raises(ValidationError, match="duplicate node id"):
        Workflow.model_validate(
            wf(nodes=[{"id": "n1", "agent": "x"}, {"id": "n1", "agent": "y"}])
        )


def test_an_edge_to_a_node_that_does_not_exist_is_rejected():
    with pytest.raises(ValidationError, match="not a node in this graph"):
        Workflow.model_validate(
            wf(edges=[{"id": "e1", "source": "n1", "target": "ghost"}])
        )


def test_a_parent_that_is_not_a_container_is_rejected():
    # Only foreach and while can contain other nodes. Parenting to a plain agent
    # would render as a container box the engine has no semantics for.
    with pytest.raises(ValidationError, match="not a\n?\\s*foreach or while container"):
        Workflow.model_validate(
            wf(
                nodes=[
                    {"id": "n1", "agent": "x"},
                    {"id": "n2", "agent": "y", "parent": "n1"},
                ]
            )
        )


def test_a_node_parented_to_a_foreach_is_accepted():
    graph = Workflow.model_validate(
        wf(
            nodes=[
                {"id": "n1", "agent": "web_search"},
                {
                    "id": "n2",
                    "kind": "control",
                    "control": "foreach",
                    "over": {"from": "n1", "path": "output.results"},
                },
                {"id": "n3", "agent": "fetch_page", "parent": "n2"},
            ]
        )
    )
    assert [n.id for n in graph.children_of("n2")] == ["n3"]
    assert [n.id for n in graph.containers()] == ["n2"]


def test_a_missing_parent_is_rejected():
    with pytest.raises(ValidationError, match="does not exist"):
        Workflow.model_validate(wf(nodes=[{"id": "n1", "agent": "x", "parent": "ghost"}]))


def test_a_node_cannot_be_its_own_parent():
    with pytest.raises(ValidationError, match="its own parent"):
        Workflow.model_validate(wf(nodes=[{"id": "n1", "agent": "x", "parent": "n1"}]))


def test_a_branch_targeting_a_missing_node_is_rejected():
    with pytest.raises(ValidationError, match="does not exist"):
        Workflow.model_validate(
            wf(
                nodes=[
                    {"id": "n1", "agent": "x"},
                    {
                        "id": "n2",
                        "kind": "control",
                        "control": "branch",
                        "cases": [{"when": "a > 1", "target": "ghost"}],
                    },
                ]
            )
        )


def test_on_error_routing_to_a_missing_node_is_rejected():
    with pytest.raises(ValidationError, match="routes errors to"):
        Workflow.model_validate(
            wf(nodes=[{"id": "n1", "agent": "x", "on_error": "route:ghost"}])
        )


@pytest.mark.parametrize("value", ["fail", "continue", "route:n1"])
def test_valid_on_error_values_are_accepted(value):
    graph = Workflow.model_validate(wf(nodes=[{"id": "n1", "agent": "x", "on_error": value}]))
    assert graph.nodes[0].on_error == value


def test_a_nonsense_on_error_value_is_rejected():
    with pytest.raises(ValidationError):
        Workflow.model_validate(wf(nodes=[{"id": "n1", "agent": "x", "on_error": "retry"}]))


# --------------------------------------------------------------------------- #
# Loop safety
# --------------------------------------------------------------------------- #


def test_a_while_without_max_iterations_is_rejected():
    # This is the guard that stops the planner emitting a graph that never ends.
    with pytest.raises(ValidationError):
        Workflow.model_validate(
            wf(nodes=[{"id": "n1", "kind": "control", "control": "while", "cond": "x"}])
        )


def test_max_iterations_is_capped():
    with pytest.raises(ValidationError):
        Workflow.model_validate(
            wf(
                nodes=[
                    {
                        "id": "n1",
                        "kind": "control",
                        "control": "while",
                        "cond": "x",
                        "max_iterations": 100_000,
                    }
                ]
            )
        )


def test_foreach_carries_its_own_caps():
    graph = Workflow.model_validate(
        wf(
            nodes=[
                {"id": "n1", "agent": "x"},
                {
                    "id": "n2",
                    "kind": "control",
                    "control": "foreach",
                    "over": {"from": "n1", "path": "output.items"},
                },
            ]
        )
    )
    foreach = graph.nodes[1]
    assert isinstance(foreach, ForeachNode)
    assert foreach.max_concurrency == 4
    assert foreach.max_items == 100
    assert foreach.collect_as == "results"


# --------------------------------------------------------------------------- #
# Hygiene
# --------------------------------------------------------------------------- #


def test_unknown_fields_are_rejected_rather_than_silently_dropped():
    # A model that invents `retries: 3` should be told, not quietly ignored --
    # otherwise the retry it thought it configured never happens.
    with pytest.raises(ValidationError):
        Workflow.model_validate(wf(nodes=[{"id": "n1", "agent": "x", "retries": 3}]))


def test_meta_stays_open_for_planner_annotations():
    graph = Workflow.model_validate(
        wf(meta={"layout": "elk-layered", "assumptions": ["daily run"], "confidence": 0.8})
    )
    assert graph.meta.assumptions == ["daily run"]
    assert graph.meta.confidence == 0.8


def test_an_empty_graph_is_rejected():
    with pytest.raises(ValidationError):
        Workflow.model_validate(wf(nodes=[]))


def test_secrets_have_no_place_to_live_in_a_node():
    # There is deliberately no `api_key` field: credentials are referenced by id
    # and resolved inside the executor, so a graph on the wire carries no secrets.
    assert "api_key" not in AgentNode.model_fields
    assert "credential_id" in AgentNode.model_fields
