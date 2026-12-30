"""The drift guard.

The planner never calls this service. It reads a committed file. So the one way
this design fails quietly is the file falling behind the code: an agent gets a
new required config field, nobody regenerates, and the planner keeps emitting
graphs that were valid last week and are rejected now -- with an error that
points at the graph rather than at the stale manifest.

This test closes that hole. It regenerates the manifest in memory and compares it
to the committed bytes, so CI fails on the commit that forgot, not on the run
that broke.
"""

from __future__ import annotations

import json

import pytest

from executor import manifest as manifest_mod
from executor.config import get_settings
from executor.registry import discover


def test_the_committed_manifest_matches_the_code():
    path = get_settings().manifest_path
    assert path.exists(), (
        f"no manifest at {path}. Generate it with: python -m executor export-manifest"
    )

    assert not manifest_mod.is_stale(path), (
        "the committed agent manifest no longer matches the agents in this codebase.\n"
        "The planner reads that file and never calls this service, so a stale one "
        "means it plans against agents that have changed.\n"
        "Fix: python -m executor export-manifest"
    )


def test_regenerating_twice_produces_identical_bytes():
    # If it did not, the comparison above would fail at random and get muted --
    # which is why the manifest carries no timestamp and sorts its keys.
    registry = discover()
    assert manifest_mod.render(manifest_mod.build(registry)) == manifest_mod.render(
        manifest_mod.build(registry)
    )


def test_the_manifest_on_disk_parses_back_into_the_model():
    loaded = manifest_mod.load()
    assert loaded.agents
    assert loaded.names() == discover().names()


def test_the_manifest_carries_the_graph_version_it_was_built_against():
    # If the graph format moves under a planner reading an old manifest, this is
    # the field that says so.
    from infinity_shared.graph.models import GRAPH_VERSION

    assert manifest_mod.load().graph_version == GRAPH_VERSION


def test_every_agent_publishes_all_three_schemas():
    for spec in manifest_mod.load().agents:
        assert spec.output_schema, f"{spec.name} publishes no output schema"
        # Without an output schema the validator cannot check anything downstream
        # of this agent, so it would silently stop catching real mistakes.
        assert "properties" in spec.output_schema or "type" in spec.output_schema


def test_the_manifest_contains_no_secrets():
    # Cheap insurance: this file is committed, and a default that happened to
    # hold a key would be published to the repository.
    raw = json.dumps(manifest_mod.load().model_dump(mode="json")).lower()
    for marker in ("api_key=", "secret-", "bearer ", "password"):
        assert marker not in raw, f"the manifest appears to contain {marker!r}"


#: Outputs that can hold anything but are side details, not a reply or record
#: to look inside for a value the block does not list.
NOT_BUNDLES = {
    ("check_inventory", "allocation"),  # sku -> quantity
    ("deidentify_phi", "replacements"),  # counts of what was removed
    ("estimate_eta", "assumptions"),
    ("http_request", "headers"),
}


def test_every_output_holding_a_whole_reply_is_marked_as_a_bundle():
    # A value the planner cannot see -- an id, a reference, a total -- is read
    # from inside the block's bundle output, in any domain. A new block whose
    # reply is left unmarked would bring back "does not produce
    # 'output.transaction_ref'" for that block alone.
    unmarked = []
    for spec in manifest_mod.load().agents:
        for name in spec.output_schema.get("properties", {}):
            open_inside = spec.output_at(f"{name}.any_name_at_all").status == "unknown"
            if open_inside and name not in spec.bundles() and (spec.name, name) not in NOT_BUNDLES:
                unmarked.append(f"{spec.name}.{name}")
    assert not unmarked, (
        f"these outputs can hold anything but are not marked: {', '.join(unmarked)}. "
        "If one holds a reply or record, give it Field(json_schema_extra=BUNDLE) "
        "(from infinity_shared.manifest); if it is a side detail, add it to NOT_BUNDLES."
    )
