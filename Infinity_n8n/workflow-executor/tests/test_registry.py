"""Tests for agent declaration and the registry.

Most of these check that a *malformed* agent is rejected at import time. That is
the point of doing the validation in the decorator: a broken agent should stop
the process from starting, not surface halfway through someone's workflow when
that node is finally reached.
"""

from __future__ import annotations

import pytest
from pydantic import BaseModel, Field

from executor.errors import RegistryError
from executor.registry import Agent, Registry, agent, discover

GOOD_DESCRIPTION = (
    "Do a specific useful thing. Use this when a downstream block needs that "
    "thing done rather than something else."
)


def make_agent(registry: Registry, **overrides):
    kwargs = {"name": "demo", "description": GOOD_DESCRIPTION, "registry": registry}
    kwargs.update(overrides)

    @agent(**kwargs)
    class Demo(Agent):
        class Config(BaseModel):
            factor: int = 2

        class Input(BaseModel):
            value: int = Field(description="A number")

        class Output(BaseModel):
            doubled: int

        async def run(self, i, cfg, ctx):
            return self.Output(doubled=i.value * cfg.factor)

    return Demo


# --------------------------------------------------------------------------- #
# Registration
# --------------------------------------------------------------------------- #


def test_a_declared_agent_lands_in_the_registry(registry):
    make_agent(registry)
    assert registry.names() == ["demo"]
    assert "demo" in registry


def test_the_manifest_is_generated_from_the_inner_models(registry):
    # The whole design rests on this: one declaration, no hand-written schema.
    make_agent(registry)
    spec = registry.manifest().get("demo")

    assert spec.input_schema["properties"]["value"]["type"] == "integer"
    assert spec.output_schema["properties"]["doubled"]["type"] == "integer"
    assert spec.config_schema["properties"]["factor"]["default"] == 2
    assert spec.input_schema["properties"]["value"]["description"] == "A number"


def test_field_descriptions_reach_the_manifest(registry):
    # They end up in front of the planning model, so they must survive the trip.
    make_agent(registry)
    spec = registry.manifest().get("demo")
    assert "A number" in str(spec.input_schema)


def test_registering_two_agents_under_one_name_is_refused(registry):
    make_agent(registry)
    with pytest.raises(RegistryError, match="both called 'demo'"):
        make_agent(registry)


def test_re_registering_the_same_class_is_allowed(registry):
    # Module reimports happen; only a genuine name collision is a problem.
    cls = make_agent(registry)
    registry.register(cls.__agent_entry__)
    assert len(registry) == 1


# --------------------------------------------------------------------------- #
# Rejecting malformed declarations
# --------------------------------------------------------------------------- #


def test_a_thin_description_is_rejected(registry):
    # This is prompt text, not documentation. A description that only restates
    # the name produces a planner that silently never picks the agent -- a
    # failure with no error message, which is why it is enforced here.
    with pytest.raises(RegistryError, match="fuller description"):
        make_agent(registry, description="Does stuff")


def test_a_synchronous_run_is_rejected(registry):
    with pytest.raises(RegistryError, match="async def run"):

        @agent(name="sync", description=GOOD_DESCRIPTION, registry=registry)
        class Sync(Agent):
            class Input(BaseModel):
                pass

            class Output(BaseModel):
                pass

            def run(self, i, cfg, ctx):  # not async
                return self.Output()


def test_a_non_pydantic_input_is_rejected(registry):
    with pytest.raises(RegistryError, match="must be a pydantic BaseModel"):

        @agent(name="bad_input", description=GOOD_DESCRIPTION, registry=registry)
        class BadInput(Agent):
            Input = dict  # type: ignore[assignment]

            class Output(BaseModel):
                pass

            async def run(self, i, cfg, ctx):
                return self.Output()


def test_a_class_that_is_not_an_agent_is_rejected(registry):
    with pytest.raises(RegistryError, match="must subclass Agent"):

        @agent(name="stray", description=GOOD_DESCRIPTION, registry=registry)
        class Stray:
            pass


def test_an_uppercase_name_is_rejected_by_the_manifest(registry):
    # Names are looked up by the executor and written into graphs by the planner;
    # mixed case would make that lookup fragile.
    make_agent(registry, name="Demo_Agent")
    with pytest.raises(Exception):
        registry.manifest()


# --------------------------------------------------------------------------- #
# Lookup
# --------------------------------------------------------------------------- #


def test_asking_for_a_missing_agent_lists_what_exists(registry):
    make_agent(registry)
    with pytest.raises(RegistryError) as exc:
        registry.get("ghost")
    assert "demo" in str(exc.value)


def test_a_version_mismatch_is_reported(registry):
    make_agent(registry, version="2.0")
    with pytest.raises(RegistryError, match="version 2.0"):
        registry.get("demo", version="1.0")


def test_find_returns_none_rather_than_raising(registry):
    assert registry.find("ghost") is None


def test_deprecated_agents_stay_available_but_leave_the_catalog(registry):
    # Old graphs must keep validating; only new planning should avoid them.
    make_agent(registry, name="old", deprecated=True)
    manifest = registry.manifest()
    assert manifest.get("old") is not None
    assert manifest.live() == []


# --------------------------------------------------------------------------- #
# Discovery
# --------------------------------------------------------------------------- #


def test_discovery_finds_the_core_agents_without_an_import_list():
    # A registry you edit by hand eventually disagrees with the files on disk,
    # so the real one is import-driven.
    found = discover()
    for name in ("set_value", "http_request", "json_transform", "python_code", "delay"):
        assert name in found, f"{name} was not discovered"


def test_discovery_is_idempotent():
    first = len(discover())
    assert len(discover()) == first


def test_every_shipped_agent_has_a_description_worth_prompting_with():
    for entry in discover().entries():
        assert len(entry.description) >= 30, f"{entry.name} has a thin description"
        # "Use it..." / "Use this when..." -- the description has to say when to
        # reach for the agent, which is what the planner is actually choosing on.
        assert "use" in entry.description.lower(), (
            f"{entry.name} does not say when to use it"
        )
