"""Fixtures for the planner. The scripted doubles live in planner_testkit."""

from __future__ import annotations

import pytest

from planner.catalog import Catalog
from planner.config import Settings

from planner_testkit import GOOD_GRAPH, MANIFEST_PATH, Recorder  # noqa: F401


@pytest.fixture
def catalog() -> Catalog:
    """The real shipped manifest, so tests validate against what actually exists."""
    return Catalog.load(MANIFEST_PATH)


@pytest.fixture
def settings() -> Settings:
    return Settings(
        max_rounds=4,
        max_emit_attempts=2,
        max_clarification_rounds=1,
        clarification_timeout_s=2.0,
        thinking_frame_ms=0,  # flush every delta, so tests do not race a timer
        session_timeout_s=30.0,
        # These tests script one JSON answer per try. The guided design asks
        # three questions instead; test_guided.py covers it.
        design_mode="single",
        # An LLM_BACKEND in the shell would otherwise switch the tests' server.
        llm_backend=None,
    )


@pytest.fixture
def recorder() -> Recorder:
    return Recorder()
