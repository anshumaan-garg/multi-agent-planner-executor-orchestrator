"""Shared fixtures.

The important one is ``registry``: an isolated instance, so a test that declares
a fixture agent cannot leak into the real manifest and quietly break the drift
test.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from executor.config import Settings, set_settings
from executor.context import Credentials, NodeEvent, RunContext
from executor.registry import Registry

from executor_testkit import EXAMPLES, example  # noqa: F401


@pytest.fixture
def registry() -> Registry:
    """A registry of its own, isolated from the process-wide one."""
    return Registry()


@pytest.fixture
def settings() -> Settings:
    """Predictable settings, restored after each test."""
    # llm_backend=None: an LLM_BACKEND in the shell would otherwise switch the
    # tests' model server.
    values = Settings(
        allow_python_code=True, llm_concurrency=1, http_timeout_s=5.0, llm_backend=None
    )
    set_settings(values)
    yield values
    set_settings(Settings())


@pytest.fixture
def events() -> list[NodeEvent]:
    return []


@pytest.fixture
def ctx(settings: Settings, events: list[NodeEvent]) -> RunContext:
    """A context that records what an agent reports, instead of discarding it."""
    return RunContext(
        run_id="test-run",
        node_id="n1",
        agent="test",
        settings=settings,
        credentials=Credentials({"tavily": "secret-value"}),
        on_event=events.append,
    )


@pytest.fixture
def logs(events: list[NodeEvent]) -> list[str]:
    """Live view of log messages recorded so far."""

    class LogView(list):
        def __iter__(self):
            return iter([e.payload["message"] for e in events if e.kind == "log"])

        def __len__(self):
            return len([e for e in events if e.kind == "log"])

        def __contains__(self, item):
            return any(item in message for message in self)

        def __repr__(self):
            return repr(list(self))

    return LogView()
