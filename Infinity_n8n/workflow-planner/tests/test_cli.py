"""The `planner` command that pyproject.toml installs.

Regression: [project.scripts] pointed at planner.cli, which did not exist, so
the installed `planner` command died with ModuleNotFoundError.
"""

from __future__ import annotations

import importlib
import tomllib
from pathlib import Path

import pytest

from planner import config
from planner.config import Settings

PYPROJECT = Path(__file__).resolve().parent.parent / "pyproject.toml"


def test_every_installed_command_points_at_a_real_function():
    scripts = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]["scripts"]
    assert scripts, "pyproject.toml installs no command"
    for name, target in scripts.items():
        module_name, _, attribute = target.partition(":")
        module = importlib.import_module(module_name)
        assert callable(getattr(module, attribute, None)), f"{name} -> {target}"


@pytest.fixture
def served(monkeypatch):
    """Record what the command hands to uvicorn.run instead of serving."""
    import uvicorn

    calls: list[tuple[str, dict]] = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: calls.append((app, kwargs)))
    # Defaults must come from the settings, not from constants in the command.
    # Unusual values prove it, and replace whatever another test or a .env left.
    monkeypatch.setattr(config, "_settings", Settings(host="127.0.0.9", port=8123))
    return calls


def test_the_command_serves_the_app_on_the_configured_address(served):
    from planner import cli

    assert cli.main([]) == 0
    assert served == [("planner.main:app", {"host": "127.0.0.9", "port": 8123, "reload": False})]


def test_host_port_and_reload_can_be_given_on_the_command_line(served):
    from planner import cli

    cli.main(["--host", "localhost", "--port", "9001", "--reload"])
    assert served == [("planner.main:app", {"host": "localhost", "port": 9001, "reload": True})]


def test_help_starts_no_server(served, capsys):
    from planner import cli

    with pytest.raises(SystemExit) as exit_info:
        cli.main(["--help"])

    assert exit_info.value.code == 0
    assert served == []
    assert "--port" in capsys.readouterr().out
