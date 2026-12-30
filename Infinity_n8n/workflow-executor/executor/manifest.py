"""Publishing what this executor can do.

The manifest is generated from the registry, never written by hand. It is the
only thing the planner learns about agents, and the two services never talk, so
this file on disk is the entire interface between them.

Output is sorted and carries no timestamp so that a regeneration with no code
change produces a byte-identical file. That is what makes the drift test
possible: the committed manifest cannot quietly fall behind the code, because CI
regenerates it and compares.
"""

from __future__ import annotations

import json
from pathlib import Path

from infinity_shared.manifest import AgentManifest

from executor import domains as domains_mod
from executor.config import Settings, get_settings
from executor.registry import Registry, discover

__all__ = ["build", "load", "render", "write", "is_stale"]


def build(
    registry: Registry | None = None, settings: Settings | None = None
) -> AgentManifest:
    """The manifest for whatever is switched on right now.

    Domains that are off are absent, not marked -- the planner reads this file
    and never calls the executor, so leaving them out is what makes the switch
    real on both sides.
    """
    resolved = settings or get_settings()
    selection = resolved.enabled_areas()
    return (registry or discover()).manifest(
        domains=set(selection),
        domain_specs=domains_mod.enabled_specs(selection),
        areas=domains_mod.areas_for(selection),
    )


def render(manifest: AgentManifest) -> str:
    return (
        json.dumps(
            manifest.model_dump(mode="json"),
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
        )
        + "\n"
    )


def write(
    path: Path | None = None,
    registry: Registry | None = None,
    settings: Settings | None = None,
) -> Path:
    resolved = settings or get_settings()
    target = path or resolved.manifest_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(render(build(registry, resolved)), encoding="utf-8")
    return target


def load(path: Path | None = None) -> AgentManifest:
    target = path or get_settings().manifest_path
    if not target.exists():
        raise FileNotFoundError(
            f"no agent manifest at {target}. Generate it with: "
            f"python -m executor export-manifest"
        )
    return AgentManifest.model_validate_json(target.read_text(encoding="utf-8"))


def is_stale(
    path: Path | None = None,
    registry: Registry | None = None,
    settings: Settings | None = None,
) -> bool:
    """True when the committed manifest no longer matches the code and switches."""
    resolved = settings or get_settings()
    target = path or resolved.manifest_path
    current = target.read_text(encoding="utf-8") if target.exists() else ""
    return current != render(build(registry, resolved))
