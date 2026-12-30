"""Workflows edited by hand on the planner page.

The page lets a person change a block's inputs, add a block (a real one from the
catalogue, or an imagined one nobody has built yet), delete one or move it. This
module is the server's side of that:

* :func:`agent_fields` turns an agent's JSON schemas into the plain field lists
  the page's editor shows (name, type, required, description, default, choices),
  so the page does not have to understand JSON Schema.
* :func:`check` parses an edited workflow and runs the same validator the
  planner uses, with stand-ins for imagined blocks. Imagined blocks are
  warnings here, as they are for the planner's own; the executor refuses them.
* :func:`adopt` is what a revise uses to start from the edited workflow instead
  of the planner's own copy.

Nothing here repairs the workflow. The planner's automatic repairs (reading a
missing step from an added imagined block, and so on) are for a model's
mistakes; a person who wired something by hand is shown what is wrong instead.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from infinity_shared.graph.issues import ValidationIssue
from infinity_shared.graph.models import Workflow
from infinity_shared.graph.validator import validate
from infinity_shared.manifest import AgentManifest, AgentSpec
from pydantic import ValidationError

from planner import guided
from planner.catalog import Catalog

__all__ = [
    "CheckResult",
    "EditedWorkflowError",
    "adopt",
    "agent_fields",
    "check",
    "imagined_warnings",
    "manifest_for",
    "parse_issues",
]

#: How deep the output field list goes: ``data`` and ``data.total``, no further.
OUTPUT_DEPTH = 2


# --------------------------------------------------------------------------- #
# Field lists for the editor
# --------------------------------------------------------------------------- #


def _resolve(schema: Any, root: dict[str, Any]) -> dict[str, Any]:
    """Follow a local ``$ref`` (one hop is all the manifest uses)."""
    if not isinstance(schema, dict):
        return {}
    ref = schema.get("$ref")
    if isinstance(ref, str) and ref.startswith("#/"):
        target: Any = root
        for part in ref[2:].split("/"):
            target = target.get(part, {}) if isinstance(target, dict) else {}
        merged = {**(target if isinstance(target, dict) else {}), **{k: v for k, v in schema.items() if k != "$ref"}}
        return merged
    return schema


def _type_of(schema: dict[str, Any], root: dict[str, Any]) -> tuple[str, bool]:
    """A one-word type for the editor, and whether null is also allowed."""
    schema = _resolve(schema, root)
    if "enum" in schema and "type" not in schema:
        values = schema["enum"]
        if values and all(isinstance(v, bool) for v in values):
            return "boolean", False
        if values and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values):
            return "number", False
        return "string", False
    kind = schema.get("type")
    if isinstance(kind, list):
        nullable = "null" in kind
        rest = [k for k in kind if k != "null"]
        return (rest[0] if len(rest) == 1 else "any"), nullable
    if isinstance(kind, str):
        return kind, False
    for key in ("anyOf", "oneOf"):
        options = schema.get(key)
        if isinstance(options, list):
            kinds = [_type_of(option, root) for option in options]
            nullable = any(k == "null" for k, _ in kinds)
            rest = sorted({k for k, _ in kinds if k != "null"})
            return (rest[0] if len(rest) == 1 else "any"), nullable
    if "properties" in schema:
        return "object", False
    return "any", False


def _enum_of(schema: dict[str, Any], root: dict[str, Any]) -> list[Any] | None:
    schema = _resolve(schema, root)
    if isinstance(schema.get("enum"), list):
        return schema["enum"]
    for key in ("anyOf", "oneOf"):
        for option in schema.get(key) or []:
            found = _enum_of(option, root)
            if found:
                return found
    return None


def _fields(schema: dict[str, Any], *, depth: int = 1, prefix: str = "", root: dict | None = None) -> list[dict[str, Any]]:
    root = root if root is not None else schema
    schema = _resolve(schema, root)
    properties = schema.get("properties") or {}
    required = set(schema.get("required") or [])
    listed: list[dict[str, Any]] = []
    for name, raw in properties.items():
        sub = _resolve(raw, root)
        kind, nullable = _type_of(sub, root)
        entry: dict[str, Any] = {
            "name": f"{prefix}{name}",
            "type": kind,
            "required": name in required,
        }
        if nullable:
            entry["nullable"] = True
        description = sub.get("description") or (raw.get("description") if isinstance(raw, dict) else None)
        if description:
            entry["description"] = str(description).strip().splitlines()[0]
        if "default" in sub:
            entry["default"] = sub["default"]
        enum = _enum_of(sub, root)
        if enum:
            entry["enum"] = enum
        if sub.get("x-bundle") is True:
            entry["bundle"] = True
        listed.append(entry)
        if depth > 1 and kind == "object" and sub.get("properties"):
            listed += _fields(sub, depth=depth - 1, prefix=f"{prefix}{name}.", root=root)
    return listed


def agent_fields(spec: AgentSpec) -> dict[str, Any]:
    """What the page's editor needs to know about one agent's inputs, outputs and config."""
    return {
        "inputs": _fields(spec.input_schema),
        "outputs": _fields(spec.output_schema, depth=OUTPUT_DEPTH),
        "config": _fields(spec.config_schema),
        "credential_types": list(spec.credential_types),
    }


# --------------------------------------------------------------------------- #
# Checking an edited workflow
# --------------------------------------------------------------------------- #


@dataclass
class CheckResult:
    workflow: Workflow | None
    errors: list[ValidationIssue] = field(default_factory=list)
    warnings: list[ValidationIssue] = field(default_factory=list)

    @property
    def parsed(self) -> bool:
        return self.workflow is not None

    @property
    def ok(self) -> bool:
        return self.workflow is not None and not self.errors

    def to_json(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "parsed": self.parsed,
            "errors": [i.model_dump(mode="json") for i in self.errors],
            "warnings": [i.model_dump(mode="json") for i in self.warnings],
        }


def imagined_of(workflow: Workflow, catalog: Catalog) -> dict[str, str]:
    """Agent name -> what it should do, for the blocks that really are imagined.

    A block listed in ``meta.imagined`` whose agent is a real one is real: it
    was replaced by hand, and is checked as the real block it now is.
    """
    return {
        node.agent: workflow.meta.imagined[node.id]
        for node in workflow.agent_nodes()
        if node.id in workflow.meta.imagined and catalog.get(node.agent) is None
    }


def manifest_for(workflow: Workflow, catalog: Catalog) -> AgentManifest:
    """The real agents, plus stand-ins for this workflow's imagined blocks."""
    imagined = imagined_of(workflow, catalog)
    if not imagined:
        return catalog.manifest
    agents = [*catalog.manifest.agents, *guided.imagined_specs(imagined)]
    return catalog.manifest.model_copy(update={"agents": agents})


def imagined_warnings(workflow: Workflow) -> list[ValidationIssue]:
    return [
        ValidationIssue(
            code="imagined_block",
            message=(
                f"{node.agent!r} is imagined: no real block does this yet "
                f"({workflow.meta.imagined[node.id]}). It is drawn so the gap "
                f"shows; build it, or change this step, before running."
            ),
            node_id=node.id,
            severity="warning",
        )
        for node in workflow.agent_nodes()
        if node.id in workflow.meta.imagined
    ]


def parse_issues(exc: ValidationError, raw: Any = None) -> list[ValidationIssue]:
    """Parse errors in the same shape as the validator's, each on its block where known.

    Pydantic places an error by the block's position in ``nodes``; with the
    workflow given as ``raw``, the position is turned into the block's id, so
    the page can mark the block.
    """
    nodes = raw.get("nodes") if isinstance(raw, dict) else None
    issues: list[ValidationIssue] = []
    for error in exc.errors()[:12]:
        parts = error.get("loc") or ()
        location = ".".join(str(part) for part in parts)
        node_id = None
        if len(parts) >= 2 and parts[0] == "nodes":
            node_id = str(parts[1])
            if isinstance(parts[1], int) and isinstance(nodes, list) and 0 <= parts[1] < len(nodes):
                found = nodes[parts[1]].get("id") if isinstance(nodes[parts[1]], dict) else None
                if isinstance(found, str):
                    node_id = found
        message = str(error.get("msg", "invalid"))
        issues.append(
            ValidationIssue(
                code="schema",
                message=f"{location}: {message}" if location else message,
                node_id=node_id,
            )
        )
    return issues


_AGENT_NAME = re.compile(r"^[a-z][a-z0-9_.]{0,63}$")


def check(raw: Any, catalog: Catalog) -> CheckResult:
    """Parse, then the planner's validator, with stand-ins for imagined blocks.

    Never raises. A workflow that does not parse comes back with ``workflow``
    None and the parse errors; one that parses comes back with the validator's
    errors and warnings, plus a warning for each imagined block.
    """
    if not isinstance(raw, dict):
        return CheckResult(
            None, [ValidationIssue(code="not_a_workflow", message="the workflow must be a JSON object")]
        )
    try:
        workflow = Workflow.model_validate(raw)
    except ValidationError as exc:
        return CheckResult(None, parse_issues(exc, raw))

    report = validate(workflow, manifest_for(workflow, catalog))
    misnamed = [
        node
        for node in workflow.agent_nodes()
        if node.id in workflow.meta.imagined and not _AGENT_NAME.match(node.agent)
    ]
    # Such a block gets no stand-in, so the validator calls it imagined and
    # unbuildable; the real problem is its name, said once below.
    errors = [
        issue
        for issue in report.errors
        if not (issue.code == "imagined_block" and issue.node_id in {n.id for n in misnamed})
    ]
    warnings = imagined_warnings(workflow) + list(report.warnings)

    ids = {node.id for node in workflow.nodes}
    for node_id in sorted(set(workflow.meta.imagined) - ids):
        warnings.append(
            ValidationIssue(
                code="imagined_unused",
                message=f"meta.imagined lists {node_id!r}, which is not a block in this workflow",
                severity="warning",
            )
        )
    for node in misnamed:
        errors.append(
            ValidationIssue(
                code="imagined_name",
                message=(
                    f"{node.agent!r} cannot be a block name: use lower-case letters, "
                    f"digits and _ only, starting with a letter"
                ),
                node_id=node.id,
            )
        )
    return CheckResult(workflow, errors, warnings)


class EditedWorkflowError(ValueError):
    """An edited workflow that does not parse, so a revise cannot start from it."""

    def __init__(self, issues: list[ValidationIssue]) -> None:
        self.issues = issues
        listed = "; ".join(
            (f"{i.node_id}: " if i.node_id else "") + i.message for i in issues[:5]
        )
        super().__init__(f"the edited workflow could not be read: {listed}")


def adopt(raw: Any, catalog: Catalog) -> CheckResult:
    """The edited workflow, parsed and checked, ready to be revised.

    Raises :class:`EditedWorkflowError` when it does not parse. A workflow that
    parses but has check errors is still adopted: a revise is one way to fix
    them, and it is what the person sees on the page.
    """
    result = check(raw, catalog)
    if result.workflow is None:
        raise EditedWorkflowError(result.errors)
    workflow = result.workflow
    # Only imagined entries for blocks that exist and are not real agents.
    real_now = {
        node.id
        for node in workflow.agent_nodes()
        if node.id in workflow.meta.imagined and catalog.get(node.agent) is not None
    }
    ids = {node.id for node in workflow.nodes}
    kept = {k: v for k, v in workflow.meta.imagined.items() if k in ids and k not in real_now}
    if kept != workflow.meta.imagined:
        meta = workflow.meta.model_copy(update={"imagined": kept})
        workflow = workflow.model_copy(update={"meta": meta})
        result.workflow = workflow
    return result
