"""Checking a workflow against the agents that actually exist.

This runs in two places for two different reasons. The planner runs it before
emitting, so a model that referenced a field that is not there gets the error
back and fixes itself rather than handing the user a broken graph. The executor
runs it again on every submission, because the planner's pass is a convenience,
not a trust boundary -- a graph can arrive from a file, a paste, or a different
version of the planner entirely.

Issues carry a code, a node id and a field so they can be rendered inline in the
UI and fed back to the model as self-correction input. The rendering is one line
each, deliberately: a model correcting itself does better with fifteen terse
errors than with three paragraphs.

The guiding rule for what counts as an error: only report something that is
definitely wrong. The schema walker answers ok / unknown / missing precisely so
that "I cannot tell" stays silent. A validator that guesses will reject working
graphs, and a validator that rejects working graphs gets switched off.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from infinity_shared.graph.issues import ValidationIssue
from infinity_shared.graph.mapping import extract_refs, template_syntax_errors
from infinity_shared.graph.models import (
    AgentNode,
    BranchNode,
    ForeachNode,
    LiteralValue,
    Ref,
    WhileNode,
    Workflow,
)
from infinity_shared.manifest import AgentManifest, AgentSpec, types_compatible

from infinity_shared.graph import deps as deps_mod
from infinity_shared.graph.expressions import ExpressionError, names_used

__all__ = ["ValidationReport", "validate"]


@dataclass
class ValidationReport:
    issues: list[ValidationIssue] = field(default_factory=list)

    @property
    def errors(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.severity == "error"]

    @property
    def warnings(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.severity == "warning"]

    @property
    def ok(self) -> bool:
        return not self.errors

    def add(
        self,
        code: str,
        message: str,
        *,
        node_id: str | None = None,
        field: str | None = None,
        severity: str = "error",
    ) -> None:
        self.issues.append(
            ValidationIssue(
                code=code, message=message, node_id=node_id, field=field, severity=severity
            )
        )

    def render(self) -> str:
        return "\n".join(issue.render() for issue in self.issues)


def validate(
    workflow: Workflow,
    manifest: AgentManifest,
    switched_off: dict[str, str] | None = None,
) -> ValidationReport:
    """Check a workflow against a manifest. Never raises; returns what it found.

    ``switched_off`` maps agent names to the area currently hiding them. Passing
    it turns "no such agent" into "that agent exists but fintech/payments is off"
    -- the difference between flipping a flag and hunting for a typo that is not
    there.
    """
    report = ValidationReport()
    nodes = workflow.node_map()
    specs = _check_agents_exist(workflow, manifest, report, switched_off or {})

    _check_config(workflow, specs, report)
    _check_bindings(workflow, nodes, specs, report)
    _check_conditions(workflow, specs, report)
    _check_foreach_sources(workflow, nodes, specs, report)
    _check_credentials(workflow, report)
    _check_dependencies(workflow, nodes, report)

    return report


# --------------------------------------------------------------------------- #
# Agents and config
# --------------------------------------------------------------------------- #


def _check_agents_exist(
    workflow: Workflow,
    manifest: AgentManifest,
    report: ValidationReport,
    switched_off: dict[str, str],
) -> dict[str, AgentSpec]:
    by_name = manifest.by_name()
    specs: dict[str, AgentSpec] = {}
    imagined = workflow.meta.imagined

    for node in workflow.agent_nodes():
        spec = by_name.get(node.agent)
        if spec is None:
            if node.id in imagined:
                # The planner drew this on purpose: nothing real did the step.
                # Saying so beats "no agent called ...", which reads like a typo.
                report.add(
                    "imagined_block",
                    f"{node.agent!r} is an imagined block: no real agent does this "
                    f"yet (it should: {imagined[node.id]}). Build the agent, or "
                    f"replace this step, before running.",
                    node_id=node.id,
                )
                continue
            area = switched_off.get(node.agent)
            if area:
                # A real agent behind a closed switch. Saying so saves someone
                # searching the codebase for a name that is right there.
                report.add(
                    "domain_switched_off",
                    f"{node.agent!r} exists, but the {area} area is switched off in "
                    f"this executor. Enable it and regenerate the manifest, or use "
                    f"a different agent.",
                    node_id=node.id,
                )
                continue

            close = _did_you_mean(node.agent, list(by_name))
            hint = f"; did you mean {close}?" if close else ""
            if not close:
                # No near name either. Point at what does cover the request,
                # because "nothing is called that" is rarely the useful answer --
                # there is usually a generic agent that can do the work.
                nearby = manifest.closest(node.agent.replace("_", " "), limit=3)
                if nearby:
                    options = ", ".join(f"{spec.name}" for _, spec in nearby)
                    hint = f"; the closest available are: {options}"
            report.add(
                "unknown_agent",
                f"there is no agent called {node.agent!r}{hint}",
                node_id=node.id,
            )
            continue

        if node.agent_version and node.agent_version != spec.version:
            report.add(
                "agent_version_mismatch",
                f"{node.agent!r} is version {spec.version}, but this node asks for "
                f"{node.agent_version}",
                node_id=node.id,
            )
        if spec.deprecated:
            report.add(
                "deprecated_agent",
                f"{node.agent!r} is deprecated and should not be used in new workflows",
                node_id=node.id,
                severity="warning",
            )
        specs[node.id] = spec

    return specs


def _check_config(
    workflow: Workflow, specs: dict[str, AgentSpec], report: ValidationReport
) -> None:
    for node in workflow.agent_nodes():
        spec = specs.get(node.id)
        if spec is None:
            continue

        allowed = spec.config_names()
        for key in node.config:
            if key not in allowed:
                close = _did_you_mean(key, sorted(allowed))
                hint = _hint(close, "its config options are", allowed)
                report.add(
                    "unknown_config_key",
                    f"{node.agent!r} has no config option {key!r}{hint}",
                    node_id=node.id,
                    field=key,
                )

        options = (spec.config_schema or {}).get("properties", {})
        for key in sorted(spec.required_config() - set(node.config)):
            # Say what to write: told only "requires 'fields'", a model left it
            # out three tries running (16 Dec 2026).
            about = _first_line(options.get(key, {}).get("description"))
            report.add(
                "missing_config",
                f"{node.agent!r} requires the config option {key!r}"
                + (f" ({about})" if about else "")
                + '; add it to this node\'s "config"',
                node_id=node.id,
                field=key,
            )

        for key, value in node.config.items():
            short = _too_short(value, options.get(key))
            if short:
                report.add(
                    "config_too_short",
                    f"the config option {key!r} of {node.agent!r} {short}",
                    node_id=node.id,
                    field=key,
                )


def _first_line(text: Any) -> str:
    return str(text).strip().splitlines()[0].strip() if text and str(text).strip() else ""


def _too_short(value: Any, schema: Any) -> str:
    """What is wrong when ``value`` has fewer entries than its option allows, else "".

    Only the option's own stated minimum is used, so this complains only when
    sure: an empty ``fields`` or a one-word list of ``labels`` would fail the
    moment the block ran.
    """
    if not isinstance(schema, dict):
        return ""
    for kind, word, least in (
        (str, "characters", schema.get("minLength")),
        (list, "items", schema.get("minItems")),
        (dict, "entries", schema.get("minProperties")),
    ):
        if isinstance(value, kind) and isinstance(least, int) and len(value) < least:
            return f"needs at least {least} {word}, and has {len(value)}"
    return ""


# --------------------------------------------------------------------------- #
# Bindings
# --------------------------------------------------------------------------- #


def _check_bindings(
    workflow: Workflow,
    nodes: dict[str, Any],
    specs: dict[str, AgentSpec],
    report: ValidationReport,
) -> None:
    after = _waiting_on(workflow)
    for node in workflow.nodes:
        inputs = getattr(node, "inputs", {}) or {}
        spec = specs.get(node.id)

        if spec is not None:
            _check_input_names(node, spec, inputs, report)

        for name, binding in inputs.items():
            _check_template_syntax(node, name, binding, report)
            for ref in extract_refs(binding):
                _check_ref(workflow, nodes, specs, node, name, ref, binding, report, after)

        # A foreach's `over` is a ref like any other, just not in `inputs`.
        if isinstance(node, ForeachNode):
            for ref in extract_refs(node.over):
                _check_ref(workflow, nodes, specs, node, "over", ref, node.over, report, after)


def _waiting_on(workflow: Workflow) -> dict[str, set[str]]:
    """Each node -> every node that waits for it, directly or further down."""
    waits = deps_mod.dependencies(workflow)
    readers: dict[str, set[str]] = {node_id: set() for node_id in waits}
    for node_id, needs in waits.items():
        for need in needs:
            readers.setdefault(need, set()).add(node_id)
    after: dict[str, set[str]] = {}
    for node_id in readers:
        seen: set[str] = set()
        todo = list(readers[node_id])
        while todo:
            at = todo.pop()
            if at not in seen:
                seen.add(at)
                todo.extend(readers.get(at, ()))
        after[node_id] = seen
    return after


def _check_input_names(
    node: AgentNode, spec: AgentSpec, inputs: dict[str, Any], report: ValidationReport
) -> None:
    declared = spec.input_names()
    for name in inputs:
        if declared and name not in declared:
            close = _did_you_mean(name, sorted(declared))
            hint = _hint(close, "its inputs are", declared)
            report.add(
                "unknown_input",
                f"{node.agent!r} has no input called {name!r}{hint}",
                node_id=node.id,
                field=name,
            )

    for name in sorted(spec.required_inputs() - set(inputs)):
        report.add(
            "missing_input",
            f"{node.agent!r} requires the input {name!r}, which nothing supplies",
            node_id=node.id,
            field=name,
        )


def _check_template_syntax(
    node: Any, name: str, binding: Any, report: ValidationReport
) -> None:
    if not isinstance(binding, str):
        return
    for problem in template_syntax_errors(binding):
        # A malformed placeholder is worse than a wrong one: it renders as
        # literal text, so the model silently receives "{{ n1.text }}" as prose.
        report.add(
            "bad_placeholder", problem, node_id=node.id, field=name
        )


def _check_ref(
    workflow: Workflow,
    nodes: dict[str, Any],
    specs: dict[str, AgentSpec],
    node: Any,
    name: str,
    ref: Any,
    binding: Any,
    report: ValidationReport,
    after: dict[str, set[str]] | None = None,
) -> None:
    source = nodes.get(ref.node_id)
    if source is None:
        close = _did_you_mean(ref.node_id, list(nodes))
        hint = f"; did you mean {close}?" if close else ""
        report.add(
            "unknown_ref_node",
            f"refers to node {ref.node_id!r}, which is not in this workflow{hint}",
            node_id=node.id,
            field=name,
        )
        return

    if ref.node_id == node.id and not isinstance(node, ForeachNode):
        report.add(
            "self_reference",
            f"refers to its own output, which does not exist yet",
            node_id=node.id,
            field=name,
        )
        return

    if not _check_scope(workflow, nodes, node, name, ref, source, report):
        return

    _check_ref_type(specs, node, name, ref, binding, source, report, (after or {}).get(node.id, set()))


def _check_scope(
    workflow: Workflow,
    nodes: dict[str, Any],
    node: Any,
    name: str,
    ref: Any,
    source: Any,
    report: ValidationReport,
) -> bool:
    """Enforce that per-iteration values are only read from inside their loop."""
    root = ref.root

    if root in ("item", "index"):
        if not isinstance(source, ForeachNode):
            report.add(
                "bad_scope",
                f"{root!r} is only available on a foreach node, and {ref.node_id!r} is not one",
                node_id=node.id,
                field=name,
            )
            return False
        if not _is_inside(nodes, node, ref.node_id):
            report.add(
                "outside_loop",
                f"reads {root!r} from the foreach {ref.node_id!r}, but this node does not "
                f"run inside it -- the value only exists per iteration",
                node_id=node.id,
                field=name,
            )
            return False
        return True

    # Reading a normal output from a node that lives inside a container, from
    # somewhere outside it, means reading one arbitrary iteration's value.
    container = getattr(source, "parent", None)
    if container is not None and not _is_inside(nodes, node, container):
        report.add(
            "output_escapes_loop",
            f"reads the output of {ref.node_id!r}, which runs inside the loop "
            f"{container!r} -- use the loop's collected output instead",
            node_id=node.id,
            field=name,
        )
        return False

    return True


def _check_ref_type(
    specs: dict[str, AgentSpec],
    node: Any,
    name: str,
    ref: Any,
    binding: Any,
    source: Any,
    report: ValidationReport,
    after: set[str] = frozenset(),
) -> None:
    if ref.root != "output":
        return

    source_spec = specs.get(ref.node_id)
    if source_spec is None:
        return  # control node, or an agent that did not resolve; nothing to check

    path = ref.path.split(".", 1)
    subpath = path[1] if len(path) > 1 else ""
    resolution = source_spec.output_at(subpath) if subpath else source_spec.output_at("")

    if resolution.definitely_missing:
        available = ", ".join(resolution.available[:8])
        hint = f"; it has: {available}" if available else ""
        report.add(
            "unknown_output_field",
            f"{ref.node_id!r} ({source_spec.name}) does not produce {ref.path!r}{hint}",
            node_id=node.id,
            field=name,
        )
        return

    if not resolution.ok:
        return  # unknown -- stay quiet rather than guess

    target_spec = specs.get(node.id)
    if target_spec is None:
        return

    target = target_spec.input_at(name)
    if not target.ok:
        return

    # A template that is more than a single placeholder produces a string, no
    # matter what type went into it.
    is_interpolated = isinstance(binding, str) and binding.strip() != _sole_placeholder(binding)
    source_schema = {"type": "string"} if is_interpolated else resolution.schema

    if not types_compatible(source_schema, target.schema):
        from infinity_shared.manifest import type_names

        got = ", ".join(sorted(type_names(source_schema))) or "unknown"
        want = ", ".join(sorted(type_names(target.schema))) or "unknown"
        note = " (interpolating into a string produces a string)" if is_interpolated else ""
        fits = "" if is_interpolated else _outputs_that_fit(specs, node.id, ref.node_id, target.schema, after)
        report.add(
            "type_mismatch",
            f"{name!r} wants {want} but {ref} is {got}{note}{fits}",
            node_id=node.id,
            field=name,
        )


#: How many outputs a type mismatch suggests.
FITTING_SHOWN = 5


def _outputs_that_fit(
    specs: dict[str, AgentSpec], reader: str, source: str, wanted: dict[str, Any], after: set[str]
) -> str:
    """Outputs of other steps that would fit, as a hint; "" when there are none.

    Told only "'left' wants array but submit_claim.output.elapsed_ms is
    number", a model tried the same wrong kind of field three times (16 Dec
    2026). Outputs of the type asked for come first, the step already read
    before others, then outputs that could hold anything. A step that waits
    for the reader is left out: reading it would make a loop.
    """
    from infinity_shared.manifest import type_names

    ranked: list[tuple[int, str]] = []
    for node_id in [source, *sorted(n for n in specs if n != source)]:
        spec = specs.get(node_id)
        if spec is None or node_id == reader or node_id in after:
            continue
        for out in sorted((spec.output_schema or {}).get("properties", {})):
            found = spec.output_at(out)
            if not found.ok or not types_compatible(found.schema, wanted):
                continue
            typed = bool(type_names(found.schema))
            ranked.append(((0 if typed else 2) + (0 if node_id == source else 1), f"{node_id}.output.{out}"))
    if not ranked:
        return ""
    shown = [path for _, path in sorted(ranked, key=lambda r: r[0])[:FITTING_SHOWN]]
    return "; outputs that fit: " + ", ".join(shown)


def _sole_placeholder(text: str) -> str:
    from infinity_shared.graph.mapping import TEMPLATE_REF_RE

    match = TEMPLATE_REF_RE.fullmatch(text.strip())
    return match.group(0) if match else ""


# --------------------------------------------------------------------------- #
# Conditions, loops, credentials
# --------------------------------------------------------------------------- #


def _check_conditions(
    workflow: Workflow, specs: dict[str, AgentSpec], report: ValidationReport
) -> None:
    # Every (node, top-level output field) in the graph, for a concrete example
    # in the message when a condition names a value the node never declared.
    outputs = [
        (node_id, out)
        for node_id, spec in specs.items()
        for out in sorted((spec.output_schema or {}).get("properties", {}))
    ]
    for node in workflow.nodes:
        if isinstance(node, BranchNode):
            available = set(node.inputs)
            # Its own targets run after it, so they cannot feed its conditions.
            targets = {case.target for case in node.cases} | {node.default}
            sources = [(n, f) for n, f in outputs if n != node.id and n not in targets]
            for index, case in enumerate(node.cases):
                _check_condition(
                    node, f"cases[{index}].when", case.when, available, report, sources
                )
            if node.default is None:
                report.add(
                    "branch_without_default",
                    "no default case, so nothing runs when none of the conditions match",
                    node_id=node.id,
                    severity="warning",
                )
        elif isinstance(node, WhileNode):
            sources = [(n, f) for n, f in outputs if n != node.id]
            _check_condition(node, "cond", node.cond, set(node.inputs), report, sources)


def _check_condition(
    node: Any,
    field_name: str,
    source: str,
    available: set[str],
    report: ValidationReport,
    sources: list[tuple[str, str]] | None = None,
) -> None:
    try:
        used = names_used(source)
    except ExpressionError as exc:
        report.add("bad_condition", str(exc), node_id=node.id, field=field_name)
        return

    for name in sorted(used - available):
        close = _did_you_mean(name, sorted(available))
        if close:
            hint = f"; did you mean {close}?"
        else:
            # No near match, so list what the node does have. A model correcting
            # itself needs the alternatives, not just the rejection.
            hint = f"; it declares: {', '.join(sorted(available))}" if available else                 "; this node declares no inputs at all"
            hint += _how_to_declare(name, sources or [])
        report.add(
            "unknown_condition_name",
            f"the condition uses {name!r}, which this node does not declare as an "
            f"input{hint}",
            node_id=node.id,
            field=field_name,
        )


def _how_to_declare(name: str, sources: list[tuple[str, str]]) -> str:
    """The exact entry to add to a node's inputs, for a condition's unknown name.

    "Does not declare it as an input" alone was not enough: Qwen3-8B got that
    message for a branch condition two tries running, changed nothing, and the
    session failed (13 Dec 2026). So say what to write. When an output field in
    the graph is close to the name (``status`` for ``http_status``), the example
    points at it; otherwise it shows the shape with placeholders.
    """
    import difflib

    outs = sorted({out for _, out in sources})
    close = difflib.get_close_matches(name, outs, n=1, cutoff=0.6)
    if close:
        node_id, out = next(pair for pair in sorted(sources) if pair[1] == close[0])
    else:
        node_id, out = "<node id>", "<field>"
    return (
        f'. Add "{name}": {{"from": "{node_id}", "path": "output.{out}"}} to this '
        f'node\'s "inputs", pointing at the value the condition should test'
    )


def _check_foreach_sources(
    workflow: Workflow,
    nodes: dict[str, Any],
    specs: dict[str, AgentSpec],
    report: ValidationReport,
) -> None:
    for node in workflow.nodes:
        if not isinstance(node, ForeachNode):
            continue

        if not workflow.children_of(node.id):
            report.add(
                "empty_loop",
                "this foreach has no nodes inside it, so it will do nothing",
                node_id=node.id,
                severity="warning",
            )

        source_spec = specs.get(node.over.from_)
        if source_spec is None or node.over.root != "output":
            continue

        parts = node.over.path.split(".", 1)
        resolution = source_spec.output_at(parts[1] if len(parts) > 1 else "")
        if not resolution.ok:
            continue

        from infinity_shared.manifest import type_names

        types = type_names(resolution.schema)
        if types and "array" not in types:
            report.add(
                "foreach_not_a_list",
                f"iterates over {node.over}, which is {', '.join(sorted(types))}, not a list",
                node_id=node.id,
                field="over",
            )


def _check_credentials(workflow: Workflow, report: ValidationReport) -> None:
    declared = {c.id for c in workflow.credentials}
    for node in workflow.agent_nodes():
        if node.credential_id and node.credential_id not in declared:
            report.add(
                "undeclared_credential",
                f"uses credential {node.credential_id!r}, which the workflow does not declare",
                node_id=node.id,
                field="credential_id",
            )


# --------------------------------------------------------------------------- #
# Ordering
# --------------------------------------------------------------------------- #


def _check_dependencies(
    workflow: Workflow, nodes: dict[str, Any], report: ValidationReport
) -> None:
    deps = deps_mod.dependencies(workflow)

    cycle = deps_mod.find_cycle(deps)
    if cycle:
        report.add(
            "cycle",
            "these nodes depend on each other in a loop, so none of them can start: "
            + " -> ".join(cycle),
        )
        return

    if len(workflow.nodes) > 1:
        depended_on = {dep for group in deps.values() for dep in group}
        branch_targets = {
            target
            for node in workflow.nodes
            if isinstance(node, BranchNode)
            for target in [c.target for c in node.cases] + ([node.default] if node.default else [])
        }
        for node in workflow.nodes:
            connected = deps[node.id] or node.id in depended_on or node.id in branch_targets
            if not connected:
                report.add(
                    "orphan_node",
                    "is not connected to anything -- nothing feeds it and nothing uses it",
                    node_id=node.id,
                    severity="warning",
                )


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _is_inside(nodes: dict[str, Any], node: Any, container_id: str) -> bool:
    """Walk the parent chain, tolerating a malformed graph without looping."""
    seen: set[str] = set()
    current = node
    while current is not None:
        parent_id = getattr(current, "parent", None)
        if parent_id is None or parent_id in seen:
            return False
        if parent_id == container_id:
            return True
        seen.add(parent_id)
        current = nodes.get(parent_id)
    return False


def _hint(close: str | None, label: str, names: Any) -> str:
    """The near name if there is one, otherwise every real name.

    "has no input called 'amount'" alone gave the planner's model nothing to
    correct from: Qwen3-8B wrote amount, currency, payment_method_id and
    description as inputs of payment_gateway_request, whose inputs are body,
    headers, id, object, path_values and query, and failed again (13 Dec 2026).
    """
    if close:
        return f"; did you mean {close}?"
    listed = ", ".join(sorted(names))
    return f"; {label}: {listed}" if listed else ""


def _did_you_mean(value: str, candidates: list[str]) -> str | None:
    """Nearest candidate, for error messages a model can act on directly."""
    import difflib

    matches = difflib.get_close_matches(value, candidates, n=1, cutoff=0.6)
    return repr(matches[0]) if matches else None
