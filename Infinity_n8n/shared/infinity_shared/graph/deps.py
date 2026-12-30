"""What each node waits for.

Used by the validator to detect cycles and by the scheduler to decide what can
start. Deliberately one implementation: if the two disagreed, the validator would
approve an ordering the scheduler then deadlocks on.

Dependencies come from data, not only from drawn edges. A node that reads another
node's output waits for it whether or not anyone drew an arrow -- which also
means a graph with no edges at all still executes in the right order, and the
edges are free to be a purely visual concern.
"""

from __future__ import annotations

from typing import Any

from infinity_shared.graph.mapping import extract_refs
from infinity_shared.graph.models import BranchNode, ForeachNode, Workflow

__all__ = ["dependencies", "find_cycle", "scope_of", "restrict"]


def dependencies(workflow: Workflow) -> dict[str, set[str]]:
    """Every node mapped to the nodes that must finish first."""
    deps: dict[str, set[str]] = {node.id: set() for node in workflow.nodes}

    for node in workflow.nodes:
        for binding in (getattr(node, "inputs", {}) or {}).values():
            for ref in extract_refs(binding):
                if ref.node_id in deps and ref.node_id != node.id:
                    deps[node.id].add(ref.node_id)

        if isinstance(node, ForeachNode):
            for ref in extract_refs(node.over):
                if ref.node_id in deps and ref.node_id != node.id:
                    deps[node.id].add(ref.node_id)

        # A node inside a loop cannot start before the loop that contains it.
        if node.parent:
            deps[node.id].add(node.parent)

        # Every path a branch could take waits for the branch itself. Without
        # this the targets have no data dependency on the branch, so they start
        # alongside it and the untaken one has already finished by the time the
        # branch decides to skip it.
        if isinstance(node, BranchNode):
            for target in [case.target for case in node.cases] + (
                [node.default] if node.default else []
            ):
                if target in deps and target != node.id:
                    deps[target].add(node.id)

    for edge in workflow.edges:
        # Data edges order the graph; case and default edges are the same branch
        # relationship expressed visually, and are already covered above. Adding
        # them again is harmless and keeps a hand-written graph honest.
        if edge.source != edge.target and edge.source in deps and edge.target in deps:
            if edge.kind in ("data", "case", "default"):
                deps[edge.target].add(edge.source)

    return deps


def scope_of(workflow: Workflow, container_id: str | None) -> list[Any]:
    """The nodes that run directly inside a container, or at the top level."""
    return [node for node in workflow.nodes if node.parent == container_id]


def restrict(
    deps: dict[str, set[str]], node_ids: set[str]
) -> dict[str, set[str]]:
    """Narrow a dependency map to one scope.

    Dependencies pointing outside the scope are dropped rather than being an
    error: a loop body's nodes depend on the loop itself, and by the time the
    body runs the loop has already produced the value they need.
    """
    return {node_id: deps.get(node_id, set()) & node_ids for node_id in node_ids}


def find_cycle(deps: dict[str, set[str]]) -> list[str] | None:
    """A cycle in the dependency graph, as a readable path, or None."""
    WHITE, GREY, BLACK = 0, 1, 2
    colour = dict.fromkeys(deps, WHITE)
    stack: list[str] = []

    def visit(node: str) -> list[str] | None:
        colour[node] = GREY
        stack.append(node)
        for dep in sorted(deps[node]):
            if colour.get(dep) == GREY:
                return stack[stack.index(dep) :] + [dep]
            if colour.get(dep) == WHITE:
                found = visit(dep)
                if found:
                    return found
        stack.pop()
        colour[node] = BLACK
        return None

    for node in sorted(deps):
        if colour[node] == WHITE:
            found = visit(node)
            if found:
                return found
    return None


def branch_targets(workflow: Workflow) -> set[str]:
    """Nodes reachable only because a branch chose them."""
    targets: set[str] = set()
    for node in workflow.nodes:
        if isinstance(node, BranchNode):
            targets.update(case.target for case in node.cases)
            if node.default:
                targets.add(node.default)
    return targets
