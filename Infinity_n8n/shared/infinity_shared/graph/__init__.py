"""The workflow graph: its model, its binding grammar, and its checks.

This package's ``__init__`` deliberately only exports the *model* layer. The
validator, dependency graph and expression evaluator are imported from their own
modules::

    from infinity_shared.graph.validator import validate
    from infinity_shared.graph.deps import dependencies
    from infinity_shared.graph.expressions import is_true

That is not stylistic. The validator needs the agent manifest, and the manifest
needs the graph model -- so re-exporting the validator here would make importing
a Workflow pull in a cycle. Keeping the entry point at the model layer is what
lets the dependency run one way: models, then manifest, then validation.
"""

from infinity_shared.graph.issues import ValidationIssue
from infinity_shared.graph.models import (
    GRAPH_VERSION,
    AgentNode,
    BranchCase,
    BranchNode,
    CredentialDecl,
    Edge,
    ForeachNode,
    InputBinding,
    LiteralValue,
    Node,
    Position,
    Ref,
    Retry,
    WhileNode,
    Workflow,
    WorkflowMeta,
    dump,
)

__all__ = [
    "GRAPH_VERSION",
    "AgentNode",
    "BranchCase",
    "BranchNode",
    "CredentialDecl",
    "Edge",
    "ForeachNode",
    "InputBinding",
    "LiteralValue",
    "Node",
    "Position",
    "Ref",
    "Retry",
    "ValidationIssue",
    "WhileNode",
    "Workflow",
    "WorkflowMeta",
    "dump",
]
