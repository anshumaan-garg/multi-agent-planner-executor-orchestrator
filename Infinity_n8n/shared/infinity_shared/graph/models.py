"""Workflow graph model -- the format the planner emits and the executor runs.

A node input gets its value from one of three binding shapes::

    {"from": "n1", "path": "output.text"}      Ref       -- checkable at plan time
    {"value": {"a": 1}}                        Literal   -- an explicit constant
    "Summarize this: {{ n1.output.text }}"     Template  -- refs inline in a string

A bare scalar (str / int / float / bool) is shorthand for a literal. Bare strings
are treated as templates, so a string containing no placeholder is simply a
constant. Non-scalars (lists, objects) must use the explicit ``{"value": ...}``
form so they cannot be confused with a Ref.

Control flow is expressed as node types rather than a side-channel structure, so a
graph renderer can draw it directly: ``foreach`` and ``while`` are containers, and
the nodes that run inside them carry ``parent`` pointing at the container.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal, Union

from pydantic import (
    BaseModel,
    ConfigDict,
    Discriminator,
    Field,
    StringConstraints,
    Tag,
    model_validator,
)

GRAPH_VERSION = "1.0"

#: Node ids deliberately exclude "." so that a template placeholder is
#: unambiguous to parse -- the first dotted segment is always the node id.
NODE_ID_PATTERN = r"^[A-Za-z_][A-Za-z0-9_-]{0,63}$"

#: A binding path is rooted at one of three scopes: a node's ``output``, or --
#: inside a foreach -- the current ``item`` and its ``index``.
PATH_PATTERN = r"^(output|item|index)(\.[A-Za-z0-9_-]+)*$"

ON_ERROR_PATTERN = r"^(fail|continue|route:[A-Za-z_][A-Za-z0-9_-]{0,63})$"

NodeId = Annotated[str, StringConstraints(pattern=NODE_ID_PATTERN)]
BindingPath = Annotated[str, StringConstraints(pattern=PATH_PATTERN)]
OnError = Annotated[str, StringConstraints(pattern=ON_ERROR_PATTERN)]


# --------------------------------------------------------------------------- #
# Input bindings
# --------------------------------------------------------------------------- #


class Ref(BaseModel):
    """Point at a value another node produced.

    This is the form the validator can fully check before anything runs: that the
    node exists, that it runs earlier, that the path exists in its declared output
    schema, and that the type fits the target input.
    """

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    from_: NodeId = Field(alias="from", description="Id of the node that produced the value")
    path: BindingPath = Field(description="Dotted path rooted at output / item / index")

    @property
    def node_id(self) -> str:
        return self.from_

    @property
    def root(self) -> str:
        """The scope the path starts in: ``output``, ``item`` or ``index``.

        Mirrors ``ExtractedRef.root`` so callers can treat the two the same way.
        """
        return self.path.split(".", 1)[0]

    def __str__(self) -> str:  # pragma: no cover - debugging aid
        return f"{self.from_}.{self.path}"


class LiteralValue(BaseModel):
    """An explicit constant.

    Needed for non-scalar constants (lists, objects) and for strings that must be
    passed through verbatim rather than rendered as a template.
    """

    model_config = ConfigDict(extra="forbid")

    value: Any = Field(description="The constant, used exactly as given")


InputBinding = Union[Ref, LiteralValue, bool, int, float, str]


# --------------------------------------------------------------------------- #
# Node building blocks
# --------------------------------------------------------------------------- #


class Retry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max: int = Field(0, ge=0, le=10, description="Extra attempts after the first failure")
    backoff_s: float = Field(1.0, ge=0, le=60, description="Base delay, doubled per attempt")


class Position(BaseModel):
    """Canvas coordinates. Advisory only -- the UI may re-layout automatically."""

    model_config = ConfigDict(extra="forbid")

    x: float = 0.0
    y: float = 0.0


class _NodeBase(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    id: NodeId
    label: str | None = Field(None, description="Human-readable caption for the canvas")
    parent: NodeId | None = Field(
        None, description="Container (foreach/while) this node runs inside, if any"
    )
    position: Position | None = None


class AgentNode(_NodeBase):
    """A block backed by an agent implemented in the executor."""

    kind: Literal["agent"] = "agent"
    agent: str = Field(min_length=1, description="Agent name as it appears in the manifest")
    agent_version: str | None = Field(None, description="Pin a specific agent version")
    config: dict[str, Any] = Field(default_factory=dict)
    inputs: dict[str, InputBinding] = Field(default_factory=dict)
    credential_id: str | None = Field(
        None, description="Id of a declared credential. Secrets are never inlined here."
    )
    retry: Retry = Field(default_factory=Retry)
    timeout_s: float | None = Field(None, gt=0, le=3600)
    on_error: OnError = Field("fail", description="fail | continue | route:<node_id>")


class _ControlBase(_NodeBase):
    kind: Literal["control"] = "control"


class BranchCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    when: str = Field(min_length=1, description="Restricted expression over the node's inputs")
    target: NodeId


class BranchNode(_ControlBase):
    """Route to exactly one downstream path. Untaken paths report as skipped."""

    control: Literal["branch"] = "branch"
    inputs: dict[str, InputBinding] = Field(
        default_factory=dict, description="Names the `when` expressions may reference"
    )
    cases: list[BranchCase] = Field(min_length=1)
    default: NodeId | None = Field(None, description="Taken when no case matches")


class ForeachNode(_ControlBase):
    """Fan the container's children out once per item, then collect the results."""

    control: Literal["foreach"] = "foreach"
    over: Ref = Field(description="Must resolve to a list")
    collect_as: str = Field(
        "results",
        pattern=r"^[A-Za-z_][A-Za-z0-9_]{0,63}$",
        description="Key the collected results appear under in this node's output",
    )
    max_concurrency: int = Field(4, ge=1, le=64)
    max_items: int = Field(100, ge=1, le=10_000, description="Hard cap; extra items are dropped")


class WhileNode(_ControlBase):
    """Re-run the container's children until the condition is false."""

    control: Literal["while"] = "while"
    inputs: dict[str, InputBinding] = Field(default_factory=dict)
    cond: str = Field(min_length=1, description="Restricted expression over the node's inputs")
    max_iterations: int = Field(
        ...,
        ge=1,
        le=1000,
        description="Required. A graph must never be able to loop unbounded.",
    )


#: The field each node type requires and no other type allows, in the order they
#: are tried. See ``_node_tag``.
_TAG_BY_FIELD = (
    ("agent", "agent"),
    ("cases", "control:branch"),
    ("over", "control:foreach"),
    ("cond", "control:while"),
    ("max_iterations", "control:while"),
)


def _node_tag(value: Any) -> str:
    """Two-level discriminator: ``kind`` first, then ``control`` for control nodes.

    Both have defaults, so the JSON schema lets a writer leave them out, and an AI
    writing under that schema did (LM Studio, Qwen3-8B, 13 Dec 2026): a branch
    with only ``id``, ``cases`` and ``default`` was read as an agent node, and
    failed with "agent: Field required". So a node that names neither is told by
    the field only its type requires: ``agent``, ``cases``, ``over``, or ``cond``
    and ``max_iterations``. ``control`` without ``kind`` is enough on its own.
    """
    if not isinstance(value, dict):
        kind = getattr(value, "kind", "agent")
        return "agent" if kind == "agent" else f"control:{getattr(value, 'control', None)}"
    kind = value.get("kind")
    if kind == "agent":
        return "agent"
    control = value.get("control")
    if control is not None:
        return f"control:{control}"
    for field, tag in _TAG_BY_FIELD:
        if field in value and (kind is None or tag != "agent"):
            return tag
    return "agent" if kind is None else "control:None"


Node = Annotated[
    Union[
        Annotated[AgentNode, Tag("agent")],
        Annotated[BranchNode, Tag("control:branch")],
        Annotated[ForeachNode, Tag("control:foreach")],
        Annotated[WhileNode, Tag("control:while")],
    ],
    Discriminator(_node_tag),
]

CONTAINER_CONTROLS = frozenset({"foreach", "while"})


# --------------------------------------------------------------------------- #
# Graph
# --------------------------------------------------------------------------- #


class Edge(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    source: NodeId
    target: NodeId
    kind: Literal["data", "case", "default", "loop"] = "data"
    case: int | None = Field(None, ge=0, description="Index into the branch's cases")


class CredentialDecl(BaseModel):
    """Declares that a credential is needed. The value itself lives in the executor."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    type: Literal["api_key", "bearer", "basic", "oauth2", "custom"] = "api_key"
    label: str | None = None


class WorkflowMeta(BaseModel):
    model_config = ConfigDict(extra="allow")

    layout: str = "elk-layered"
    created_by: str | None = None
    assumptions: list[str] = Field(default_factory=list)
    open_questions: list[str] = Field(default_factory=list)
    imagined: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "Blocks the planner found no real agent for: node id -> what the block "
            "should do. They are drawn so the gap is visible, and none of them can "
            "run until a real agent exists or the step is replaced."
        ),
    )


class Workflow(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: Literal["1.0"] = GRAPH_VERSION
    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    description: str | None = None
    nodes: list[Node] = Field(min_length=1)
    edges: list[Edge] = Field(default_factory=list)
    credentials: list[CredentialDecl] = Field(default_factory=list)
    meta: WorkflowMeta = Field(default_factory=WorkflowMeta)

    # -- lookups ------------------------------------------------------------ #

    def node_map(self) -> dict[str, Any]:
        return {n.id: n for n in self.nodes}

    def get(self, node_id: str) -> Any | None:
        return self.node_map().get(node_id)

    def children_of(self, container_id: str) -> list[Any]:
        return [n for n in self.nodes if n.parent == container_id]

    def containers(self) -> list[Any]:
        return [
            n for n in self.nodes if n.kind == "control" and n.control in CONTAINER_CONTROLS
        ]

    def agent_nodes(self) -> list[AgentNode]:
        return [n for n in self.nodes if isinstance(n, AgentNode)]

    # -- structural checks that need no manifest ---------------------------- #

    @model_validator(mode="after")
    def _check_structure(self) -> Workflow:
        by_id: dict[str, Any] = {}
        for node in self.nodes:
            if node.id in by_id:
                raise ValueError(f"duplicate node id: {node.id!r}")
            by_id[node.id] = node

        for node in self.nodes:
            if node.parent is not None:
                if node.parent == node.id:
                    raise ValueError(f"node {node.id!r} is its own parent")
                parent = by_id.get(node.parent)
                if parent is None:
                    raise ValueError(
                        f"node {node.id!r} has parent {node.parent!r}, which does not exist"
                    )
                if not (parent.kind == "control" and parent.control in CONTAINER_CONTROLS):
                    raise ValueError(
                        f"node {node.id!r} has parent {node.parent!r}, which is not a "
                        f"foreach or while container"
                    )

        for edge in self.edges:
            for end in ("source", "target"):
                ref = getattr(edge, end)
                if ref not in by_id:
                    raise ValueError(
                        f"edge {edge.id!r} has {end} {ref!r}, which is not a node in this graph"
                    )

        for node in self.nodes:
            if isinstance(node, BranchNode):
                for i, case in enumerate(node.cases):
                    if case.target not in by_id:
                        raise ValueError(
                            f"branch {node.id!r} case {i} targets {case.target!r}, "
                            f"which does not exist"
                        )
                if node.default is not None and node.default not in by_id:
                    raise ValueError(
                        f"branch {node.id!r} default targets {node.default!r}, "
                        f"which does not exist"
                    )
            elif isinstance(node, AgentNode) and node.on_error.startswith("route:"):
                target = node.on_error.split(":", 1)[1]
                if target not in by_id:
                    raise ValueError(
                        f"node {node.id!r} routes errors to {target!r}, which does not exist"
                    )

        return self


def dump(model: BaseModel) -> dict[str, Any]:
    """Serialise using JSON field names, so ``from_`` comes back out as ``from``."""
    return model.model_dump(mode="json", by_alias=True, exclude_none=True)
