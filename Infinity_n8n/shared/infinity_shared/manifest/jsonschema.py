"""Walking the JSON Schemas that agents publish.

This is what lets the validator answer "does ``n1.output.results.0.url`` actually
exist, and is it the right type for this input?" before anything runs.

The schemas come from ``pydantic.model_json_schema()``, so the walker has to cope
with what pydantic really emits rather than an idealised subset: ``$ref`` into
``$defs`` for nested models, ``anyOf`` for optional fields, ``items`` for lists,
and ``additionalProperties`` for free-form dicts.

The three-way answer matters more than it looks. A validator that treats "I can't
tell" as "missing" will reject perfectly good graphs the moment an agent declares
a ``dict[str, Any]`` output -- so unknown is its own result, and the caller stays
quiet about it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

__all__ = [
    "Resolution",
    "deref",
    "branches",
    "resolve_path",
    "type_names",
    "types_compatible",
]

Status = Literal["ok", "unknown", "missing"]


@dataclass(frozen=True)
class Resolution:
    """The outcome of walking a path into a schema.

    ``ok``      -- the path exists; ``schema`` describes it.
    ``unknown`` -- the schema is too loose to say; the caller must not complain.
    ``missing`` -- the path definitively is not there; safe to report as an error.
    """

    status: Status
    schema: dict[str, Any] | None = None
    reason: str = ""
    available: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return self.status == "ok"

    @property
    def definitely_missing(self) -> bool:
        return self.status == "missing"


def deref(schema: dict[str, Any], root: dict[str, Any]) -> dict[str, Any]:
    """Follow ``$ref`` chains into the root document's ``$defs``."""
    seen: set[str] = set()
    while isinstance(schema, dict) and "$ref" in schema:
        ref = schema["$ref"]
        if ref in seen:  # pragma: no cover - malformed schema guard
            return {}
        seen.add(ref)
        if not ref.startswith("#/"):
            return {}
        target: Any = root
        for part in ref.lstrip("#/").split("/"):
            if not isinstance(target, dict) or part not in target:
                return {}
            target = target[part]
        schema = target if isinstance(target, dict) else {}
    return schema if isinstance(schema, dict) else {}


def branches(schema: dict[str, Any], root: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten ``anyOf`` / ``oneOf`` into concrete alternatives, dropping ``null``.

    ``str | None`` becomes ``anyOf: [{type: string}, {type: null}]`` in pydantic;
    for path-walking purposes the interesting branch is the non-null one.
    """
    schema = deref(schema, root)
    for key in ("anyOf", "oneOf"):
        if key in schema:
            out: list[dict[str, Any]] = []
            for option in schema[key]:
                option = deref(option, root)
                if option.get("type") == "null":
                    continue
                out.extend(branches(option, root) or [option])
            return out
    return [schema]


def _is_open(schema: dict[str, Any]) -> bool:
    """True when the schema permits keys it does not name."""
    if not schema:
        return True
    extra = schema.get("additionalProperties")
    if extra is True or isinstance(extra, dict):
        return True
    # `Any`-typed fields carry no type at all.
    return "type" not in schema and "properties" not in schema and "$ref" not in schema


def _step(schema: dict[str, Any], root: dict[str, Any], segment: str, walked: str) -> Resolution:
    options = branches(schema, root)

    # Try every branch of a union; the first that resolves wins.
    misses: list[Resolution] = []
    for option in options:
        option = deref(option, root)

        if segment.isdigit():
            if option.get("type") == "array" or "items" in option:
                items = option.get("items")
                if isinstance(items, dict):
                    return Resolution("ok", deref(items, root))
                return Resolution("unknown", None, f"{walked!r} is a list of unspecified items")
            misses.append(
                Resolution("missing", None, f"{walked!r} indexes into something that is not a list")
            )
            continue

        props = option.get("properties")
        if isinstance(props, dict):
            if segment in props:
                return Resolution("ok", deref(props[segment], root))
            if _is_open(option):
                return Resolution("unknown", None, f"{walked!r} is not declared but may exist")
            misses.append(
                Resolution(
                    "missing",
                    None,
                    f"{walked!r} is not a field of this value",
                    tuple(sorted(props)),
                )
            )
            continue

        if _is_open(option):
            return Resolution("unknown", None, f"{walked!r} cannot be checked")

        misses.append(
            Resolution(
                "missing",
                None,
                f"{walked!r} cannot be read from a value of type "
                f"{option.get('type', 'unknown')}",
            )
        )

    if not misses:
        return Resolution("unknown", None, f"{walked!r} cannot be checked")
    return misses[0]


def resolve_path(schema: dict[str, Any], path: str, root: dict[str, Any] | None = None) -> Resolution:
    """Walk a dotted path (``a.b.0.c``) into a JSON Schema.

    ``root`` is the document that owns ``$defs``; it defaults to ``schema`` itself,
    which is what you want when passing a whole ``model_json_schema()`` result.
    """
    root = root if root is not None else schema
    current: dict[str, Any] = schema
    walked: list[str] = []

    for segment in path.split("."):
        if not segment:
            continue
        walked.append(segment)
        result = _step(current, root, segment, ".".join(walked))
        if result.status != "ok":
            return result
        current = result.schema or {}

    return Resolution("ok", current)


def type_names(schema: dict[str, Any] | None, root: dict[str, Any] | None = None) -> set[str]:
    """Every JSON type a value matching this schema could have.

    An empty set means "anything", which callers should read as unconstrained
    rather than as an impossible type.
    """
    if not schema:
        return set()
    root = root if root is not None else schema
    names: set[str] = set()
    for option in branches(schema, root):
        declared = option.get("type")
        if isinstance(declared, str):
            names.add(declared)
        elif isinstance(declared, list):
            names.update(t for t in declared if t != "null")
        elif "enum" in option:
            names.update(
                {
                    "string" if isinstance(v, str) else "number" if isinstance(v, (int, float)) else "object"
                    for v in option["enum"]
                }
            )
        elif "properties" in option:
            names.add("object")
        else:
            return set()  # at least one branch is unconstrained
    return names


def types_compatible(source: dict[str, Any] | None, target: dict[str, Any] | None) -> bool:
    """Could a value described by ``source`` be accepted where ``target`` is wanted?

    Deliberately permissive: this exists to catch obvious mistakes -- feeding a
    list into a string field -- not to police every nuance. When either side is
    unconstrained the answer is yes, because a false rejection here blocks a graph
    that would have run fine.
    """
    src = type_names(source)
    dst = type_names(target)
    if not src or not dst:
        return True
    if src & dst:
        return True
    # An integer is a perfectly good number.
    if src <= {"integer"} and "number" in dst:
        return True
    return False
