"""The binding grammar -- one parser, used by both services for opposite jobs.

The planner calls :func:`extract_refs` to find every value a node depends on, so
the validator can prove those nodes and fields exist *before* the graph is ever
shown to a user. The executor calls :func:`resolve` to turn the same binding into
an actual value at run time.

They have to agree exactly. If the planner accepted a placeholder the executor
could not evaluate, the planner would bless graphs that fail halfway through a
run -- which is the whole reason this module lives in the shared package rather
than being written twice.

Placeholders inside template strings are parsed too, which is what makes the
"both" approach worthwhile: a typo in ``{{ n1.ouput.text }}`` is caught at plan
time, not discovered as a silently empty summary an hour later.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from infinity_shared.graph.models import LiteralValue, Ref

__all__ = [
    "ID_WORDS",
    "ExtractedRef",
    "MappingError",
    "PathError",
    "UnknownNodeError",
    "TEMPLATE_REF_RE",
    "extract_refs",
    "find_key",
    "get_path",
    "has_placeholder",
    "matching_name",
    "iter_template_refs",
    "render_template",
    "resolve",
    "resolve_inputs",
    "template_syntax_errors",
]


#: ``{{ node_id.root.rest.of.path }}`` -- group 1 is the node id, group 2 the path.
TEMPLATE_REF_RE = re.compile(
    r"\{\{\s*([A-Za-z_][A-Za-z0-9_-]*)\.((?:output|item|index)(?:\.[A-Za-z0-9_-]+)*)\s*\}\}"
)

_OPEN = "{{"
_CLOSE = "}}"


class MappingError(Exception):
    """A binding could not be resolved."""


class UnknownNodeError(MappingError):
    """A binding referenced a node that is not in scope."""


class PathError(MappingError):
    """A binding referenced a path that does not exist in the value."""


@dataclass(frozen=True)
class ExtractedRef:
    """One dependency found in a binding, wherever it was written."""

    node_id: str
    path: str
    origin: str  # "ref" | "template"
    raw: str

    @property
    def root(self) -> str:
        """The scope the path starts in: ``output``, ``item`` or ``index``."""
        return self.path.split(".", 1)[0]

    def __str__(self) -> str:  # pragma: no cover - debugging aid
        return f"{self.node_id}.{self.path}"


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #


def has_placeholder(text: str) -> bool:
    return _OPEN in text


def iter_template_refs(text: str) -> Iterator[ExtractedRef]:
    """Yield every well-formed placeholder in a template string."""
    for match in TEMPLATE_REF_RE.finditer(text):
        yield ExtractedRef(
            node_id=match.group(1),
            path=match.group(2),
            origin="template",
            raw=match.group(0),
        )


def template_syntax_errors(text: str) -> list[str]:
    """Report placeholders that open but never form a valid reference.

    A malformed placeholder is worse than a wrong one: it renders literally, so
    the model silently receives ``{{ n1.text }}`` as prose. Catching it here means
    the planner can fix it before emitting.
    """
    errors: list[str] = []
    valid_spans = {m.start() for m in TEMPLATE_REF_RE.finditer(text)}

    pos = 0
    while True:
        start = text.find(_OPEN, pos)
        if start == -1:
            break
        if start in valid_spans:
            pos = start + len(_OPEN)
            continue

        end = text.find(_CLOSE, start)
        if end == -1:
            errors.append(f"unclosed placeholder starting at position {start}")
            break

        body = text[start + len(_OPEN) : end].strip()
        errors.append(
            f"placeholder {{{{ {body} }}}} is not a valid reference; expected "
            f"<node_id>.<output|item|index>[.field...]"
        )
        pos = end + len(_CLOSE)

    return errors


def extract_refs(binding: Any) -> list[ExtractedRef]:
    """Every node/path this binding depends on, from refs and templates alike."""
    if isinstance(binding, Ref):
        return [
            ExtractedRef(
                node_id=binding.from_, path=binding.path, origin="ref", raw=str(binding)
            )
        ]
    if isinstance(binding, LiteralValue):
        return []
    if isinstance(binding, str):
        return list(iter_template_refs(binding))
    return []


# --------------------------------------------------------------------------- #
# Resolution
# --------------------------------------------------------------------------- #


#: The last word of a name that makes it an identifier: invoice_id, order_ref,
#: tracking_number, patientId.
ID_WORDS = frozenset({"id", "ref", "reference", "number", "no", "num", "identifier", "uuid"})
#: How many levels further in a misplaced key is looked for.
SEARCH_DEPTH = 3


def get_path(root: Any, path: str, notes: list[str] | None = None, *, name: str = "") -> Any:
    """Walk a dotted path over plain data.

    Mappings are indexed by key, sequences by integer segment. Attribute access is
    deliberately not supported -- bindings address data, never Python objects.

    A key that is not there under exactly that name is looked for before giving
    up (``find_key``). The planner checks every name a block declares, so this
    only matters inside a reply whose contents nobody could see before the run --
    a payment gateway's answer, an ERP record -- where an id the plan called
    ``transaction_ref`` may arrive as ``transactionRef``, one level further in,
    or as the reply's own ``id``. Each such pick is described in ``notes``, when
    given, so the run can show it rather than use it silently; ``name`` (a node
    id) is put in front of the paths the note shows.
    """
    current = root
    walked: list[str] = []
    picked: list[str] = []
    for segment in path.split("."):
        current, keys, how = _step(current, segment, ".".join([*walked, segment]))
        walked.extend(keys)
        if how:
            picked.append(how)

    if picked and notes is not None:
        lead = f"{name}." if name else ""
        notes.append(
            f"{lead}{path} is not there as written; read {lead}{'.'.join(walked)} "
            f"({'; '.join(picked)})"
        )
    return current


def _step(current: Any, segment: str, here: str) -> tuple[Any, list[str], str | None]:
    """One step of a path: the value, the keys walked, and how a key was found
    when it was not there as written (None when it was)."""
    if isinstance(current, Mapping):
        if segment in current:
            return current[segment], [segment], None
        found = find_key(current, segment)
        if found is None:
            available = ", ".join(sorted(map(str, current.keys()))[:10]) or "nothing"
            raise PathError(f"{here!r} not found; available keys: {available}")
        keys, how = found
        for key in keys:
            current = current[key]
        return current, keys, how

    if isinstance(current, Sequence) and not isinstance(current, (str, bytes)):
        if not segment.isdigit():
            raise PathError(f"{here!r} indexes a list, so it must be a number")
        index = int(segment)
        if index >= len(current):
            raise PathError(f"{here!r} is out of range; the list has {len(current)} items")
        return current[index], [segment], None

    raise PathError(f"{here!r} cannot be read from a value of type {type(current).__name__}")


def find_key(mapping: Mapping[str, Any], wanted: str) -> tuple[list[str], str] | None:
    """Where a key the data lacks under exactly that name most likely is.

    Returns the keys to walk and a plain description of the pick, or None when
    nothing is clearly it. In order, and only when there is exactly one match:

    1. the same name written differently: ``transactionRef``, ``Transaction-Ref``;
    2. for an identifier (``order_ref``), the same thing under another id word
       (``order_id``, ``orderNumber``; see ``matching_name``), or a key named
       after the thing itself (``"customer": "cus_123"``, or ``"customer": {"id": ...}``);
    3. the name further inside, up to ``SEARCH_DEPTH`` levels: ``payment.transaction_ref``;
    4. for an identifier, the only identifier here -- usually the reply's ``id``.
    """
    named = matching_name(mapping, wanted)
    if named is not None:
        return [named[0]], named[1]

    is_id = _is_identifier(wanted)
    if is_id:
        found = _named_after(mapping, "".join(_words(wanted)[:-1]))
        if found is not None:
            return found

    deeper = _search(mapping, _squash(wanted), SEARCH_DEPTH)
    if len(deeper) == 1:
        return deeper[0], "found further inside"

    if is_id:
        ids = [key for key in mapping if isinstance(key, str) and _is_identifier(key)]
        if len(ids) == 1:
            return ids, "the only identifier here"
    return None


def matching_name(names: Iterable[Any], wanted: str) -> tuple[str, str] | None:
    """The one name among ``names`` that is ``wanted`` written another way.

    ``transactionRef`` for ``transaction_ref``; for an identifier, the same
    thing under another id word: ``order_id`` or ``orderNumber`` for
    ``order_ref``. Returns the name and a plain description, or None when
    there is no single match. The planner uses this on a block's listed
    outputs, the executor on a real reply, so both read names the same way.
    """
    keys = [name for name in names if isinstance(name, str)]
    target = _squash(wanted)
    same = [key for key in keys if _squash(key) == target]
    if len(same) == 1:
        return same[0], "the same name, written differently"
    thing = "".join(_words(wanted)[:-1]) if _is_identifier(wanted) else ""
    if thing:
        others = [
            key for key in keys if _is_identifier(key) and "".join(_words(key)[:-1]) == thing
        ]
        if len(others) == 1:
            return others[0], "the same thing under another id name"
    return None


def _named_after(mapping: Mapping[str, Any], thing: str) -> tuple[list[str], str] | None:
    """For ``customer_id``: ``"customer": "cus_1"`` or ``"customer": {"id": "cus_1"}``."""
    if not thing:
        return None
    named = [key for key in mapping if isinstance(key, str) and _squash(key) == thing]
    if len(named) != 1:
        return None
    value = mapping[named[0]]
    if isinstance(value, (str, int)) and not isinstance(value, bool):
        return [named[0]], "the value named after it"
    if isinstance(value, Mapping):
        ids = [key for key in value if isinstance(key, str) and _is_identifier(key)]
        if len(ids) == 1:
            return [named[0], ids[0]], "the identifier of the value named after it"
    return None


def _search(value: Mapping[str, Any], target: str, depth: int) -> list[list[str]]:
    """Key paths below ``value`` whose last key is ``target``, written any way."""
    found: list[list[str]] = []
    if depth <= 0:
        return found
    for key, inner in value.items():
        if not isinstance(inner, Mapping):
            continue
        found.extend([key, k] for k in inner if isinstance(k, str) and _squash(k) == target)
        found.extend([key, *rest] for rest in _search(inner, target, depth - 1))
    return found


def _squash(name: str) -> str:
    """A name with case and separators taken out: ``transactionRef`` -> ``transactionref``."""
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _words(name: str) -> list[str]:
    """``transactionRef``, ``transaction_ref`` and ``transaction-ref`` -> transaction, ref."""
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name)
    return [word for word in re.split(r"[^A-Za-z0-9]+", spaced.lower()) if word]


def _is_identifier(name: str) -> bool:
    words = _words(name)
    return bool(words) and words[-1] in ID_WORDS


def _lookup(
    node_id: str, path: str, scope: Mapping[str, Any], notes: list[str] | None = None
) -> Any:
    if node_id not in scope:
        known = ", ".join(sorted(scope.keys())[:10]) or "nothing"
        raise UnknownNodeError(
            f"reference to {node_id!r} but that node has no value in scope; known: {known}"
        )
    try:
        return get_path(scope[node_id], path, notes, name=node_id)
    except PathError as exc:
        raise PathError(f"{node_id}.{path}: {exc}") from exc


def _stringify(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    return json.dumps(value, ensure_ascii=False, default=str)


def render_template(
    text: str, scope: Mapping[str, Any], notes: list[str] | None = None
) -> Any:
    """Render a template string.

    If the whole string is exactly one placeholder, the referenced value is
    returned with its type intact -- so ``"{{ n1.output.count }}"`` yields the
    integer 5, not the string "5". Anything else is string interpolation.
    """
    stripped = text.strip()
    whole = TEMPLATE_REF_RE.fullmatch(stripped)
    if whole is not None:
        return _lookup(whole.group(1), whole.group(2), scope, notes)

    def replace(match: re.Match[str]) -> str:
        return _stringify(_lookup(match.group(1), match.group(2), scope, notes))

    return TEMPLATE_REF_RE.sub(replace, text)


def resolve(binding: Any, scope: Mapping[str, Any], notes: list[str] | None = None) -> Any:
    """Turn a binding into a concrete value.

    ``scope`` maps node id to that node's visible values, e.g.
    ``{"n1": {"output": {...}}, "n2": {"item": {...}, "index": 3}}``. ``notes``,
    when given, collects a line for each value found under another name.
    """
    if isinstance(binding, Ref):
        return _lookup(binding.from_, binding.path, scope, notes)
    if isinstance(binding, LiteralValue):
        return binding.value
    if isinstance(binding, str):
        return render_template(binding, scope, notes) if has_placeholder(binding) else binding
    return binding


def resolve_inputs(
    inputs: Mapping[str, Any], scope: Mapping[str, Any], notes: list[str] | None = None
) -> dict[str, Any]:
    """Resolve a node's whole input map, naming the field in any error or note."""
    resolved: dict[str, Any] = {}
    for name, binding in inputs.items():
        picks: list[str] = []
        try:
            resolved[name] = resolve(binding, scope, picks)
        except MappingError as exc:
            raise type(exc)(f"input {name!r}: {exc}") from exc
        if notes is not None:
            notes.extend(f"input {name!r}: {pick}" for pick in picks)
    return resolved
