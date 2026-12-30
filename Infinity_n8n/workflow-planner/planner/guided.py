"""The guided design step: the model answers small questions, the code builds the graph.

Writing a whole workflow as JSON in one answer asks an 8B model to recall exact
block names out of forty, the exact inputs of each, and which step feeds which,
all at once. Given a plain-language goal, Qwen3-8B got part of that wrong every
time (13 Dec 2026): blocks that do not exist, inputs a block does not have, links
to steps that are not there.

So the work is split into four short answers, each under a template that only
allows real choices:

1. **Steps.** The plan as a list: an id, a short title, what the step does in
   plain words, and whether it is an action, a decision or a "for each" loop.
2. **Blocks.** For each action the code shortlists the real blocks that match its
   words (``planner.matching``), and the model picks one or "none". The template
   lists only those names, so a made-up name cannot be written.
3. **Wiring.** Each step's inputs. The template allows only the chosen block's
   real input names, and a value read from another step can only name a real
   step and one of that step's real outputs.

The code then puts the graph together and checks it. A step with no real block
becomes an *imagined* block: drawn and marked (``meta.imagined``), and refused
by the executor until someone builds it or swaps it for a real one.

4. **Order.** Given the rules of the business areas the workflow works in, the
   model numbers the blocks in the order they should run, and the code makes
   the run and the drawing follow that order (``apply_order``). This is the only
   step that decides the order; the list order before it only says which step
   may read which.

Everything here is plain functions over plain data, so it is tested without a
model; ``planner.session`` does the asking.
"""

from __future__ import annotations

import difflib
import re
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Any

from infinity_shared.graph.deps import branch_targets, dependencies, find_cycle
from infinity_shared.graph.issues import ValidationIssue
from infinity_shared.graph.mapping import TEMPLATE_REF_RE, extract_refs, find_key, matching_name
from infinity_shared.graph.models import (
    NODE_ID_PATTERN,
    AgentNode,
    BranchNode,
    Edge,
    ForeachNode,
    LiteralValue,
    Ref,
    Workflow,
)
from infinity_shared.manifest import AgentManifest, AgentSpec, type_names, types_compatible

__all__ = [
    "NONE",
    "Ordered",
    "Step",
    "apply_order",
    "assemble",
    "break_loops",
    "choice_schema",
    "fix_output_paths",
    "imagined_name",
    "imagined_specs",
    "kept_blocks",
    "loop_over_lists",
    "drop_mistyped_inputs",
    "order_lines",
    "order_schema",
    "order_text",
    "plan_order",
    "read_choices",
    "read_order",
    "read_steps",
    "steps_of",
    "steps_schema",
    "settle_missing_targets",
    "supply_missing_sources",
    "wiring_schema",
]

#: The answer for "no block on the list does this step".
NONE = "none"

STEP_TYPES = ("action", "decision", "for_each")
MAX_STEPS = 20
TITLE_LENGTH = 40
STEP_ID_PATTERN = r"^[a-z][a-z0-9_]{0,30}$"
#: Where a foreach puts what each round produced (``ForeachNode.collect_as``).
COLLECTED = "results"


@dataclass(frozen=True)
class Step:
    id: str
    title: str
    does: str
    type: str = "action"
    #: The for_each this step repeats inside, if any.
    inside: str | None = None

    @property
    def words(self) -> str:
        """What the block search matches on."""
        return f"{self.title}. {self.does}"


# --------------------------------------------------------------------------- #
# 1. Steps
# --------------------------------------------------------------------------- #


def steps_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "steps": {
                "type": "array",
                "minItems": 1,
                "maxItems": MAX_STEPS,
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string", "pattern": STEP_ID_PATTERN},
                        "title": {"type": "string"},
                        "does": {"type": "string"},
                        "type": {"enum": list(STEP_TYPES)},
                        "inside": {"type": "string"},
                    },
                    "required": ["id", "title", "does", "type", "inside"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["name", "steps"],
        "additionalProperties": False,
    }


def read_steps(raw: Any) -> tuple[str, list[Step]]:
    """The model's step list, made safe to build from.

    Ids are cleaned and made unique, unknown types become actions, and
    ``inside`` is kept only when it names a for_each step without going round in
    a circle. An unusable answer gives no steps.
    """
    if not isinstance(raw, dict):
        return "Workflow", []
    name = _words(raw.get("name")) or "Workflow"
    items = raw.get("steps") if isinstance(raw.get("steps"), list) else []

    steps: list[Step] = []
    seen: set[str] = set()
    for index, item in enumerate(items[:MAX_STEPS], start=1):
        if isinstance(item, dict):
            step = _read_step(item, index, seen)
            seen.add(step.id)
            steps.append(step)
    return name, _settle_loops(steps)


def _words(value: Any) -> str:
    return " ".join(str(value or "").split())


def _read_step(item: dict[str, Any], index: int, taken: set[str]) -> Step:
    step_id = base = _clean_id(item.get("id"), index)
    n = 2
    while step_id in taken:
        step_id, n = f"{base[:27]}_{n}", n + 1
    does = _words(item.get("does"))
    title = _words(item.get("title")) or does or step_id
    return Step(
        id=step_id,
        title=_shorten(title, TITLE_LENGTH),
        does=does or title,
        type=item.get("type") if item.get("type") in STEP_TYPES else "action",
        inside=str(item.get("inside") or "").strip() or None,
    )


def _settle_loops(steps: list[Step]) -> list[Step]:
    """Keep ``inside`` only where it names a for_each and goes round no circle."""
    loops = {step.id for step in steps if step.type == "for_each"}
    parents = {s.id: s.inside for s in steps if s.inside in loops and s.inside != s.id}

    def circular(step_id: str) -> bool:
        seen, at = {step_id}, parents.get(step_id)
        while at is not None:
            if at in seen:
                return True
            seen.add(at)
            at = parents.get(at)
        return False

    return [
        replace(step, inside=None if circular(step.id) else parents.get(step.id))
        for step in steps
    ]


def _clean_id(value: Any, index: int) -> str:
    text = re.sub(r"[^a-z0-9_]+", "_", str(value or "").lower()).strip("_")
    if not text or not text[0].isalpha():
        text = f"step{index}_{text}".rstrip("_") if text else f"step{index}"
    return text[:31]


def _shorten(text: str, length: int) -> str:
    return text if len(text) <= length else text[: length - 1].rstrip() + "…"


def steps_of(workflow: Workflow, does: Mapping[str, str]) -> list[Step]:
    """The steps a workflow's blocks stand for, in its order: where a revise starts.

    ``does`` gives what each block does, by id: the step's own words where the
    workflow was designed step by step, else what the block is for. Only the
    step types the guided design knows are listed; the caller checks there is
    no ``while`` first.
    """
    steps: list[Step] = []
    for node in workflow.nodes:
        if isinstance(node, BranchNode):
            kind = "decision"
        elif isinstance(node, ForeachNode):
            kind = "for_each"
        else:
            kind = "action"
        title = _shorten(_words(node.label) or node.id, TITLE_LENGTH)
        steps.append(
            Step(id=node.id, title=title, does=_words(does.get(node.id)) or title, type=kind, inside=node.parent)
        )
    return steps


def kept_blocks(
    before: list[Step], after: list[Step], workflow: Workflow, find: Callable[[str], AgentSpec | None]
) -> dict[str, AgentSpec | None]:
    """Step id -> its block, for each action a revise left as it was.

    A step is left as it was when it keeps its id, its type and its words. Its
    block is then kept too, an imagined one included, rather than picked again:
    a second pick can land on a different block for a step nobody asked to
    change. ``find`` looks a block up by name; a step whose block is not there
    any more is picked again.
    """
    was = {step.id: step for step in before}
    nodes = {node.id: node for node in workflow.agent_nodes()}
    kept: dict[str, AgentSpec | None] = {}
    for step in after:
        old, node = was.get(step.id), nodes.get(step.id)
        if old is None or node is None or step.type != "action" or old.type != "action":
            continue
        if _words(old.does).lower() != _words(step.does).lower():
            continue
        if node.id in workflow.meta.imagined:
            kept[step.id] = None
        elif (spec := find(node.agent)) is not None:
            kept[step.id] = spec
    return kept


# --------------------------------------------------------------------------- #
# 2. Blocks
# --------------------------------------------------------------------------- #


def choice_schema(options: dict[str, list[str]]) -> dict[str, Any]:
    """One answer per step, and only a name from that step's own list (or none)."""
    return {
        "type": "object",
        "properties": {
            step_id: {"enum": [*names, NONE]} for step_id, names in options.items()
        },
        "required": list(options),
        "additionalProperties": False,
    }


def read_choices(raw: Any, options: dict[str, list[str]]) -> dict[str, str | None]:
    """Step id -> the block picked, or None for an imagined block.

    "none" is taken at its word. A missing or unlisted answer -- the server
    ignored the template, or the reply did not parse -- falls back to the step's
    best match rather than to an imagined block: the list is ranked, and its top
    entry is right far more often than not.
    """
    answers = raw if isinstance(raw, dict) else {}
    chosen: dict[str, str | None] = {}
    for step_id, names in options.items():
        answer = answers.get(step_id)
        if answer == NONE:
            chosen[step_id] = None
        elif answer in names:
            chosen[step_id] = answer
        else:
            chosen[step_id] = names[0] if names else None
    return chosen


# --------------------------------------------------------------------------- #
# 3. Wiring
# --------------------------------------------------------------------------- #

_ANY_PATH = r"(\.[A-Za-z0-9_]+)*"


def wiring_schema(steps: list[Step], blocks: dict[str, AgentSpec | None]) -> dict[str, Any]:
    """Each step's inputs, allowing only real names wherever names are known.

    Values run down the list: a step reads only from steps listed before it,
    and a decision leads only to steps listed after it. The steps come in the
    plan's order, so this is what the plan means anyway, and it makes a loop
    of steps waiting for each other impossible to write. Before this, a run on
    16 Dec 2026 failed every try on "fetch_invoices -> process_invoices ->
    fetch_invoices": the first step read its input from the second.

    An input is offered only the outputs whose type fits it, by the same rule
    the check uses (``types_compatible``): another run that day failed every
    try on "'left' wants array but submit_claim.output.elapsed_ms is number".
    A for_each's list comes only from outputs that can be lists.

    A block that cannot work without a config option (``llm_extract`` needs
    ``fields``) must be given it: the first run left ``fields`` out three times.
    """
    wiring = _Wiring(steps, blocks)
    properties: dict[str, Any] = {}
    for index, step in enumerate(steps):
        earlier = [s.id for s in steps[:index] if s.type != "decision"]
        later = [s.id for s in steps[index + 1 :]]
        properties[step.id] = _wiring_for(
            step, earlier, later, blocks.get(step.id),
            lambda wanted, step=step, earlier=earlier: wiring.given(step.id, earlier, wanted),
            lambda wanted, earlier=earlier: wiring.refs(earlier, wanted),
        )

    schema: dict[str, Any] = {
        "type": "object",
        "properties": properties,
        "required": [step.id for step in steps],
        "additionalProperties": False,
    }
    if wiring.defs:
        schema["$defs"] = wiring.defs
    return schema


#: What a for_each goes over.
_A_LIST: dict[str, Any] = {"type": "array"}


class _Wiring:
    """The template's shared parts ($defs), each written once and named.

    ``from_<step>`` is a value read from that step, and ``given_<step>`` any
    value that step may be given, when no type is asked for. A version that
    keeps only what fits one type is named with a number after a hyphen
    (``from_submit_claim-2``), which no step id can contain.
    """

    def __init__(self, steps: list[Step], blocks: dict[str, AgentSpec | None]) -> None:
        self._steps = {step.id: step for step in steps}
        self._blocks = blocks
        self.defs: dict[str, Any] = {}
        self._named: dict[tuple[Any, ...], str] = {}

    def _name(self, key: tuple[Any, ...], base: str, typed: bool) -> tuple[str, bool]:
        """The def's name, and whether it is new."""
        if key in self._named:
            return self._named[key], False
        name = base
        if typed or base in self.defs:
            count = 2
            while f"{base}-{count}" in self.defs:
                count += 1
            name = f"{base}-{count}"
        self._named[key] = name
        return name, True

    def ref(self, source_id: str, wanted: dict[str, Any] | None) -> str | None:
        """The def for a value read from ``source_id`` that fits ``wanted``; None if none fits."""
        pattern = _path_pattern(self._steps[source_id], self._blocks.get(source_id), wanted)
        if pattern is None:
            return None
        untyped = pattern == _path_pattern(self._steps[source_id], self._blocks.get(source_id), None)
        name, new = self._name(("from", source_id, pattern), _from(source_id), typed=not untyped)
        if new:
            self.defs[name] = _ref_object(source_id, pattern)
        return name

    def refs(self, earlier: list[str], wanted: dict[str, Any] | None) -> list[dict[str, str]]:
        found = (self.ref(source_id, wanted) for source_id in earlier)
        return [{"$ref": f"#/$defs/{name}"} for name in found if name]

    def given(self, step_id: str, earlier: list[str], wanted: dict[str, Any] | None) -> dict[str, str]:
        """Any value ``step_id`` may be given where ``wanted`` is asked for."""
        refs = self.refs(earlier, wanted)
        constants = _constants_for(wanted)
        key = ("given", step_id, *(r["$ref"] for r in refs), *(str(c) for c in constants))
        name, new = self._name(key, _given(step_id), typed=wanted is not None)
        if new:
            self.defs[name] = {"anyOf": [*refs, *constants]}
        return {"$ref": f"#/$defs/{name}"}


def _from(step_id: str) -> str:
    """The $defs name of "a value read from this step"."""
    return f"from_{step_id}"


def _given(step_id: str) -> str:
    """The $defs name of "any value this step may be given"."""
    return f"given_{step_id}"


#: The fixed values any input may be given.
_CONSTANTS: list[dict[str, Any]] = [
    {
        "type": "object",
        "properties": {"value": {}},
        "required": ["value"],
        "additionalProperties": False,
    },
    {"type": "string"},
    {"type": "number"},
    {"type": "boolean"},
]


def _constants_for(wanted: dict[str, Any] | None) -> list[dict[str, Any]]:
    """The fixed values offered where ``wanted`` is asked for.

    Bare text is offered only to an input that takes text, and so on: on
    29 Dec 2026 a model wrote "... {{ convert_currency.output.original_currency }}"
    into ``erp_query``'s ``headers`` and ``path_values`` (objects) on every
    try, and text with a value in it is still text. The ``{"value": ...}``
    form stays open to every input, for an object or list written out in full.
    """
    names = type_names(wanted) if wanted is not None else set()
    if not names:
        return _CONSTANTS
    keep = [_CONSTANTS[0]]
    if "string" in names:
        keep.append(_CONSTANTS[1])
    if names & {"number", "integer"}:
        keep.append(_CONSTANTS[2])
    if "boolean" in names:
        keep.append(_CONSTANTS[3])
    return keep

#: For a for_each listed first: its list can only come from outside the
#: workflow, which ``supply_missing_sources`` turns into an imagined block.
_OUTSIDE_REF: dict[str, Any] = {
    "type": "object",
    "properties": {
        "from": {"type": "string", "pattern": STEP_ID_PATTERN},
        "path": {"type": "string", "pattern": rf"^output{_ANY_PATH}$"},
    },
    "required": ["from", "path"],
    "additionalProperties": False,
}


def _ref_object(step_id: str, pattern: str) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "from": {"enum": [step_id]},
            "path": {"type": "string", "pattern": pattern},
        },
        "required": ["from", "path"],
        "additionalProperties": False,
    }


def _path_pattern(step: Step, spec: AgentSpec | None, wanted: dict[str, Any] | None) -> str | None:
    """The paths a value read from ``step`` may take, as a pattern; None if none fits.

    With ``wanted`` (the schema of the input being filled), only outputs of a
    fitting type, and paths further into outputs that hold fields or items:
    what is inside those is only known at run time, so the check lets them
    through too. Without it, any real output.
    """
    if step.type == "for_each":
        if wanted is not None and not types_compatible(_A_LIST, wanted):
            return rf"^(item|index){_ANY_PATH}$"
        return rf"^((item|index){_ANY_PATH}|output(\.{COLLECTED}{_ANY_PATH})?)$"
    fields = sorted((spec.output_schema or {}).get("properties", {})) if spec else []
    if not fields:
        return rf"^output{_ANY_PATH}$"
    if wanted is None:
        names = "|".join(re.escape(field) for field in fields)
        return rf"^output(\.({names}){_ANY_PATH})?$"

    fit = [f for f in fields if _fits(spec.output_at(f), wanted)]
    deeper = [f for f in fields if _opens(spec.output_at(f))]
    choices = []
    if types_compatible(spec.output_schema, wanted):
        choices.append("output")
    if fit:
        choices.append(rf"output\.({'|'.join(re.escape(f) for f in fit)})")
    if deeper:
        choices.append(rf"output\.({'|'.join(re.escape(f) for f in deeper)})(\.[A-Za-z0-9_]+)+")
    return f"^({'|'.join(choices)})$" if choices else None


def _fits(found: Any, wanted: dict[str, Any]) -> bool:
    return not found.ok or types_compatible(found.schema, wanted)


def _opens(found: Any) -> bool:
    """Whether a path can go further into an output: it holds fields or items."""
    if not found.ok:
        return True
    kinds = type_names(found.schema)
    return not kinds or bool(kinds & {"object", "array"})


def _wiring_for(
    step: Step,
    earlier: list[str],
    later: list[str],
    spec: AgentSpec | None,
    bind: Callable[[dict[str, Any] | None], dict[str, str]],
    refs: Callable[[dict[str, Any] | None], list[dict[str, str]]],
) -> dict[str, Any]:
    """What one step may be given: ``earlier`` steps it may read, ``later`` ones it may lead to.

    ``bind(wanted)`` is any value that fits ``wanted``; ``refs(wanted)`` only
    the values read from earlier steps that fit it.
    """
    def free_inputs() -> dict[str, Any]:
        return {"type": "object", "additionalProperties": bind(None)}

    optional: set[str] = set()

    if step.type == "decision":
        properties: dict[str, Any] = {
            "inputs": free_inputs(),
            "cases": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "object",
                    "properties": {
                        "when": {"type": "string"},
                        # With no step after it, no path can lead anywhere;
                        # ``assemble`` drops a path back to the decision itself.
                        "target": {"enum": later or [step.id]},
                    },
                    "required": ["when", "target"],
                    "additionalProperties": False,
                },
            },
            "default": {"enum": [*later, NONE]},
        }
    elif step.type == "for_each":
        lists = refs(_A_LIST) or [_OUTSIDE_REF]
        properties = {"over": lists[0] if len(lists) == 1 else {"anyOf": lists}}
    elif spec is None:
        properties = {"inputs": free_inputs()}
    else:
        properties = {"inputs": _inputs_of(spec, bind)}
        config = _config_of(spec)
        if config is not None:
            properties["config"] = config
            if not config["required"]:
                optional.add("config")

    return {
        "type": "object",
        "properties": properties,
        "required": [name for name in properties if name not in optional],
        "additionalProperties": False,
    }


def _inputs_of(spec: AgentSpec, bind: Callable[[dict[str, Any] | None], dict[str, str]]) -> dict[str, Any]:
    names = sorted((spec.input_schema or {}).get("properties", {}))
    if not names:
        return {"type": "object", "additionalProperties": bind(None)}

    def wanted(name: str) -> dict[str, Any] | None:
        found = spec.input_at(name)
        return found.schema if found.ok else None

    return {
        "type": "object",
        "properties": {name: bind(wanted(name)) for name in names},
        "required": sorted(spec.required_inputs() & set(names)),
        "additionalProperties": False,
    }


def _config_of(spec: AgentSpec) -> dict[str, Any] | None:
    """The block's config options, each in the shape the block reads it in."""
    options = (spec.config_schema or {}).get("properties", {})
    if not options:
        return None
    return {
        "type": "object",
        "properties": {name: _shape(options[name]) for name in sorted(options)},
        "required": sorted(spec.required_config() & set(options)),
        "additionalProperties": False,
    }


_SIMPLE_TYPES = ("string", "number", "integer", "boolean")


def _shape(schema: Any) -> dict[str, Any]:
    """A value's shape, in the few schema words every grammar engine reads.

    Enough that ``fields`` comes back as an object of descriptions and
    ``labels`` as a list of words. Anything more involved (references,
    choices between shapes) is left open rather than risk a server refusing
    the whole template, as LM Studio did over ``oneOf`` (13 Dec 2026).
    """
    if not isinstance(schema, dict):
        return {}
    enum = schema.get("enum")
    if isinstance(enum, list) and enum and all(isinstance(v, (str, int, float, bool)) for v in enum):
        return {"enum": list(enum)}
    kind = schema.get("type")
    if kind in _SIMPLE_TYPES:
        return {"type": kind}
    if kind == "array":
        shape: dict[str, Any] = {"type": "array"}
        items = _shape(schema.get("items"))
        if items:
            shape["items"] = items
        least = schema.get("minItems")
        if isinstance(least, int) and not isinstance(least, bool) and least > 0:
            shape["minItems"] = least
        return shape
    if kind == "object":
        shape = {"type": "object"}
        extra = _shape(schema.get("additionalProperties"))
        if extra:
            shape["additionalProperties"] = extra
        return shape
    return {}


# --------------------------------------------------------------------------- #
# Putting it together
# --------------------------------------------------------------------------- #


def imagined_name(step_id: str, real_names: set[str]) -> str:
    """The block name an imagined step gets: its id, unless a real block has it."""
    return step_id if step_id not in real_names else f"{step_id}_new"


def assemble(
    name: str,
    steps: list[Step],
    blocks: dict[str, AgentSpec | None],
    wiring: Any,
    *,
    real_names: set[str],
) -> dict[str, Any]:
    """The workflow in the shared JSON format, imagined blocks marked in ``meta``.

    Built as plain JSON rather than models so that anything still wrong is
    reported by the same parse and validator as every other workflow, and goes
    back to the model as a correction.
    """
    answers = _mapping(wiring)
    ids = {step.id for step in steps}
    nodes: list[dict[str, Any]] = []
    imagined: dict[str, str] = {}

    for step in steps:
        got = _mapping(answers.get(step.id))
        node: dict[str, Any] = {"id": step.id, "label": step.title}
        if step.inside:
            node["parent"] = step.inside

        if step.type == "decision":
            node.update(_decision(step, got, ids))
        elif step.type == "for_each":
            node.update(kind="control", control="foreach", over=got.get("over"))
        else:
            spec = blocks.get(step.id)
            if spec is None:
                imagined[step.id] = step.does
            node.update(_action(step, spec, got, real_names))
        nodes.append(node)

    return {
        "version": "1.0",
        "id": f"wf_{uuid.uuid4().hex[:8]}",
        "name": name,
        "nodes": nodes,
        "edges": [],
        "meta": {"created_by": "planner (guided)", "imagined": imagined},
    }


def _decision(step: Step, got: dict[str, Any], ids: set[str]) -> dict[str, Any]:
    """A branch, keeping only the paths that lead to a real step other than itself."""
    def leads_on(target: Any) -> bool:
        return target in ids and target != step.id

    node: dict[str, Any] = {
        "kind": "control",
        "control": "branch",
        "inputs": _mapping(got.get("inputs")),
        "cases": [
            {"when": str(case["when"]), "target": case["target"]}
            for case in got.get("cases") or []
            if isinstance(case, dict) and _words(case.get("when")) and leads_on(case.get("target"))
        ],
    }
    if leads_on(got.get("default")):
        node["default"] = got["default"]
    return node


def _action(
    step: Step, spec: AgentSpec | None, got: dict[str, Any], real_names: set[str]
) -> dict[str, Any]:
    """An agent node: the chosen block, or an imagined one named after the step."""
    node: dict[str, Any] = {
        "kind": "agent",
        "agent": spec.name if spec else imagined_name(step.id, real_names),
        "inputs": _mapping(got.get("inputs")),
    }
    config = _mapping(got.get("config"))
    if spec is not None and config:
        node["config"] = config
    return node


def _mapping(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def imagined_specs(agents: dict[str, str]) -> list[AgentSpec]:
    """Stand-ins for imagined blocks, so the rest of the graph can be checked.

    They declare no inputs or outputs, which the validator reads as "anything":
    the steps around an imagined block are still checked against real blocks,
    and nothing is claimed about a block nobody has built.
    """
    return [
        AgentSpec(
            name=agent,
            description=f"Imagined block, not built yet: {does or agent}",
            tags=["imagined"],
        )
        for agent, does in agents.items()
        # A name no agent could have (a model writing meta by hand) stays unknown
        # and is reported as such, rather than crashing the check.
        if _AGENT_NAME.fullmatch(agent)
    ]


_AGENT_NAME = re.compile(r"[a-z][a-z0-9_.]{0,63}")


# --------------------------------------------------------------------------- #
# 4. Order
# --------------------------------------------------------------------------- #

#: How far after a block one that must follow it is put, when it was given an
#: earlier place: right behind it, ahead of the next whole place.
_JUST_AFTER = Fraction(1, 100)
#: The id of a line that only orders two blocks: "<before>_then_<after>".
THEN = "_then_"


def order_schema(workflow: Workflow) -> dict[str, Any]:
    """A place in the run for every block: 1 runs first, a shared number side by side."""
    places = list(range(1, len(workflow.nodes) + 1))
    return {
        "type": "object",
        "properties": {node.id: {"enum": places} for node in workflow.nodes},
        "required": [node.id for node in workflow.nodes],
        "additionalProperties": False,
    }


def order_lines(workflow: Workflow, does: Mapping[str, str]) -> list[str]:
    """Each block as the order step is shown it: what it does, and what it already waits for."""
    deciders = _deciders(workflow)
    return [_order_line(workflow, node, does, deciders.get(node.id, [])) for node in workflow.nodes]


def _deciders(workflow: Workflow) -> dict[str, list[str]]:
    """Block id -> the decisions that lead to it."""
    found: dict[str, list[str]] = {}
    for node in workflow.nodes:
        if isinstance(node, BranchNode):
            for target in dict.fromkeys(_paths_of(node)):
                found.setdefault(target, []).append(node.id)
    return found


def _paths_of(branch: BranchNode) -> list[str]:
    return [case.target for case in branch.cases] + ([branch.default] if branch.default else [])


def _order_line(workflow: Workflow, node: Any, does: Mapping[str, str], deciders: list[str]) -> str:
    what = _words(does.get(node.id)) or _words(node.label) or node.id
    parts = [f'- {node.id} "{node.label or node.id}": {what}']
    if isinstance(node, BranchNode):
        parts.append(f"a decision; it leads to {', '.join(dict.fromkeys(_paths_of(node))) or 'nothing'}")
    elif isinstance(node, ForeachNode):
        inside = [n.id for n in workflow.nodes if n.parent == node.id]
        parts.append(f"repeats for each item: {', '.join(inside) or 'nothing yet'}")
    elif isinstance(node, AgentNode):
        imagined = " (imagined, not built yet)" if node.id in workflow.meta.imagined else ""
        parts.append(f"block: {node.agent}{imagined}")
    sources = sorted({ref.node_id for b in _bindings_of(node) for ref in extract_refs(b)} - {node.id})
    if sources:
        parts.append(f"uses values from: {', '.join(sources)}")
    if deciders:
        parts.append(f"runs only when {', '.join(deciders)} leads to it")
    if node.parent:
        parts.append(f"repeats inside: {node.parent}")
    return "\n  ".join(parts)


def read_order(raw: Any, workflow: Workflow) -> dict[str, Fraction] | None:
    """Block id -> its place in the run, from the answer; None if it gives no place at all.

    A block the answer leaves out keeps its place in the list: just after the
    block listed before it.
    """
    answers = raw if isinstance(raw, dict) else {}
    given = {node.id: _place(answers.get(node.id)) for node in workflow.nodes}
    if all(place is None for place in given.values()):
        return None
    places: dict[str, Fraction] = {}
    last = Fraction(0)
    for node in workflow.nodes:
        place = given[node.id]
        places[node.id] = last = place if place is not None else last + _JUST_AFTER
    return places


def _place(value: Any) -> Fraction | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, str) and value.strip().isdigit():
        value = int(value.strip())
    if isinstance(value, (int, float)) and value > 0:
        return Fraction(value).limit_denominator(1000)
    return None


def plan_order(workflow: Workflow) -> dict[str, Fraction]:
    """Every block in its own place, in the order the plan listed them."""
    return {node.id: Fraction(index) for index, node in enumerate(workflow.nodes, start=1)}


@dataclass(frozen=True)
class Ordered:
    workflow: Workflow
    #: Block id -> its place, after everything it waits for. Blocks inside a
    #: loop are placed among themselves.
    places: dict[str, Fraction]
    #: (before, after) for each line added only to keep the order.
    added: list[tuple[str, str]]


def apply_order(workflow: Workflow, places: Mapping[str, Fraction]) -> Ordered:
    """Make the run, and the drawing, follow ``places`` as far as the graph allows.

    A block runs as soon as what it waits for is done, and the canvas lays it
    out by the same lines. An order kept only in a list was not an order at
    all: blocks with no value passing between them ran at once and were drawn
    side by side, so a flow could look scrambled even when the plan was right.
    So:

    * a block that reads another, or that a decision leads to, stays after it
      whatever place it was given: it goes just after that block;
    * blocks sharing a place run side by side, and every other block waits for
      the blocks in the place before its own, by a line ``<a>_then_<b>``;
    * except a block on one path of a decision, when the block after it would
      run on the other path too: waiting for a skipped block skips the waiting
      one (``executor.engine.scheduler``). The line comes from the nearest
      earlier place that is safe instead;
    * no such line starts at a decision: the lines out of a decision are its
      paths, and one more would read as a path. It starts before the decision;
    * blocks inside a loop are ordered among themselves the same way;
    * the list of blocks is sorted into the order, which the canvas follows.

    No line is drawn that another way through the graph already implies.
    """
    deps = dependencies(workflow)
    waits = {node_id: set(found) for node_id, found in deps.items()}
    below = _all_waited_for(deps)
    paths = branch_targets(workflow)
    # The decision paths that must be taken for a block to run.
    needs = {node_id: ({node_id} | below[node_id]) & paths for node_id in deps}
    position = {node.id: index for index, node in enumerate(workflow.nodes)}

    scopes: dict[str | None, list[str]] = {}
    for node in workflow.nodes:
        scopes.setdefault(node.parent, []).append(node.id)

    # A block may follow these, but not by a line of its own (see above).
    no_line_from = needs.keys() & {node.id for node in workflow.nodes if isinstance(node, BranchNode)}
    placed: dict[str, Fraction] = {}
    added: list[tuple[str, str]] = []
    for members in scopes.values():
        placed.update(_place_scope(members, deps, places, position))
        added += _link_scope(members, placed, needs, waits, position, no_line_from)

    by_id = workflow.node_map()

    def sort_key(node: Any) -> tuple[tuple[Fraction, int], ...]:
        chain = []
        while node is not None:
            chain.append((placed[node.id], position[node.id]))
            node = by_id.get(node.parent) if node.parent else None
        return tuple(reversed(chain))

    update = {"nodes": sorted(workflow.nodes, key=sort_key), "edges": _then_edges(workflow, added)}
    return Ordered(workflow.model_copy(update=update), placed, added)


def _place_scope(
    members: list[str],
    deps: Mapping[str, set[str]],
    places: Mapping[str, Fraction],
    position: Mapping[str, int],
) -> dict[str, Fraction]:
    """Each block's place among ``members``, just after anything it waits for that came later."""
    inside = set(members)
    local = {member: deps[member] & inside for member in members}

    def given(member: str) -> Fraction:
        return Fraction(places[member]) if member in places else Fraction(position[member] + 1)

    placed: dict[str, Fraction] = {}
    for member in _dependency_order(members, local, given, position):
        placed[member] = max([given(member), *(placed[dep] + _JUST_AFTER for dep in local[member])])
    return placed


def _link_scope(
    members: list[str],
    placed: Mapping[str, Fraction],
    needs: Mapping[str, set[str]],
    waits: dict[str, set[str]],
    position: Mapping[str, int],
    no_line_from: set[str],
) -> list[tuple[str, str]]:
    """The lines that make each block wait for the place before its own; ``waits`` gains them."""
    levels = sorted({placed[member] for member in members})
    added: list[tuple[str, str]] = []
    for member in sorted(members, key=lambda m: (placed[m], position[m])):
        for level in reversed(levels[: levels.index(placed[member])]):
            # Waiting for a block that may be skipped when this one is not would skip this one.
            safe = [
                o for o in members
                if placed[o] == level and needs[o] <= needs[member] and o not in no_line_from
            ]
            if not safe:
                continue
            for other in sorted(safe, key=position.__getitem__):
                if not _reaches(waits, member, other) and not _reaches(waits, other, member):
                    waits[member].add(other)
                    added.append((other, member))
            break
    return added


def _then_edges(workflow: Workflow, added: list[tuple[str, str]]) -> list[Edge]:
    edges = list(workflow.edges)
    taken = {edge.id for edge in edges}
    for before, after in added:
        edge_id, count = f"{before}{THEN}{after}", 2
        while edge_id in taken:
            edge_id, count = f"{before}{THEN}{after}_{count}", count + 1
        taken.add(edge_id)
        edges.append(Edge(id=edge_id, source=before, target=after, kind="data"))
    return edges


def order_text(ordered: Ordered) -> str:
    """The order in one line: "a + b -> c -> loop (d -> e) -> f"."""
    by_parent: dict[str | None, list[str]] = {}
    for node in ordered.workflow.nodes:
        by_parent.setdefault(node.parent, []).append(node.id)

    def line(parent: str | None) -> str:
        levels: dict[Fraction, list[str]] = {}
        for node_id in by_parent.get(parent, []):
            inner = f" ({line(node_id)})" if node_id in by_parent else ""
            levels.setdefault(ordered.places[node_id], []).append(node_id + inner)
        return " -> ".join(" + ".join(ids) for _, ids in sorted(levels.items()))

    return line(None)


def _all_waited_for(deps: Mapping[str, set[str]]) -> dict[str, set[str]]:
    """Every block each block waits for, directly or through others."""
    found: dict[str, set[str]] = {}

    def visit(node_id: str, seen: frozenset[str]) -> set[str]:
        if node_id not in found:
            result: set[str] = set()
            for dep in deps.get(node_id, ()):
                if dep not in seen:  # a loop cannot pass the check; never recurse forever
                    result |= {dep} | visit(dep, seen | {dep})
            found[node_id] = result
        return found[node_id]

    for node_id in deps:
        visit(node_id, frozenset({node_id}))
    return found


def _dependency_order(
    members: list[str],
    local: Mapping[str, set[str]],
    given: Callable[[str], Fraction],
    position: Mapping[str, int],
) -> list[str]:
    """``members`` with every block after what it waits for; otherwise by place, then list."""
    waiting = {member: set(local[member]) for member in members}
    done: list[str] = []
    while waiting:
        ready = [m for m, deps in waiting.items() if not deps] or list(waiting)  # a loop: take the rest as listed
        member = min(ready, key=lambda m: (given(m), position[m]))
        done.append(member)
        del waiting[member]
        for deps in waiting.values():
            deps.discard(member)
    return done


def _reaches(waits: Mapping[str, set[str]], start: str, goal: str) -> bool:
    """Whether ``start`` waits for ``goal``, directly or through other blocks."""
    seen, stack = {start}, [start]
    while stack:
        for dep in waits.get(stack.pop(), ()):
            if dep == goal:
                return True
            if dep not in seen:
                seen.add(dep)
                stack.append(dep)
    return False


# --------------------------------------------------------------------------- #
# Values read from steps that do not exist
# --------------------------------------------------------------------------- #

#: How alike a missing step id and a real one must be to count as a typo.
TYPO_CUTOFF = 0.85
#: How many fields an added source lists in its description.
FIELDS_SHOWN = 6
_NODE_ID = re.compile(NODE_ID_PATTERN)


def supply_missing_sources(
    workflow: Workflow, real_names: set[str]
) -> tuple[Workflow, list[ValidationIssue]]:
    """Give every value a step to come from, instead of failing the graph.

    A goal often needs data from outside the workflow: what a person types in,
    a bank feed, the day's exchange rate. The workflow format has no place for
    that -- a value is fixed, or another step's output -- so a model reads it
    from a step that does not exist (``user_input``, ``payment_details``) and
    the check fails. Telling the model does not help, because no answer it can
    give is right: Qwen3-8B failed three tries on exactly this (13 Dec 2026).

    So the code settles each missing name, in this order:

    * it is the block of exactly one step ("fx_convert", for the step "convert"
      that uses it): the value is read from that step;
    * it is a near-miss of a step id ("convrt" for "convert"): read from that
      step;
    * otherwise an imagined block of that name is added, supplying the fields
      read from it. Like any imagined block it is drawn and marked, and cannot
      run until a real source replaces it.

    A name read only as a loop's ``item`` or ``index`` gets no added block: only
    a loop gives those, so the check's own message is the useful one. Returns
    the workflow and a warning for each value that now comes from another step.
    """
    missing = _missing_reads(workflow)
    if not missing:
        return workflow, []

    rename: dict[str, str] = {}
    issues: list[ValidationIssue] = []
    sources: dict[str, set[str]] = {}
    for name, fields in missing.items():
        meant, why = _step_meant(workflow, name)
        if meant is not None:
            rename[name] = meant
            issues.append(_read_instead(name, meant, why))
        elif fields is not None and _NODE_ID.fullmatch(name):
            sources[name] = fields

    nodes = [_renamed(node, rename) for node in workflow.nodes] if rename else list(workflow.nodes)
    imagined = dict(workflow.meta.imagined)
    added: list[AgentNode] = []
    for name, fields in sources.items():
        agent = imagined_name(_agent_name(name), real_names)
        added.append(AgentNode(id=name, label=_label(name), agent=agent))
        imagined[name] = _supplies(fields)

    meta = workflow.meta.model_copy(update={"imagined": imagined})
    return workflow.model_copy(update={"nodes": [*added, *nodes], "meta": meta}), issues


def _missing_reads(workflow: Workflow) -> dict[str, set[str] | None]:
    """Each missing step name -> the output fields read from it.

    None when any read of it was not an output (a loop's item or index).
    """
    ids = {node.id for node in workflow.nodes}
    missing: dict[str, set[str] | None] = {}
    refs = [ref for node in workflow.nodes for b in _bindings_of(node) for ref in extract_refs(b)]
    for ref in refs:
        if ref.node_id in ids:
            continue
        fields = missing.setdefault(ref.node_id, set())
        if ref.root != "output" or fields is None:
            missing[ref.node_id] = None
        elif "." in ref.path:
            fields.add(ref.path.split(".")[1])
    return missing


def _step_meant(workflow: Workflow, name: str) -> tuple[str | None, str]:
    """The step a missing name stands for, if it clearly stands for one, and why."""
    owners = [node.id for node in workflow.agent_nodes() if node.agent == name]
    if len(owners) == 1:
        return owners[0], f"the step that uses the block {name!r}"
    ids = sorted(node.id for node in workflow.nodes)
    close = difflib.get_close_matches(name, ids, n=1, cutoff=TYPO_CUTOFF)
    if close:
        return close[0], "the nearest step id"
    return None, ""


#: Names a model gives a decision path that means "go nowhere", not a step.
_NOWHERE = {"", "none", "null", "end", "stop", "done", "finish", "nothing"}


def settle_missing_targets(raw: Any, real_names: set[str]) -> list[ValidationIssue]:
    """Paths, loops and error routes that name a step the workflow does not have.

    Any of these fails the whole graph before it can be checked properly, so
    they are settled first, on the raw answer:

    * a decision path to a missing step gets an imagined block of that name --
      the plan meant a step there and none was written. A path to "none" or
      "end" is dropped instead;
    * a block inside a loop that does not exist moves out of it;
    * an error route to a missing step goes back to stopping the run.

    The guided design never writes these (its templates and ``assemble`` allow
    only real steps); a workflow written in one go can. Changes ``raw`` in place
    and returns a warning for each change.
    """
    if not isinstance(raw, dict) or not isinstance(raw.get("nodes"), list):
        return []
    nodes = [node for node in raw["nodes"] if isinstance(node, dict)]
    ids = {node["id"] for node in nodes if isinstance(node.get("id"), str)}
    issues: list[ValidationIssue] = []
    added: dict[str, str] = {}

    def settle(target: Any, branch: str) -> bool:
        """Whether the path can stay: it leads to a step, or to a new imagined one."""
        if not isinstance(target, str) or target in ids:
            return True
        if target.strip().lower() in _NOWHERE or not _NODE_ID.fullmatch(target):
            issues.append(_warning(f"removed a path of {branch!r} to {target!r}: there is no such step", branch))
            return False
        ids.add(target)
        added[target] = (
            f"Run when {branch!r} takes this path: the plan leads here, but no step was written for it"
        )
        raw["nodes"].append(
            {"id": target, "kind": "agent", "agent": imagined_name(_agent_name(target), real_names),
             "label": _label(target), "inputs": {}}
        )
        return True

    for node in nodes:
        node_id = str(node.get("id"))
        if isinstance(node.get("cases"), list):
            node["cases"] = [
                case for case in node["cases"]
                if not isinstance(case, dict) or settle(case.get("target"), node_id)
            ]
        if "default" in node and node["default"] is not None and not settle(node["default"], node_id):
            node.pop("default")

        parent = node.get("parent")
        if isinstance(parent, str) and parent not in ids:
            node.pop("parent")
            issues.append(_warning(f"moved out of the loop {parent!r}, which does not exist", node_id))

        on_error = node.get("on_error")
        if isinstance(on_error, str) and on_error.startswith("route:") and on_error[6:] not in ids:
            node["on_error"] = "fail"
            issues.append(
                _warning(f"errors were routed to {on_error[6:]!r}, which does not exist; a failure now stops the run", node_id)
            )

    if added:
        meta = raw.setdefault("meta", {})
        if isinstance(meta, dict):
            imagined = meta.setdefault("imagined", {})
            if isinstance(imagined, dict):
                imagined.update(added)
    return issues


def _warning(message: str, node_id: str | None = None) -> ValidationIssue:
    return ValidationIssue(code="graph_repaired", message=message, node_id=node_id, severity="warning")


def _bindings_of(node: Any) -> list[Any]:
    bindings = list((getattr(node, "inputs", None) or {}).values())
    if isinstance(node, ForeachNode):
        bindings.append(node.over)
    return bindings


def _renamed(node: Any, rename: dict[str, str]) -> Any:
    return _rewritten(node, lambda node_id, path: (rename.get(node_id, node_id), path))


#: Rewrites where one value is read from: (step id, path) -> (step id, path).
Change = Callable[[str, str], tuple[str, str]]


def _rewritten(node: Any, change: Change) -> Any:
    """The node with ``change`` applied to every value it reads."""
    update: dict[str, Any] = {}
    inputs = getattr(node, "inputs", None)
    if inputs:
        update["inputs"] = {name: _rewrite(binding, change) for name, binding in inputs.items()}
    if isinstance(node, ForeachNode):
        update["over"] = _rewrite(node.over, change)
    return node.model_copy(update=update) if update else node


def _rewrite(binding: Any, change: Change) -> Any:
    """One binding with ``change`` applied, in a ref and in text placeholders alike."""
    if isinstance(binding, Ref):
        node_id, path = change(binding.from_, binding.path)
        if (node_id, path) == (binding.from_, binding.path):
            return binding
        return binding.model_copy(update={"from_": node_id, "path": path})
    if isinstance(binding, str):
        def swap(match: re.Match[str]) -> str:
            node_id, path = change(match.group(1), match.group(2))
            text = match.string
            return (
                text[match.start(0) : match.start(1)] + node_id
                + text[match.end(1) : match.start(2)] + path
                + text[match.end(2) : match.end(0)]
            )

        return TEMPLATE_REF_RE.sub(swap, binding)
    return binding


# --------------------------------------------------------------------------- #
# Steps that wait for each other
# --------------------------------------------------------------------------- #

#: Enough rounds to cut every link a graph could have; each round cuts one.
_MAX_CUTS = 1000


def break_loops(workflow: Workflow) -> tuple[Workflow, list[ValidationIssue]]:
    """Cut a link that makes steps wait for each other, where it goes against the plan.

    Steps run when the values they read are ready, so a step that reads a
    later step which in turn waits for it can never start, and the check
    refuses the whole graph. The guided template stops a step reading a later
    step by reference, but text can still name one (``"{{ later.output.x }}"``),
    a server may ignore the template, and a workflow written in one go has no
    template for this at all.

    The steps are listed in the order the plan runs them, so in a loop the link
    that points back up the list is the mistake. It is cut, the rest kept:

    * an input that reads a step listed at or after its own is removed (the
      check then asks for it, if it was needed);
    * a decision path back to a step listed before the decision is removed;
    * a line drawn back up the list is removed.

    A loop with no such link (a for_each whose list comes from a step inside
    it) is left for the check to report. Returns the workflow and a warning for
    each cut.
    """
    order = {node.id: index for index, node in enumerate(workflow.nodes)}
    issues: list[ValidationIssue] = []
    for _ in range(_MAX_CUTS):
        cycle = find_cycle(dependencies(workflow))
        if cycle is None:
            break
        for reader, source in zip(cycle, cycle[1:]):
            if order.get(source, -1) < order.get(reader, -1):
                continue  # runs the plan's way
            cut = _cut(workflow, reader, source, cycle)
            if cut is not None:
                workflow, issue = cut
                issues.append(issue)
                break
        else:
            break  # nothing in this loop can be cut: the check reports it
    return workflow, issues


def _cut(
    workflow: Workflow, reader: str, source: str, cycle: list[str]
) -> tuple[Workflow, ValidationIssue] | None:
    """``reader`` no longer waits for ``source``, if that link can be cut."""
    by_id = {node.id: node for node in workflow.nodes}
    node, upstream = by_id.get(reader), by_id.get(source)
    # Told from the step being changed: "a -> b" reads "a waits for b".
    body = cycle[:-1]
    start = body.index(reader) if reader in body else 0
    loop = " -> ".join([*body[start:], *body[:start], body[start]])
    nodes = list(workflow.nodes)

    inputs = getattr(node, "inputs", None) or {}
    dropped = sorted(
        name for name, binding in inputs.items()
        if any(ref.node_id == source for ref in extract_refs(binding))
    )
    paths = 0
    if isinstance(upstream, BranchNode):
        kept = [case for case in upstream.cases if case.target != reader]
        default = None if upstream.default == reader else upstream.default
        paths = len(upstream.cases) - len(kept) + (upstream.default != default)
        if paths and not kept:
            paths = 0  # its only paths: a decision with nowhere to go is no fix
    edges = [e for e in workflow.edges if e.source == source and e.target == reader]
    if not (dropped or paths or edges):
        return None

    if dropped:
        trimmed = {name: b for name, b in inputs.items() if name not in dropped}
        nodes[_position(nodes, reader)] = node.model_copy(update={"inputs": trimmed})
        names = ", ".join(repr(name) for name in dropped)
        # Shown on the block itself, so it leads with what changed and does not
        # repeat the block's name.
        message = (
            f"removed input {names}: it read {source!r}, a later step, so the steps "
            f"waited for each other ({loop}). Give it a fixed value or one from an "
            f"earlier step"
        )
        where = reader
    elif paths:
        nodes[_position(nodes, source)] = upstream.model_copy(update={"cases": kept, "default": default})
        message = (
            f"removed the path back to {reader!r}, an earlier step: the decision "
            f"led back to it, so the steps waited for each other ({loop})"
        )
        where = source
    else:
        message = f"the line from {source!r} back to {reader!r} made a loop ({loop}); removed it"
        where = reader

    renumber = _case_numbers(upstream, reader) if paths else {}
    lines = []
    for edge in workflow.edges:
        if edge.source == source and edge.target == reader:
            continue
        if edge.source == source and edge.case is not None and renumber:
            edge = edge.model_copy(update={"case": renumber.get(edge.case)})
        lines.append(edge)
    issue = ValidationIssue(code="loop_cut", message=message, node_id=where, severity="warning")
    return workflow.model_copy(update={"nodes": nodes, "edges": lines}), issue


def _position(nodes: list[Any], node_id: str) -> int:
    return next(index for index, node in enumerate(nodes) if node.id == node_id)


def _case_numbers(branch: Any, removed: str) -> dict[int, int | None]:
    """Old case number -> new, once the cases leading to ``removed`` are gone."""
    numbers: dict[int, int | None] = {}
    new = 0
    for old, case in enumerate(branch.cases):
        if case.target == removed:
            numbers[old] = None
        else:
            numbers[old], new = new, new + 1
    return numbers


# --------------------------------------------------------------------------- #
# Outputs a block does not have
# --------------------------------------------------------------------------- #

#: How alike a wrong output name and a real one must be to count as a slip.
FIELD_CUTOFF = 0.7
#: Bundle outputs by name, for a block list made before blocks carried the
#: bundle mark (``infinity_shared.manifest.BUNDLE``). A list with any mark at
#: all uses the marks alone.
OLD_BUNDLE_NAMES = ("data", "json_body", "body", "result")


def fix_output_paths(
    workflow: Workflow, manifest: AgentManifest
) -> tuple[Workflow, list[ValidationIssue]]:
    """Read a value a block does not list from where it really is, when that is clear.

    A model names the value it expects -- ``confirm_payment.output.transaction_ref``
    -- but ``payment_gateway_request`` gives the gateway's whole reply as
    ``output.data``, and the reference is somewhere inside it. A real run failed
    on exactly this (14 Dec 2026). So, for an output the block definitely does
    not have:

    * the same output written another way ("transactionRef"), or the same
      thing under another id word ("order_id" for "order_ref"), is read as
      that output -- the executor reads a real reply by the same rule;
    * a near-miss of a real output ("amount_usd" for "amount") is read as that
      output;
    * otherwise, if the block has one bundle output -- one that holds a whole
      reply or record whose fields it does not list, marked ``BUNDLE`` where the
      block is written -- the value is read from inside it:
      ``output.data.transaction_ref``. This works the same for any block in
      any domain, and for any name: ids, references, amounts. A bundle that
      passes on a value the plan writes out in full (a ``set_value``) is not
      guessed at: the value is looked up in what was written.

    Each change is a warning on the block that reads the value, since the
    last kind is a guess at a name inside a reply nobody has seen yet. When the
    run gets the real reply and the name is not there as written, the executor
    looks for it (another spelling, another id word, further inside) and logs
    what it picked; if nothing is clearly it, the run stops at that block and
    says which value is missing. Anything else is left for the check to report.
    """
    specs = {node.id: manifest.get(node.agent) for node in workflow.agent_nodes()}
    marked = any(spec.bundles() for spec in manifest.agents)
    by_id = {node.id: node for node in workflow.nodes}
    issues: list[ValidationIssue] = []
    nodes = []
    for node in workflow.nodes:
        fixes: dict[tuple[str, str], str] = {}
        for binding in _bindings_of(node):
            for ref in extract_refs(binding):
                found = _real_path(
                    specs.get(ref.node_id), ref.path, marked=marked, source=by_id.get(ref.node_id)
                )
                if found and (ref.node_id, ref.path) not in fixes:
                    fixes[(ref.node_id, ref.path)] = found[0]
                    issues.append(_path_changed(node.id, ref.node_id, ref.path, *found))
        if fixes:
            node = _rewritten(node, lambda source, path, f=fixes: (source, f.get((source, path), path)))
        nodes.append(node)
    if not issues:
        return workflow, []
    return workflow.model_copy(update={"nodes": nodes}), issues


def _real_path(
    spec: AgentSpec | None, path: str, *, marked: bool, source: Any = None
) -> tuple[str, str] | None:
    """Where a missing output really is, and how it was found; None if unclear.

    "How" is ``"same: <why>"`` or ``"near"`` for one of the block's own outputs,
    else the name of the bundle output the value is read from.
    """
    parts = path.split(".")
    if spec is None or parts[0] != "output" or len(parts) < 2:
        return None
    if not spec.output_at(".".join(parts[1:])).definitely_missing:
        return None
    fields = sorted((spec.output_schema or {}).get("properties", {}))
    wanted = parts[1]
    if wanted in fields:
        return None  # a real output, wrong deeper down: nothing clear to do
    same = matching_name(fields, wanted)
    if same:
        return ".".join(["output", same[0], *parts[2:]]), f"same: {same[1]}"
    close = difflib.get_close_matches(wanted, fields, n=1, cutoff=FIELD_CUTOFF)
    if close:
        return ".".join(["output", close[0], *parts[2:]]), "near"
    bundles = spec.bundles() if marked else [f for f in OLD_BUNDLE_NAMES if f in fields]
    bodies = [f for f in bundles if spec.output_at(f"{f}.{wanted}").status == "unknown"]
    if len(bodies) != 1:
        return None
    inside = _keys_in_written_value(spec, bodies[0], source, wanted)
    if inside is None:
        return ".".join(["output", bodies[0], *parts[1:]]), bodies[0]
    if not inside:
        return None  # the plan wrote the value out, and this is not in it
    return ".".join(["output", bodies[0], *inside, *parts[2:]]), bodies[0]


def _keys_in_written_value(
    spec: AgentSpec, bundle: str, source: Any, wanted: str
) -> list[str] | None:
    """Where ``wanted`` is in a bundle the plan writes out in full.

    The keys to walk, ``[]`` when the value is written out and ``wanted`` is
    not in it, None when what the bundle holds is only known at run time.
    """
    given = spec.bundle_source(bundle)
    if given is None or not isinstance(source, AgentNode):
        return None
    binding = source.inputs.get(given)
    if isinstance(binding, Ref):
        return None
    if isinstance(binding, str) and TEMPLATE_REF_RE.fullmatch(binding.strip()):
        return None  # a whole placeholder keeps the other step's value, unseen
    value = binding.value if isinstance(binding, LiteralValue) else binding
    if not isinstance(value, Mapping):
        return []
    if wanted in value:
        return [wanted]
    found = find_key(value, wanted)
    return found[0] if found else []


def _path_changed(reader: str, source: str, old: str, new: str, how: str) -> ValidationIssue:
    wanted = old.split(".")[1]
    if how == "near":
        message = (
            f"{source!r} has no output {wanted!r}; reading {source}.{new}, its nearest "
            f"output, instead"
        )
    elif how.startswith("same: "):
        message = (
            f"{source!r} has no output {wanted!r}; reading {source}.{new}, "
            f"{how.removeprefix('same: ')}"
        )
    else:
        message = (
            f"{source!r} has no output {wanted!r} of its own; reading it from inside its "
            f"{how!r} ({source}.{new}). Check that name against a real reply before running"
        )
    return ValidationIssue(code="output_path_guessed", message=message, node_id=reader, severity="warning")


def _read_instead(old: str, new: str, why: str) -> ValidationIssue:
    return ValidationIssue(
        code="ref_repaired",
        message=f"there is no step {old!r}; its values are read from {new!r}, {why}",
        severity="warning",
    )


def _agent_name(node_id: str) -> str:
    """A block name for an added source: lower case, letters, digits and _."""
    name = re.sub(r"[^a-z0-9_]", "_", node_id.lower())
    if not name[:1].isalpha():
        name = f"from_{name}"
    return name[:60]


def _label(node_id: str) -> str:
    return re.sub(r"[_-]+", " ", node_id).strip().capitalize()[:TITLE_LENGTH] or node_id


def _supplies(fields: set[str]) -> str:
    named = sorted(fields)
    listed = ", ".join(named[:FIELDS_SHOWN]) + (", ..." if len(named) > FIELDS_SHOWN else "")
    what = listed or "a value"
    return (
        f"Supply {what} from outside the workflow (a person, a file, another "
        f"system): no step here produces {'it' if len(named) < 2 else 'them'} yet"
    )


# --------------------------------------------------------------------------- #
# A field of each item of a list
# --------------------------------------------------------------------------- #

#: What a list holds, for the type check: a block wanting this takes a whole list.
_LIST: dict[str, Any] = {"type": "array"}


def loop_over_lists(
    workflow: Workflow, manifest: AgentManifest
) -> tuple[Workflow, list[ValidationIssue]]:
    """Run a block once for each item, when it reads a field of a list's items.

    ``reconcile_transactions`` gives ``matched``, a list of rows, and
    ``fx_convert`` converts one amount. Wiring the two, a model writes
    ``reconcile.output.matched.amount``, meaning "the amount of each match",
    and the check refuses it, rightly: a list has no field ``amount``. No retry
    can fix that, because the steps are settled before the wiring and only a
    for_each can say "each". A revise failed every try on exactly this (29 Dec
    2026). So the code says it:

    * a for_each over the list is added where the block was, and the block
      moves inside it, reading the field from the loop's ``item``
      (``each_matched.item.amount``);
    * a block that read a moved block from outside the loop moves in with it
      when it wants one item's value, and reads the list the loop collects
      (``each_matched.output.results``) when every such input takes a list.

    Only a block whose every such read is of one list is moved, and only
    blocks are moved, never decisions or loops: anything else is left for the
    check to report. Returns the workflow and a warning for each block moved
    or re-read.
    """
    specs = {node.id: manifest.get(node.agent) for node in workflow.agent_nodes()}
    groups: dict[tuple[str, str, str | None], list[str]] = {}
    for node in workflow.agent_nodes():
        lists = {
            (ref.node_id, field)
            for binding in _bindings_of(node)
            for ref in extract_refs(binding)
            if ref.node_id != node.id
            and (field := _list_read(specs.get(ref.node_id), ref.root, ref.path)) is not None
        }
        if len(lists) == 1:
            source, field = next(iter(lists))
            groups.setdefault((source, field, node.parent), []).append(node.id)

    issues: list[ValidationIssue] = []
    moved: set[str] = set()
    for (source, field, parent), readers in groups.items():
        readers = [reader for reader in readers if reader not in moved]
        if readers:
            workflow, inside, found = _loop_for(workflow, manifest, source, field, parent, readers)
            moved |= inside
            issues += found
    return workflow, issues


def _list_read(spec: AgentSpec | None, root: str, path: str) -> str | None:
    """The list output whose items ``path`` reads a field of, if that is what it reads."""
    parts = path.split(".")
    if spec is None or root != "output" or len(parts) < 3 or parts[2].isdigit():
        return None
    whole = spec.output_at(parts[1])
    if not whole.ok or type_names(whole.schema) != {"array"}:
        return None
    if not spec.output_at(".".join(parts[1:])).definitely_missing:
        return None
    if spec.output_at(".".join([parts[1], "0", *parts[2:]])).definitely_missing:
        return None  # not a field of an item either: nothing clear to do
    return parts[1]


def _loop_for(
    workflow: Workflow,
    manifest: AgentManifest,
    source: str,
    field: str,
    parent: str | None,
    readers: list[str],
) -> tuple[Workflow, set[str], list[ValidationIssue]]:
    """A loop over ``source.output.<field>`` holding ``readers`` and the blocks that need their single values.

    Returns the workflow, the ids now inside the loop, and the warnings.
    """
    taken = {node.id for node in workflow.nodes}
    base = _agent_name(f"each_{field}")[:31]
    loop_id, count = base, 2
    while loop_id in taken:
        loop_id, count = f"{base[:28]}_{count}", count + 1

    inside = set(readers)
    issues = [
        _loop_warning(
            reader,
            f"read a field of each item of {source}.output.{field}, which is a list; it "
            f"now runs once for each item, inside the new loop {loop_id!r}",
        )
        for reader in readers
    ]

    # Blocks that read a moved block from outside the loop, until none is left.
    collected: set[str] = set()
    changed = True
    while changed:
        changed = False
        for node in workflow.agent_nodes():
            if node.id in inside or node.id == source or node.parent != parent:
                continue
            takes = _takes_lists(node, inside, manifest)
            if takes and all(takes.values()):
                collected.add(node.id)
            elif takes:
                inside.add(node.id)
                collected.discard(node.id)
                changed = True
                issues.append(
                    _loop_warning(node.id, f"moved into the loop {loop_id!r}: it uses one item's value from a block inside it")
                )
    issues += [
        _loop_warning(node_id, f"now reads the list the loop {loop_id!r} collects ({loop_id}.output.{COLLECTED})")
        for node_id in sorted(collected)
    ]

    def to_item(node_id: str, path: str) -> tuple[str, str]:
        parts = path.split(".")
        if node_id == source and parts[:2] == ["output", field] and len(parts) > 2 and not parts[2].isdigit():
            return loop_id, ".".join(["item", *parts[2:]])
        return node_id, path

    def to_results(node_id: str, path: str) -> tuple[str, str]:
        return (loop_id, f"output.{COLLECTED}") if node_id in inside else (node_id, path)

    loop = ForeachNode(
        id=loop_id,
        label=_shorten(f"For each {field.replace('_', ' ')}", TITLE_LENGTH),
        over=Ref.model_validate({"from": source, "path": f"output.{field}"}),
        parent=parent,
    )
    nodes: list[Any] = []
    for node in workflow.nodes:
        if node.id in inside:
            if loop not in nodes:
                nodes.append(loop)  # where the first block it holds was
            node = _rewritten(node, to_item).model_copy(update={"parent": loop_id})
        elif node.id in collected:
            node = _rewritten(node, to_results)
        nodes.append(node)

    # A drawn line across the loop's border is not one the canvas lays out;
    # the lines that matter are drawn again from the data.
    edges = [edge for edge in workflow.edges if (edge.source in inside) == (edge.target in inside)]
    return workflow.model_copy(update={"nodes": nodes, "edges": edges}), inside, issues


def _takes_lists(node: AgentNode, sources: set[str], manifest: AgentManifest) -> dict[str, bool]:
    """Input name -> whether it takes a whole list, for each input of ``node`` that reads ``sources``.

    Text with a value written into it takes one value. So does an input of a
    block not in the manifest, or of no known type: moving such a block into
    the loop is the safe guess, since what it reads now comes one per item.
    """
    spec = manifest.get(node.agent)
    takes: dict[str, bool] = {}
    for name, binding in node.inputs.items():
        if not any(ref.node_id in sources for ref in extract_refs(binding)):
            continue
        if isinstance(binding, str) and not TEMPLATE_REF_RE.fullmatch(binding.strip()):
            takes[name] = False
            continue
        wanted = spec.input_at(name) if spec is not None else None
        takes[name] = wanted is not None and wanted.ok and type_names(wanted.schema) == {"array"}
    return takes


def _loop_warning(node_id: str, message: str) -> ValidationIssue:
    return ValidationIssue(code="loop_added", message=message, node_id=node_id, severity="warning")


# --------------------------------------------------------------------------- #
# An optional input given the wrong type of value
# --------------------------------------------------------------------------- #


def drop_mistyped_inputs(
    workflow: Workflow, manifest: AgentManifest
) -> tuple[Workflow, list[ValidationIssue]]:
    """Take out each optional input whose value is of the wrong type.

    A block runs without an optional input, so a wrong value there need not
    fail the whole plan. On 29 Dec 2026 a model gave ``erp_query``'s optional
    ``headers`` and ``path_values`` (objects) text with a value in it, on every
    try. A required input is left as it is: the check still reports it, so the
    model is asked again. Each input taken out is reported as a warning.
    """
    from infinity_shared.graph.validator import validate  # noqa: PLC0415

    wrong: dict[str, set[str]] = {}
    for issue in validate(workflow, manifest).errors:
        if issue.code == "type_mismatch" and issue.node_id and issue.field:
            wrong.setdefault(issue.node_id, set()).add(issue.field)
    if not wrong:
        return workflow, []

    issues: list[ValidationIssue] = []
    nodes = []
    for node in workflow.nodes:
        names = wrong.get(node.id)
        spec = manifest.get(node.agent) if isinstance(node, AgentNode) and names else None
        if spec is None:
            nodes.append(node)
            continue
        required = spec.required_inputs()
        dropped = sorted(name for name in names if name in node.inputs and name not in required)
        if not dropped:
            nodes.append(node)
            continue
        inputs = {k: v for k, v in node.inputs.items() if k not in dropped}
        nodes.append(node.model_copy(update={"inputs": inputs}))
        for name in dropped:
            issues.append(ValidationIssue(
                code="input_dropped",
                message=(f"{node.id!r}: took out the optional input {name!r}, whose value was of "
                         f"the wrong type; the block runs without it"),
                node_id=node.id,
                field=name,
                severity="warning",
            ))
    if not issues:
        return workflow, []
    return workflow.model_copy(update={"nodes": nodes}), issues
