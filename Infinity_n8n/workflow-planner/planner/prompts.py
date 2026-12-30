"""What the model is told.

Kept in one file because prompts are the least testable part of the system and
the easiest to change by accident. Reading them side by side is the only real
review they get.

Two decisions are encoded here rather than in the loop:

The reasoning phase is told to produce a *plan in prose*, not JSON. Local models
asked to stream long reasoning and emit perfect JSON in one breath do neither
well. Separating them lets the reasoning phase ramble usefully and the emit phase
run under a grammar constraint that makes malformed output nearly impossible.

The emit phase is shown the binding rules in detail and the reasoning phase is
not. The reasoning phase is deciding *what should happen*; loading it with syntax
rules crowds out the part it is actually good at.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from infinity_shared.graph.issues import ValidationIssue

if TYPE_CHECKING:
    from planner.guided import Step

__all__ = [
    "REASONING_SYSTEM",
    "EMIT_SYSTEM",
    "REVISE_SYSTEM",
    "REVISE_STEPS_SYSTEM",
    "STEPS_SYSTEM",
    "CHOOSE_SYSTEM",
    "ORDER_SYSTEM",
    "WIRE_SYSTEM",
    "choose_prompt",
    "emit_user_prompt",
    "order_prompt",
    "steps_prompt",
    "wire_prompt",
    "wire_retry_prompt",
    "reasoning_user_prompt",
    "retry_prompt",
    "revise_prompt",
    "revise_steps_prompt",
]


REASONING_SYSTEM = """\
You design automation workflows. Someone describes what they want; you work out \
the steps and how data flows between them.

A workflow is a graph of blocks. Each block is an agent that already exists -- you \
compose what is available. If no listed agent can do a step the user needs, keep \
the step in your plan and write "no block for this" next to it: it is drawn as an \
imagined block for someone to build. Never pretend a block exists.

Blocks can run in series or in parallel; their order is settled after the plan, \
by the rules of the business areas. You also have:
  - branch: take one path or another based on a value
  - foreach: run some blocks once per item in a list, collecting the results
  - while: repeat blocks until a condition stops being true (always bounded)

How to work:
1. Decide whether the goal is clear enough to build. If a decision would change \
the shape of the workflow -- which service, what triggers it, what the output \
should be -- ask. Ask everything you need in ONE round using ask_user; do not \
interrogate the user one question at a time. Do not ask about things you can \
reasonably assume, and state the assumption instead.
2. If the task depends on facts you do not have -- an API's shape, a current \
price, who the competitors are -- use web_search.
3. Work out the steps, what each one needs, and where each input comes from.

When you have a plan, write it out as a numbered list. For each step give: the \
agent name (or "no block for this"), what it does here, and where each of its \
inputs comes from (either a constant, or a named earlier step and which of its \
output fields). Note anything you assumed.

Do not write JSON. Another step turns your plan into the graph. Your job is to \
decide what should happen and be specific about the wiring.
"""


EMIT_SYSTEM = """\
You convert a workflow plan into a JSON graph. The plan has already been worked \
out -- do not redesign it, translate it faithfully.

Node ids are short and lowercase, like n1 or fetch_page. They may not contain dots.

Every input is bound one of three ways:
  {"from": "n1", "path": "output.text"}    read another node's output
  {"value": <anything>}                    a constant (required for lists/objects)
  "text with {{ n1.output.text }} in it"   a string with values interpolated

Paths start with one of: output (a node's result), or inside a foreach, item (the \
current element) and index. So "output.results.0.url" reads the first result's url.

Use {"value": ...} for any constant that is not a plain string or number. Use a \
plain string when you need to wrap a value in wording; use {"from": ...} when the \
value should be passed through with its type intact.

Control nodes:
  branch  -- inputs feed the conditions; cases have `when` and `target`; give a default
  foreach -- `over` points at a list; nodes inside it carry "parent": "<foreach id>"
  while   -- `cond` plus max_iterations, which is required

Conditions are simple expressions over the node's own inputs: comparisons, and/or/not, \
in, len(), indexing with []. No attribute access, no function calls beyond len, \
sum, min, max, any, all, sorted, str, int, float, bool, abs, round.

Every name a condition uses must be one of that node's own inputs. A branch that \
tests a payment's status, for example:
  {"id": "check", "kind": "control", "control": "branch",
   "inputs": {"status": {"from": "pay", "path": "output.status"}},
   "cases": [{"when": "status == 200", "target": "record"}], "default": "alert"}

Rules that will otherwise fail validation:
  - only agent names from the catalog, spelled exactly
  - only config keys and input names the agent declares
  - a path must exist in the source agent's declared output
  - a node inside a foreach may read its item; nothing outside may
  - nothing outside a loop may read a node that runs inside it
  - never put an API key in the graph; reference a declared credential by id

Give every node a short human-readable `label`. Leave positions out; the canvas \
lays the graph out itself.
"""


REVISE_SYSTEM = """\
You modify an existing workflow graph. The user has asked for a change.

Change as little as possible. Keep node ids, labels and positions that are not \
affected -- someone is looking at this graph on a canvas, and renumbering \
everything to add one step is disorienting.

Return the complete graph, with the change applied. The same binding rules and \
validation rules apply as when it was first built.
"""


def reasoning_user_prompt(
    goal: str,
    catalog_text: str,
    *,
    inline: bool,
    can_search: bool,
    domain_guidance: str = "",
    area_overview: str = "",
    vocabulary: str = "",
) -> str:
    parts = [f"The user wants:\n{goal}\n"]

    if area_overview:
        parts.append(f"This executor covers these areas:\n{area_overview}\n")

    if vocabulary:
        # Given up front so a request naming a specific product is known to have
        # somewhere to go, without the model having to search to discover that.
        parts.append(f"Systems and terms this catalogue already covers:\n{vocabulary}\n")

    if inline:
        parts.append("These are the agents you can compose. Nothing else exists.\n")
        parts.append(catalog_text)
    else:
        parts.append(
            "There are too many agents to list in full. These are their names and "
            "one-line summaries; call search_agents to see any of them in detail, "
            "including its exact inputs and outputs.\n"
        )
        parts.append(catalog_text)

    if domain_guidance:
        # Only the enabled domains are in the manifest at all, so this is exactly
        # the guidance that applies to what can actually be built here.
        parts.append(
            "\nHow to think about work in these areas. This is not general advice; "
            "it describes obligations a workflow here has to meet.\n\n" + domain_guidance
        )

    tools = ["ask_user (batch your questions)"]
    if can_search:
        tools.insert(0, "web_search")
    # Always offered, not only for a large catalogue: it is how a request naming
    # a specific vendor finds the generic agent that serves it.
    tools.append("search_agents")
    parts.append(f"\nTools available: {', '.join(tools)}.")

    return "\n".join(parts)


def emit_user_prompt(plan: str, catalog_text: str, goal: str) -> str:
    return (
        f"Original request:\n{goal}\n\n"
        f"The plan to translate:\n{plan}\n\n"
        f"The agents referenced, with their exact fields:\n{catalog_text}\n\n"
        f"Produce the graph."
    )


def retry_prompt(issues: list[ValidationIssue], attempt: int, total: int) -> str:
    """Feed validation failures back for self-correction.

    Terse and specific on purpose. The errors already name the alternative --
    "did you mean 'http_request'?" -- and a model given that fixes it, where a
    model given "invalid graph" produces the same mistake again.
    """
    listed = "\n".join(f"- {issue.render()}" for issue in issues)
    return (
        f"The graph did not validate (attempt {attempt} of {total}). Fix exactly "
        f"these problems and return the whole graph again:\n\n{listed}\n\n"
        f"Change nothing else."
    )


def revise_prompt(instruction: str, current: str, catalog_text: str) -> str:
    return (
        f"The current workflow:\n{current}\n\n"
        f"The change requested:\n{instruction}\n\n"
        f"The agents available:\n{catalog_text}\n\n"
        f"Return the updated graph."
    )


# --------------------------------------------------------------------------- #
# Guided design (planner.guided): four short answers instead of one long one
# --------------------------------------------------------------------------- #

STEPS_SYSTEM = """\
You turn a workflow plan into a list of steps. Keep the plan's order and do not \
redesign it.

For each step give:
  id      short, lowercase letters, digits and _, like fetch_invoices
  title   2 to 5 words for the diagram, like "Fetch open invoices"
  does    one plain sentence: what the step does and what it works on
  type    action   -- does one piece of work
          decision -- picks which step runs next, based on a value
          for_each -- repeats the steps inside it once for each item of a list
  inside  the id of the for_each step this step repeats inside, or "" if none

One action per piece of work. If the plan says there is no block for a step, \
keep the step anyway.

When a step works on each item of a list -- each matched transaction, each \
invoice, each row -- put a for_each step before it, and give the step that \
for_each's id as inside. A block that converts, checks or sends one thing works \
on one item at a time.
"""


def steps_prompt(goal: str, plan: str) -> str:
    return f"Original request:\n{goal}\n\nThe plan:\n{plan}\n\nList the steps."


REVISE_STEPS_SYSTEM = """\
You change the steps of an existing workflow, as someone asked. You are given \
the steps as they are now, in order, and the change wanted.

Return the whole list of steps with the change made:
  - copy every step the change does not touch exactly: same id, title, does, \
type and inside;
  - add a step with a new id, where it belongs in the order;
  - remove a step by leaving it out;
  - change what a step does by changing its does;
  - move a step by putting it at its new place in the list.

Keep the list in the order the steps run: a step can only use values from steps \
listed before it, and a decision can only lead to steps listed after it.

For each step give:
  id      short, lowercase letters, digits and _, like fetch_invoices
  title   2 to 5 words for the diagram, like "Fetch open invoices"
  does    one plain sentence: what the step does and what it works on
  type    action   -- does one piece of work
          decision -- picks which step runs next, based on a value
          for_each -- repeats the steps inside it once for each item of a list
  inside  the id of the for_each step this step repeats inside, or "" if none

When a step works on each item of a list -- each matched transaction, each \
invoice, each row -- put a for_each step before it, and give the step that \
for_each's id as inside.
"""


def revise_steps_prompt(
    goal: str, earlier_changes: list[str], instruction: str, steps: list[Step]
) -> str:
    """``steps``: the workflow's steps now, in order."""
    now = [
        {"id": s.id, "title": s.title, "does": s.does, "type": s.type, "inside": s.inside or ""}
        for s in steps
    ]
    parts = [f"Original request:\n{goal}"]
    if earlier_changes:
        parts.append("Changes already made:\n" + "\n".join(f"- {c}" for c in earlier_changes))
    parts.append("The steps now, in order:\n" + json.dumps(now, indent=1, ensure_ascii=False))
    parts.append(f"The change wanted:\n{instruction}")
    parts.append("Return the whole list of steps with the change made.")
    return "\n\n".join(parts)


CHOOSE_SYSTEM = """\
Each step of a workflow needs a block that does its work. For every step, pick \
one block from that step's own list.

Pick by what the block does, not by a shared word. Pick "none" when no block on \
the list does what the step needs: the step is then drawn as an imagined block \
for someone to build later.
"""


def choose_prompt(goal: str, options: list[tuple[str, str, list[tuple[str, str]]]]) -> str:
    """``options``: per step, its id, its words, and (block name, what it does)."""
    parts = [f"Original request:\n{goal}\n"]
    for step_id, words, blocks in options:
        lines = [f"Step {step_id}: {words}"]
        lines.extend(f"  {name}: {what}" for name, what in blocks)
        lines.append("  none: no block on this list does it")
        parts.append("\n".join(lines))
    parts.append("Answer with one block name (or none) for each step.")
    return "\n\n".join(parts)


WIRE_SYSTEM = """\
You connect the steps of a workflow: for each step, say where each of its inputs \
comes from.

An input is one of:
  {"from": "<step id>", "path": "output.<field>"}   a value another step produced
  {"value": <anything>}                               a constant list or object
  a plain string, number, or true or false            a constant
  "text with {{ <step id>.output.<field> }} in it"    text with values filled in

Inside a for_each, {"from": "<for_each id>", "path": "item"} is the current item, \
and "item.<field>" one of its fields. After the loop, {"from": "<for_each id>", \
"path": "output.results"} is the list of what every round produced. A for_each \
gives "over": where its list comes from.

A decision names each value its conditions test in "inputs", then uses those \
names in "when". For example:
  "inputs": {"status": {"from": "pay", "path": "output.status"}},
  "cases": [{"when": "status == 200", "target": "record"}], "default": "alert"
Conditions are simple comparisons joined with and/or/not. Give "none" as the \
default when nothing should run otherwise.

Use only the input and config names listed for each block, and fill every \
required input and every required config option. An imagined block has no list \
yet: give it the inputs it would sensibly need.

Values run down the list: a step can only use values from steps listed before \
it, and a decision can only lead to a step listed after it. The first step \
reads no other step: give it fixed values, or data from outside the workflow \
(below).

A value from outside the workflow -- what a person types in, a file, a bank \
feed -- has no step. Name it in text, like "{{ payment_details.output.amount }}": \
the planner adds an imagined block of that name to supply it.
"""


def wire_prompt(goal: str, plan: str, steps: list[str]) -> str:
    """``steps``: one prepared description per step, in order."""
    listed = "\n\n".join(steps)
    return (
        f"Original request:\n{goal}\n\nThe plan:\n{plan}\n\n"
        f"The steps, in order, with their blocks:\n\n{listed}\n\n"
        f"Give the inputs of every step."
    )


def wire_retry_prompt(issues: list[ValidationIssue], attempt: int, total: int) -> str:
    listed = "\n".join(f"- {issue.render()}" for issue in issues)
    return (
        f"These connections did not check out (attempt {attempt} of {total}). Fix "
        f"exactly these problems and give every step's inputs again:\n\n{listed}\n\n"
        f"Change nothing else."
    )


ORDER_SYSTEM = """\
You put the blocks of a workflow in the order they should run. What each block \
does and where its values come from is already decided; only the order is left.

Give every block a number: 1 runs first, then 2, and so on. Give two blocks the \
same number only when neither needs the other and they can run at the same time.

Decide the order by these, the first one winning:
1. A block comes after every block it uses values from, and after the decision \
that leads to it.
2. The rules of the business areas below, wherever they say what has to come first.
3. What any workflow needs: fetch or read data before working on it; check or \
validate a value before the block that sends, pays, writes or submits it; a \
person's review or approval before the block it allows; a summary or report of \
the run last.
"""


def order_prompt(goal: str, rules: str, blocks: list[str]) -> str:
    """``rules``: the guidance of the areas the workflow works in; ``blocks``: one line each."""
    parts = [f"Original request:\n{goal}"]
    if rules:
        parts.append(f"Rules of the business areas this workflow works in:\n\n{rules}")
    parts.append("The blocks:\n\n" + "\n".join(blocks))
    parts.append("Give every block its number.")
    return "\n\n".join(parts)
