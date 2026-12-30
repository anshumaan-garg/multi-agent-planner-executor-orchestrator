"""Finding the real blocks a plain-language step could use.

The guided design step (``planner.guided``) does not ask the model to recall a
block name out of forty. It shows each step a short list and lets the model pick
one, or "none". This module builds those lists.

A step's words, widened by a few words that mean the same thing
(``SAME_MEANING``), are scored against every block's name, known terms, tags,
area and description -- the same scoring ``AgentManifest.closest`` uses for "did
you mean". Then two adjustments:

* A block the step names exactly ("use fx_convert") goes first.
* A block from an area that none of the *other* steps' best matches is in is
  pushed down, not removed. In a finance workflow a healthcare block that
  shares the word "record" should not crowd out the ERP block. A step does not
  vote for its own area: "Write a short summary" scores a hospital-handover
  summariser highest on the words alone, and would otherwise keep it above the
  general one. A step that really is about patients still finds its block --
  the push halves the score, and its own words score it far ahead -- and a step
  with no other step to go by keeps its own best match's area.
"""

from __future__ import annotations

import re

from infinity_shared.manifest import AgentSpec

from planner.catalog import Catalog

__all__ = ["SAME_MEANING", "SHORTLIST_SIZE", "shortlists", "widen"]

#: How many blocks a step is offered. Enough that the right one is nearly always
#: there; few enough that a small model reads them all.
SHORTLIST_SIZE = 5

#: Words people write in a step, and the words the blocks use for the same
#: thing. Add to this when a step keeps missing a block it should find: the key
#: is the word in the step, the values are words from the block's name, tags or
#: description.
SAME_MEANING: dict[str, tuple[str, ...]] = {
    # money in and out
    "pay": ("payment",),
    "paid": ("payment",),
    "payout": ("payment",),
    "charge": ("payment", "card"),
    "refund": ("payment",),
    "payable": ("erp", "invoice"),
    "payables": ("erp", "invoice"),
    "receivable": ("erp", "invoice"),
    "receivables": ("erp", "invoice"),
    "invoice": ("erp",),
    "invoices": ("erp",),
    "bill": ("erp", "invoice"),
    "bills": ("erp", "invoice"),
    "ledger": ("erp", "reconcile"),
    "accounting": ("erp",),
    "vendor": ("erp", "supplier"),
    "supplier": ("erp",),
    "dollars": ("currency", "fx"),
    "euros": ("currency", "fx"),
    "rupees": ("currency", "fx"),
    "exchange": ("currency", "fx"),
    "convert": ("currency",),
    # checking money
    "fraud": ("anomalies", "risk"),
    "suspicious": ("anomalies", "risk"),
    "unusual": ("anomalies",),
    "duplicate": ("anomalies", "reconcile"),
    "duplicates": ("anomalies", "reconcile"),
    "match": ("reconcile",),
    "matching": ("reconcile",),
    "settlement": ("reconcile",),
    "settlements": ("reconcile",),
    "expense": ("categorize", "transaction"),
    "expenses": ("categorize", "transaction"),
    "spend": ("categorize", "transaction"),
    "categorise": ("categorize",),
    "category": ("categorize",),
    "classify": ("categorize",),
    "loan": ("amortization", "lending"),
    "emi": ("amortization", "lending"),
    # telling people, calling things
    "alert": ("http", "webhook"),
    "notify": ("http", "webhook"),
    "notification": ("http", "webhook"),
    "email": ("http", "webhook"),
    "message": ("http", "webhook"),
    "slack": ("http", "webhook"),
    "teams": ("http", "webhook"),
    "api": ("http", "request"),
    "endpoint": ("http", "request"),
    "webpage": ("fetch", "page"),
    "website": ("fetch", "page"),
    # text work
    "summary": ("summarize",),
    "summarise": ("summarize",),
    "extract": ("extract",),
    "reshape": ("transform", "json"),
    "save": ("set", "value"),
    "store": ("set", "value"),
    "wait": ("delay",),
    "pause": ("delay",),
    # other areas
    "shipment": ("shipping", "carrier"),
    "parcel": ("shipping", "carrier"),
    "track": ("tracking", "carrier"),
    "stock": ("inventory",),
    "patient": ("clinical",),
    "student": ("assessment",),
    "students": ("assessment",),
    "grade": ("rubric", "assessment"),
    "quiz": ("quiz", "assessment"),
    "product": ("catalog", "product"),
    "cart": ("cart", "orders"),
}

_WORD = re.compile(r"[a-z0-9]+")


def widen(text: str) -> str:
    """The step's words plus the words that mean the same to the blocks."""
    words = _WORD.findall(text.lower().replace("_", " "))
    extra = [same for word in words for same in SAME_MEANING.get(word, ())]
    return " ".join([*words, *extra])


def shortlists(
    catalog: Catalog, steps: dict[str, str], size: int = SHORTLIST_SIZE
) -> dict[str, list[AgentSpec]]:
    """Step id -> the real blocks it could use, best first. Empty when none match.

    ``steps`` maps each step id to its words (title and what it does).
    """
    everything = len(catalog.manifest.live())
    ranked = {
        step_id: catalog.manifest.closest(widen(text), limit=everything)
        for step_id, text in steps.items()
    }
    # The areas this workflow is about: where each step's best match sits.
    area_of_best = {
        step_id: hits[0][1].domain for step_id, hits in ranked.items() if hits
    }

    lists: dict[str, list[AgentSpec]] = {}
    for step_id, hits in ranked.items():
        text = steps[step_id].lower()
        named = [spec for spec in catalog.manifest.live() if spec.name in text]
        others = [area for other, area in area_of_best.items() if other != step_id]
        in_play = set(filter(None, others)) if any(others) else {area_of_best.get(step_id)}

        def weight(pair: tuple[int, AgentSpec], in_play: set[str | None] = in_play) -> float:
            score, spec = pair
            if spec.domain is None or spec.domain in in_play:
                return float(score)
            return score / 2

        best = [spec for _, spec in sorted(hits, key=lambda p: (-weight(p), p[1].name))]
        seen: set[str] = set()
        chosen: list[AgentSpec] = []
        for spec in [*named, *best]:
            if spec.name not in seen:
                seen.add(spec.name)
                chosen.append(spec)
        lists[step_id] = chosen[:size]
    return lists
