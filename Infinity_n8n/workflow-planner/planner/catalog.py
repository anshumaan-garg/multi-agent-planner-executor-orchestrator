"""What the planner is allowed to build with, and how it is shown to a model.

The manifest is read from disk, not fetched. The two services never talk, so this
file is the entire interface between them -- and because the executor regenerates
it from its own registry with a drift test in CI, reading a file is not the
fragile option it sounds like.

Three things this module exists to get right:

**Grouping.** Agents are presented by ``domain/subdomain``, not as a flat list. A
model reading "fintech/payments" above four payment agents infers far more about
when to use them than the same four agents scattered alphabetically.

**Guidance.** Each enabled domain and subdomain carries a prompt, and only the
enabled ones are in the manifest at all -- so a logistics-only executor produces
a planner that was never told how to think about prior authorisations.

**Closest match.** There will never be an agent for every product a request might
name. Rather than letting the model conclude nothing exists and invent a block,
the catalogue claims vendor names explicitly and can always answer "nothing covers
this exactly; here is the nearest thing, and say what you assumed."
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path

from infinity_shared.manifest import AgentManifest, AgentSpec, DomainSpec

__all__ = ["Catalog"]


def _names(text: str, term: str) -> bool:
    """Whether lower-case ``text`` names ``term`` as a whole word, or its plural."""
    return re.search(rf"(?<![a-z0-9]){re.escape(term.lower())}(e?s)?(?![a-z0-9])", text) is not None

#: Below this score a match is a suggestion rather than an answer, and the model
#: is told so explicitly.
WEAK_MATCH = 8


class Catalog:
    """The agent manifest, plus the ways of showing it to a model."""

    def __init__(self, manifest: AgentManifest, inline_threshold: int = 40) -> None:
        self.manifest = manifest
        self.inline_threshold = inline_threshold

    @classmethod
    def load(cls, path: Path, inline_threshold: int = 40) -> Catalog:
        if not path.exists():
            raise FileNotFoundError(
                f"no agent manifest at {path}.\n"
                f"The planner cannot compose blocks it does not know about. Generate "
                f"it from the executor:\n"
                f"    cd workflow-executor && python -m executor export-manifest"
            )
        return cls(
            AgentManifest.model_validate_json(path.read_text(encoding="utf-8")),
            inline_threshold,
        )

    # -- basics ------------------------------------------------------------- #

    def __len__(self) -> int:
        return len(self.manifest.live())

    @property
    def inline(self) -> bool:
        """Whether the whole catalogue still fits comfortably in a prompt."""
        return len(self) <= self.inline_threshold

    def get(self, name: str) -> AgentSpec | None:
        return self.manifest.get(name)

    def names(self) -> list[str]:
        return [spec.name for spec in self.manifest.live()]

    def domains(self) -> list[DomainSpec]:
        return self.manifest.domains

    def search(self, query: str, limit: int = 8) -> list[AgentSpec]:
        return self.manifest.search(query, limit=limit)

    # -- prompt text --------------------------------------------------------- #

    def describe(self, spec: AgentSpec) -> str:
        """One agent, in the detail a model needs to wire it up correctly.

        Inputs and outputs are listed by name and type because the model has to
        produce bindings between them. A description alone leads to invented field
        names, which the validator then rejects -- correct, but a round trip that
        never needed to happen.
        """
        lines = [f"#### {spec.name}", spec.description]

        if spec.aliases:
            # Stated explicitly so a request naming a vendor lands here rather
            # than concluding no block exists.
            lines.append(f"covers: {', '.join(spec.aliases)}")
        if spec.tags:
            lines.append(f"tags: {', '.join(spec.tags)}")

        for label, schema in (
            ("config", spec.config_schema),
            ("inputs", spec.input_schema),
            ("outputs", spec.output_schema),
        ):
            fields = _fields(schema)
            if fields:
                lines.append(f"{label}: " + "; ".join(fields))

        if spec.credential_types:
            lines.append(f"credentials: {', '.join(spec.credential_types)}")

        return "\n".join(lines)

    def full_text(self) -> str:
        """Every agent, grouped by area."""
        blocks: list[str] = []
        for area, specs in self.manifest.by_area().items():
            heading = "### general purpose" if area == "general" else f"### {area}"
            blocks.append(heading)
            blocks.extend(self.describe(spec) for spec in specs)
        return "\n\n".join(blocks)

    def text_for(self, mentioned: set[str], minimum: int = 3) -> str:
        """Full detail for just the agents a plan actually names.

        The emit phase does not need the catalogue -- it needs the exact fields of
        the five agents the plan chose. Sending all of them costs thousands of
        tokens of prompt that an 8B model then has to read past to find the one
        it is wiring up, and attention over a long prompt is precisely what small
        models are worst at.

        Falls back to everything when a plan named too few agents to be trusted,
        because a short prompt that omits the agent the model needs is worse than
        a long one that includes it.
        """
        specs = [spec for spec in self.manifest.live() if spec.name in mentioned]
        if len(specs) < minimum:
            return self.full_text()

        blocks: list[str] = []
        current = None
        for spec in sorted(specs, key=lambda s: (s.area, s.name)):
            if spec.area != current:
                heading = "### general purpose" if spec.area == "general" else f"### {spec.area}"
                blocks.append(heading)
                current = spec.area
            blocks.append(self.describe(spec))
        return "\n\n".join(blocks)

    def mentioned_in(self, text: str) -> set[str]:
        """Which agent names appear in a piece of text."""
        lowered = text.lower()
        return {spec.name for spec in self.manifest.live() if spec.name in lowered}

    def summary_text(self) -> str:
        """One line each, grouped by area, for when the full text is too long."""
        blocks: list[str] = []
        for area, specs in self.manifest.by_area().items():
            heading = "general purpose" if area == "general" else area
            listed = "\n".join(f"- {spec.summary()}" for spec in specs)
            blocks.append(f"### {heading}\n{listed}")
        return "\n\n".join(blocks)

    def domain_guidance(self) -> str:
        """The industry guidance for whatever is switched on."""
        return self.manifest.domain_prompts()

    def areas_of(self, agents: Iterable[str], text: str = "") -> set[tuple[str, str | None]]:
        """The business areas a workflow works in, as (domain, subdomain).

        The areas of its blocks, and any area whose terms ``text`` (the goal)
        names: a claims workflow built from finance blocks, because no claims
        block exists yet, still works in healthcare claims, and is ordered by
        its rules.
        """
        found: set[tuple[str, str | None]] = set()
        for name in agents:
            spec = self.get(name)
            if spec is not None and spec.domain:
                found.add((spec.domain, spec.subdomain))
        words = text.lower()
        for domain in self.manifest.domains:
            for sub in domain.subdomains:
                if any(_names(words, term) for term in sub.covers):
                    found.add((domain.name, sub.name))
        return found

    def rules_for(self, areas: set[tuple[str, str | None]]) -> tuple[str, list[str]]:
        """The guidance of only these areas, as prompt text, and their names for the page."""
        wanted: dict[str, set[str]] = {}
        for domain, sub in areas:
            wanted.setdefault(domain, set()).update([sub] if sub else [])

        blocks: list[str] = []
        labels: list[str] = []
        for domain in self.manifest.domains:
            if domain.name not in wanted:
                continue
            subs = [sub for sub in domain.subdomains if sub.name in wanted[domain.name]]
            labels.append(domain.label + (f" ({', '.join(s.label for s in subs)})" if subs else ""))
            if domain.prompt.strip():
                blocks.append(f"## {domain.label}\n{domain.prompt.strip()}")
            blocks.extend(
                f"### {domain.label} / {sub.label}\n{sub.prompt.strip()}" for sub in subs if sub.prompt.strip()
            )
        return "\n\n".join(blocks), labels

    def area_overview(self) -> str:
        """A short map of what this executor covers, for the top of a prompt."""
        lines: list[str] = []
        for domain in self.manifest.domains:
            subs = ", ".join(sub.label for sub in domain.subdomains)
            lines.append(f"- {domain.label} ({domain.name}): {subs or 'no subdomains enabled'}")
        return "\n".join(lines)

    # -- lookup, including when nothing matches well -------------------------- #

    def search_text(self, query: str, limit: int = 8) -> str:
        """What the ``search_agents`` tool returns.

        The important case is the one where nothing matches well. Saying so, and
        naming the nearest options, is what stops a model inventing a block --
        which the validator would reject anyway, costing a correction round to
        learn something that could have been said up front.
        """
        scored = self.manifest.closest(query, limit=limit)
        if not scored:
            covered = self.manifest.vocabulary()
            area = covered.get(query.strip().lower())
            if area:
                return (
                    f"Nothing is named {query!r}, but it is covered by {area}. "
                    f"Search for that area to see what it offers."
                )
            return (
                f"Nothing in this catalogue covers {query!r}. Do not invent a block "
                f"for it. Either build the capability from the general-purpose "
                f"agents -- http_request can reach any API -- or say plainly in the "
                f"plan that this part cannot be done with what is available."
            )

        best = scored[0][0]
        blocks = [self.describe(spec) for _, spec in scored]

        if best < WEAK_MATCH:
            header = (
                f"No agent covers {query!r} exactly. These are the closest available. "
                f"Pick the one that can actually do the work, configure it for this "
                f"case, and record what you assumed in meta.assumptions:"
            )
        else:
            header = f"Agents matching {query!r}:"

        return header + "\n\n" + "\n\n".join(blocks)

    def closest_names(self, query: str, limit: int = 3) -> list[str]:
        return [spec.name for _, spec in self.manifest.closest(query, limit=limit)]

    def vocabulary_text(self, limit: int = 90) -> str:
        """The vendor and industry terms this catalogue claims.

        Given to the model up front so it knows a request naming Workday or
        PhonePe has somewhere to go, without having to search to find that out.
        """
        vocab = self.manifest.vocabulary()
        if not vocab:
            return ""
        shown = sorted(vocab)[:limit]
        listed = ", ".join(f"{term} -> {vocab[term]}" for term in shown)
        more = f" (and {len(vocab) - len(shown)} more)" if len(vocab) > len(shown) else ""
        return listed + more


def _fields(schema: dict) -> list[str]:
    properties = schema.get("properties") or {}
    required = set(schema.get("required", []))
    out: list[str] = []

    for name, prop in properties.items():
        kind = _type_name(prop)
        mark = "*" if name in required else ""
        note = prop.get("description")
        default = prop.get("default")

        parts = [f"{name}{mark}: {kind}"]
        if default is not None and name not in required:
            parts.append(f"= {default!r}")
        if note:
            parts.append(f"-- {note}")
        out.append(" ".join(parts))

    return out


def _type_name(prop: dict) -> str:
    if "enum" in prop:
        options = [str(v) for v in prop["enum"]]
        # Provider lists get long; the model needs to know the shape and that a
        # list exists, not to read thirty values inline.
        if len(options) > 8:
            return "one of " + "|".join(options[:8]) + f"|... ({len(options)} total)"
        return "one of " + "|".join(options)
    kind = prop.get("type")
    if kind == "array":
        inner = prop.get("items") or {}
        return f"list[{_type_name(inner)}]" if inner else "list"
    if isinstance(kind, str):
        return kind
    if "anyOf" in prop:
        options = [_type_name(o) for o in prop["anyOf"] if o.get("type") != "null"]
        return (options[0] if options else "any") + "?"
    return "any"
