"""The agent manifest -- the executor's answer to "what blocks exist?".

The executor generates this from its own agent registry; the planner reads it and
plans against it. It is the only thing the two services share about agents, which
is what keeps them decoupled without letting the planner invent blocks that do
not exist.

There is deliberately no timestamp or machine name in here. The manifest is
compared byte-for-byte against the committed copy by a drift test, and anything
that changes on every regeneration would make that test useless.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from infinity_shared.graph.models import GRAPH_VERSION
from infinity_shared.manifest.jsonschema import Resolution, resolve_path

__all__ = [
    "BUNDLE",
    "bundle_from",
    "AgentSpec",
    "AgentManifest",
    "DomainSpec",
    "SubdomainSpec",
    "MANIFEST_VERSION",
]

MANIFEST_VERSION = "1.0"

#: Put on an output field (``Field(json_schema_extra=BUNDLE)``) that holds a
#: reply or result whose inside the block does not describe: a gateway's answer,
#: an ERP record, fields an AI pulled out. A value the block does not list --
#: an id, a reference, a total -- is then looked for inside it, at plan time by
#: the planner and at run time by the executor. Side details that can hold
#: anything (an HTTP reply's headers, a count of redactions) are not bundles.
BUNDLE: dict[str, Any] = {"x-bundle": True}


def bundle_from(input_name: str) -> dict[str, Any]:
    """The bundle mark for an output that passes on one of the block's inputs
    as it came (set_value's ``value``). When the plan writes that input out in
    full, the planner looks inside it rather than guessing; when the input is
    another step's output, it is a bundle like any other."""
    return {**BUNDLE, "x-bundle-from": input_name}

#: Words that carry no signal about which agent is wanted. Without this, a query
#: like "send a fax" scores against every agent whose text contains "a", and the
#: "nothing covers this" answer -- the one that stops a block being invented --
#: never fires.
_STOPWORDS = frozenset(
    """
    a an and are as at be by do does for from get got has have how i if in into is
    it its me my need needs of on or our out so that the their them then there
    these they this to up us use used using want wants was we what when where
    which who will with would you your
    """.split()
)

#: Terms shorter than this are substring noise: "id" appears inside "idempotency",
#: "provider" and half the descriptions in the catalogue.
_MIN_TERM_LENGTH = 3


def _terms(query: str) -> list[str]:
    """The words in a query worth matching on."""
    return [
        word
        for word in query.lower().replace("_", " ").replace("-", " ").split()
        if len(word) >= _MIN_TERM_LENGTH and word not in _STOPWORDS
    ]


class SubdomainSpec(BaseModel):
    """A slice of a domain, with its own guidance.

    Domains are too coarse to prompt with on their own. "Fintech" covers both a
    reconciliation run and a card capture, and the things worth saying about
    those two barely overlap. A subdomain is where the useful specifics live.
    """

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, pattern=r"^[a-z][a-z0-9_]{0,31}$")
    label: str = Field(min_length=1)
    description: str = Field(min_length=1)
    prompt: str = Field("", description="Injected only when this subdomain is enabled")
    #: Vendors, systems and industry terms this subdomain covers. Used to answer
    #: "the user said PhonePe and no agent is called that" with the right area
    #: rather than with nothing.
    covers: list[str] = Field(default_factory=list)


class DomainSpec(BaseModel):
    """A business domain, and how to think inside it.

    ``prompt`` is the reason this exists. Domain agents are only half of what
    makes a planner useful in an industry; the other half is knowing that a
    payments workflow needs idempotency, or that a clinical one must not infer
    facts the source did not state. That guidance travels with the agents,
    reaches the planning model through the manifest, and is only injected when
    the domain is switched on -- so a logistics company's planner is never told
    how to think about prior authorisations.
    """

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, pattern=r"^[a-z][a-z0-9_]{0,31}$")
    label: str = Field(min_length=1, description="Human-readable name for the UI")
    description: str = Field(min_length=1, description="What this domain covers")
    prompt: str = Field(
        "",
        description=(
            "Guidance injected into the planner's system prompt when this domain "
            "is enabled. Industry conventions, obligations, and the shape its "
            "workflows usually take."
        ),
    )
    subdomains: list[SubdomainSpec] = Field(
        default_factory=list, description="The enabled slices of this domain"
    )


class AgentSpec(BaseModel):
    """Everything the planner knows about one agent."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, pattern=r"^[a-z][a-z0-9_.]{0,63}$")
    version: str = "1.0"
    description: str = Field(
        min_length=1,
        description=(
            "Prompt text for the planning model. This is the ONLY thing the planner "
            "knows about the agent, so it should say when to reach for it, not just "
            "what it is."
        ),
    )
    tags: list[str] = Field(default_factory=list)
    config_schema: dict[str, Any] = Field(default_factory=dict)
    input_schema: dict[str, Any] = Field(default_factory=dict)
    output_schema: dict[str, Any] = Field(default_factory=dict)
    credential_types: list[str] = Field(
        default_factory=list, description="Credential types this agent can consume, if any"
    )
    domain: str | None = Field(
        None,
        description="The business domain this agent belongs to. None for general-purpose.",
    )
    subdomain: str | None = Field(None, description="The slice of that domain")
    aliases: list[str] = Field(
        default_factory=list,
        description=(
            "Vendors, systems and industry terms this agent covers. There will never "
            "be a block per vendor, so a generic agent claims the names it can "
            "actually serve -- which is what lets a request naming a specific product "
            "find the agent that can do the work."
        ),
    )
    deprecated: bool = False

    # -- schema introspection, used by the validator ------------------------ #

    def output_at(self, path: str) -> Resolution:
        """Resolve a dotted path (minus its ``output.`` root) in the output schema."""
        return resolve_path(self.output_schema, path)

    def input_at(self, name: str) -> Resolution:
        return resolve_path(self.input_schema, name)

    def bundles(self) -> list[str]:
        """The outputs marked as holding a reply of unknown shape (``BUNDLE``)."""
        fields = self.output_schema.get("properties", {})
        return sorted(name for name, schema in fields.items() if schema.get("x-bundle") is True)

    def bundle_source(self, output: str) -> str | None:
        """The input a bundle output passes on unchanged (``bundle_from``), if any."""
        source = self.output_schema.get("properties", {}).get(output, {}).get("x-bundle-from")
        return source if isinstance(source, str) else None

    def input_names(self) -> set[str]:
        return set(self.input_schema.get("properties", {}))

    def required_inputs(self) -> set[str]:
        return set(self.input_schema.get("required", []))

    def config_names(self) -> set[str]:
        return set(self.config_schema.get("properties", {}))

    def required_config(self) -> set[str]:
        return set(self.config_schema.get("required", []))

    @property
    def area(self) -> str:
        """Where this agent sits, for grouping in a prompt."""
        if self.domain and self.subdomain:
            return f"{self.domain}/{self.subdomain}"
        return self.domain or "general"

    def summary(self) -> str:
        """One line for the planner's prompt when the full catalog is too large."""
        tags = f" [{', '.join(self.tags)}]" if self.tags else ""
        covers = f" (covers: {', '.join(self.aliases[:6])})" if self.aliases else ""
        return f"{self.name}{tags}: {self.description}{covers}"


class AgentManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    manifest_version: Literal["1.0"] = MANIFEST_VERSION
    graph_version: str = GRAPH_VERSION
    generated_by: str = "workflow-executor"
    agents: list[AgentSpec] = Field(default_factory=list)
    domains: list[DomainSpec] = Field(
        default_factory=list,
        description=(
            "The domains switched on when this manifest was generated. Only these "
            "appear here, so the planner sees exactly what the executor will accept."
        ),
    )

    def by_name(self) -> dict[str, AgentSpec]:
        return {a.name: a for a in self.agents}

    def get(self, name: str) -> AgentSpec | None:
        return self.by_name().get(name)

    def names(self) -> list[str]:
        return sorted(a.name for a in self.agents)

    def live(self) -> list[AgentSpec]:
        """Agents the planner should still compose with."""
        return [a for a in self.agents if not a.deprecated]

    def search(self, query: str, limit: int = 10) -> list[AgentSpec]:
        """Keyword search over names, tags and descriptions.

        Used once the catalog outgrows the prompt: rather than inlining every
        agent, the planner calls this as a tool and gets back only what is
        relevant. Scoring is intentionally simple -- name and tag hits outrank
        description hits, which is enough to rank a few hundred agents sensibly.
        """
        terms = _terms(query)
        if not terms:
            return self.live()[:limit]

        scored: list[tuple[int, AgentSpec]] = []
        for spec in self.live():
            name = spec.name.lower()
            tags = " ".join(spec.tags).lower()
            text = spec.description.lower()
            score = 0
            for term in terms:
                if term in name:
                    score += 5
                if term in tags:
                    score += 3
                if term in text:
                    score += 1
            if score:
                scored.append((score, spec))

        scored.sort(key=lambda pair: (-pair[0], pair[1].name))
        return [spec for _, spec in scored[:limit]]

    def closest(self, query: str, limit: int = 6) -> list[tuple[int, AgentSpec]]:
        """Best-effort matches with their scores, even when nothing matches well.

        The honest constraint behind this: there will never be an agent for every
        product a request might name. Returning the nearest options with their
        scores lets the caller distinguish "this is the agent you want" from
        "nothing covers this, here is the closest thing" -- and say which.
        """
        terms = _terms(query)
        if not terms:
            return [(0, spec) for spec in self.live()[:limit]]

        scored: list[tuple[int, AgentSpec]] = []
        for spec in self.live():
            haystacks = {
                "name": spec.name.lower().replace("_", " "),
                "alias": " ".join(spec.aliases).lower(),
                "tag": " ".join(spec.tags).lower(),
                "area": spec.area.lower().replace("/", " "),
                "text": spec.description.lower(),
            }
            score = 0
            for term in terms:
                # Aliases outrank everything: a request naming a vendor should
                # land on the agent that claims that vendor, not on whichever
                # description happens to share a word with it.
                if term in haystacks["alias"]:
                    score += 8
                if term in haystacks["name"]:
                    score += 5
                if term in haystacks["tag"]:
                    score += 3
                if term in haystacks["area"]:
                    score += 3
                if term in haystacks["text"]:
                    score += 1
            if score:
                scored.append((score, spec))

        scored.sort(key=lambda pair: (-pair[0], pair[1].name))
        return scored[:limit]

    def catalog_text(self) -> str:
        """The whole catalog as prompt text, for small manifests."""
        return "\n".join(spec.summary() for spec in self.live())

    # -- domains and subdomains --------------------------------------------- #

    def domain_map(self) -> dict[str, DomainSpec]:
        return {domain.name: domain for domain in self.domains}

    def subdomain_specs(self) -> list[SubdomainSpec]:
        return [sub for domain in self.domains for sub in domain.subdomains]

    def by_domain(self) -> dict[str | None, list[AgentSpec]]:
        """Agents grouped by domain, with general-purpose ones under None."""
        grouped: dict[str | None, list[AgentSpec]] = {}
        for spec in self.live():
            grouped.setdefault(spec.domain, []).append(spec)
        return grouped

    def by_area(self) -> dict[str, list[AgentSpec]]:
        """Agents grouped by domain/subdomain, which is how a prompt reads best."""
        grouped: dict[str, list[AgentSpec]] = {}
        for spec in self.live():
            grouped.setdefault(spec.area, []).append(spec)
        return dict(sorted(grouped.items()))

    def domain_prompts(self) -> str:
        """Guidance for every enabled domain and subdomain, as prompt text.

        Only the enabled ones are here at all, so this is safe to inject wholesale:
        a logistics-only executor produces a planner that was never told how to
        think about prior authorisations.
        """
        blocks: list[str] = []
        for domain in self.domains:
            if domain.prompt.strip():
                blocks.append(f"## {domain.label}\n{domain.prompt.strip()}")
            for sub in domain.subdomains:
                if sub.prompt.strip():
                    blocks.append(f"### {domain.label} / {sub.label}\n{sub.prompt.strip()}")
        return "\n\n".join(blocks)

    def vocabulary(self) -> dict[str, str]:
        """Every vendor or industry term the catalogue claims, and what serves it.

        This is what makes "the user said Workday" answerable. There will never be
        an agent per product, so generic agents and subdomains claim the names they
        can actually serve, and a request naming one can be pointed at the right
        block instead of concluding nothing exists.
        """
        found: dict[str, str] = {}
        for domain in self.domains:
            for sub in domain.subdomains:
                for term in sub.covers:
                    found.setdefault(term.lower(), f"{domain.name}/{sub.name}")
        for spec in self.live():
            for term in spec.aliases:
                found[term.lower()] = spec.name
        return found
