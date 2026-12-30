"""Declaring agents, and the registry that collects them.

One declaration produces everything: the manifest entry the planner reads, the
runtime validation of a node's config and inputs, and the auto-generated form in
the executor UI. There is no hand-written schema anywhere in this project -- if
you find yourself writing one, something has gone wrong.

    @agent(
        name="llm_summarize",
        description="Condense long text into a short summary. Use when a "
                    "downstream block needs the gist of a large document "
                    "rather than its full text.",
        tags=["llm"],
    )
    class LlmSummarize(Agent):
        class Config(BaseModel):
            max_words: int = 200
        class Input(BaseModel):
            text: str
        class Output(BaseModel):
            summary: str
        async def run(self, i, cfg, ctx): ...

Adding a domain agent is that file and nothing else -- no registry edit, no
planner change beyond regenerating the manifest.

A note on ``description``: it is not documentation, it is prompt text. It is the
only thing the planning model ever learns about an agent, so it has to say *when
to reach for this*, not merely what it is. That is enforced below rather than
left to discipline, because the failure it prevents is silent: a vague
description produces a planner that quietly never uses the agent.
"""

from __future__ import annotations

import importlib
import inspect
import pkgutil
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, ClassVar

from pydantic import BaseModel

from infinity_shared.manifest import AgentManifest, AgentSpec, DomainSpec, SubdomainSpec

from executor.errors import RegistryError

__all__ = [
    "Agent",
    "AgentEntry",
    "EmptyModel",
    "Registry",
    "agent",
    "default_registry",
    "discover",
]

#: Descriptions shorter than this are almost never telling the planner when to
#: use the agent, only restating its name.
MIN_DESCRIPTION_CHARS = 30

AGENT_PACKAGE = "executor.agents"


class EmptyModel(BaseModel):
    """Default for agents that take no config."""

    model_config = {"extra": "forbid"}


class Agent(ABC):
    """Base class for every block the executor can run.

    The three inner models are the contract. They are read by the manifest
    generator, so their field descriptions end up in front of the planning model
    -- a ``Field(description=...)`` here is worth more than a comment.
    """

    Config: ClassVar[type[BaseModel]] = EmptyModel
    Input: ClassVar[type[BaseModel]] = EmptyModel
    Output: ClassVar[type[BaseModel]] = EmptyModel

    @abstractmethod
    async def run(self, i: Any, cfg: Any, ctx: Any) -> Any:
        """Do the work.

        ``i`` and ``cfg`` arrive already validated against ``Input`` and
        ``Config``. Return an ``Output`` instance, or a dict that validates as
        one. Raise to fail the node; the scheduler owns retries and error
        routing, so an agent should not implement its own.
        """


@dataclass(frozen=True)
class AgentEntry:
    """A registered agent plus its generated schemas."""

    name: str
    version: str
    description: str
    cls: type[Agent]
    tags: tuple[str, ...] = ()
    credential_types: tuple[str, ...] = ()
    #: The business domain this agent belongs to, or None for general-purpose.
    domain: str | None = None
    #: The slice of that domain, e.g. fintech/payments.
    subdomain: str | None = None
    #: Vendors and industry terms this agent can actually serve. There will never
    #: be an agent per product, so a generic one claims the names it covers.
    aliases: tuple[str, ...] = ()
    deprecated: bool = False
    #: Set by an agent that must not run when a config flag is off.
    requires_setting: str | None = None

    @property
    def key(self) -> str:
        return f"{self.name}@{self.version}"

    def config_schema(self) -> dict[str, Any]:
        return self.cls.Config.model_json_schema()

    def input_schema(self) -> dict[str, Any]:
        return self.cls.Input.model_json_schema()

    def output_schema(self) -> dict[str, Any]:
        return self.cls.Output.model_json_schema()

    def spec(self) -> AgentSpec:
        return AgentSpec(
            name=self.name,
            version=self.version,
            description=self.description,
            tags=list(self.tags),
            config_schema=self.config_schema(),
            input_schema=self.input_schema(),
            output_schema=self.output_schema(),
            credential_types=list(self.credential_types),
            domain=self.domain,
            subdomain=self.subdomain,
            aliases=list(self.aliases),
            deprecated=self.deprecated,
        )

    def instantiate(self) -> Agent:
        return self.cls()


@dataclass
class Registry:
    """The agents this executor can run.

    A module-level default registry is what the decorator writes into. Tests
    build their own so that registering a fixture agent cannot leak into the
    real manifest.
    """

    _entries: dict[str, AgentEntry] = field(default_factory=dict)

    # -- registration ------------------------------------------------------- #

    def register(self, entry: AgentEntry) -> AgentEntry:
        existing = self._entries.get(entry.name)
        if existing is not None and existing.cls is not entry.cls:
            raise RegistryError(
                f"two agents are both called {entry.name!r}: "
                f"{existing.cls.__module__}.{existing.cls.__qualname__} and "
                f"{entry.cls.__module__}.{entry.cls.__qualname__}"
            )
        self._entries[entry.name] = entry
        return entry

    def clear(self) -> None:
        self._entries.clear()

    # -- lookup ------------------------------------------------------------- #

    def __contains__(self, name: object) -> bool:
        return name in self._entries

    def __len__(self) -> int:
        return len(self._entries)

    def names(self) -> list[str]:
        return sorted(self._entries)

    def entries(self) -> list[AgentEntry]:
        return [self._entries[name] for name in self.names()]

    def get(self, name: str, version: str | None = None) -> AgentEntry:
        entry = self._entries.get(name)
        if entry is None:
            raise RegistryError(f"no agent called {name!r}; known agents: {', '.join(self.names())}")
        if version is not None and entry.version != version:
            raise RegistryError(
                f"agent {name!r} is version {entry.version}, but the graph asked for {version}"
            )
        return entry

    def find(self, name: str) -> AgentEntry | None:
        return self._entries.get(name)

    # -- domains ------------------------------------------------------------- #

    def domains(self) -> set[str]:
        """Every domain that has at least one agent registered."""
        return {entry.domain for entry in self._entries.values() if entry.domain}

    def areas(self) -> set[str]:
        """Every domain/subdomain pair that has agents."""
        return {
            f"{entry.domain}/{entry.subdomain}"
            for entry in self._entries.values()
            if entry.domain and entry.subdomain
        }

    @staticmethod
    def _allowed(entry: AgentEntry, domains: set[str], areas: set[str] | None) -> bool:
        if entry.domain is None:
            return True  # general-purpose agents are never switched off
        if entry.domain not in domains:
            return False
        if areas is None or entry.subdomain is None:
            return True
        return f"{entry.domain}/{entry.subdomain}" in areas

    def enabled(
        self, domains: set[str] | None, areas: set[str] | None = None
    ) -> list[AgentEntry]:
        """Agents available given the switches.

        ``domains=None`` means no filtering at all, which is what the CLI uses to
        show everything that exists regardless of configuration.
        """
        if domains is None:
            return self.entries()
        return [entry for entry in self.entries() if self._allowed(entry, domains, areas)]

    def switched_off(
        self, domains: set[str], areas: set[str] | None = None
    ) -> dict[str, str]:
        """Agent name to the area that is currently hiding it.

        Kept so the validator can say "that agent exists, but fintech/payments is
        switched off" rather than "no such agent" -- which would send someone
        hunting for a typo that is not there.
        """
        return {
            entry.name: entry.subdomain and f"{entry.domain}/{entry.subdomain}" or entry.domain
            for entry in self._entries.values()
            if not self._allowed(entry, domains, areas)
        }

    # -- output ------------------------------------------------------------- #

    def manifest(
        self,
        domains: set[str] | None = None,
        domain_specs: list[DomainSpec] | None = None,
        areas: set[str] | None = None,
    ) -> AgentManifest:
        """The manifest for whatever is switched on.

        The planner reads this and never calls the executor, so anything left out
        here is genuinely invisible to it -- which is the entire mechanism behind
        the switches.
        """
        return AgentManifest(
            agents=[entry.spec() for entry in self.enabled(domains, areas)],
            domains=list(domain_specs or []),
        )


default_registry = Registry()


def _check_model(cls: type[Agent], attr: str) -> None:
    model = getattr(cls, attr, None)
    if model is None or not (inspect.isclass(model) and issubclass(model, BaseModel)):
        raise RegistryError(
            f"{cls.__qualname__}.{attr} must be a pydantic BaseModel subclass; "
            f"the manifest is generated from it"
        )


def agent(
    *,
    name: str,
    description: str,
    version: str = "1.0",
    tags: list[str] | tuple[str, ...] = (),
    credential_types: list[str] | tuple[str, ...] = (),
    domain: str | None = None,
    subdomain: str | None = None,
    aliases: list[str] | tuple[str, ...] = (),
    deprecated: bool = False,
    requires_setting: str | None = None,
    registry: Registry | None = None,
):
    """Register an agent class.

    Everything is checked at import time rather than when a graph runs, so a
    malformed agent fails the moment the process starts instead of halfway
    through someone's workflow.
    """

    def decorate(cls: type[Agent]) -> type[Agent]:
        if not (inspect.isclass(cls) and issubclass(cls, Agent)):
            raise RegistryError(f"{cls!r} must subclass Agent to be registered")

        for attr in ("Config", "Input", "Output"):
            _check_model(cls, attr)

        text = " ".join(description.split())
        if len(text) < MIN_DESCRIPTION_CHARS:
            raise RegistryError(
                f"agent {name!r} needs a fuller description ({len(text)} chars, "
                f"minimum {MIN_DESCRIPTION_CHARS}). This text is the only thing the "
                f"planning model learns about the agent, so it should say when to "
                f"use it, not just restate the name."
            )

        run = getattr(cls, "run", None)
        if not inspect.iscoroutinefunction(run):
            raise RegistryError(f"agent {name!r} must define `async def run(self, i, cfg, ctx)`")

        entry = AgentEntry(
            name=name,
            version=version,
            description=text,
            cls=cls,
            tags=tuple(tags),
            credential_types=tuple(credential_types),
            domain=domain,
            subdomain=subdomain,
            aliases=tuple(aliases),
            deprecated=deprecated,
            requires_setting=requires_setting,
        )
        # `registry or default_registry` would be wrong: Registry defines
        # __len__, so an empty one is falsy and every agent would land in the
        # global registry instead -- including test fixtures.
        target = registry if registry is not None else default_registry
        target.register(entry)
        cls.__agent_entry__ = entry  # type: ignore[attr-defined]
        return cls

    return decorate


def discover(package: str = AGENT_PACKAGE) -> Registry:
    """Import every module under ``package`` so its decorators run.

    Import-driven rather than list-driven on purpose: a registry you have to edit
    by hand is a registry that eventually disagrees with the files on disk.
    """
    root = importlib.import_module(package)
    for module in pkgutil.walk_packages(root.__path__, prefix=f"{package}."):
        importlib.import_module(module.name)
    return default_registry
