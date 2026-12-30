"""Finding the business domains and their subdomains.

The folder layout is the registration::

    agents/domain/fintech/__init__.py            DOMAIN    = DomainSpec(...)
    agents/domain/fintech/payments/__init__.py   SUBDOMAIN = SubdomainSpec(...)
    agents/domain/fintech/payments/agents.py     @agent(domain=..., subdomain=...)

Discovered by looking, never by a list someone has to remember to edit.

Everything is imported regardless of the switches, and filtering happens after.
Importing a disabled subdomain costs a few class definitions and buys a much
better error: the validator can say *"fintech/payments is switched off"* rather
than *"no such agent"*, which is the difference between flipping a flag and
hunting for a typo that is not there.

Two levels rather than one because a domain is too coarse to prompt with. What is
worth telling a model about a card capture and about a month-end reconciliation
barely overlap, even though both are "fintech".
"""

from __future__ import annotations

import importlib
import pkgutil
from functools import lru_cache

from infinity_shared.manifest import DomainSpec, SubdomainSpec

__all__ = [
    "DOMAIN_PACKAGE",
    "areas_for",
    "domain_specs",
    "enabled_specs",
    "load_domains",
    "load_subdomains",
]

DOMAIN_PACKAGE = "executor.agents.domain"


@lru_cache(maxsize=1)
def _scan() -> tuple[dict[str, DomainSpec], dict[str, dict[str, SubdomainSpec]]]:
    package = importlib.import_module(DOMAIN_PACKAGE)
    domains: dict[str, DomainSpec] = {}
    subdomains: dict[str, dict[str, SubdomainSpec]] = {}

    for module in pkgutil.iter_modules(package.__path__):
        if not module.ispkg:
            continue

        imported = importlib.import_module(f"{DOMAIN_PACKAGE}.{module.name}")
        spec = getattr(imported, "DOMAIN", None)
        if not isinstance(spec, DomainSpec):
            continue
        if spec.name != module.name:
            raise ValueError(
                f"the domain package {module.name!r} declares itself as {spec.name!r}; "
                f"they must match, because the folder name is what the switch "
                f"EXECUTOR_DOMAIN_{module.name.upper()} refers to"
            )

        domains[spec.name] = spec
        subdomains[spec.name] = {}

        for child in pkgutil.iter_modules(imported.__path__):
            if not child.ispkg:
                continue
            sub_module = importlib.import_module(
                f"{DOMAIN_PACKAGE}.{module.name}.{child.name}"
            )
            sub = getattr(sub_module, "SUBDOMAIN", None)
            if not isinstance(sub, SubdomainSpec):
                continue
            if sub.name != child.name:
                raise ValueError(
                    f"the subdomain package {module.name}/{child.name} declares itself "
                    f"as {sub.name!r}; the folder name and the spec name must match"
                )
            subdomains[spec.name][sub.name] = sub

    return domains, subdomains


def load_domains() -> dict[str, DomainSpec]:
    """Every domain on disk, whether or not it is enabled."""
    return dict(_scan()[0])


def load_subdomains(domain: str) -> dict[str, SubdomainSpec]:
    return dict(_scan()[1].get(domain, {}))


def domain_specs() -> dict[str, DomainSpec]:
    return load_domains()


def areas_for(enabled: dict[str, set[str] | None]) -> set[str]:
    """The ``domain/subdomain`` pairs switched on.

    A value of ``None`` for a domain means "all of its subdomains", which is the
    default -- someone enabling a domain almost always wants the whole thing, and
    narrowing further is the exception.
    """
    _, all_subs = _scan()
    areas: set[str] = set()
    for domain, wanted in enabled.items():
        available = all_subs.get(domain, {})
        chosen = set(available) if wanted is None else (wanted & set(available))
        areas.update(f"{domain}/{name}" for name in chosen)
    return areas


def enabled_specs(enabled: dict[str, set[str] | None]) -> list[DomainSpec]:
    """Domain specs carrying only the subdomains that are switched on.

    Assembled rather than returned as declared, so the guidance the planner
    receives describes exactly what it can actually use. Telling a model how to
    think about pharmacy workflows when the pharmacy agents are switched off just
    produces plans it cannot build.
    """
    domains, all_subs = _scan()
    out: list[DomainSpec] = []

    for name in sorted(enabled):
        spec = domains.get(name)
        if spec is None:
            continue
        available = all_subs.get(name, {})
        wanted = enabled[name]
        chosen = sorted(available) if wanted is None else sorted(wanted & set(available))
        out.append(spec.model_copy(update={"subdomains": [available[s] for s in chosen]}))

    return out


def unknown_subdomains(domain: str, requested: set[str]) -> set[str]:
    """Requested subdomains that do not exist, so a typo is reported not ignored."""
    return requested - set(load_subdomains(domain))
