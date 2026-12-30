"""Choosing a search provider.

    provider = make_search_provider()          # whatever SEARCH_PROVIDER says
    results = await provider.search("ev charging startups india")

Configuration is read from the environment so both services pick up the same keys
without either owning them.
"""

from __future__ import annotations

import os
from typing import Any

from infinity_shared.search.base import (
    SearchError,
    SearchProvider,
    SearchResult,
    SearchUnavailable,
)
from infinity_shared.search.providers import (
    BraveProvider,
    DuckDuckGoProvider,
    GoogleCSEProvider,
    SearxngProvider,
    SerperProvider,
    TavilyProvider,
)

__all__ = [
    "PROVIDERS",
    "SearchError",
    "SearchProvider",
    "SearchResult",
    "SearchUnavailable",
    "available_providers",
    "make_search_provider",
    "provider_status",
]

PROVIDERS: dict[str, type[SearchProvider]] = {
    "tavily": TavilyProvider,
    "brave": BraveProvider,
    "serper": SerperProvider,
    "google_cse": GoogleCSEProvider,
    "searxng": SearxngProvider,
    "duckduckgo": DuckDuckGoProvider,
}

_ENV = {
    "tavily": {"api_key": "SEARCH_TAVILY_API_KEY"},
    "brave": {"api_key": "SEARCH_BRAVE_API_KEY"},
    "serper": {"api_key": "SEARCH_SERPER_API_KEY"},
    "google_cse": {"api_key": "SEARCH_GOOGLE_API_KEY", "cx": "SEARCH_GOOGLE_CX"},
    "searxng": {"base_url": "SEARCH_SEARXNG_URL"},
    "duckduckgo": {},
}


def _settings_for(name: str, environ: dict[str, str]) -> dict[str, Any]:
    return {
        key: environ[var] for key, var in _ENV.get(name, {}).items() if environ.get(var)
    }


def make_search_provider(
    name: str | None = None,
    *,
    environ: dict[str, str] | None = None,
    **overrides: Any,
) -> SearchProvider:
    """Build the configured provider.

    Defaults to ``SEARCH_PROVIDER``, falling back to DuckDuckGo, which needs no
    key -- so a fresh clone can search without anyone signing up for anything.
    """
    env = environ if environ is not None else dict(os.environ)
    key = (name or env.get("SEARCH_PROVIDER") or "duckduckgo").strip().lower()

    if key not in PROVIDERS:
        known = ", ".join(sorted(PROVIDERS))
        raise SearchUnavailable(f"unknown search provider {key!r}; available: {known}")

    kwargs = _settings_for(key, env)
    kwargs.update(overrides)
    return PROVIDERS[key](**kwargs)


def provider_status(environ: dict[str, str] | None = None) -> dict[str, bool]:
    """Which providers are actually usable right now.

    Shown in the planner UI, so a search that quietly does nothing is visible as
    a missing key rather than as the model deciding not to research.
    """
    env = environ if environ is not None else dict(os.environ)
    status: dict[str, bool] = {}
    for name, cls in PROVIDERS.items():
        try:
            status[name] = cls(**_settings_for(name, env)).configured
        except Exception:  # pragma: no cover - defensive
            status[name] = False
    return status


def available_providers(environ: dict[str, str] | None = None) -> list[str]:
    return sorted(name for name, ok in provider_status(environ).items() if ok)
