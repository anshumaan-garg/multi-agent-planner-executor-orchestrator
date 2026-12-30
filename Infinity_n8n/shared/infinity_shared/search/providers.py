"""The search backends.

Each is small on purpose: normalise one API's response into SearchResult and get
out of the way. What differs between them is mostly whether they hand back real
page text, which is recorded on each class as ``returns_content`` so a caller can
decide whether it also needs to fetch the pages.
"""

from __future__ import annotations

from typing import Any

from infinity_shared.search.base import (
    SearchError,
    SearchProvider,
    SearchResult,
    SearchUnavailable,
)

__all__ = [
    "BraveProvider",
    "DuckDuckGoProvider",
    "GoogleCSEProvider",
    "SearxngProvider",
    "SerperProvider",
    "TavilyProvider",
]


class TavilyProvider(SearchProvider):
    """Built for agents: returns extracted page content, not just links."""

    name = "tavily"
    returns_content = True
    required_settings = ("SEARCH_TAVILY_API_KEY",)

    @property
    def configured(self) -> bool:
        return bool(self.api_key)

    async def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
        self.require_configured()
        payload = await self._request(
            "POST",
            "https://api.tavily.com/search",
            json={
                "api_key": self.api_key,
                "query": query,
                "max_results": max_results,
                "include_raw_content": True,
                "search_depth": self.options.get("depth", "basic"),
            },
        )
        return [
            SearchResult(
                title=item.get("title") or item.get("url", ""),
                url=item.get("url", ""),
                snippet=item.get("content"),
                content=item.get("raw_content"),
                score=item.get("score"),
            )
            for item in payload.get("results", [])
        ]


class BraveProvider(SearchProvider):
    name = "brave"
    required_settings = ("SEARCH_BRAVE_API_KEY",)

    @property
    def configured(self) -> bool:
        return bool(self.api_key)

    async def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
        self.require_configured()
        payload = await self._request(
            "GET",
            "https://api.search.brave.com/res/v1/web/search",
            params={"q": query, "count": max_results},
            headers={"X-Subscription-Token": self.api_key, "Accept": "application/json"},
        )
        return [
            SearchResult(
                title=item.get("title", ""),
                url=item.get("url", ""),
                snippet=_strip_tags(item.get("description")),
            )
            for item in (payload.get("web") or {}).get("results", [])[:max_results]
        ]


class SerperProvider(SearchProvider):
    """Google results through serper.dev."""

    name = "serper"
    required_settings = ("SEARCH_SERPER_API_KEY",)

    @property
    def configured(self) -> bool:
        return bool(self.api_key)

    async def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
        self.require_configured()
        payload = await self._request(
            "POST",
            "https://google.serper.dev/search",
            json={"q": query, "num": max_results},
            headers={"X-API-KEY": self.api_key, "Content-Type": "application/json"},
        )
        return [
            SearchResult(
                title=item.get("title", ""),
                url=item.get("link", ""),
                snippet=item.get("snippet"),
            )
            for item in payload.get("organic", [])[:max_results]
        ]


class GoogleCSEProvider(SearchProvider):
    name = "google_cse"
    required_settings = ("SEARCH_GOOGLE_API_KEY", "SEARCH_GOOGLE_CX")

    @property
    def configured(self) -> bool:
        return bool(self.api_key and self.options.get("cx"))

    async def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
        self.require_configured()
        payload = await self._request(
            "GET",
            "https://www.googleapis.com/customsearch/v1",
            params={
                "key": self.api_key,
                "cx": self.options["cx"],
                "q": query,
                "num": min(max_results, 10),
            },
        )
        return [
            SearchResult(
                title=item.get("title", ""),
                url=item.get("link", ""),
                snippet=item.get("snippet"),
            )
            for item in payload.get("items", [])[:max_results]
        ]


class SearxngProvider(SearchProvider):
    """A self-hosted metasearch instance. No key, no quota, nothing leaves the box."""

    name = "searxng"
    required_settings = ("SEARCH_SEARXNG_URL",)

    @property
    def configured(self) -> bool:
        return bool(self.base_url)

    async def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
        self.require_configured()
        payload = await self._request(
            "GET",
            f"{self.base_url}/search",
            params={
                "q": query,
                "format": "json",
                "language": self.options.get("language", "en"),
            },
        )
        return [
            SearchResult(
                title=item.get("title", ""),
                url=item.get("url", ""),
                snippet=item.get("content"),
                score=item.get("score"),
            )
            for item in payload.get("results", [])[:max_results]
        ]


class DuckDuckGoProvider(SearchProvider):
    """No key and no signup, which makes it the right default for a fresh clone.

    Needs the optional ``ddgs`` package. It is rate limited and occasionally
    flaky, and it returns snippets only -- fine for finding pages, not enough to
    reason over without fetching them.
    """

    name = "duckduckgo"
    required_settings = ()

    @property
    def configured(self) -> bool:
        try:
            import ddgs  # noqa: F401
        except ImportError:
            try:
                import duckduckgo_search  # noqa: F401
            except ImportError:
                return False
        return True

    async def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
        try:
            from ddgs import DDGS
        except ImportError:
            try:
                from duckduckgo_search import DDGS
            except ImportError as exc:
                raise SearchUnavailable(
                    "the duckduckgo provider needs the `ddgs` package: pip install ddgs"
                ) from exc

        import asyncio

        def blocking() -> list[dict[str, Any]]:
            with DDGS() as client:
                return list(client.text(query, max_results=max_results))

        try:
            # The library is synchronous, so it goes to a thread rather than
            # blocking the event loop for the whole request.
            rows = await asyncio.to_thread(blocking)
        except Exception as exc:
            raise SearchError(f"duckduckgo search failed: {exc}") from exc

        return [
            SearchResult(
                title=row.get("title", ""),
                url=row.get("href") or row.get("url", ""),
                snippet=row.get("body"),
            )
            for row in rows
        ]


def _strip_tags(text: str | None) -> str | None:
    """Brave marks matched terms with <strong>; the model does not need markup."""
    if not text:
        return text
    import re

    return re.sub(r"<[^>]+>", "", text)
