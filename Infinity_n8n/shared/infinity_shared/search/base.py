"""Web search behind one interface, switchable by config.

Both services need this. The planner researches while it reasons; the executor
has a ``web_search`` agent. Two implementations of the same provider switch would
mean two places to add a key and two sets of quirks to remember.

The providers differ in a way that matters to callers: some return only a title
and a snippet, others return the extracted page text. A reasoning model given
snippets alone will confidently summarise headlines it never read, so
``SearchResult.content`` is either real page text or None, never a snippet
promoted to look like one. When it is None the caller should fetch the page.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict, Field

__all__ = [
    "SearchError",
    "SearchProvider",
    "SearchResult",
    "SearchUnavailable",
]


class SearchError(Exception):
    """A search request failed."""


class SearchUnavailable(SearchError):
    """The provider is not configured, or its dependency is not installed."""


class SearchResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str
    url: str
    snippet: str | None = Field(None, description="The provider's own short summary")
    content: str | None = Field(
        None,
        description=(
            "Extracted page text, when the provider actually returns it. None means "
            "nobody has read the page -- fetch it before reasoning over it."
        ),
    )
    score: float | None = None

    @property
    def has_content(self) -> bool:
        return bool(self.content and self.content.strip())


class SearchProvider(ABC):
    """One search backend."""

    #: Config key and display name.
    name: str = "base"
    #: Whether this provider returns real page text rather than just snippets.
    returns_content: bool = False
    #: Environment variables that must be set for it to work.
    required_settings: tuple[str, ...] = ()

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_s: float = 20.0,
        client: httpx.AsyncClient | None = None,
        **options: Any,
    ) -> None:
        self.api_key = api_key
        self.base_url = (base_url or "").rstrip("/")
        self.timeout_s = timeout_s
        self.options = options
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=timeout_s)

    @property
    def configured(self) -> bool:
        """True when this provider has what it needs to run."""
        return True

    def require_configured(self) -> None:
        if not self.configured:
            needed = ", ".join(self.required_settings) or "configuration"
            raise SearchUnavailable(
                f"the {self.name} search provider needs {needed}; set it in .env or "
                f"choose a different SEARCH_PROVIDER"
            )

    @abstractmethod
    async def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
        """Run a query."""

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def __aenter__(self) -> SearchProvider:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    # -- helpers for subclasses --------------------------------------------- #

    async def _request(self, method: str, url: str, **kwargs: Any) -> Any:
        try:
            response = await self._client.request(method, url, **kwargs)
        except httpx.TimeoutException as exc:
            raise SearchError(f"{self.name} timed out after {self.timeout_s}s") from exc
        except httpx.RequestError as exc:
            raise SearchError(f"could not reach {self.name}: {exc}") from exc

        if response.status_code == 401 or response.status_code == 403:
            raise SearchUnavailable(
                f"{self.name} rejected the API key ({response.status_code})"
            )
        if response.status_code == 429:
            raise SearchError(f"{self.name} rate limit reached")
        if response.is_error:
            detail = response.text[:200]
            raise SearchError(f"{self.name} returned {response.status_code}: {detail}")

        try:
            return response.json()
        except ValueError as exc:
            raise SearchError(f"{self.name} returned a non-JSON response") from exc
