"""Finding pages and reading them.

``fetch_page`` extracts readable text with ``trafilatura`` when it is installed
and falls back to a small built-in extractor when it is not. That keeps a fresh
clone light -- no lxml build, nothing to compile on a laptop -- while letting
anyone who cares about extraction quality get it with one pip install and no code
change.

The pairing with ``web_search`` matters. Most providers return snippets only, and
a model handed snippets will confidently summarise headlines it never read. So
``web_search`` reports whether its results carry real page text, and when they do
not the graph should fetch them.
"""

from __future__ import annotations

import re
from html.parser import HTMLParser
from typing import Any

import httpx
from infinity_shared.search import SearchError, make_search_provider
from pydantic import BaseModel, Field

from executor.context import RunContext
from executor.errors import AgentFailed
from executor.registry import Agent, agent

MAX_PAGE_CHARS = 200_000


@agent(
    name="web_search",
    description=(
        "Search the web and return ranked results with titles, URLs and snippets. "
        "Use it to find sources for a question the workflow cannot answer from its "
        "own inputs. Follow it with fetch_page when the results carry no page text."
    ),
    tags=["web"],
    credential_types=["api_key"],
)
class WebSearch(Agent):
    class Config(BaseModel):
        provider: str | None = Field(
            None, description="tavily | brave | serper | google_cse | searxng | duckduckgo"
        )
        max_results: int = Field(5, ge=1, le=25)

    class Input(BaseModel):
        query: str = Field(min_length=1)

    class Output(BaseModel):
        results: list[dict[str, Any]]
        count: int
        provider: str
        has_content: bool = Field(
            description=(
                "True when the results include real page text. When false, the "
                "snippets are all anyone has read -- fetch the pages before "
                "reasoning over them."
            )
        )

    async def run(self, i: Input, cfg: Config, ctx: RunContext) -> Output:
        overrides: dict[str, Any] = {}
        if ctx.credential_id:
            overrides["api_key"] = ctx.credential(ctx.credential_id)

        provider = make_search_provider(cfg.provider, **overrides)
        ctx.log(f"searching {provider.name} for {i.query!r}")

        try:
            results = await provider.search(i.query, max_results=cfg.max_results)
        except SearchError as exc:
            raise AgentFailed(str(exc)) from exc
        finally:
            await provider.aclose()

        ctx.log(f"{len(results)} results")
        has_content = any(r.has_content for r in results)
        if results and not has_content:
            ctx.log(
                f"{provider.name} returns snippets only; use fetch_page to read them",
                level="warning",
            )

        return self.Output(
            results=[r.model_dump(mode="json") for r in results],
            count=len(results),
            provider=provider.name,
            has_content=has_content,
        )


@agent(
    name="fetch_page",
    description=(
        "Download a web page and return its readable text with the navigation, "
        "adverts and boilerplate stripped out. Use it after web_search, or whenever "
        "a block needs the actual contents of a URL rather than a description."
    ),
    tags=["web"],
)
class FetchPage(Agent):
    class Config(BaseModel):
        timeout_s: float = Field(20.0, gt=0, le=120)
        max_chars: int = Field(MAX_PAGE_CHARS, ge=500, le=MAX_PAGE_CHARS)
        user_agent: str = "Mozilla/5.0 (compatible; InfinityWorkflow/1.0)"

    class Input(BaseModel):
        url: str = Field(description="Full URL including scheme")

    class Output(BaseModel):
        text: str
        title: str = ""
        url: str = Field(description="Final URL after redirects")
        chars: int
        truncated: bool = False
        extractor: str = Field(description="trafilatura, or the built-in fallback")

    async def run(self, i: Input, cfg: Config, ctx: RunContext) -> Output:
        ctx.log(f"fetching {i.url}")
        try:
            async with httpx.AsyncClient(
                timeout=cfg.timeout_s,
                follow_redirects=True,
                headers={"User-Agent": cfg.user_agent},
            ) as client:
                response = await client.get(i.url)
                response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise AgentFailed(
                f"{i.url} returned {exc.response.status_code}"
            ) from exc
        except httpx.TimeoutException as exc:
            raise AgentFailed(f"{i.url} did not respond within {cfg.timeout_s}s") from exc
        except httpx.RequestError as exc:
            raise AgentFailed(f"could not reach {i.url}: {exc}") from exc

        html = response.text
        text, extractor = _extract(html)
        title = _title(html)

        truncated = len(text) > cfg.max_chars
        if truncated:
            ctx.log(f"page is {len(text)} characters; keeping the first {cfg.max_chars}")
            text = text[: cfg.max_chars]

        if not text.strip():
            ctx.log("no readable text found on the page", level="warning")

        ctx.log(f"{len(text)} characters via {extractor}")
        return self.Output(
            text=text,
            title=title,
            url=str(response.url),
            chars=len(text),
            truncated=truncated,
            extractor=extractor,
        )


# --------------------------------------------------------------------------- #
# Extraction
# --------------------------------------------------------------------------- #


def _extract(html: str) -> tuple[str, str]:
    try:
        import trafilatura
    except ImportError:
        return _fallback_text(html), "builtin"

    extracted = trafilatura.extract(html, include_comments=False, include_tables=True)
    if extracted:
        return extracted, "trafilatura"
    # Trafilatura returns None when it finds no article body, which happens on
    # listing pages and single-page apps. The crude extractor still gets
    # something useful out of those.
    return _fallback_text(html), "builtin"


class _TextExtractor(HTMLParser):
    """Good enough without pulling in a parser library.

    Drops the tags whose contents are never page text, keeps everything else, and
    inserts breaks at block boundaries so paragraphs do not run together.
    """

    SKIP = {"script", "style", "noscript", "nav", "header", "footer", "aside", "svg", "form"}
    BREAK = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "section"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skipping = 0

    def handle_starttag(self, tag: str, attrs: Any) -> None:
        if tag in self.SKIP:
            self._skipping += 1
        elif tag in self.BREAK:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self.SKIP and self._skipping:
            self._skipping -= 1
        elif tag in self.BREAK:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skipping and data.strip():
            self.parts.append(data.strip())

    def text(self) -> str:
        joined = " ".join(self.parts)
        joined = re.sub(r"[ \t]+", " ", joined)
        joined = re.sub(r"\s*\n\s*", "\n", joined)
        return re.sub(r"\n{3,}", "\n\n", joined).strip()


def _fallback_text(html: str) -> str:
    parser = _TextExtractor()
    try:
        parser.feed(html)
    except Exception:  # pragma: no cover - malformed markup
        return re.sub(r"<[^>]+>", " ", html)
    return parser.text()


def _title(html: str) -> str:
    match = re.search(r"<title[^>]*>(.*?)</title>", html, re.IGNORECASE | re.DOTALL)
    return re.sub(r"\s+", " ", match.group(1)).strip() if match else ""
