"""Talking to an HTTP API."""

from __future__ import annotations

import time
from typing import Any, Literal

import httpx
from infinity_shared.manifest import BUNDLE
from pydantic import BaseModel, Field

from executor.context import RunContext
from executor.errors import AgentFailed
from executor.registry import Agent, agent

#: Bodies larger than this are truncated in the output. A node's output is held
#: in memory for the whole run and shown in the UI; a 200MB download would take
#: the process down and be unreadable anyway.
MAX_BODY_CHARS = 1_000_000


@agent(
    name="http_request",
    description=(
        "Call an HTTP endpoint and return its status, headers and body. Use it to "
        "read from or write to any REST API, webhook or JSON feed that does not "
        "have a more specific agent. JSON responses are parsed automatically."
    ),
    tags=["core", "http"],
    credential_types=["api_key", "bearer", "basic"],
)
class HttpRequest(Agent):
    class Config(BaseModel):
        method: Literal["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD"] = "GET"
        timeout_s: float | None = Field(None, gt=0, le=600)
        follow_redirects: bool = True
        #: How the credential, if any, is presented.
        auth_style: Literal["bearer", "header", "query", "none"] = "bearer"
        auth_name: str = Field(
            "Authorization",
            description="Header or query parameter name when auth_style is header/query",
        )
        raise_for_status: bool = Field(
            True, description="Fail the node on a 4xx or 5xx rather than returning it"
        )

    class Input(BaseModel):
        url: str = Field(description="Full URL including scheme")
        headers: dict[str, str] = Field(default_factory=dict)
        params: dict[str, Any] = Field(default_factory=dict, description="Query string values")
        json_body: Any = Field(None, description="Sent as a JSON body when set")
        text_body: str | None = Field(None, description="Sent as a raw body when set")

    class Output(BaseModel):
        status: int
        ok: bool
        headers: dict[str, str]
        json_body: Any = Field(None, description="Parsed body when the response is JSON", json_schema_extra=BUNDLE)
        text: str = Field("", description="Raw body text, truncated if very large")
        truncated: bool = False
        url: str = Field(description="Final URL, after any redirects")
        elapsed_ms: float

    async def run(self, i: Input, cfg: Config, ctx: RunContext) -> Output:
        headers = dict(i.headers)
        params = dict(i.params)

        if ctx.credential_id:
            secret = ctx.credential(ctx.credential_id)
            if cfg.auth_style == "bearer":
                headers.setdefault("Authorization", f"Bearer {secret}")
            elif cfg.auth_style == "header":
                headers.setdefault(cfg.auth_name, secret)
            elif cfg.auth_style == "query":
                params.setdefault(cfg.auth_name, secret)

        timeout = cfg.timeout_s or ctx.settings.http_timeout_s
        ctx.log(f"{cfg.method} {i.url}")

        # Timed here rather than read from response.elapsed, which is only
        # populated once the response has been read and is an httpx internal.
        started = time.monotonic()

        try:
            async with httpx.AsyncClient(
                timeout=timeout, follow_redirects=cfg.follow_redirects
            ) as client:
                response = await client.request(
                    cfg.method,
                    i.url,
                    headers=headers or None,
                    params=params or None,
                    json=i.json_body if i.json_body is not None else None,
                    content=i.text_body if i.text_body is not None else None,
                )
        except httpx.TimeoutException as exc:
            raise AgentFailed(f"{i.url} did not respond within {timeout}s") from exc
        except httpx.RequestError as exc:
            raise AgentFailed(f"could not reach {i.url}: {exc}") from exc

        elapsed_ms = (time.monotonic() - started) * 1000

        text = response.text
        truncated = len(text) > MAX_BODY_CHARS
        if truncated:
            ctx.log(
                f"response body was {len(text)} characters; truncated to {MAX_BODY_CHARS}",
                level="warning",
            )
            text = text[:MAX_BODY_CHARS]

        parsed: Any = None
        content_type = response.headers.get("content-type", "")
        if "json" in content_type and not truncated:
            try:
                parsed = response.json()
            except ValueError:
                ctx.log("content-type said JSON but the body did not parse", level="warning")

        ctx.log(f"{response.status_code} in {elapsed_ms:.0f}ms")

        if cfg.raise_for_status and response.is_error:
            preview = text[:300]
            raise AgentFailed(f"{i.url} returned {response.status_code}: {preview}")

        return self.Output(
            status=response.status_code,
            ok=not response.is_error,
            headers=dict(response.headers),
            json_body=parsed,
            text=text,
            truncated=truncated,
            url=str(response.url),
            elapsed_ms=elapsed_ms,
        )
