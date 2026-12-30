"""The shared body of every provider-backed agent.

One request builder, used by the payment, ERP, carrier, storefront and health
connector agents. They differ in which family of profiles they offer and what
their descriptions say; the mechanics of "resolve a profile, fill a path,
authenticate, send, report" are identical and live here once.
"""

from __future__ import annotations

import re
from typing import Any

import httpx
from infinity_shared.manifest import BUNDLE
from pydantic import BaseModel, Field

from executor.connectors import CONNECTORS, Connector, connectors_for
from executor.context import RunContext
from executor.errors import AgentFailed

__all__ = ["ConnectorInput", "ConnectorOutput", "call_provider"]

MAX_BODY_CHARS = 500_000


class ConnectorInput(BaseModel):
    """What every connector agent takes."""

    object: str = Field(
        "",
        description=(
            "The resource being acted on, e.g. purchaseOrders, workers, products. "
            "Required by providers whose paths include one."
        ),
    )
    id: str = Field("", description="Record identifier, for operations that address one")
    query: dict[str, Any] = Field(default_factory=dict, description="Query string values")
    body: Any = Field(None, description="Sent as a JSON body for writes")
    headers: dict[str, str] = Field(default_factory=dict, description="Extra headers")
    path_values: dict[str, str] = Field(
        default_factory=dict,
        description="Fills remaining placeholders in a provider's base URL or path, e.g. host, tenant",
    )


class ConnectorOutput(BaseModel):
    provider: str
    operation: str
    status: int
    ok: bool
    data: Any = Field(None, description="Parsed body when the response is JSON", json_schema_extra=BUNDLE)
    text: str = Field("", description="Raw body, truncated if very large")
    url: str = Field(description="What was actually called, with any secrets removed")


def _fill(template: str, values: dict[str, str], where: str) -> str:
    """Substitute {placeholders}, reporting what is missing rather than sending a broken URL."""
    missing = [
        name
        for name in re.findall(r"\{(\w+)\}", template)
        if name not in values or not str(values[name]).strip()
    ]
    if missing:
        raise AgentFailed(
            f"{where} needs {', '.join(sorted(set(missing)))}. Supply them in "
            f"path_values, or in `object` / `id` where those are the placeholders."
        )
    return template.format(**values)


def resolve(family: str, provider: str) -> Connector:
    available = connectors_for(family)
    connector = available.get(provider) or CONNECTORS.get(provider)

    if connector is None or connector.family != family:
        known = ", ".join(sorted(available))
        raise AgentFailed(
            f"no {family} provider called {provider!r}. Configured: {known}. "
            f"If yours is not listed, use http_request -- this agent is a shaped "
            f"call, not the only way to reach an API."
        )
    return connector


async def call_provider(
    *,
    family: str,
    provider: str,
    operation: str,
    method: str,
    payload: ConnectorInput,
    ctx: RunContext,
    timeout_s: float,
    base_url_override: str = "",
) -> ConnectorOutput:
    connector = resolve(family, provider)

    path = connector.path_for(operation)
    if path is None:
        supported = ", ".join(sorted(connector.operations)) or "none"
        raise AgentFailed(
            f"{connector.label} has no {operation!r} operation in this profile. "
            f"It supports: {supported}. Anything else is still reachable with "
            f"http_request."
        )

    values = {
        **payload.path_values,
        **({"object": payload.object} if payload.object else {}),
        **({"id": payload.id} if payload.id else {}),
    }
    base = base_url_override or connector.base_url
    url = _fill(base, values, f"{connector.label}'s base URL") + _fill(
        path, values, f"the {operation} path"
    )

    headers = dict(payload.headers)
    query = dict(payload.query)

    if connector.auth_style != "none":
        if not ctx.credential_id:
            raise AgentFailed(
                f"{connector.label} needs a credential. Declare one on the workflow "
                f"and set credential_id on this node -- the secret is resolved here, "
                f"never carried in the graph."
            )
        secret = ctx.credential(ctx.credential_id)
        if connector.auth_style == "bearer":
            headers.setdefault("Authorization", f"Bearer {secret}")
        elif connector.auth_style == "basic":
            # Already-encoded credentials are passed through; a raw "user:pass"
            # is encoded here so callers do not have to think about it.
            if secret.lower().startswith("basic "):
                headers.setdefault("Authorization", secret)
            else:
                import base64

                encoded = base64.b64encode(secret.encode()).decode()
                headers.setdefault("Authorization", f"Basic {encoded}")
        elif connector.auth_style == "header":
            headers.setdefault(connector.auth_header, secret)
        elif connector.auth_style == "query":
            query.setdefault(connector.auth_header, secret)

    if connector.notes:
        ctx.log(f"{connector.label}: {connector.notes}")
    ctx.log(f"{method} {url}")

    try:
        async with httpx.AsyncClient(timeout=timeout_s, follow_redirects=True) as client:
            response = await client.request(
                method,
                url,
                headers=headers or None,
                params=query or None,
                json=payload.body if payload.body is not None else None,
            )
    except httpx.TimeoutException as exc:
        raise AgentFailed(f"{connector.label} did not respond within {timeout_s}s") from exc
    except httpx.RequestError as exc:
        raise AgentFailed(f"could not reach {connector.label}: {exc}") from exc

    text = response.text[:MAX_BODY_CHARS]
    data: Any = None
    if "json" in response.headers.get("content-type", ""):
        try:
            data = response.json()
        except ValueError:
            ctx.log("content-type said JSON but the body did not parse", level="warning")

    ctx.log(f"{response.status_code} from {connector.label}")
    if response.is_error:
        raise AgentFailed(
            f"{connector.label} returned {response.status_code}: {text[:300]}"
        )

    # The query string can carry an API key for query-auth providers, so the
    # reported URL is the path only -- node outputs are shown in the UI and kept
    # for the life of the run.
    safe_url = str(response.url).split("?")[0]

    return ConnectorOutput(
        provider=connector.key,
        operation=operation,
        status=response.status_code,
        ok=not response.is_error,
        data=data,
        text=text,
        url=safe_url,
    )
