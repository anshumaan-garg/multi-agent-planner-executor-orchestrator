"""Storefront reads and writes, with the platform chosen by configuration.

Shopify, WooCommerce and BigCommerce all expose products, orders and
customers as addressable resources. The object name differs; the shape of
the call does not."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from executor.agents.connector_agent import ConnectorInput, ConnectorOutput, call_provider
from executor.connectors import connectors_for, describe_connectors, family_aliases
from executor.context import RunContext
from executor.registry import Agent, agent

DOMAIN = "ecommerce"
SUBDOMAIN = "catalog"

PROVIDERS = sorted(connectors_for("storefront"))
METHODS = {'query': 'GET', 'get': 'GET', 'create': 'POST', 'update': 'PUT'}


@agent(
    name="storefront_request",
    domain=DOMAIN,
    subdomain=SUBDOMAIN,
    aliases=family_aliases("storefront"),
    description=(
        "Read or write products, orders and customers on a storefront "
        f"({describe_connectors('storefront')}). Use it to sync a catalogue, "
        "fetch orders, or update stock. Set `object` to the resource you want."
    ),
    tags=['ecommerce', 'catalogue', 'integration'],
    credential_types=["bearer", "basic", "api_key"],
)
class StorefrontRequest(Agent):
    """A shaped storefront call.\n\n    Set `object` to the resource -- products, orders, customers -- and the\n    operation to what you are doing with it. Write operations against a live\n    store should carry a business key you can search on, so a retry can check\n    before it creates a duplicate."""

    class Config(BaseModel):
        provider: Literal[tuple(PROVIDERS)] = Field(  # type: ignore[valid-type]
            PROVIDERS[0], description="Which service to call"
        )
        operation: Literal["query", "get", "create", "update"] = "query"
        base_url: str = Field(
            "", description="Overrides the profile's base URL, for a private host"
        )
        timeout_s: float = Field(45.0, gt=0, le=300)

    class Input(ConnectorInput):
        pass

    class Output(ConnectorOutput):
        pass

    async def run(self, i: Input, cfg: Config, ctx: RunContext) -> Output:
        result = await call_provider(
            family="storefront",
            provider=cfg.provider,
            operation=cfg.operation,
            method=METHODS[cfg.operation],
            payload=i,
            ctx=ctx,
            timeout_s=cfg.timeout_s,
            base_url_override=cfg.base_url,
        )
        return self.Output(**result.model_dump())
