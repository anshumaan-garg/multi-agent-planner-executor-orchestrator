"""ERP operations, with the system chosen by configuration.

There is one agent here, not one per ERP. Oracle Fusion, Workday, SAP S/4HANA,
NetSuite, Dynamics and the rest all answer the same five moves against different
URLs, and modelling that as five blocks rather than thirty is the only version
that stays current.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from executor.agents.connector_agent import ConnectorInput, ConnectorOutput, call_provider
from executor.connectors import connectors_for, describe_connectors, family_aliases
from executor.context import RunContext
from executor.registry import Agent, agent

DOMAIN = "erp"
SUBDOMAIN = "core"

PROVIDERS = sorted(connectors_for("erp"))
METHODS = {"query": "GET", "get": "GET", "create": "POST", "update": "PATCH"}


@agent(
    name="erp_query",
    domain=DOMAIN,
    subdomain=SUBDOMAIN,
    aliases=family_aliases("erp"),
    description=(
        "Read or write a record in an ERP or HR system -- Oracle Fusion, Workday, "
        f"SAP, NetSuite, Dynamics and others ({describe_connectors('erp')}). Use it "
        "whenever a workflow needs data from a system of record. Pick the provider "
        "in config; the operations are the same across all of them."
    ),
    tags=["erp", "integration"],
    credential_types=["bearer", "basic", "api_key"],
)
class ErpQuery(Agent):
    """One agent, many systems.

    If a request names a product with no profile here, that is not a dead end:
    the same call is available through ``http_request``, and adding the profile
    is a dict entry in ``executor/connectors.py``.
    """

    class Config(BaseModel):
        provider: Literal[tuple(PROVIDERS)] = Field(  # type: ignore[valid-type]
            PROVIDERS[0], description="Which system of record"
        )
        operation: Literal["query", "get", "create", "update"] = "query"
        base_url: str = Field(
            "", description="Overrides the profile's base URL, for a private host"
        )
        timeout_s: float = Field(60.0, gt=0, le=300)

    class Input(ConnectorInput):
        pass

    class Output(ConnectorOutput):
        pass

    async def run(self, i: Input, cfg: Config, ctx: RunContext) -> Output:
        result = await call_provider(
            family="erp",
            provider=cfg.provider,
            operation=cfg.operation,
            method=METHODS[cfg.operation],
            payload=i,
            ctx=ctx,
            timeout_s=cfg.timeout_s,
            base_url_override=cfg.base_url,
        )
        return self.Output(**result.model_dump())
