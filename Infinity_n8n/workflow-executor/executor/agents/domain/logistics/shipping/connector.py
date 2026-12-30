"""Carrier tracking and rating, with the carrier chosen by configuration.

FedEx, UPS, DHL, Delhivery, Blue Dart, Shiprocket and AfterShip differ in
URL and in the vocabulary of their status fields, not in what a workflow
asks them. AfterShip is worth knowing about: it aggregates most of the
others, which is often simpler than maintaining a profile per carrier."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from executor.agents.connector_agent import ConnectorInput, ConnectorOutput, call_provider
from executor.connectors import connectors_for, describe_connectors, family_aliases
from executor.context import RunContext
from executor.registry import Agent, agent

DOMAIN = "logistics"
SUBDOMAIN = "shipping"

PROVIDERS = sorted(connectors_for("carrier"))
METHODS = {'track': 'GET', 'rate': 'POST'}


@agent(
    name="carrier_tracking",
    domain=DOMAIN,
    subdomain=SUBDOMAIN,
    aliases=family_aliases("carrier"),
    description=(
        "Track a shipment or fetch a rate from a carrier "
        f"({describe_connectors('carrier')}). Use it to check where a parcel is "
        "or what a shipment will cost. Carriers use different status words, so "
        "normalise them before branching on the result."
    ),
    tags=['logistics', 'shipping', 'integration'],
    credential_types=["bearer", "basic", "api_key"],
)
class CarrierTracking(Agent):
    """A shaped carrier call.\n\n    Carriers rate-limit hard. Track a batch in one scheduled pass rather\n    than fanning one call per shipment out of a foreach -- a throttled\n    workflow looks broken when it is only being polite."""

    class Config(BaseModel):
        provider: Literal[tuple(PROVIDERS)] = Field(  # type: ignore[valid-type]
            PROVIDERS[0], description="Which service to call"
        )
        operation: Literal["track", "rate"] = "track"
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
            family="carrier",
            provider=cfg.provider,
            operation=cfg.operation,
            method=METHODS[cfg.operation],
            payload=i,
            ctx=ctx,
            timeout_s=cfg.timeout_s,
            base_url_override=cfg.base_url,
        )
        return self.Output(**result.model_dump())
