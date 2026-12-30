"""Clinical and drug reference lookups.

FHIR covers most EHR vendors, because Epic, Cerner and the rest expose R4 --
one profile with the host pointed at the vendor. RxNorm and openFDA are
public drug references.

These are lookups against a source, which is the entire point: a code or an
interaction recalled by a model rather than retrieved is a clinical hazard
wearing the shape of an answer."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from executor.agents.connector_agent import ConnectorInput, ConnectorOutput, call_provider
from executor.connectors import connectors_for, describe_connectors, family_aliases
from executor.context import RunContext
from executor.registry import Agent, agent

DOMAIN = "healthcare"
SUBDOMAIN = "pharmacy"

PROVIDERS = sorted(connectors_for("health"))
METHODS = {'query': 'GET', 'get': 'GET', 'create': 'POST'}


@agent(
    name="health_reference_lookup",
    domain=DOMAIN,
    subdomain=SUBDOMAIN,
    aliases=family_aliases("health"),
    description=(
        "Look up a clinical or drug reference from a named source "
        f"({describe_connectors('health')}). Use it whenever a workflow needs a "
        "code, a label or a resource -- always retrieve these, never let a model "
        "recall them. FHIR covers most EHR vendors; point host at theirs."
    ),
    tags=['healthcare', 'reference', 'integration'],
    credential_types=["bearer", "basic", "api_key"],
)
class HealthReferenceLookup(Agent):
    """A shaped reference lookup.\n\n    Retrieval only. Nothing here decides a dose, substitutes a drug, or\n    judges an interaction -- it fetches what a named source says, and the\n    workflow carries which source it came from."""

    class Config(BaseModel):
        provider: Literal[tuple(PROVIDERS)] = Field(  # type: ignore[valid-type]
            PROVIDERS[0], description="Which service to call"
        )
        operation: Literal["query", "get", "create"] = "query"
        base_url: str = Field(
            "", description="Overrides the profile's base URL, for a private host"
        )
        timeout_s: float = Field(30.0, gt=0, le=300)

    class Input(ConnectorInput):
        pass

    class Output(ConnectorOutput):
        pass

    async def run(self, i: Input, cfg: Config, ctx: RunContext) -> Output:
        result = await call_provider(
            family="health",
            provider=cfg.provider,
            operation=cfg.operation,
            method=METHODS[cfg.operation],
            payload=i,
            ctx=ctx,
            timeout_s=cfg.timeout_s,
            base_url_override=cfg.base_url,
        )
        return self.Output(**result.model_dump())
