"""Payment gateway calls, with the gateway chosen by configuration.

One agent rather than one per gateway. Stripe, Razorpay, PhonePe, Paytm,
Cashfree and Adyen all express the same handful of operations -- create an
intent, read its status, capture, refund -- against different URLs.

Two of these sign every request with a checksum computed from the payload
and a merchant salt. That signature is a preceding step, not something this
profile invents; the agent says so at run time rather than failing opaquely."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from executor.agents.connector_agent import ConnectorInput, ConnectorOutput, call_provider
from executor.connectors import connectors_for, describe_connectors, family_aliases
from executor.context import RunContext
from executor.registry import Agent, agent

DOMAIN = "fintech"
SUBDOMAIN = "payments"

PROVIDERS = sorted(connectors_for("payment"))
METHODS = {'create_payment': 'POST', 'get_payment': 'GET', 'capture_payment': 'POST', 'refund': 'POST', 'list_payments': 'GET'}


@agent(
    name="payment_gateway_request",
    domain=DOMAIN,
    subdomain=SUBDOMAIN,
    aliases=family_aliases("payment"),
    description=(
        "Call a payment gateway to create, check, capture or refund a payment "
        f"({describe_connectors('payment')}). Use it for any money movement; "
        "pick the gateway in config. Always pass an idempotency key in headers "
        "-- this node can be retried."
    ),
    tags=['fintech', 'payments', 'integration'],
    credential_types=["bearer", "basic", "api_key"],
)
class PaymentGatewayRequest(Agent):
    """A shaped gateway call.\n\n    Idempotency is the caller's responsibility and it matters more here than\n    anywhere else in the system: the scheduler retries failed nodes, and a\n    retried capture without an idempotency key is a double charge. Pass one\n    in `headers`, derived from something stable in the order."""

    class Config(BaseModel):
        provider: Literal[tuple(PROVIDERS)] = Field(  # type: ignore[valid-type]
            PROVIDERS[0], description="Which service to call"
        )
        operation: Literal["create_payment", "get_payment", "capture_payment", "refund", "list_payments"] = "get_payment"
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
            family="payment",
            provider=cfg.provider,
            operation=cfg.operation,
            method=METHODS[cfg.operation],
            payload=i,
            ctx=ctx,
            timeout_s=cfg.timeout_s,
            base_url_override=cfg.base_url,
        )
        return self.Output(**result.model_dump())
