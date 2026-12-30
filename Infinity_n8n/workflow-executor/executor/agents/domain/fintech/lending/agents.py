"""Loan and repayment arithmetic."""

from __future__ import annotations

import re
from datetime import date, datetime
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Any, Literal

from pydantic import BaseModel, Field

from executor.context import RunContext
from executor.errors import AgentFailed
from executor.registry import Agent, agent

DOMAIN = "fintech"
SUBDOMAIN = "lending"


def _money(value: Any, field: str) -> Decimal:
    """Parse an amount without ever going through a float."""
    try:
        return Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError) as exc:
        raise AgentFailed(f"{field} is not a valid amount: {value!r}") from exc


def _round(value: Decimal, places: int = 2) -> Decimal:
    return value.quantize(Decimal(10) ** -places, rounding=ROUND_HALF_UP)


# --------------------------------------------------------------------------- #
# Instrument validation
# --------------------------------------------------------------------------- #


@agent(
    name="amortization_schedule",
    domain=DOMAIN,
    subdomain=SUBDOMAIN,
    aliases=['emi', 'loan', 'mortgage', 'repayment'],
    description=(
        "Work out a loan's full repayment schedule: the fixed instalment, and the "
        "split between interest and principal for every period. Use it for quotes, "
        "statements, or to check what a borrower actually owes at a given point."
    ),
    tags=["fintech", "lending", "calculation"],
)
class AmortizationSchedule(Agent):
    class Config(BaseModel):
        periods_per_year: int = Field(12, ge=1, le=365)
        max_periods: int = Field(600, ge=1, le=1200, description="Guards against a runaway term")

    class Input(BaseModel):
        principal: float | str = Field(description="Amount borrowed")
        annual_rate_percent: float | str = Field(description="Nominal annual rate, e.g. 7.5")
        periods: int = Field(ge=1, description="Number of instalments")

    class Output(BaseModel):
        instalment: str = Field(description="The fixed payment, as a decimal string")
        total_paid: str
        total_interest: str
        schedule: list[dict[str, Any]]

    async def run(self, i: Input, cfg: Config, ctx: RunContext) -> Output:
        if i.periods > cfg.max_periods:
            raise AgentFailed(f"{i.periods} periods exceeds max_periods={cfg.max_periods}")

        principal = _money(i.principal, "principal")
        annual = _money(i.annual_rate_percent, "annual_rate_percent")
        rate = annual / Decimal(100) / Decimal(cfg.periods_per_year)
        n = i.periods

        if rate == 0:
            instalment = _round(principal / n)
        else:
            factor = (Decimal(1) + rate) ** n
            instalment = _round(principal * rate * factor / (factor - Decimal(1)))

        balance = principal
        schedule: list[dict[str, Any]] = []
        total_interest = Decimal(0)

        for period in range(1, n + 1):
            interest = _round(balance * rate)
            principal_part = instalment - interest

            # Rounding leaves a few pence unaccounted across the term; the last
            # instalment absorbs it so the balance lands exactly on zero.
            if period == n:
                principal_part = balance
                payment = _round(principal_part + interest)
            else:
                payment = instalment

            balance = _round(balance - principal_part)
            total_interest += interest
            schedule.append(
                {
                    "period": period,
                    "payment": str(payment),
                    "interest": str(interest),
                    "principal": str(_round(principal_part)),
                    "balance": str(balance),
                }
            )

        ctx.log(f"{n} instalments of {instalment}")
        return self.Output(
            instalment=str(instalment),
            total_paid=str(_round(principal + total_interest)),
            total_interest=str(_round(total_interest)),
            schedule=schedule,
        )
