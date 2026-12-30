"""Transaction monitoring."""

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
SUBDOMAIN = "risk"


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
    name="detect_transaction_anomalies",
    domain=DOMAIN,
    subdomain=SUBDOMAIN,
    aliases=['fraud', 'aml', 'anomaly', 'velocity', 'suspicious activity'],
    description=(
        "Flag transactions that stand out from a history -- unusual amounts, bursts "
        "of activity, odd hours, new counterparties. Use it to produce a review "
        "queue. It scores and explains; it does not block anything."
    ),
    tags=["fintech", "risk", "monitoring"],
)
class DetectTransactionAnomalies(Agent):
    class Config(BaseModel):
        amount_field: str = "amount"
        timestamp_field: str = "timestamp"
        counterparty_field: str = "counterparty"
        amount_sigma: float = Field(
            3.0, ge=1, le=10, description="Standard deviations before an amount is unusual"
        )
        velocity_count: int = Field(5, ge=2, description="Transactions within the window")
        velocity_window_minutes: int = Field(10, ge=1)
        unusual_hours: list[int] = Field(
            default_factory=lambda: [0, 1, 2, 3, 4], description="Hours treated as odd"
        )

    class Input(BaseModel):
        transactions: list[dict[str, Any]] = Field(description="The ones being checked")
        history: list[dict[str, Any]] = Field(
            default_factory=list,
            description="Prior transactions used as the baseline. Without it, only "
            "rules that need no baseline apply.",
        )

    class Output(BaseModel):
        flagged: list[dict[str, Any]] = Field(
            description="Each with the reasons that flagged it and a score from 0 to 1"
        )
        clean_count: int
        baseline_used: bool

    async def run(self, i: Input, cfg: Config, ctx: RunContext) -> Output:
        amounts = [
            float(_money(row.get(cfg.amount_field, 0), cfg.amount_field))
            for row in i.history
            if row.get(cfg.amount_field) is not None
        ]
        baseline = len(amounts) >= 5

        mean = sum(amounts) / len(amounts) if baseline else 0.0
        variance = (
            sum((value - mean) ** 2 for value in amounts) / len(amounts) if baseline else 0.0
        )
        deviation = variance**0.5

        known = {
            row.get(cfg.counterparty_field)
            for row in i.history
            if row.get(cfg.counterparty_field)
        }

        def stamp(row: dict[str, Any]) -> datetime | None:
            raw = row.get(cfg.timestamp_field)
            if not raw:
                return None
            try:
                return datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
            except ValueError:
                return None

        times = sorted(t for t in (stamp(row) for row in i.transactions) if t)
        flagged: list[dict[str, Any]] = []

        for row in i.transactions:
            reasons: list[str] = []
            score = 0.0
            amount = float(_money(row.get(cfg.amount_field, 0), cfg.amount_field))

            if baseline and deviation > 0:
                sigma = abs(amount - mean) / deviation
                if sigma >= cfg.amount_sigma:
                    reasons.append(f"amount is {sigma:.1f} standard deviations from usual")
                    score = max(score, min(1.0, sigma / (cfg.amount_sigma * 2)))

            when = stamp(row)
            if when:
                if when.hour in cfg.unusual_hours:
                    reasons.append(f"took place at {when.hour:02d}:00")
                    score = max(score, 0.4)

                nearby = sum(
                    1
                    for other in times
                    if abs((other - when).total_seconds()) <= cfg.velocity_window_minutes * 60
                )
                if nearby >= cfg.velocity_count:
                    reasons.append(
                        f"{nearby} transactions within {cfg.velocity_window_minutes} minutes"
                    )
                    score = max(score, 0.7)

            counterparty = row.get(cfg.counterparty_field)
            if known and counterparty and counterparty not in known:
                reasons.append(f"first transaction with {counterparty}")
                score = max(score, 0.3)

            if reasons:
                flagged.append(
                    {"transaction": row, "reasons": reasons, "score": round(score, 2)}
                )

        if not baseline:
            ctx.log(
                "fewer than five history rows, so amount and counterparty rules were "
                "skipped -- only timing rules applied",
                level="warning",
            )

        ctx.log(f"{len(flagged)} of {len(i.transactions)} flagged for review")
        return self.Output(
            flagged=sorted(flagged, key=lambda row: -row["score"]),
            clean_count=len(i.transactions) - len(flagged),
            baseline_used=baseline,
        )
