"""Reconciliation and transaction categorisation."""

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
SUBDOMAIN = "accounting"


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
    name="reconcile_transactions",
    domain=DOMAIN,
    subdomain=SUBDOMAIN,
    aliases=['reconciliation', 'bank statement', 'ledger', 'quickbooks', 'xero', 'tally'],
    description=(
        "Match two lists of transactions -- a ledger against a bank feed, say -- "
        "and report what matched, what only one side has, and what nearly matched. "
        "Use it as the core of any reconciliation; the unmatched remainder is the "
        "output that matters."
    ),
    tags=["fintech", "accounting", "reconciliation"],
)
class ReconcileTransactions(Agent):
    class Config(BaseModel):
        amount_field: str = "amount"
        date_field: str = "date"
        reference_field: str = Field(
            "reference", description="Matched exactly first, when both sides have one"
        )
        date_tolerance_days: int = Field(
            2, ge=0, le=30, description="Settlement usually lags the ledger by a day or two"
        )
        amount_tolerance: float = Field(
            0.0, ge=0, description="Absolute tolerance, for fees and rounding"
        )

    class Input(BaseModel):
        left: list[dict[str, Any]] = Field(description="Your records, e.g. the ledger")
        right: list[dict[str, Any]] = Field(description="The other side, e.g. the bank feed")

    class Output(BaseModel):
        matched: list[dict[str, Any]]
        only_left: list[dict[str, Any]]
        only_right: list[dict[str, Any]]
        matched_count: int
        unmatched_count: int

    async def run(self, i: Input, cfg: Config, ctx: RunContext) -> Output:
        remaining = list(enumerate(i.right))
        matched: list[dict[str, Any]] = []
        only_left: list[dict[str, Any]] = []
        used: set[int] = set()

        def parse_date(row: dict[str, Any]) -> date | None:
            raw = row.get(cfg.date_field)
            if not raw:
                return None
            try:
                return datetime.fromisoformat(str(raw)[:10]).date()
            except ValueError:
                return None

        tolerance = _money(cfg.amount_tolerance, "amount_tolerance")

        for row in i.left:
            reference = row.get(cfg.reference_field)
            partner: dict[str, Any] | None = None
            how = ""

            # An exact reference match is the strongest signal, so it is tried
            # first and never overridden by a looser amount/date match.
            if reference:
                for index, candidate in remaining:
                    if index in used:
                        continue
                    if candidate.get(cfg.reference_field) == reference:
                        partner, how = candidate, "reference"
                        used.add(index)
                        break

            if partner is None:
                amount = _money(row.get(cfg.amount_field, 0), cfg.amount_field)
                row_date = parse_date(row)
                for index, candidate in remaining:
                    if index in used:
                        continue
                    other = _money(candidate.get(cfg.amount_field, 0), cfg.amount_field)
                    if abs(amount - other) > tolerance:
                        continue
                    other_date = parse_date(candidate)
                    if row_date and other_date:
                        if abs((row_date - other_date).days) > cfg.date_tolerance_days:
                            continue
                    partner, how = candidate, "amount and date"
                    used.add(index)
                    break

            if partner is None:
                only_left.append(row)
            else:
                matched.append({"left": row, "right": partner, "matched_on": how})

        only_right = [row for index, row in remaining if index not in used]

        ctx.log(
            f"{len(matched)} matched, {len(only_left)} only on the left, "
            f"{len(only_right)} only on the right"
        )
        return self.Output(
            matched=matched,
            only_left=only_left,
            only_right=only_right,
            matched_count=len(matched),
            unmatched_count=len(only_left) + len(only_right),
        )


@agent(
    name="categorize_transaction",
    domain=DOMAIN,
    subdomain=SUBDOMAIN,
    aliases=['bookkeeping', 'expense', 'chart of accounts', 'quickbooks', 'xero'],
    description=(
        "Sort a bank or card transaction into an accounting category from its "
        "description and merchant. Use it for bookkeeping and expense workflows, "
        "where a person would otherwise assign every line by hand."
    ),
    tags=["fintech", "accounting", "llm"],
)
class CategorizeTransaction(Agent):
    DEFAULT_CATEGORIES = [
        "income", "software", "hardware", "travel", "meals", "office",
        "professional_services", "marketing", "payroll", "taxes", "rent",
        "utilities", "bank_fees", "transfer", "other",
    ]

    class Config(BaseModel):
        model: str | None = None
        categories: list[str] = Field(
            default_factory=lambda: CategorizeTransaction.DEFAULT_CATEGORIES,
            min_length=2,
        )
        hint: str | None = Field(None, description="Anything specific to this business")

    class Input(BaseModel):
        description: str = Field(min_length=1)
        merchant: str = ""
        amount: float | str | None = None

    class Output(BaseModel):
        category: str
        confidence: float = Field(ge=0, le=1)
        reasoning: str = ""

    async def run(self, i: Input, cfg: Config, ctx: RunContext) -> Output:
        from infinity_shared.llm import system, user

        gate = ctx.llm()
        model = cfg.model or gate.model

        # Constrained to the configured list, so the model cannot invent a
        # category the downstream ledger has no account for.
        schema = {
            "title": "Category",
            "type": "object",
            "properties": {
                "category": {"type": "string", "enum": cfg.categories},
                "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                "reasoning": {"type": "string"},
            },
            "required": ["category", "confidence", "reasoning"],
            "additionalProperties": False,
        }

        detail = f"Merchant: {i.merchant}\n" if i.merchant else ""
        if i.amount is not None:
            detail += f"Amount: {i.amount}\n"
        guidance = f"\n{cfg.hint}" if cfg.hint else ""

        async with gate.acquire() as provider:
            try:
                result = await provider.complete_json(
                    [
                        system(
                            "Assign the transaction to exactly one accounting category "
                            f"from: {', '.join(cfg.categories)}. If it is genuinely "
                            f"unclear, choose the closest and say so with a low "
                            f"confidence.{guidance}"
                        ),
                        user(f"{detail}Description: {i.description}"),
                    ],
                    model=model,
                    json_schema=schema,
                    temperature=0.0,
                )
            except Exception as exc:
                raise AgentFailed(f"{model}: {exc}") from exc

        if not isinstance(result, dict) or result.get("category") not in cfg.categories:
            raise AgentFailed(f"the model returned {result!r}, which is not a configured category")

        ctx.log(f"{result['category']} ({float(result.get('confidence', 0)):.0%})")
        return self.Output(
            category=result["category"],
            confidence=float(result.get("confidence", 0)),
            reasoning=result.get("reasoning", ""),
        )
