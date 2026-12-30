"""Inventory: reorder points and safety stock.

Standard formulas, with the variance term kept rather than dropped. That term is
the whole point: a supplier averaging seven days but occasionally taking twenty
needs stock sized for the twenty, and a reorder point built on the average alone
will stock out roughly half the time it matters.
"""

from __future__ import annotations

import math
from typing import Any

from pydantic import BaseModel, Field

from executor.context import RunContext
from executor.registry import Agent, agent

DOMAIN = "logistics"
SUBDOMAIN = "inventory"

#: Service level to z-score. Interpolating a normal inverse CDF is overkill when
#: three or four choices cover every real decision.
Z_SCORES = {0.50: 0.00, 0.80: 0.84, 0.90: 1.28, 0.95: 1.65, 0.975: 1.96, 0.99: 2.33, 0.999: 3.09}


@agent(
    name="calculate_reorder_point",
    domain=DOMAIN,
    subdomain=SUBDOMAIN,
    aliases=["reorder point", "safety stock", "rop", "replenishment", "min max", "eoq"],
    description=(
        "Work out the reorder point and safety stock for a SKU from its demand and "
        "lead time, including how much both vary. Use it to decide when to reorder. "
        "Sizing on averages alone is what causes stockouts."
    ),
    tags=["logistics", "inventory", "calculation"],
)
class CalculateReorderPoint(Agent):
    class Config(BaseModel):
        service_level: float = Field(
            0.95,
            ge=0.5,
            le=0.999,
            description="Probability of not stocking out during lead time",
        )
        include_eoq: bool = Field(
            False, description="Also compute economic order quantity, if costs are given"
        )

    class Input(BaseModel):
        average_daily_demand: float = Field(ge=0)
        demand_std_dev: float = Field(
            0, ge=0, description="Day-to-day variation in demand. Zero assumes it is steady."
        )
        average_lead_time_days: float = Field(gt=0)
        lead_time_std_dev: float = Field(
            0, ge=0, description="Variation in supplier lead time. This is the term that matters."
        )
        current_stock: float | None = Field(None, ge=0)
        order_cost: float | None = Field(None, ge=0, description="Cost of placing one order")
        holding_cost_per_unit_year: float | None = Field(None, gt=0)

    class Output(BaseModel):
        reorder_point: float
        safety_stock: float
        lead_time_demand: float
        should_reorder: bool | None = Field(
            None, description="Only answered when current_stock was supplied"
        )
        economic_order_quantity: float | None = None
        service_level_used: float
        z_score: float
        notes: list[str]

    async def run(self, i: Input, cfg: Config, ctx: RunContext) -> Output:
        # Nearest tabulated service level, reported back so the number is traceable.
        level = min(Z_SCORES, key=lambda candidate: abs(candidate - cfg.service_level))
        z = Z_SCORES[level]
        notes: list[str] = []

        if abs(level - cfg.service_level) > 0.001:
            notes.append(
                f"service level rounded from {cfg.service_level} to {level}, "
                f"the nearest tabulated value"
            )

        lead_demand = i.average_daily_demand * i.average_lead_time_days

        # The standard combined formula: demand variance over the lead time, plus
        # demand-squared times lead time variance.
        variance = (
            i.average_lead_time_days * i.demand_std_dev**2
            + (i.average_daily_demand**2) * i.lead_time_std_dev**2
        )
        safety = z * math.sqrt(variance)

        if i.demand_std_dev == 0 and i.lead_time_std_dev == 0:
            notes.append(
                "no variation was supplied, so safety stock is zero -- this reorder "
                "point only holds if demand and lead time really are steady"
            )

        reorder_point = lead_demand + safety

        should_reorder: bool | None = None
        if i.current_stock is not None:
            should_reorder = i.current_stock <= reorder_point
            if should_reorder:
                notes.append(
                    f"stock ({i.current_stock}) is at or below the reorder point -- "
                    f"propose a purchase order for approval"
                )

        eoq: float | None = None
        if cfg.include_eoq:
            if i.order_cost and i.holding_cost_per_unit_year:
                annual = i.average_daily_demand * 365
                eoq = math.sqrt(2 * annual * i.order_cost / i.holding_cost_per_unit_year)
            else:
                notes.append("EOQ needs both order_cost and holding_cost_per_unit_year")

        ctx.log(f"reorder at {reorder_point:.1f} (safety {safety:.1f})")
        return self.Output(
            reorder_point=round(reorder_point, 2),
            safety_stock=round(safety, 2),
            lead_time_demand=round(lead_demand, 2),
            should_reorder=should_reorder,
            economic_order_quantity=round(eoq, 2) if eoq is not None else None,
            service_level_used=level,
            z_score=z,
            notes=notes,
        )


@agent(
    name="detect_stock_issues",
    domain=DOMAIN,
    subdomain=SUBDOMAIN,
    aliases=["stockout", "overstock", "dead stock", "slow moving", "stock alert"],
    description=(
        "Scan stock levels against demand and flag what needs attention -- about to "
        "run out, sitting too long, or not moving at all. Use it for a daily "
        "inventory review, to produce a list a planner acts on."
    ),
    tags=["logistics", "inventory", "monitoring"],
)
class DetectStockIssues(Agent):
    class Config(BaseModel):
        sku_field: str = "sku"
        stock_field: str = "stock"
        demand_field: str = Field("daily_demand", description="Units per day")
        low_days_cover: float = Field(
            7.0, ge=0, description="Below this many days of cover, flag it as low"
        )
        overstock_days_cover: float = Field(
            120.0, gt=0, description="Above this many days of cover, flag it as overstocked"
        )

    class Input(BaseModel):
        items: list[dict[str, Any]] = Field(min_length=1)

    class Output(BaseModel):
        low: list[dict[str, Any]]
        overstocked: list[dict[str, Any]]
        dead: list[dict[str, Any]] = Field(description="Stock on hand with no demand at all")
        healthy_count: int

    async def run(self, i: Input, cfg: Config, ctx: RunContext) -> Output:
        low: list[dict[str, Any]] = []
        over: list[dict[str, Any]] = []
        dead: list[dict[str, Any]] = []
        healthy = 0

        for row in i.items:
            sku = row.get(cfg.sku_field, "?")
            stock = float(row.get(cfg.stock_field, 0) or 0)
            demand = float(row.get(cfg.demand_field, 0) or 0)

            if demand <= 0:
                # No demand and no stock is not a problem; no demand with stock
                # tied up in it is.
                if stock > 0:
                    dead.append({"sku": sku, "stock": stock, "reason": "no recorded demand"})
                else:
                    healthy += 1
                continue

            cover = stock / demand
            entry = {"sku": sku, "stock": stock, "days_cover": round(cover, 1)}

            if cover <= cfg.low_days_cover:
                low.append({**entry, "reason": f"{cover:.1f} days of cover left"})
            elif cover >= cfg.overstock_days_cover:
                over.append({**entry, "reason": f"{cover:.0f} days of cover held"})
            else:
                healthy += 1

        ctx.log(
            f"{len(low)} low, {len(over)} overstocked, {len(dead)} not moving, "
            f"{healthy} fine"
        )
        return self.Output(
            low=sorted(low, key=lambda row: row["days_cover"]),
            overstocked=sorted(over, key=lambda row: -row["days_cover"]),
            dead=dead,
            healthy_count=healthy,
        )
