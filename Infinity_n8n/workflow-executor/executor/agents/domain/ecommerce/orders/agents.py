"""Cart pricing and stock allocation."""

from __future__ import annotations

from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Any, Literal

from pydantic import BaseModel, Field

from executor.context import RunContext
from executor.errors import AgentFailed
from executor.registry import Agent, agent

DOMAIN = "ecommerce"
SUBDOMAIN = "orders"


def _money(value: Any, field: str) -> Decimal:
    try:
        return Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError) as exc:
        raise AgentFailed(f"{field} is not a valid amount: {value!r}") from exc


def _round(value: Decimal) -> Decimal:
    return value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


@agent(
    name="calculate_cart",
    domain=DOMAIN,
    subdomain=SUBDOMAIN,
    aliases=['cart', 'checkout', 'pricing', 'tax', 'pos'],
    description=(
        "Work out a cart's totals: line subtotals, discounts, tax and shipping, with "
        "every step shown. Use it wherever an order total is needed -- never ask a "
        "language model to add up money."
    ),
    tags=["ecommerce", "pricing", "calculation"],
)
class CalculateCart(Agent):
    class Config(BaseModel):
        currency: str = Field("USD", min_length=3, max_length=3)
        tax_percent: float | str = Field(0, description="Applied to the taxable subtotal")
        tax_on_shipping: bool = Field(False, description="Jurisdiction-dependent")
        # The single most common source of a wrong total, so it is explicit and
        # reported back in the breakdown rather than assumed.
        discount_before_tax: bool = Field(
            True, description="Whether order discounts come off before tax is worked out"
        )
        free_shipping_over: float | str | None = None

    class Item(BaseModel):
        sku: str = ""
        name: str = ""
        unit_price: float | str
        quantity: int = Field(1, ge=1)
        discount_percent: float | str = 0
        taxable: bool = True

    class Input(BaseModel):
        items: list["CalculateCart.Item"] = Field(min_length=1)
        order_discount_percent: float | str = 0
        order_discount_amount: float | str = 0
        shipping: float | str = 0

    class Output(BaseModel):
        currency: str
        subtotal: str
        line_discounts: str
        order_discount: str
        taxable_base: str
        tax: str
        shipping: str
        total: str
        lines: list[dict[str, Any]]
        breakdown: list[str] = Field(description="The steps taken, in order, in plain words")

    async def run(self, i: Input, cfg: Config, ctx: RunContext) -> Output:
        lines: list[dict[str, Any]] = []
        subtotal = Decimal(0)
        line_discounts = Decimal(0)
        taxable_subtotal = Decimal(0)

        for index, item in enumerate(i.items):
            unit = _money(item.unit_price, f"items[{index}].unit_price")
            gross = _round(unit * item.quantity)
            discount = _round(gross * _money(item.discount_percent, "discount_percent") / 100)
            net = gross - discount

            subtotal += gross
            line_discounts += discount
            if item.taxable:
                taxable_subtotal += net

            lines.append(
                {
                    "sku": item.sku,
                    "name": item.name,
                    "quantity": item.quantity,
                    "unit_price": str(unit),
                    "gross": str(gross),
                    "discount": str(discount),
                    "net": str(net),
                    "taxable": item.taxable,
                }
            )

        net_subtotal = subtotal - line_discounts
        order_discount = _round(
            net_subtotal * _money(i.order_discount_percent, "order_discount_percent") / 100
        ) + _money(i.order_discount_amount, "order_discount_amount")
        order_discount = min(order_discount, net_subtotal)

        shipping = _money(i.shipping, "shipping")
        threshold = _money(cfg.free_shipping_over, "free_shipping_over") if cfg.free_shipping_over else None
        if threshold is not None and net_subtotal - order_discount >= threshold:
            shipping = Decimal(0)

        steps = [
            f"line totals: {_round(subtotal)}",
            f"line discounts: -{_round(line_discounts)}",
        ]

        taxable = taxable_subtotal
        if cfg.discount_before_tax and order_discount:
            # Apportioned across the taxable share so a mixed cart is not
            # over-relieved on its taxable portion.
            share = (taxable_subtotal / net_subtotal) if net_subtotal else Decimal(0)
            taxable = taxable_subtotal - _round(order_discount * share)
            steps.append(f"order discount applied before tax: -{_round(order_discount)}")
        elif order_discount:
            steps.append(f"order discount applied after tax: -{_round(order_discount)}")

        if cfg.tax_on_shipping:
            taxable += shipping
            steps.append("shipping is taxable here")

        tax = _round(taxable * _money(cfg.tax_percent, "tax_percent") / 100)
        steps.append(f"tax at {cfg.tax_percent}% on {_round(taxable)}: {tax}")

        total = net_subtotal - order_discount + tax + shipping
        if shipping:
            steps.append(f"shipping: {shipping}")
        steps.append(f"total: {_round(total)}")

        ctx.log(f"{len(lines)} lines, total {_round(total)} {cfg.currency}")
        return self.Output(
            currency=cfg.currency,
            subtotal=str(_round(subtotal)),
            line_discounts=str(_round(line_discounts)),
            order_discount=str(_round(order_discount)),
            taxable_base=str(_round(taxable)),
            tax=str(tax),
            shipping=str(_round(shipping)),
            total=str(_round(total)),
            lines=lines,
            breakdown=steps,
        )


@agent(
    name="check_inventory",
    domain=DOMAIN,
    subdomain=SUBDOMAIN,
    aliases=['stock', 'availability', 'allocation', 'oversell'],
    description=(
        "Compare what an order wants against what stock says is there, and report "
        "what can be fulfilled. Use it before confirming an order -- it rejects "
        "rather than overselling when a line cannot be met."
    ),
    tags=["ecommerce", "inventory"],
)
class CheckInventory(Agent):
    class Config(BaseModel):
        allow_partial: bool = Field(
            False,
            description=(
                "Whether a partly-fulfillable order is acceptable. Default is no: "
                "recovering from a rejection is a message, recovering from an "
                "oversell is a refund."
            ),
        )
        reserve_buffer: int = Field(
            0, ge=0, description="Units held back per SKU, against stock drift"
        )

    class Input(BaseModel):
        requested: dict[str, int] = Field(description="SKU to quantity wanted")
        stock: dict[str, int] = Field(description="SKU to units on hand")

    class Output(BaseModel):
        fulfillable: bool
        allocation: dict[str, int] = Field(description="What can actually be shipped")
        shortfalls: list[dict[str, Any]]
        unknown_skus: list[str]

    async def run(self, i: Input, cfg: Config, ctx: RunContext) -> Output:
        allocation: dict[str, int] = {}
        shortfalls: list[dict[str, Any]] = []
        unknown: list[str] = []

        for sku, wanted in i.requested.items():
            if sku not in i.stock:
                unknown.append(sku)
                continue

            available = max(0, i.stock[sku] - cfg.reserve_buffer)
            if available >= wanted:
                allocation[sku] = wanted
            else:
                allocation[sku] = available if cfg.allow_partial else 0
                shortfalls.append(
                    {"sku": sku, "requested": wanted, "available": available, "short": wanted - available}
                )

        fulfillable = not shortfalls and not unknown
        if unknown:
            ctx.log(f"not in the stock feed: {', '.join(unknown)}", level="warning")
        if shortfalls:
            ctx.log(f"{len(shortfalls)} line(s) cannot be met in full", level="warning")

        return self.Output(
            fulfillable=fulfillable,
            allocation=allocation,
            shortfalls=shortfalls,
            unknown_skus=unknown,
        )
