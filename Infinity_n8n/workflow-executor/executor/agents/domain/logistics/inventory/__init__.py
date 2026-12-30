"""Warehouse & Inventory."""

from infinity_shared.manifest import SubdomainSpec

SUBDOMAIN = SubdomainSpec(
    name="inventory",
    label="Warehouse & Inventory",
    description="Stock levels, reorder points and safety stock.",
    covers=['warehouse', 'wms', 'reorder', 'safety stock', 'lead time', 'stockout', 'replenishment', 'cycle count', 'eoq', 'putaway'],
    prompt="""\
Reorder decisions depend on lead time variance, not the average. A supplier
averaging seven days but occasionally taking twenty needs stock sized for twenty.

Produce proposed purchase orders for approval rather than placing them.

A stock figure is true as of a moment. Carry the timestamp with the number.
""",
)
