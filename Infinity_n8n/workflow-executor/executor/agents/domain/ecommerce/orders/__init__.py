"""Orders & Fulfilment."""

from infinity_shared.manifest import SubdomainSpec

SUBDOMAIN = SubdomainSpec(
    name="orders",
    label="Orders & Fulfilment",
    description="Carts, pricing, stock allocation and order processing.",
    covers=['cart', 'checkout', 'order', 'pos', 'point of sale', 'inventory', 'stock', 'fulfilment', 'fulfillment', 'oversell', 'allocation', 'tax', 'discount'],
    prompt="""\
Never let a model compute a total. Prices, discounts, tax and shipping are
arithmetic with rules, and the order those rules apply in changes the answer.

Stock is a moving number: a check and the write that depends on it are different
moments. Re-check close to the write, and prefer rejecting to overselling.

Do not parallelise steps that touch the same stock.
""",
)
