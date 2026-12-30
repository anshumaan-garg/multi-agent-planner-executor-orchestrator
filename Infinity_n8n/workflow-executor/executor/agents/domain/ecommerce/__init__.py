"""E-commerce and retail: storefronts, inventory, point of sale.

Pricing and stock arithmetic is deterministic here -- discounts, tax and
availability are computed, never estimated. The model-backed agents in this
package do the things models are actually good at: turning messy supplier text
into structured fields, and writing copy.
"""

from infinity_shared.manifest import DomainSpec

DOMAIN = DomainSpec(
    name="ecommerce",
    label="E-Commerce & Retail",
    description="Online storefronts, inventory tracking and point-of-sale systems.",
    prompt="""Retail workflows are mostly about keeping several systems agreeing with each
other, and the failures are usually about ordering and staleness.

**Never let a model calculate a price.** Discounts, tax, shipping and totals are
arithmetic with rules attached. Compute them with an agent that does arithmetic;
use a model for describing products, not for pricing them.

**Stock is a moving number.** A check and the action that depends on it are two
different moments. Plan for the gap: re-check close to the write, prefer a
reservation over a read-then-write, and treat "available" as a claim with a
timestamp rather than a fact.

**Oversell is the expensive failure.** When a workflow can either reject an order
or oversell, plan it to reject. Recovering from a rejection is a message;
recovering from an oversell is a refund, an apology and a lost customer.

**Currency and tax are jurisdictional.** A total is only meaningful with its
currency and the tax rules that produced it. Carry both.

**Generated product copy is a draft.** Descriptions, titles and category
assignments produced by a model should be marked as proposed unless the workflow
explicitly says otherwise -- claims about materials, compatibility or safety that
nobody checked will end up on a product page.

Typical shapes: catalogue enrichment (fetch supplier data, normalise, categorise,
write copy, propose), order processing (validate, price, reserve stock, confirm),
and monitoring (poll, compare, flag anomalies). Enrichment parallelises well
across products; order processing should not.
""",
)
