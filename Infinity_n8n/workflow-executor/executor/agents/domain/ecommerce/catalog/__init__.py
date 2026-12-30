"""Catalogue & Merchandising."""

from infinity_shared.manifest import SubdomainSpec

SUBDOMAIN = SubdomainSpec(
    name="catalog",
    label="Catalogue & Merchandising",
    description="Product data, enrichment, categorisation and copy.",
    covers=['shopify', 'woocommerce', 'magento', 'bigcommerce', 'salesforce commerce', 'product feed', 'pim', 'sku', 'catalogue', 'catalog', 'listing', 'merchandising'],
    prompt="""\
Enrichment parallelises well: one product per iteration, with capped concurrency.

Generated copy and categories are drafts. Never let a workflow publish a claim
about materials, compatibility or safety that nobody checked.

Normalise from the source only. Guessing a brand from a product name is how a
catalogue fills with confident errors.
""",
)
