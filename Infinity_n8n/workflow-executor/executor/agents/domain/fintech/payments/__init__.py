"""Payments & Transfers."""

from infinity_shared.manifest import SubdomainSpec

SUBDOMAIN = SubdomainSpec(
    name="payments",
    label="Payments & Transfers",
    description="Taking payments, moving money, and validating the instruments involved.",
    covers=['upi', 'phonepe', 'google pay', 'gpay', 'paytm', 'razorpay', 'stripe', 'adyen', 'cashfree', 'payu', 'square', 'card', 'iban', 'sepa', 'ach', 'swift', 'wire', 'refund', 'chargeback', 'payout', 'settlement'],
    prompt="""\
Payment steps are the ones that must not run twice. Give every capture, refund or
payout an idempotency key built from something stable in the source data.

Validate the instrument locally before sending it anywhere. A checksum costs
nothing and catches the typo that would otherwise become a failed payment.

Gateways differ in wording, not in shape: create an intent, confirm it, poll or
receive a webhook, then reconcile. Plan that shape and fill in the provider.
""",
)
