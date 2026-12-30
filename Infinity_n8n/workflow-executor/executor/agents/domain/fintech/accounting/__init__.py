"""Accounting & Reconciliation."""

from infinity_shared.manifest import SubdomainSpec

SUBDOMAIN = SubdomainSpec(
    name="accounting",
    label="Accounting & Reconciliation",
    description="Bookkeeping, ledgers, reconciliation and categorisation.",
    covers=['quickbooks', 'xero', 'tally', 'zoho books', 'sage', 'ledger', 'journal', 'bank statement', 'reconciliation', 'invoice', 'expense', 'gst', 'vat'],
    prompt="""\
The output of a reconciliation is the unmatched remainder, not the matches. Plan
the flow so what did not match is what a person receives.

Statement lines and ledger rows rarely share a reference, so matching usually
falls back to amount and date within a tolerance. Settlement lags posting.

A category is a suggestion until someone accepts it. Keep the confidence and the
reasoning next to it.
""",
)
