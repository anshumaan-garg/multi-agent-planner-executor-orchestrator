"""Lending & Credit."""

from infinity_shared.manifest import SubdomainSpec

SUBDOMAIN = SubdomainSpec(
    name="lending",
    label="Lending & Credit",
    description="Loan pricing, schedules and repayment arithmetic.",
    covers=['loan', 'emi', 'mortgage', 'amortization', 'amortisation', 'interest', 'repayment', 'principal', 'apr', 'credit line', 'installment'],
    prompt="""\
Repayment arithmetic is deterministic. Never let a model produce a figure a
borrower will be held to.

Rounding accumulates across a term. The final instalment absorbs the difference
so the balance lands exactly on zero; say so if a statement shows it.

Nothing here decides whether to lend. Eligibility and pricing belong with a
person and a policy, not in a workflow.
""",
)
