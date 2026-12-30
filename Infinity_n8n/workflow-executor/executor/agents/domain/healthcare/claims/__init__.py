"""Claims & Billing."""

from infinity_shared.manifest import SubdomainSpec

SUBDOMAIN = SubdomainSpec(
    name="claims",
    label="Claims & Billing",
    description="Coding, eligibility, claims and remittance.",
    covers=['icd', 'icd-10', 'cpt', 'hcpcs', 'drg', 'claim', 'edi', '837', '835', 'prior authorization', 'eligibility', 'payer', 'remittance', 'denial'],
    prompt="""\
Codes are looked up, never generated. A model producing a plausible ICD-10 code
is a billing error waiting to happen, and coding errors carry legal weight.

Denial handling is the common flow: read the remittance, group by reason, route.
The grouping is useful automation; the appeal is not.

Never plan a workflow that submits a claim without a review step.
""",
)
