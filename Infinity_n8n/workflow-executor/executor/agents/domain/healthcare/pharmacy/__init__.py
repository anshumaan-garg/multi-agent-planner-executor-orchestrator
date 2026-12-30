"""Pharmacy & Medication."""

from infinity_shared.manifest import SubdomainSpec

SUBDOMAIN = SubdomainSpec(
    name="pharmacy",
    label="Pharmacy & Medication",
    description="Medication lists, drug references and prescription data.",
    covers=['rxnorm', 'ndc', 'snomed', 'prescription', 'medication', 'drug', 'dosage', 'formulary', 'pharmacy', 'meds', 'interaction', 'openfda'],
    prompt="""\
Drug references are lookups against a source, never recall. If a workflow needs a
code, an interaction or a dose, it queries a reference and carries which one.

Never plan a workflow that decides a dose, substitutes a drug, or judges an
interaction. Retrieve and present; that decision belongs to a prescriber or a
pharmacist.

Medication lists are safety-critical. Preserve exactly what the source said,
including strengths and units, rather than normalising them away.
""",
)
