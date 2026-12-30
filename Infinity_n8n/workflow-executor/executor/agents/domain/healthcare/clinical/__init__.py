"""Clinical Records."""

from infinity_shared.manifest import SubdomainSpec

SUBDOMAIN = SubdomainSpec(
    name="clinical",
    label="Clinical Records",
    description="Clinical documents, messages and record extraction.",
    covers=['ehr', 'emr', 'epic', 'cerner', 'meditech', 'athenahealth', 'allscripts', 'hl7', 'fhir', 'adt', 'oru', 'discharge summary', 'referral', 'clinical note', 'patient record', 'hospital'],
    prompt="""\
Extract, do not infer. A field the document does not state must come back empty.

De-identify before anything leaves the clinical system, including before a
general-purpose summariser sees it.

Reading is safe to automate. Writing to a patient record should produce a
proposed change for review, not an applied one.
""",
)
