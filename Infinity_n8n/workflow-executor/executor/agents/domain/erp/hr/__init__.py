"""HR & Workforce."""

from infinity_shared.manifest import SubdomainSpec

SUBDOMAIN = SubdomainSpec(
    name="hr",
    label="HR & Workforce",
    description="Workers, org structure, absence and payroll data.",
    covers=['workday', 'successfactors', 'bamboohr', 'darwinbox', 'peoplesoft', 'zoho people', 'keka', 'hris', 'hcm', 'employee', 'worker', 'org chart', 'absence', 'payroll', 'onboarding', 'time off'],
    prompt="""\
Worker data is personal data. Fetch the narrowest set of fields a step needs, and
do not send it to an external service unless the request says that is acceptable.

HR systems are effective-dated: a record is true as of a date, not in general.
Carry the effective date through the workflow or the answer means nothing.

Never automate an outcome that affects someone's employment or pay. Produce the
data and the proposed change; a person decides.
""",
)
