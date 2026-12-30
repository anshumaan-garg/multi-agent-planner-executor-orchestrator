"""Healthcare and HealthTech: records, telemedicine, patient management.

A deliberate boundary runs through this package: these agents **parse, extract,
de-identify and summarise**. None of them diagnose, triage, recommend treatment,
or score clinical risk.

That is a design decision, not a gap. A local model asked to triage will produce
a confident answer, that answer will be wrong some of the time, and a workflow
gives it the authority of a system output. Extraction is checkable against the
source; a diagnosis is not. If a clinical decision-support step is genuinely
needed, it belongs behind a clinician, not behind a `foreach`.
"""

from infinity_shared.manifest import DomainSpec

DOMAIN = DomainSpec(
    name="healthcare",
    label="Healthcare & HealthTech",
    description="Electronic health records, telemedicine and patient management.",
    prompt="""\
Clinical workflows carry obligations that make some ordinary patterns unsafe.

**Never infer a clinical fact the source did not state.** Extraction and
summarisation steps must be instructed to leave a field empty rather than fill it
with something plausible. A blank allergy field is a gap someone can notice; a
fabricated one is a hazard that looks like data.

**Do not plan workflows that diagnose, triage, or recommend treatment.** No agent
here does that, and composing generic language-model blocks to do it anyway is
worse -- it produces a clinical-sounding output with nothing behind it. If a
request needs clinical judgement, plan the workflow to gather and present the
information, and say plainly in the plan that the decision stays with a clinician.

**De-identify before anything leaves the clinical system.** If a workflow sends
patient text to an external service, or to a general-purpose summariser, put a
de-identification step in front of it. This includes obvious identifiers and the
ones people forget: dates of birth, record numbers, addresses, phone numbers,
and identifying detail inside free text.

**Minimise what each step receives.** A step that only needs a medication list
should not be handed the whole record. Narrow the data as early as possible in
the graph.

**Preserve provenance.** A summary or extraction should carry which document it
came from. When someone later questions a value, the workflow must be able to
answer where it came from.

The common shapes are: ingest a message or document, parse its structure, extract
named fields, de-identify, then route or store. Read paths are safe to automate;
anything that writes to a patient record should produce a proposed change for
review rather than applying it.
""",
)
