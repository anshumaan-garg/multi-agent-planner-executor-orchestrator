"""Clinical document parsing, extraction and de-identification."""

from __future__ import annotations

import re
from typing import Any

from infinity_shared.manifest import BUNDLE
from pydantic import BaseModel, Field

from executor.context import RunContext
from executor.errors import AgentFailed
from executor.registry import Agent, agent

DOMAIN = "healthcare"
SUBDOMAIN = "clinical"


@agent(
    name="validate_npi",
    domain=DOMAIN,
    subdomain=SUBDOMAIN,
    aliases=['npi', 'provider id', 'clinician id'],
    description=(
        "Check a US National Provider Identifier's format and Luhn checksum. Use it "
        "when a workflow receives a provider id, to catch a transcription error "
        "before it is written to a record or used in a claim."
    ),
    tags=["healthcare", "validation"],
)
class ValidateNpi(Agent):
    class Input(BaseModel):
        npi: str = Field(min_length=1)

    class Output(BaseModel):
        valid: bool
        npi: str = ""
        reason: str = ""

    async def run(self, i: Input, cfg: Any, ctx: RunContext) -> Output:
        digits = re.sub(r"[\s-]", "", i.npi)

        if not digits.isdigit() or len(digits) != 10:
            return self.Output(valid=False, reason="an NPI is exactly ten digits")

        # The NPI check digit is Luhn over the number prefixed with 80840, the
        # NCPDP issuer identifier.
        payload = "80840" + digits[:9]
        total = 0
        for index, char in enumerate(reversed(payload)):
            value = int(char)
            if index % 2 == 0:
                value *= 2
                if value > 9:
                    value -= 9
            total += value

        expected = (10 - total % 10) % 10
        if expected != int(digits[9]):
            return self.Output(valid=False, reason="checksum failed -- likely a transcription error")

        ctx.log(f"valid NPI {digits}")
        return self.Output(valid=True, npi=digits)


@agent(
    name="deidentify_phi",
    domain=DOMAIN,
    subdomain=SUBDOMAIN,
    aliases=['phi', 'pii', 'hipaa', 'anonymise', 'redact'],
    description=(
        "Redact identifying details from clinical free text -- names, dates, record "
        "numbers, contact details, identifiers. Use it before any step that sends "
        "patient text outside the clinical system or to a general-purpose model."
    ),
    tags=["healthcare", "privacy"],
)
class DeidentifyPhi(Agent):
    """Pattern-based redaction, and honest about what that means.

    Structured identifiers -- numbers, dates, emails, phones -- are caught
    reliably because they have shape. Names in prose are not: this catches
    titled names and any names it is given, and misses the rest.

    The output says which categories ran and how many replacements each made, so
    a workflow can gate on that rather than assuming the text is clean. Treat it
    as a strong first pass, not a compliance guarantee.
    """

    PATTERNS: list[tuple[str, str]] = [
        ("ssn", r"\b\d{3}-\d{2}-\d{4}\b"),
        ("mrn", r"\b(?:MRN|mrn|Medical Record(?: Number)?)[:# ]*\s*([A-Z0-9-]{4,})\b"),
        ("nhs_number", r"\b\d{3}[ -]?\d{3}[ -]?\d{4}\b"),
        ("email", r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"),
        ("phone", r"(?:\+\d{1,3}[ -]?)?\(?\d{3}\)?[ -]?\d{3}[ -]?\d{4}\b"),
        ("date", r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b"),
        ("iso_date", r"\b\d{4}-\d{2}-\d{2}\b"),
        ("postcode_uk", r"\b[A-Z]{1,2}\d[A-Z\d]?\s*\d[A-Z]{2}\b"),
        ("zip_us", r"\b\d{5}(?:-\d{4})?\b"),
        ("titled_name", r"\b(?:Mr|Mrs|Ms|Miss|Dr|Prof)\.?\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*"),
    ]

    class Config(BaseModel):
        categories: list[str] = Field(
            default_factory=lambda: [name for name, _ in DeidentifyPhi.PATTERNS],
            description="Which detectors to run",
        )
        names: list[str] = Field(
            default_factory=list,
            description=(
                "Specific names to redact. Supply these when you have them -- "
                "untitled names in prose are not otherwise detectable."
            ),
        )
        placeholder: str = Field("[{category}]", description="{category} is substituted")

    class Input(BaseModel):
        text: str = Field(min_length=1)

    class Output(BaseModel):
        text: str
        replacements: dict[str, int] = Field(description="How many of each category were redacted")
        total: int
        categories_run: list[str]

    async def run(self, i: Input, cfg: Config, ctx: RunContext) -> Output:
        text = i.text
        counts: dict[str, int] = {}

        for name in cfg.names:
            if not name.strip():
                continue
            pattern = re.compile(rf"\b{re.escape(name.strip())}\b", re.IGNORECASE)
            text, hits = pattern.subn(cfg.placeholder.format(category="name"), text)
            if hits:
                counts["name"] = counts.get("name", 0) + hits

        for category, pattern in self.PATTERNS:
            if category not in cfg.categories:
                continue
            text, hits = re.subn(
                pattern, cfg.placeholder.format(category=category), text
            )
            if hits:
                counts[category] = counts.get(category, 0) + hits

        total = sum(counts.values())
        ctx.log(f"redacted {total} items: {', '.join(f'{k}={v}' for k, v in counts.items()) or 'none'}")
        if not total:
            ctx.log(
                "nothing was redacted -- check the text really contains no identifiers "
                "before sending it anywhere",
                level="warning",
            )

        return self.Output(
            text=text,
            replacements=counts,
            total=total,
            categories_run=list(cfg.categories) + (["name"] if cfg.names else []),
        )


@agent(
    name="parse_hl7_v2",
    domain=DOMAIN,
    subdomain=SUBDOMAIN,
    aliases=['hl7', 'adt', 'oru', 'orm', 'mirth', 'interface engine'],
    description=(
        "Break an HL7 v2 message into its segments and fields, and pull out the "
        "common patient and visit details. Use it as the first step when a workflow "
        "receives ADT, ORU or ORM messages from a hospital interface."
    ),
    tags=["healthcare", "integration", "parsing"],
)
class ParseHl7V2(Agent):
    class Config(BaseModel):
        include_raw_segments: bool = Field(
            True, description="Keep every segment, not just the summarised ones"
        )

    class Input(BaseModel):
        message: str = Field(min_length=1, description="A raw HL7 v2 message")

    class Output(BaseModel):
        message_type: str = ""
        control_id: str = ""
        sending_facility: str = ""
        patient: dict[str, Any] = Field(default_factory=dict, json_schema_extra=BUNDLE)
        segments: list[dict[str, Any]] = Field(default_factory=list)
        segment_types: list[str] = Field(default_factory=list)

    async def run(self, i: Input, cfg: Config, ctx: RunContext) -> Output:
        # HL7 messages arrive with carriage returns as the segment separator,
        # but survive round trips through systems that rewrite line endings.
        lines = [line for line in re.split(r"[\r\n]+", i.message.strip()) if line.strip()]
        if not lines or not lines[0].startswith("MSH"):
            raise AgentFailed("this does not look like HL7 v2 -- it must start with an MSH segment")

        separator = lines[0][3] if len(lines[0]) > 3 else "|"
        segments: list[dict[str, Any]] = []
        summary: dict[str, Any] = {}
        message_type = control_id = facility = ""

        for line in lines:
            fields = line.split(separator)
            kind = fields[0]

            if kind == "MSH":
                # MSH is offset by one: the separator itself occupies field 1.
                message_type = fields[8] if len(fields) > 8 else ""
                control_id = fields[9] if len(fields) > 9 else ""
                facility = fields[3] if len(fields) > 3 else ""
            elif kind == "PID":
                name = (fields[5] if len(fields) > 5 else "").split("^")
                summary = {
                    "id": fields[3].split("^")[0] if len(fields) > 3 and fields[3] else "",
                    "family_name": name[0] if name else "",
                    "given_name": name[1] if len(name) > 1 else "",
                    "date_of_birth": fields[7] if len(fields) > 7 else "",
                    "sex": fields[8] if len(fields) > 8 else "",
                }

            if cfg.include_raw_segments:
                segments.append({"type": kind, "fields": fields[1:]})

        ctx.log(f"{message_type or 'unknown type'}, {len(lines)} segments")
        return self.Output(
            message_type=message_type,
            control_id=control_id,
            sending_facility=facility,
            patient=summary,
            segments=segments,
            segment_types=[line.split(separator)[0] for line in lines],
        )


@agent(
    name="extract_clinical_fields",
    domain=DOMAIN,
    subdomain=SUBDOMAIN,
    aliases=['clinical note', 'discharge summary', 'referral letter', 'ehr', 'emr'],
    description=(
        "Pull named fields out of a clinical note or referral letter -- medications, "
        "allergies, presenting complaint, whatever you ask for. Use it to turn "
        "narrative text into structured values. It extracts only; it never infers."
    ),
    tags=["healthcare", "extraction", "llm"],
)
class ExtractClinicalFields(Agent):
    class Config(BaseModel):
        model: str | None = None
        fields: dict[str, str] = Field(
            min_length=1,
            description=(
                'Field name to what it means, e.g. {"allergies": "substances the '
                'patient reacts to, as stated"}'
            ),
        )

    class Input(BaseModel):
        text: str = Field(min_length=1)

    class Output(BaseModel):
        data: dict[str, Any] = Field(json_schema_extra=BUNDLE)
        not_stated: list[str] = Field(
            description="Fields the document did not contain. These are gaps, not zeros."
        )
        source_length: int = Field(description="Characters of source, for provenance")

    async def run(self, i: Input, cfg: Config, ctx: RunContext) -> Output:
        from infinity_shared.llm import system, user

        gate = ctx.llm()
        model = cfg.model or gate.model

        # Types are left unconstrained on purpose: forcing a value for a field
        # the note does not mention is exactly how a fabrication gets in.
        schema = {
            "title": "ClinicalExtraction",
            "type": "object",
            "properties": {name: {"description": desc} for name, desc in cfg.fields.items()},
            "required": [],
            "additionalProperties": False,
        }
        described = "\n".join(f"- {name}: {desc}" for name, desc in cfg.fields.items())

        async with gate.acquire() as provider:
            try:
                result = await provider.complete_json(
                    [
                        system(
                            "Extract the following from the clinical text. Use only what "
                            "the text explicitly states. Where the text does not state "
                            "something, return null for it -- never infer, never fill a "
                            "gap with what is usually true.\n" + described
                        ),
                        user(i.text),
                    ],
                    model=model,
                    json_schema=schema,
                    temperature=0.0,
                )
            except Exception as exc:
                raise AgentFailed(f"{model}: {exc}") from exc

        if not isinstance(result, dict):
            raise AgentFailed(f"expected an object of fields, got {type(result).__name__}")

        missing = [name for name in cfg.fields if result.get(name) in (None, "", [])]
        if missing:
            ctx.log(f"not stated in the source: {', '.join(missing)}")

        return self.Output(data=result, not_stated=missing, source_length=len(i.text))


@agent(
    name="summarize_clinical_note",
    domain=DOMAIN,
    subdomain=SUBDOMAIN,
    aliases=['handover', 'discharge summary', 'sbar'],
    description=(
        "Condense a clinical note into a short handover summary, keeping only what "
        "the note says. Use it for shift handovers or referral cover letters, where "
        "someone needs the gist of a long record."
    ),
    tags=["healthcare", "llm"],
)
class SummarizeClinicalNote(Agent):
    MAX_INPUT_CHARS = 40_000

    class Config(BaseModel):
        model: str | None = None
        max_words: int = Field(200, ge=30, le=1000)
        audience: str = Field(
            "a clinician taking over care",
            description="Who the summary is for -- it changes what matters",
        )

    class Input(BaseModel):
        text: str = Field(min_length=1)

    class Output(BaseModel):
        summary: str
        word_count: int
        truncated_input: bool

    async def run(self, i: Input, cfg: Config, ctx: RunContext) -> Output:
        from infinity_shared.llm import system, user

        text = i.text
        truncated = len(text) > self.MAX_INPUT_CHARS
        if truncated:
            # Reported loudly: a summary of a silently truncated record is worse
            # than no summary, because it looks complete.
            ctx.log(
                f"note is {len(text)} characters; only the first {self.MAX_INPUT_CHARS} "
                f"were summarised",
                level="warning",
            )
            text = text[: self.MAX_INPUT_CHARS]

        gate = ctx.llm()
        model = cfg.model or gate.model

        async with gate.acquire() as provider:
            try:
                summary = await provider.complete(
                    [
                        system(
                            f"Summarise this clinical note in at most {cfg.max_words} words "
                            f"for {cfg.audience}. Include only what the note states. Do not "
                            f"add an impression, a diagnosis, or a recommendation that is "
                            f"not already written down. If something important is missing "
                            f"from the note, say that it is missing."
                        ),
                        user(text),
                    ],
                    model=model,
                    temperature=0.2,
                )
            except Exception as exc:
                raise AgentFailed(f"{model}: {exc}") from exc

        return self.Output(
            summary=summary,
            word_count=len(summary.split()),
            truncated_input=truncated,
        )
