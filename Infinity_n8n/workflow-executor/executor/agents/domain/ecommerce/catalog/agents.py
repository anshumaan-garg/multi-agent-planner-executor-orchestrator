"""Catalogue enrichment."""

from __future__ import annotations

from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Any, Literal

from infinity_shared.manifest import BUNDLE
from pydantic import BaseModel, Field

from executor.context import RunContext
from executor.errors import AgentFailed
from executor.registry import Agent, agent

DOMAIN = "ecommerce"
SUBDOMAIN = "catalog"


def _money(value: Any, field: str) -> Decimal:
    try:
        return Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError) as exc:
        raise AgentFailed(f"{field} is not a valid amount: {value!r}") from exc


def _round(value: Decimal) -> Decimal:
    return value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


@agent(
    name="normalize_product",
    domain=DOMAIN,
    subdomain=SUBDOMAIN,
    aliases=['pim', 'product feed', 'supplier feed', 'shopify'],
    description=(
        "Turn a messy supplier product record into consistent catalogue fields -- "
        "title, brand, attributes, units. Use it when importing a feed whose shape "
        "you do not control. Values are only taken from the source, never invented."
    ),
    tags=["ecommerce", "catalogue", "llm"],
)
class NormalizeProduct(Agent):
    class Config(BaseModel):
        model: str | None = None
        fields: dict[str, str] = Field(
            default_factory=lambda: {
                "title": "a clean product title, without supplier codes or ALL CAPS",
                "brand": "the manufacturer, if stated",
                "colour": "the colour, if stated",
                "size": "the size, with its unit, if stated",
                "material": "the primary material, if stated",
            }
        )

    class Input(BaseModel):
        raw: dict[str, Any] = Field(description="The supplier's record, whatever shape it is in")

    class Output(BaseModel):
        normalized: dict[str, Any] = Field(json_schema_extra=BUNDLE)
        missing: list[str]

    async def run(self, i: Input, cfg: Config, ctx: RunContext) -> Output:
        import json

        from infinity_shared.llm import system, user

        gate = ctx.llm()
        model = cfg.model or gate.model

        schema = {
            "title": "NormalizedProduct",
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
                            "Normalise this product record into the fields below. Use only "
                            "what the record contains -- return null for anything it does "
                            "not state. Do not guess a brand or a material from the "
                            "product name.\n" + described
                        ),
                        user(json.dumps(i.raw, ensure_ascii=False, default=str)[:8000]),
                    ],
                    model=model,
                    json_schema=schema,
                    temperature=0.0,
                )
            except Exception as exc:
                raise AgentFailed(f"{model}: {exc}") from exc

        if not isinstance(result, dict):
            raise AgentFailed(f"expected an object, got {type(result).__name__}")

        missing = [name for name in cfg.fields if result.get(name) in (None, "")]
        ctx.log(f"normalised {len(cfg.fields) - len(missing)}/{len(cfg.fields)} fields")
        return self.Output(normalized=result, missing=missing)


@agent(
    name="generate_product_copy",
    domain=DOMAIN,
    subdomain=SUBDOMAIN,
    aliases=['product description', 'listing', 'seo copy'],
    description=(
        "Write a product description and bullet points from structured attributes. "
        "Use it for catalogue enrichment. It writes only from the attributes given, "
        "and the result is a draft for review."
    ),
    tags=["ecommerce", "content", "llm"],
)
class GenerateProductCopy(Agent):
    class Config(BaseModel):
        model: str | None = None
        tone: Literal["plain", "premium", "playful", "technical"] = "plain"
        max_words: int = Field(120, ge=20, le=600)
        bullet_count: int = Field(4, ge=0, le=10)

    class Input(BaseModel):
        attributes: dict[str, Any] = Field(description="Known facts about the product")

    class Output(BaseModel):
        description: str
        bullets: list[str]
        is_draft: bool = Field(
            True,
            description=(
                "Always true. Claims about materials, compatibility or safety that "
                "nobody checked should not go straight onto a product page."
            ),
        )

    async def run(self, i: Input, cfg: Config, ctx: RunContext) -> Output:
        import json

        from infinity_shared.llm import system, user

        gate = ctx.llm()
        model = cfg.model or gate.model

        schema = {
            "title": "ProductCopy",
            "type": "object",
            "properties": {
                "description": {"type": "string"},
                "bullets": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["description", "bullets"],
            "additionalProperties": False,
        }

        async with gate.acquire() as provider:
            try:
                result = await provider.complete_json(
                    [
                        system(
                            f"Write product copy in a {cfg.tone} tone: a description of at "
                            f"most {cfg.max_words} words, and {cfg.bullet_count} short "
                            f"bullet points. Use only the attributes given. Do not claim "
                            f"anything about compatibility, certification, safety or "
                            f"performance that is not in the attributes."
                        ),
                        user(json.dumps(i.attributes, ensure_ascii=False, default=str)[:4000]),
                    ],
                    model=model,
                    json_schema=schema,
                    temperature=0.7,
                )
            except Exception as exc:
                raise AgentFailed(f"{model}: {exc}") from exc

        bullets = [str(b) for b in (result.get("bullets") or [])][: cfg.bullet_count]
        ctx.log(f"{len(result.get('description', '').split())} words, {len(bullets)} bullets")
        return self.Output(description=str(result.get("description", "")), bullets=bullets)
