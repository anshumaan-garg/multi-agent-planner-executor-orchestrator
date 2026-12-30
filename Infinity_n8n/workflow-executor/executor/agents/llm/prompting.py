"""Agents backed by a local model.

Every one of these goes through ``ctx.llm()``, which hands back a provider behind
a semaphore. That matters more here than anywhere else in the project: a
``foreach`` over fifty search results with ``max_concurrency: 4`` would otherwise
put four simultaneous generations on one LM Studio instance, which on a laptop
with unified memory means swapping rather than parallelism.

They also use the plain completion path, not the streaming one. An agent's job is
to return a value; the model's internal deliberation is stripped and discarded,
so a summary never arrives with the reasoning stapled to the front.
"""

from __future__ import annotations

from typing import Any, Literal

from infinity_shared.llm import Message, system, user
from infinity_shared.manifest import BUNDLE
from pydantic import BaseModel, Field

from executor.context import RunContext
from executor.errors import AgentFailed
from executor.registry import Agent, agent


async def _complete(
    ctx: RunContext,
    messages: list[Message],
    *,
    model: str | None,
    temperature: float,
    max_tokens: int | None = None,
    json_schema: dict[str, Any] | None = None,
) -> Any:
    gate = ctx.llm()
    chosen = model or gate.model
    ctx.log(f"asking {chosen}")

    async with gate.acquire() as provider:
        try:
            if json_schema is not None:
                return await provider.complete_json(
                    messages,
                    model=chosen,
                    json_schema=json_schema,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
            return await provider.complete(
                messages, model=chosen, temperature=temperature, max_tokens=max_tokens
            )
        except Exception as exc:
            raise AgentFailed(f"{chosen}: {exc}") from exc


@agent(
    name="llm_prompt",
    description=(
        "Send a prompt to a local language model and return its answer as text. Use "
        "it for open-ended generation -- drafting, rewriting, answering a question "
        "about supplied text. Reach for llm_extract instead when the next block "
        "needs specific fields rather than prose."
    ),
    tags=["llm"],
)
class LlmPrompt(Agent):
    class Config(BaseModel):
        model: str | None = Field(None, description="Defaults to the configured model")
        system: str | None = Field(None, description="Instructions the model follows")
        temperature: float = Field(0.7, ge=0, le=2)
        max_tokens: int | None = Field(None, gt=0, le=32_000)

    class Input(BaseModel):
        prompt: str = Field(min_length=1)

    class Output(BaseModel):
        text: str
        model: str

    async def run(self, i: Input, cfg: Config, ctx: RunContext) -> Output:
        messages = [system(cfg.system)] if cfg.system else []
        messages.append(user(i.prompt))

        text = await _complete(
            ctx,
            messages,
            model=cfg.model,
            temperature=cfg.temperature,
            max_tokens=cfg.max_tokens,
        )
        ctx.log(f"{len(text)} characters back")
        return self.Output(text=text, model=cfg.model or ctx.llm().model)


@agent(
    name="llm_summarize",
    description=(
        "Condense long text into a short summary. Use it when a downstream block "
        "needs the gist of a large document rather than its full text -- for "
        "example before feeding many pages into one comparison step."
    ),
    tags=["llm"],
)
class LlmSummarize(Agent):
    class Config(BaseModel):
        model: str | None = None
        max_words: int = Field(200, ge=20, le=2000)
        style: Literal["prose", "bullets"] = "prose"
        focus: str | None = Field(
            None, description="What the summary should pay attention to"
        )
        temperature: float = Field(0.3, ge=0, le=2)

    class Input(BaseModel):
        text: str = Field(min_length=1)

    class Output(BaseModel):
        summary: str
        word_count: int
        truncated_input: bool = Field(
            description="True when the source was too long and was cut before summarising"
        )

    #: Rough character budget before the input is trimmed. A local model with a
    #: 32k context will silently drop the middle of a huge document otherwise,
    #: and a summary of a silently truncated document is worse than an error.
    MAX_INPUT_CHARS = 48_000

    async def run(self, i: Input, cfg: Config, ctx: RunContext) -> Output:
        text = i.text
        truncated = len(text) > self.MAX_INPUT_CHARS
        if truncated:
            ctx.log(
                f"input is {len(text)} characters; summarising the first "
                f"{self.MAX_INPUT_CHARS}",
                level="warning",
            )
            text = text[: self.MAX_INPUT_CHARS]

        shape = "short bullet points" if cfg.style == "bullets" else "flowing prose"
        focus = f" Pay particular attention to: {cfg.focus}." if cfg.focus else ""

        summary = await _complete(
            ctx,
            [
                system(
                    f"You summarise text. Write at most {cfg.max_words} words as "
                    f"{shape}.{focus} Use only what the text says; do not add "
                    f"anything of your own."
                ),
                user(text),
            ],
            model=cfg.model,
            temperature=cfg.temperature,
        )
        return self.Output(
            summary=summary,
            word_count=len(summary.split()),
            truncated_input=truncated,
        )


@agent(
    name="llm_classify",
    description=(
        "Sort text into one of a fixed set of labels, with a confidence score. Use "
        "it before a branch, when the path a workflow takes depends on what kind of "
        "thing arrived -- a complaint versus a sales enquiry, for instance."
    ),
    tags=["llm"],
)
class LlmClassify(Agent):
    class Config(BaseModel):
        model: str | None = None
        labels: list[str] = Field(
            min_length=2, description="The categories to choose between"
        )
        instructions: str | None = Field(
            None, description="Extra guidance on how to decide"
        )
        temperature: float = Field(0.0, ge=0, le=2)

    class Input(BaseModel):
        text: str = Field(min_length=1)

    class Output(BaseModel):
        label: str
        confidence: float = Field(ge=0, le=1)
        reasoning: str = ""

    async def run(self, i: Input, cfg: Config, ctx: RunContext) -> Output:
        # Constrained decoding with an enum, so the model cannot invent a label
        # that the downstream branch has no case for.
        schema = {
            "title": "Classification",
            "type": "object",
            "properties": {
                "label": {"type": "string", "enum": cfg.labels},
                "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                "reasoning": {"type": "string"},
            },
            "required": ["label", "confidence", "reasoning"],
            "additionalProperties": False,
        }

        guidance = f"\n{cfg.instructions}" if cfg.instructions else ""
        result = await _complete(
            ctx,
            [
                system(
                    f"Classify the text as exactly one of: {', '.join(cfg.labels)}."
                    f"{guidance}"
                ),
                user(i.text),
            ],
            model=cfg.model,
            temperature=cfg.temperature,
            json_schema=schema,
        )

        if not isinstance(result, dict) or result.get("label") not in cfg.labels:
            raise AgentFailed(
                f"the model returned {result!r}, which is not one of the configured labels"
            )

        ctx.log(f"{result['label']} ({result.get('confidence', 0):.0%})")
        return self.Output(
            label=result["label"],
            confidence=float(result.get("confidence", 0)),
            reasoning=result.get("reasoning", ""),
        )


@agent(
    name="llm_extract",
    description=(
        "Pull structured fields out of unstructured text, against a schema you "
        "define. Use it to turn a document, email or web page into named values "
        "that later blocks can reference individually."
    ),
    tags=["llm"],
)
class LlmExtract(Agent):
    class Config(BaseModel):
        model: str | None = None
        fields: dict[str, str] = Field(
            min_length=1,
            description=(
                "Field name to description, e.g. "
                '{"company": "the organisation named", "headcount": "number of staff"}'
            ),
        )
        required: list[str] = Field(
            default_factory=list, description="Fields the model must not leave out"
        )
        temperature: float = Field(0.0, ge=0, le=2)

    class Input(BaseModel):
        text: str = Field(min_length=1)

    class Output(BaseModel):
        data: dict[str, Any] = Field(json_schema_extra=BUNDLE)
        missing: list[str] = Field(
            default_factory=list, description="Requested fields the text did not contain"
        )

    async def run(self, i: Input, cfg: Config, ctx: RunContext) -> Output:
        # Types stay loose: forcing a local model to commit to a number for a
        # field the text does not contain produces a confident fabrication.
        schema = {
            "title": "Extraction",
            "type": "object",
            "properties": {
                name: {"description": description}
                for name, description in cfg.fields.items()
            },
            "required": list(cfg.required),
            "additionalProperties": False,
        }

        described = "\n".join(f"- {n}: {d}" for n, d in cfg.fields.items())
        result = await _complete(
            ctx,
            [
                system(
                    "Extract the following from the text. Use null for anything the "
                    "text does not state -- never guess.\n" + described
                ),
                user(i.text),
            ],
            model=cfg.model,
            temperature=cfg.temperature,
            json_schema=schema,
        )

        if not isinstance(result, dict):
            raise AgentFailed(f"expected an object of fields, got {type(result).__name__}")

        missing = [name for name in cfg.fields if result.get(name) in (None, "")]
        if missing:
            ctx.log(f"not found in the text: {', '.join(missing)}", level="warning")

        return self.Output(data=result, missing=missing)
