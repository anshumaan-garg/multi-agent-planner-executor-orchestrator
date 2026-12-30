"""Learning content: readability, and generating questions from source material.

The generator works from supplied text, never from recall. A question bank built
from a model's memory of a subject contains confident errors, and confident
errors in a classroom are expensive to undo -- students learn them.

Readability is real arithmetic: Flesch-Kincaid and friends, computed rather than
judged. Asking a model whether text suits a nine-year-old gets an opinion; the
formula gets a number you can check.
"""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, Field

from executor.context import RunContext
from executor.errors import AgentFailed
from executor.registry import Agent, agent

DOMAIN = "edtech"
SUBDOMAIN = "content"

VOWELS = "aeiouy"


def _syllables(word: str) -> int:
    """Approximate syllable count.

    A heuristic, and the standard one these formulas were calibrated against --
    the readability indices assume this kind of estimate rather than a dictionary.
    """
    word = re.sub(r"[^a-z]", "", word.lower())
    if not word:
        return 0

    count = 0
    previous_was_vowel = False
    for char in word:
        is_vowel = char in VOWELS
        if is_vowel and not previous_was_vowel:
            count += 1
        previous_was_vowel = is_vowel

    if word.endswith("e") and not word.endswith(("le", "ee")) and count > 1:
        count -= 1
    return max(1, count)


@agent(
    name="readability_score",
    domain=DOMAIN,
    subdomain=SUBDOMAIN,
    aliases=["readability", "reading age", "flesch", "grade level", "lexile", "plain english"],
    description=(
        "Measure how hard a piece of text is to read, as a US grade level and "
        "reading ease. Use it to check material suits its audience before it goes "
        "out -- computed from sentence and word length, not judged by a model."
    ),
    tags=["edtech", "content", "calculation"],
)
class ReadabilityScore(Agent):
    class Config(BaseModel):
        target_grade: float | None = Field(
            None, ge=1, le=16, description="If set, the output says whether the text fits"
        )

    class Input(BaseModel):
        text: str = Field(min_length=1)

    class Output(BaseModel):
        flesch_reading_ease: float = Field(description="0-100; higher is easier")
        flesch_kincaid_grade: float = Field(description="US school grade level")
        automated_readability_index: float
        words: int
        sentences: int
        syllables: int
        average_sentence_length: float
        suits_target: bool | None = None
        interpretation: str

    async def run(self, i: Input, cfg: Config, ctx: RunContext) -> Output:
        sentences = [s for s in re.split(r"[.!?]+", i.text) if s.strip()]
        words = re.findall(r"\b[\w'-]+\b", i.text)

        if not sentences or not words:
            raise AgentFailed("no complete sentences found -- readability needs prose")

        syllables = sum(_syllables(word) for word in words)
        letters = sum(len(re.sub(r"[^A-Za-z]", "", word)) for word in words)

        words_per_sentence = len(words) / len(sentences)
        syllables_per_word = syllables / len(words)

        ease = 206.835 - 1.015 * words_per_sentence - 84.6 * syllables_per_word
        grade = 0.39 * words_per_sentence + 11.8 * syllables_per_word - 15.59
        ari = 4.71 * (letters / len(words)) + 0.5 * words_per_sentence - 21.43

        if ease >= 80:
            reading = "very easy -- suits early primary"
        elif ease >= 60:
            reading = "plain English -- suits most general audiences"
        elif ease >= 40:
            reading = "fairly difficult -- secondary level"
        else:
            reading = "difficult -- academic or specialist"

        suits: bool | None = None
        if cfg.target_grade is not None:
            suits = grade <= cfg.target_grade + 1
            if not suits:
                ctx.log(
                    f"reads at grade {grade:.1f}, above the target of {cfg.target_grade}",
                    level="warning",
                )

        ctx.log(f"grade {grade:.1f}, ease {ease:.0f} ({len(words)} words)")
        return self.Output(
            flesch_reading_ease=round(ease, 1),
            flesch_kincaid_grade=round(grade, 1),
            automated_readability_index=round(ari, 1),
            words=len(words),
            sentences=len(sentences),
            syllables=syllables,
            average_sentence_length=round(words_per_sentence, 1),
            suits_target=suits,
            interpretation=reading,
        )


@agent(
    name="generate_quiz_questions",
    domain=DOMAIN,
    subdomain=SUBDOMAIN,
    aliases=["question bank", "quiz generation", "assessment items", "worksheet", "mcq"],
    description=(
        "Write quiz questions from source material you provide, with answers and "
        "the passage each one came from. Use it to build a question bank from a "
        "lesson or a chapter. Questions are drafts for a teacher to check."
    ),
    tags=["edtech", "content", "llm"],
)
class GenerateQuizQuestions(Agent):
    MAX_SOURCE_CHARS = 30_000

    class Config(BaseModel):
        model: str | None = None
        count: int = Field(5, ge=1, le=25)
        style: Literal["multiple_choice", "short_answer", "true_false", "mixed"] = "multiple_choice"
        difficulty: Literal["recall", "understanding", "application"] = "understanding"
        options_per_question: int = Field(4, ge=2, le=6)

    class Input(BaseModel):
        source: str = Field(min_length=1, description="The material to write questions from")
        topic: str = Field("", description="Narrows the focus within the source")

    class Output(BaseModel):
        questions: list[dict[str, Any]]
        count: int
        is_draft: bool = Field(
            True,
            description=(
                "Always true. Generated questions are occasionally wrong, and wrong "
                "in a classroom teaches the error."
            ),
        )
        truncated_source: bool = False

    async def run(self, i: Input, cfg: Config, ctx: RunContext) -> Output:
        from infinity_shared.llm import system, user

        source = i.source
        truncated = len(source) > self.MAX_SOURCE_CHARS
        if truncated:
            ctx.log(
                f"source is {len(source)} characters; only the first "
                f"{self.MAX_SOURCE_CHARS} were used",
                level="warning",
            )
            source = source[: self.MAX_SOURCE_CHARS]

        gate = ctx.llm()
        model = cfg.model or gate.model

        schema = {
            "title": "QuizQuestions",
            "type": "object",
            "properties": {
                "questions": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "question": {"type": "string"},
                            "type": {
                                "type": "string",
                                "enum": ["multiple_choice", "short_answer", "true_false"],
                            },
                            "options": {"type": "array", "items": {"type": "string"}},
                            "answer": {"type": "string"},
                            # Requested so a teacher can check the question
                            # against the text rather than against the model.
                            "source_quote": {
                                "type": "string",
                                "description": "The sentence from the source this tests",
                            },
                        },
                        "required": ["question", "type", "answer", "source_quote"],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["questions"],
            "additionalProperties": False,
        }

        shape = (
            f"a mix of question types"
            if cfg.style == "mixed"
            else f"{cfg.style.replace('_', ' ')} questions"
        )
        focus = f" Focus on: {i.topic}." if i.topic else ""

        async with gate.acquire() as provider:
            try:
                result = await provider.complete_json(
                    [
                        system(
                            f"Write {cfg.count} {shape} at the '{cfg.difficulty}' level "
                            f"from the source material below.{focus} Every question and "
                            f"answer must be supported by the source -- quote the "
                            f"sentence it comes from. Do not use knowledge from outside "
                            f"the material. Multiple choice questions need "
                            f"{cfg.options_per_question} options with exactly one correct."
                        ),
                        user(source),
                    ],
                    model=model,
                    json_schema=schema,
                    temperature=0.5,
                )
            except Exception as exc:
                raise AgentFailed(f"{model}: {exc}") from exc

        questions = [q for q in (result.get("questions") or []) if q.get("question")][: cfg.count]

        unsupported = [q for q in questions if not str(q.get("source_quote", "")).strip()]
        if unsupported:
            ctx.log(
                f"{len(unsupported)} question(s) came back without a source quote -- "
                f"check those against the material first",
                level="warning",
            )

        ctx.log(f"{len(questions)} questions drafted")
        return self.Output(
            questions=questions, count=len(questions), truncated_source=truncated
        )
