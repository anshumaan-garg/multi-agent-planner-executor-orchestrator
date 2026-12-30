"""Assessment: objective marking, rubric grading, and progress signals.

Objective marking against a key is deterministic and can stand as final. Rubric
grading is a model call and returns a *suggested* score with per-criterion
reasoning -- because a grade nobody can explain is a grade a student cannot
appeal, and grading affects a person.

The rubric is required rather than optional. A model asked to grade without
criteria grades on fluency, which systematically favours students who already
write well. That is a bias dressed as an assessment, and making the rubric
mandatory is the cheapest way to prevent it.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from executor.context import RunContext
from executor.errors import AgentFailed
from executor.registry import Agent, agent

DOMAIN = "edtech"
SUBDOMAIN = "assessment"


@agent(
    name="grade_objective_quiz",
    domain=DOMAIN,
    subdomain=SUBDOMAIN,
    aliases=["quiz", "multiple choice", "answer key", "marking", "auto-grade", "mcq"],
    description=(
        "Mark answers against an answer key and return a score with a per-question "
        "breakdown. Use it for multiple choice and short exact answers, where the "
        "marking is mechanical and the result can stand as final."
    ),
    tags=["edtech", "assessment", "calculation"],
)
class GradeObjectiveQuiz(Agent):
    class Config(BaseModel):
        case_sensitive: bool = False
        trim_whitespace: bool = True
        partial_credit: bool = Field(
            True, description="For multi-select questions, award per correct option"
        )
        negative_marking: float = Field(
            0.0, ge=0, le=1, description="Fraction of a mark deducted per wrong answer"
        )

    class Input(BaseModel):
        answers: dict[str, Any] = Field(description="Question id to the student's answer")
        key: dict[str, Any] = Field(description="Question id to the correct answer")
        marks: dict[str, float] = Field(
            default_factory=dict, description="Question id to its mark. Defaults to 1 each."
        )

    class Output(BaseModel):
        score: float
        total: float
        percentage: float
        correct: int
        incorrect: int
        unanswered: int
        breakdown: list[dict[str, Any]]

    def _normalise(self, value: Any, cfg: Config) -> Any:
        if isinstance(value, str):
            text = value.strip() if cfg.trim_whitespace else value
            return text if cfg.case_sensitive else text.lower()
        if isinstance(value, list):
            return sorted(self._normalise(v, cfg) for v in value)
        return value

    async def run(self, i: Input, cfg: Config, ctx: RunContext) -> Output:
        score = 0.0
        total = 0.0
        correct = incorrect = unanswered = 0
        breakdown: list[dict[str, Any]] = []

        for question, expected in i.key.items():
            available = float(i.marks.get(question, 1.0))
            total += available
            given = i.answers.get(question)

            if given is None or given == "" or given == []:
                unanswered += 1
                breakdown.append(
                    {"question": question, "result": "unanswered", "awarded": 0.0, "available": available}
                )
                continue

            want = self._normalise(expected, cfg)
            got = self._normalise(given, cfg)

            if isinstance(want, list) and isinstance(got, list) and cfg.partial_credit:
                hits = len(set(want) & set(got))
                # Selecting extra options should not score the same as selecting
                # only the right ones.
                penalty = len(set(got) - set(want))
                fraction = max(0.0, (hits - penalty) / len(want)) if want else 0.0
                awarded = available * fraction
                outcome = "correct" if fraction == 1.0 else "partial" if fraction > 0 else "incorrect"
            elif want == got:
                awarded, outcome = available, "correct"
            else:
                awarded = -available * cfg.negative_marking
                outcome = "incorrect"

            if outcome == "correct":
                correct += 1
            elif outcome == "incorrect":
                incorrect += 1

            score += awarded
            breakdown.append(
                {
                    "question": question,
                    "result": outcome,
                    "awarded": round(awarded, 2),
                    "available": available,
                    "expected": expected,
                    "given": given,
                }
            )

        extra = set(i.answers) - set(i.key)
        if extra:
            ctx.log(f"no key entry for: {', '.join(sorted(extra))}", level="warning")

        score = max(0.0, score)
        ctx.log(f"{score:.1f}/{total:.1f} ({correct} correct, {incorrect} wrong)")
        return self.Output(
            score=round(score, 2),
            total=round(total, 2),
            percentage=round(score / total * 100, 1) if total else 0.0,
            correct=correct,
            incorrect=incorrect,
            unanswered=unanswered,
            breakdown=breakdown,
        )


@agent(
    name="grade_against_rubric",
    domain=DOMAIN,
    subdomain=SUBDOMAIN,
    aliases=["rubric", "essay grading", "open response", "free text marking", "feedback"],
    description=(
        "Score an open response against rubric criteria you define, with reasoning "
        "for each one. Use it for essays and long answers. The result is a "
        "suggestion for a teacher to confirm, never a final grade."
    ),
    tags=["edtech", "assessment", "llm"],
)
class GradeAgainstRubric(Agent):
    class Criterion(BaseModel):
        name: str = Field(min_length=1)
        description: str = Field(min_length=1, description="What earns marks here")
        max_marks: float = Field(gt=0)

    class Config(BaseModel):
        model: str | None = None
        criteria: list["GradeAgainstRubric.Criterion"] = Field(
            min_length=1,
            description=(
                "Required. Grading without explicit criteria rewards fluent writing, "
                "which is a bias rather than an assessment."
            ),
        )
        year_group: str = Field("", description="Sets the standard expected")

    class Input(BaseModel):
        response: str = Field(min_length=1, description="The student's work")
        question: str = Field("", description="What they were asked")

    class Output(BaseModel):
        suggested_score: float
        total: float
        per_criterion: list[dict[str, Any]]
        overall_comment: str
        is_suggestion: bool = Field(
            True,
            description=(
                "Always true. A grade a student cannot have explained to them is a "
                "grade they cannot appeal."
            ),
        )

    async def run(self, i: Input, cfg: Config, ctx: RunContext) -> Output:
        from infinity_shared.llm import system, user

        gate = ctx.llm()
        model = cfg.model or gate.model

        schema = {
            "title": "RubricGrade",
            "type": "object",
            "properties": {
                "per_criterion": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string", "enum": [c.name for c in cfg.criteria]},
                            "marks": {"type": "number"},
                            "reasoning": {"type": "string"},
                            "evidence": {
                                "type": "string",
                                "description": "A short quote from the response",
                            },
                        },
                        "required": ["name", "marks", "reasoning", "evidence"],
                        "additionalProperties": False,
                    },
                },
                "overall_comment": {"type": "string"},
            },
            "required": ["per_criterion", "overall_comment"],
            "additionalProperties": False,
        }

        rubric = "\n".join(
            f"- {c.name} (out of {c.max_marks}): {c.description}" for c in cfg.criteria
        )
        level = f" The student is in {cfg.year_group}." if cfg.year_group else ""
        asked = f"The question was: {i.question}\n\n" if i.question else ""

        async with gate.acquire() as provider:
            try:
                result = await provider.complete_json(
                    [
                        system(
                            f"Grade the response against each criterion below, and only "
                            f"these.{level} For each one, give the marks, your reasoning, "
                            f"and a short quote from the response that supports it. Do not "
                            f"reward or penalise spelling and fluency unless a criterion "
                            f"asks for it.\n\n{rubric}"
                        ),
                        user(f"{asked}Response:\n{i.response}"),
                    ],
                    model=model,
                    json_schema=schema,
                    temperature=0.1,
                )
            except Exception as exc:
                raise AgentFailed(f"{model}: {exc}") from exc

        if not isinstance(result, dict):
            raise AgentFailed(f"expected an object, got {type(result).__name__}")

        caps = {c.name: c.max_marks for c in cfg.criteria}
        rows: list[dict[str, Any]] = []
        score = 0.0

        for row in result.get("per_criterion") or []:
            name = row.get("name")
            if name not in caps:
                continue
            # Clamped: a model handed "out of 5" will occasionally award 7.
            marks = max(0.0, min(float(row.get("marks", 0)), caps[name]))
            score += marks
            rows.append(
                {
                    "criterion": name,
                    "marks": round(marks, 2),
                    "max_marks": caps[name],
                    "reasoning": row.get("reasoning", ""),
                    "evidence": row.get("evidence", ""),
                }
            )

        missed = set(caps) - {row["criterion"] for row in rows}
        if missed:
            ctx.log(f"the model did not grade: {', '.join(sorted(missed))}", level="warning")

        total = sum(caps.values())
        ctx.log(f"suggested {score:.1f}/{total:.1f} across {len(rows)} criteria")
        return self.Output(
            suggested_score=round(score, 2),
            total=total,
            per_criterion=rows,
            overall_comment=str(result.get("overall_comment", "")),
        )


@agent(
    name="flag_students_for_review",
    domain=DOMAIN,
    subdomain=SUBDOMAIN,
    aliases=["at risk", "early warning", "attendance", "intervention", "progress"],
    description=(
        "Identify which students a teacher should look at, from attendance, scores "
        "and submission rates, with the signals that flagged each one. Use it for a "
        "weekly review. It produces a list to look at, not a judgement to record."
    ),
    tags=["edtech", "assessment", "monitoring"],
)
class FlagStudentsForReview(Agent):
    class Config(BaseModel):
        id_field: str = "student_id"
        attendance_field: str = Field("attendance_percent", description="0-100")
        score_field: str = Field("average_score_percent", description="0-100")
        submission_field: str = Field("submissions_missing", description="A count")
        attendance_below: float = Field(85.0, ge=0, le=100)
        score_below: float = Field(50.0, ge=0, le=100)
        missing_above: int = Field(2, ge=0)

    class Input(BaseModel):
        students: list[dict[str, Any]] = Field(min_length=1)

    class Output(BaseModel):
        flagged: list[dict[str, Any]] = Field(
            description="Each with the signals behind it. Never a label to write to a record."
        )
        not_flagged_count: int
        signals_used: list[str]

    async def run(self, i: Input, cfg: Config, ctx: RunContext) -> Output:
        flagged: list[dict[str, Any]] = []

        for row in i.students:
            signals: list[str] = []

            attendance = row.get(cfg.attendance_field)
            if attendance is not None and float(attendance) < cfg.attendance_below:
                signals.append(f"attendance {float(attendance):.0f}% is below {cfg.attendance_below:.0f}%")

            score = row.get(cfg.score_field)
            if score is not None and float(score) < cfg.score_below:
                signals.append(f"average score {float(score):.0f}% is below {cfg.score_below:.0f}%")

            missing = row.get(cfg.submission_field)
            if missing is not None and int(missing) > cfg.missing_above:
                signals.append(f"{int(missing)} submissions missing")

            if signals:
                flagged.append(
                    {
                        "student": row.get(cfg.id_field, "?"),
                        "signals": signals,
                        # Deliberately not a score or a category. The point is
                        # which signals fired, so a teacher can judge.
                        "signal_count": len(signals),
                    }
                )

        ctx.log(f"{len(flagged)} of {len(i.students)} students to look at")
        return self.Output(
            flagged=sorted(flagged, key=lambda row: -row["signal_count"]),
            not_flagged_count=len(i.students) - len(flagged),
            signals_used=["attendance", "average score", "missing submissions"],
        )


GradeAgainstRubric.Config.model_rebuild()
