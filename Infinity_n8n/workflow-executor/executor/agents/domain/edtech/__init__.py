"""EdTech: digital classrooms, student records, e-learning.

Objective grading here is deterministic against an answer key. The model-backed
grading agent requires an explicit rubric and returns per-criterion reasoning,
because a score with no justification is not reviewable -- and grading is a
decision that affects a person.
"""

from infinity_shared.manifest import DomainSpec

DOMAIN = DomainSpec(
    name="edtech",
    label="EdTech",
    description="Digital classrooms, student information systems and e-learning.",
    prompt="""Education workflows act on people, usually young ones, and usually without them
in the room. That shapes what should be automated.

**Grading is a proposal, not a verdict.** Objective marking against a key can be
final. Anything a model graded should be presented to a teacher as a suggested
score with its reasoning, and the plan should say so. A student cannot appeal a
number nobody can explain.

**Always require a rubric.** A model asked to grade without explicit criteria
grades on fluency, which systematically favours students who already write well.
If a request has no rubric, ask for one rather than inventing it.

**Flagging a student is not a conclusion.** At-risk detection identifies who a
teacher should look at, not who is failing. Plan it to output a list with the
signals that produced it, never a label attached to a record.

**Do not send student work or records to an external service** unless the request
explicitly says that is acceptable. Prefer local models for anything touching
identifiable student data.

**Generated teaching material needs a review step.** Quiz questions, explanations
and feedback produced by a model will occasionally be wrong, and wrong in a
classroom is expensive. Plan the workflow so a teacher sees it first.

**Feedback should reference the work.** Personalised feedback that could apply to
any student is worse than none -- it teaches students the system is not reading
what they wrote.

Common shapes: assessment (collect, grade objectively, grade open responses
against a rubric, aggregate for review), content generation (source material in,
questions out, teacher approves), and monitoring (attendance and scores in,
flagged list out).
""",
)
