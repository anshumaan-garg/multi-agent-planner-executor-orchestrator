"""Assessment & Grading."""

from infinity_shared.manifest import SubdomainSpec

SUBDOMAIN = SubdomainSpec(
    name="assessment",
    label="Assessment & Grading",
    description="Marking, rubrics, feedback and progress signals.",
    covers=['quiz', 'exam', 'grading', 'marking', 'rubric', 'assessment', 'gradebook', 'canvas', 'moodle', 'blackboard', 'google classroom', 'submission'],
    prompt="""\
Objective marking against a key can be final. Anything a model graded is a
suggestion for a teacher, with its reasoning attached.

Always require an explicit rubric. Grading without one rewards fluent writing,
which is a bias rather than an assessment.

Flagging an at-risk student identifies who a teacher should look at. It is never
a label to write to a record.
""",
)
