"""Learning Content."""

from infinity_shared.manifest import SubdomainSpec

SUBDOMAIN = SubdomainSpec(
    name="content",
    label="Learning Content",
    description="Generating and analysing teaching material.",
    covers=['curriculum', 'lesson plan', 'question bank', 'readability', 'standards', 'learning objective', 'scorm', 'lms', 'course', 'worksheet'],
    prompt="""\
Generated teaching material needs a review step before it reaches students. Wrong
in a classroom is expensive and hard to undo.

Generate from supplied source material, not from recall. A question bank built
from a model's memory of a subject will contain confident errors.

Match content to the reading age of its audience, and check rather than assume.
""",
)
