"""Test helpers for the executor.

Named uniquely rather than living in conftest, because both projects have a
`tests` directory and `tests.conftest` would resolve to whichever one pytest
saw first when the suites are run together.
"""

from __future__ import annotations

from pathlib import Path

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def example(name: str) -> str:
    """One of the committed example workflows, as text."""
    return (EXAMPLES / name).read_text(encoding="utf-8")
