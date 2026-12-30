"""The tools the reasoning model can call.

Three of them, and each exists because the model would otherwise guess:
``web_search`` for facts it does not have, ``search_agents`` for a catalog too
large to inline, and ``ask_user`` for decisions that change the shape of the
workflow.

``ask_user`` is the interesting one. It suspends the reasoning loop on a future
and resumes when an answer arrives over the socket, so from the model's point of
view asking a question is an ordinary tool call that happens to take four minutes.
Questions are batched into one round -- a model allowed to ask one at a time will,
and being interrogated is a worse experience than being asked five things at once.
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Awaitable, Callable
from typing import Any

from infinity_shared.events.models import ClarificationQuestion, QuestionOption
from infinity_shared.llm import ToolSpec
from infinity_shared.search import SearchError, SearchProvider, SearchResult

__all__ = [
    "ASK_USER",
    "SEARCH_AGENTS",
    "WEB_SEARCH",
    "ClarificationPending",
    "format_results",
    "tools_for",
]


WEB_SEARCH = ToolSpec(
    name="web_search",
    description=(
        "Search the web for facts you do not have. Use it when the workflow depends "
        "on something you would otherwise be guessing at."
    ),
    parameters={
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "What to search for"},
        },
        "required": ["query"],
    },
)

SEARCH_AGENTS = ToolSpec(
    name="search_agents",
    description=(
        "Look up agents by what they do, and see their exact inputs and outputs. "
        "Use it before wiring up any agent you have only seen summarised."
    ),
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "What the agent should do, e.g. 'summarise text'",
            }
        },
        "required": ["query"],
    },
)

ASK_USER = ToolSpec(
    name="ask_user",
    description=(
        "Ask the user for decisions you cannot reasonably assume. Ask everything "
        "you need in one call -- you get very few of these."
    ),
    parameters={
        "type": "object",
        "properties": {
            "questions": {
                "type": "array",
                "minItems": 1,
                "maxItems": 5,
                "items": {
                    "type": "object",
                    "properties": {
                        "text": {"type": "string"},
                        "kind": {"type": "string", "enum": ["choice", "text"]},
                        "options": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "For kind=choice",
                        },
                        "multi": {"type": "boolean"},
                    },
                    "required": ["text", "kind"],
                },
            }
        },
        "required": ["questions"],
    },
)


def tools_for(*, can_search: bool, can_ask: bool, catalog_search: bool) -> list[ToolSpec]:
    """Only offer what is actually usable right now.

    A model offered ``web_search`` with no provider configured will call it,
    receive an error, and spend a round of its budget learning that. A model
    offered ``ask_user`` after the clarification rounds are spent will do the
    same.
    """
    tools: list[ToolSpec] = []
    if can_search:
        tools.append(WEB_SEARCH)
    if catalog_search:
        tools.append(SEARCH_AGENTS)
    if can_ask:
        tools.append(ASK_USER)
    return tools


class ClarificationPending:
    """One outstanding question round, waiting on the user."""

    def __init__(self, question_id: str, questions: list[ClarificationQuestion]) -> None:
        self.question_id = question_id
        self.questions = questions
        self.future: asyncio.Future[dict[str, Any]] = asyncio.get_event_loop().create_future()

    def resolve(self, answers: dict[str, Any]) -> None:
        if not self.future.done():
            self.future.set_result(answers)

    def cancel(self) -> None:
        if not self.future.done():
            self.future.cancel()


def build_questions(raw: list[dict[str, Any]]) -> list[ClarificationQuestion]:
    """Turn what the model asked for into questions the UI can render."""
    questions: list[ClarificationQuestion] = []
    for index, item in enumerate(raw[:5]):
        text = str(item.get("text", "")).strip()
        if not text:
            continue
        options = [
            QuestionOption(value=str(o), label=str(o))
            for o in (item.get("options") or [])
            if str(o).strip()
        ]
        # A model can ask for a choice and then forget to supply any options. A
        # free-text box is a better outcome than a modal with no buttons.
        kind = "choice" if options else "text"
        questions.append(
            ClarificationQuestion(
                id=f"q{index + 1}",
                text=text,
                kind=kind,
                options=options,
                multi=bool(item.get("multi")),
            )
        )
    return questions


def format_answers(
    questions: list[ClarificationQuestion], answers: dict[str, Any]
) -> str:
    """Give the answers back to the model with the questions attached."""
    lines: list[str] = []
    for question in questions:
        value = answers.get(question.id)
        if isinstance(value, list):
            value = ", ".join(str(v) for v in value)
        lines.append(f"Q: {question.text}\nA: {value if value else '(no answer given)'}")
    return "The user answered:\n\n" + "\n\n".join(lines)


def format_results(results: list[SearchResult], query: str) -> str:
    """Search results as prompt text.

    Page content is included when the provider returned it and truncated when it
    did not fit. When there is no content, the text says so -- a model handed
    snippets alone will otherwise summarise headlines it never read.
    """
    if not results:
        return f"No results for {query!r}."

    blocks: list[str] = []
    for index, result in enumerate(results, start=1):
        block = [f"[{index}] {result.title}\n{result.url}"]
        if result.snippet:
            block.append(result.snippet.strip())
        if result.has_content:
            body = result.content.strip()
            block.append(body[:2000] + ("..." if len(body) > 2000 else ""))
        blocks.append("\n".join(block))

    header = f"Results for {query!r}:"
    if not any(r.has_content for r in results):
        header += (
            " (snippets only -- nobody has read these pages, so do not describe "
            "their contents as fact)"
        )
    return header + "\n\n" + "\n\n".join(blocks)


async def run_search(
    provider: SearchProvider, query: str, max_results: int
) -> tuple[list[SearchResult], str | None]:
    """Search, returning results and an error message rather than raising.

    A failed search should cost the model one round and an explanation, not end
    the session.
    """
    try:
        return await provider.search(query, max_results=max_results), None
    except SearchError as exc:
        return [], str(exc)


def new_question_id() -> str:
    return f"q_{uuid.uuid4().hex[:8]}"
