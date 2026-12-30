"""One planning session, start to finish.

The shape of this is two phases and a correction loop.

**Phase A** streams reasoning. The model thinks, searches, asks questions, and
finishes with a plan in prose. It is not asked for JSON, because a local model
asked to produce twenty thousand tokens of deliberation and a perfectly formed
graph in the same breath does neither well.

**Phase B** converts that plan to JSON under a grammar constraint -- LM Studio's
``json_schema`` response format, Ollama's ``format``. Constrained decoding makes
malformed JSON nearly impossible, which is what turns the emit step from hopeful
into reliable.

**Correction** runs the same validator the executor uses. If the graph references
a field that does not exist, the errors go back to the model and it tries again.
This is why the validator's messages name alternatives: a model told "did you
mean 'http_request'?" fixes it, where a model told "invalid" repeats itself.

Cancellation is real throughout. The session owns its task and the open HTTP
stream, so stopping actually closes the connection to the model server rather
than politely ignoring the tokens still arriving -- which on a fanless laptop is
the difference between stopping and pretending to.
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import Awaitable, Callable
from typing import Any

from infinity_shared.events.models import (
    ClarificationQuestion,
    Phase,
    SearchResult as EventSearchResult,
)
from infinity_shared.graph.issues import ValidationIssue
from infinity_shared.graph.mapping import extract_refs
from infinity_shared.graph.models import (
    AgentNode,
    BranchNode,
    Edge,
    ForeachNode,
    WhileNode,
    Workflow,
)
from infinity_shared.graph.validator import validate
from infinity_shared.llm import (
    BaseProvider,
    ContentDelta,
    LLMError,
    Message,
    StreamDone,
    ThinkingDelta,
    ToolCall,
    assistant,
    make_provider,
    profile_for,
    system,
    user,
)
from infinity_shared.manifest import AgentManifest, AgentSpec
from infinity_shared.search import SearchProvider, make_search_provider
from pydantic import ValidationError

from planner import editing, guided, matching, prompts, tools as tools_mod
from planner.catalog import Catalog
from planner.config import Settings

__all__ = ["PlanSession", "SessionOutcome"]

Emit = Callable[[str, dict[str, Any]], Awaitable[None]]


class SessionOutcome:
    completed = "completed"
    cancelled = "cancelled"
    failed = "failed"
    timeout = "timeout"


class PlanSession:
    """A goal in, a validated workflow out, everything in between on the socket."""

    def __init__(
        self,
        goal: str,
        *,
        catalog: Catalog,
        settings: Settings,
        emit: Emit,
        session_id: str | None = None,
        provider: BaseProvider | None = None,
        search: SearchProvider | None = None,
        model: str | None = None,
        allow_web_search: bool = True,
        max_clarification_rounds: int | None = None,
    ) -> None:
        self.id = session_id or f"s_{uuid.uuid4().hex[:12]}"
        self.goal = goal
        self.catalog = catalog
        self.settings = settings
        self._emit = emit

        #: Which server and model, after LLM_BACKEND is applied.
        self.backend = settings.backend()
        self.model = model or self.backend.model
        # PLANNER_EMIT_MODEL names a local model, so on the cloud the JSON phase
        # uses the cloud model too.
        self.emit_model = (
            self.model if self.backend.cloud else (settings.emit_model or self.model)
        )
        self.profile = profile_for(self.model)

        self.provider = provider or make_provider(
            self.backend.provider,
            self.backend.base_url,
            api_key=self.backend.api_key,
            context_window=settings.context_window,
        )
        self._owns_provider = provider is None

        self.allow_web_search = allow_web_search and settings.allow_web_search
        self._search = search
        self._owns_search = search is None

        self.max_clarification_rounds = (
            settings.max_clarification_rounds
            if max_clarification_rounds is None
            else max_clarification_rounds
        )

        self.workflow: Workflow | None = None
        #: The last workflow that parsed but did not validate. Shown as a draft
        #: when every try fails, and kept so a revise can fix it.
        self._draft: Workflow | None = None
        self.plan_text: str = ""
        self.revision = 0
        #: The steps of the workflow on the page, when it was designed step by
        #: step: a revise starts from their words rather than the blocks'.
        self._steps: list[guided.Step] = []
        #: Every change made by a revise, in order, so a later revise and the
        #: ordering step know what the workflow is for now.
        self._changes: list[str] = []
        self.created_at = time.time()

        self._cancelled = asyncio.Event()
        self._pending: tools_mod.ClarificationPending | None = None
        self._searches = 0
        self._clarifications = 0
        self._thinking_tokens = 0
        #: Set when the thinking budget runs out. Not a cancel: the reasoning
        #: phase stops and the session goes on to emit a graph from what it has.
        self._out_of_thinking = False
        self._frame: list[str] = []
        self._frame_deadline = 0.0

    # -- lifecycle ---------------------------------------------------------- #

    @property
    def cancelled(self) -> bool:
        return self._cancelled.is_set()

    def cancel(self) -> None:
        self._cancelled.set()
        if self._pending is not None:
            self._pending.cancel()

    def answer(self, question_id: str, answers: dict[str, Any]) -> bool:
        """Deliver a clarification answer. False if nothing was waiting for it."""
        if self._pending is None or self._pending.question_id != question_id:
            return False
        self._pending.resolve(answers)
        return True

    async def aclose(self) -> None:
        if self._owns_provider:
            await self.provider.aclose()
        if self._owns_search and self._search is not None:
            await self._search.aclose()

    def search_provider(self) -> SearchProvider:
        if self._search is None:
            self._search = make_search_provider(self.settings.search_provider)
        return self._search

    # -- the run ------------------------------------------------------------- #

    async def run(self) -> str:
        """Plan, emit, validate. Returns why the session ended."""
        try:
            await self._announce()
            plan = await self._reason()
            if self.cancelled:
                return SessionOutcome.cancelled

            self.plan_text = plan
            workflow = await self._emit_graph(plan)
            if workflow is None:
                if self.cancelled:
                    return SessionOutcome.cancelled
                if self._draft is not None:
                    # Failed, but the draft is on the page: "revise" works on it.
                    self.workflow = self._draft
                    self.revision = 1
                return SessionOutcome.failed

            self.workflow = workflow
            self.revision = 1
            await self._phase(Phase.done)
            return SessionOutcome.completed

        except asyncio.CancelledError:
            return SessionOutcome.cancelled
        except LLMError as exc:
            await self._error("llm_unavailable", str(exc))
            return SessionOutcome.failed
        except Exception as exc:
            await self._error("planner_failed", f"{type(exc).__name__}: {exc}")
            return SessionOutcome.failed

    async def _announce(self) -> None:
        provider_name: str | None = None
        if self.allow_web_search:
            try:
                provider_name = self.search_provider().name
            except Exception:
                provider_name = None

        await self._send(
            "session.ready",
            {
                "session_id": self.id,
                "model": self.model,
                "thinking_supported": self.profile.emits_thinking,
                "agent_count": len(self.catalog),
                "search_provider": provider_name,
            },
        )

    # -- phase A: reasoning --------------------------------------------------- #

    async def _reason(self) -> str:
        await self._phase(Phase.understanding)

        catalog_text = (
            self.catalog.full_text() if self.catalog.inline else self.catalog.summary_text()
        )
        messages: list[Message] = [
            system(prompts.REASONING_SYSTEM),
            user(
                prompts.reasoning_user_prompt(
                    self.goal,
                    catalog_text,
                    inline=self.catalog.inline,
                    can_search=self.allow_web_search,
                    domain_guidance=self.catalog.domain_guidance(),
                    area_overview=self.catalog.area_overview(),
                    vocabulary=self.catalog.vocabulary_text(),
                )
            ),
        ]

        transcript: list[str] = []
        # Thinking is shown on the first turn and on the turn after the user
        # answers. The turns in between only react to a tool result. With
        # thinking on there too, Qwen3 argued the whole plan out again after
        # every search, so the user read the same reasoning three times before
        # the first question.
        think_now = True

        for _round in range(self.settings.max_rounds):
            if self.cancelled:
                break

            asked_before = self._clarifications
            text, calls = await self._stream(
                messages,
                tools=self._tools(),
                think=think_now or self.settings.think_every_round,
            )
            if text.strip():
                transcript.append(text.strip())

            if not calls or self._out_of_thinking:
                break

            # The model's own turn has to go back into the conversation, or the
            # next round has no idea it already asked something.
            messages.append(
                Message(
                    role="assistant",
                    content=text,
                    tool_calls=[
                        {
                            "id": call.id or call.name,
                            "type": "function",
                            "function": {
                                "name": call.name,
                                "arguments": json.dumps(call.arguments),
                            },
                        }
                        for call in calls
                    ],
                )
            )

            for call in calls:
                result = await self._run_tool(call)
                messages.append(
                    Message(
                        role="tool",
                        name=call.name,
                        tool_call_id=call.id or call.name,
                        content=result,
                    )
                )

            # Only a question that reached the user brings new information worth
            # thinking about. A refused one (over the limit) does not.
            think_now = self._clarifications > asked_before

        plan = "\n\n".join(transcript).strip()
        if not plan and self._out_of_thinking:
            # Cut off before writing any plan. The emit step still has the goal
            # and, with no agents named here, the whole catalogue.
            plan = (
                "(The planning model ran out of thinking time before writing a "
                "plan. Design the simplest workflow that meets the original "
                "request.)"
            )
        return plan

    def _tools(self) -> list:
        return tools_mod.tools_for(
            can_search=self.allow_web_search
            and self._searches < self.settings.max_searches_per_session,
            can_ask=self._clarifications < self.max_clarification_rounds,
            # Always offered, not only for a large catalogue. It is how a request
            # naming a specific vendor finds the generic agent that serves it,
            # and how the model learns that nothing does.
            catalog_search=True,
        )

    async def _run_tool(self, call: ToolCall) -> str:
        if call.name == "web_search":
            return await self._do_search(str(call.arguments.get("query", "")).strip())
        if call.name == "search_agents":
            return self.catalog.search_text(str(call.arguments.get("query", "")).strip())
        if call.name == "ask_user":
            return await self._do_ask(call.arguments.get("questions") or [])
        return f"There is no tool called {call.name!r}."

    async def _do_search(self, query: str) -> str:
        if not query:
            return "web_search needs a query."
        if self._searches >= self.settings.max_searches_per_session:
            return "The search budget for this session is used up. Work with what you have."

        self._searches += 1
        await self._phase(Phase.researching)

        provider = self.search_provider()
        await self._send(
            "search.started",
            {"session_id": self.id, "query": query, "provider": provider.name},
        )

        results, error = await tools_mod.run_search(
            provider, query, self.settings.max_search_results
        )
        if error:
            # Handed back as text so the model can adapt, rather than raised.
            return f"The search failed: {error}. Continue without it, or try a different query."

        await self._send(
            "search.results",
            {
                "session_id": self.id,
                "query": query,
                "provider": provider.name,
                "results": [
                    EventSearchResult(
                        title=r.title, url=r.url, snippet=r.snippet, content=r.content
                    ).model_dump(mode="json")
                    for r in results
                ],
            },
        )
        return tools_mod.format_results(results, query)

    async def _do_ask(self, raw: list[dict[str, Any]]) -> str:
        if self._clarifications >= self.max_clarification_rounds:
            return (
                "No more questions can be asked. Make a reasonable assumption, state "
                "it in the plan, and continue."
            )

        questions = tools_mod.build_questions(raw)
        if not questions:
            return "ask_user needs at least one question with text."

        self._clarifications += 1
        await self._phase(Phase.clarifying)

        question_id = tools_mod.new_question_id()
        self._pending = tools_mod.ClarificationPending(question_id, questions)

        await self._send(
            "clarification.request",
            {
                "session_id": self.id,
                "question_id": question_id,
                "questions": [q.model_dump(mode="json") for q in questions],
                "round": self._clarifications,
            },
        )

        try:
            answers = await asyncio.wait_for(
                self._pending.future, timeout=self.settings.clarification_timeout_s
            )
        except asyncio.TimeoutError:
            return (
                "The user did not answer in time. Make a reasonable assumption, state "
                "it in the plan, and continue."
            )
        except asyncio.CancelledError:
            raise
        finally:
            self._pending = None

        await self._phase(Phase.understanding)
        return tools_mod.format_answers(questions, answers)

    # -- phase B: emitting ---------------------------------------------------- #

    async def _emit_graph(self, plan: str) -> Workflow | None:
        await self._phase(Phase.designing)
        if self.settings.design_mode == "guided":
            designed = await self._design_guided(plan)
            if designed is not _NOT_GUIDED:
                return designed  # type: ignore[return-value]
            await self._note(
                "[could not list the steps; writing the whole workflow in one go instead]"
            )
        return await self._design_single(plan)

    async def _design_single(self, plan: str) -> Workflow | None:
        """The whole workflow as JSON in one answer (``PLANNER_DESIGN_MODE=single``)."""
        schema = _graph_schema()

        # Only the agents the plan named. On an 8B model this is the difference
        # between roughly nine thousand tokens of prompt and roughly two, and the
        # shorter one is also more accurate -- there is less to confuse.
        mentioned = self.catalog.mentioned_in(plan)
        catalog_text = self.catalog.text_for(mentioned)
        messages: list[Message] = [
            system(prompts.EMIT_SYSTEM),
            user(prompts.emit_user_prompt(plan, catalog_text, self.goal)),
        ]

        issues: list[ValidationIssue] = []

        for attempt in range(1, self.settings.max_emit_attempts + 1):
            if self.cancelled:
                return None

            raw = await self._emit_once(messages, schema)
            if raw is None:
                return None

            workflow, issues = self._check(raw)
            if workflow is not None:
                await self._send(
                    "graph.final",
                    {
                        "session_id": self.id,
                        "workflow": workflow.model_dump(mode="json", by_alias=True),
                        "warnings": [i.model_dump(mode="json") for i in issues],
                        "revision": self.revision + 1,
                    },
                )
                return workflow

            if attempt < self.settings.max_emit_attempts:
                # Each try is a fresh request, so the model server's counter
                # starts again from zero. Without this line the page shows
                # nothing, and the restarts look like a model that will not stop
                # thinking (13 Dec 2026).
                problems = sum(1 for i in issues if i.severity == "error")
                await self._send(
                    "assistant.delta",
                    {
                        "session_id": self.id,
                        "text": (
                            f"\n[try {attempt} of {self.settings.max_emit_attempts}: "
                            f"the workflow had {problems} problem(s); asking the "
                            f"model to fix them]\n"
                        ),
                    },
                )

                # The failed graph may reference an agent the plan did not name.
                # Widening the context on retry means the correction round has
                # the fields it needs to actually fix the reference.
                widened = mentioned | self.catalog.mentioned_in(json.dumps(raw))
                if widened != mentioned:
                    mentioned = widened
                    messages[1] = user(
                        prompts.emit_user_prompt(
                            plan, self.catalog.text_for(mentioned), self.goal
                        )
                    )

                # Self-correction: the same errors a human would be shown, fed
                # back verbatim.
                messages.append(assistant(json.dumps(raw)[:4000]))
                messages.append(
                    user(prompts.retry_prompt(issues, attempt, self.settings.max_emit_attempts))
                )

        await self._give_up(issues)
        return None

    async def _emit_once(self, messages: list[Message], schema: dict) -> Any:
        """One attempt at the graph; reports an error when no JSON came back."""
        parsed = await self._ask_json(messages, schema)
        if parsed is None and not self.cancelled:
            await self._error(
                "emit_not_json",
                "the model did not produce parseable JSON, with or without a schema "
                "constraint. This usually means it ran out of tokens mid-object -- try "
                "a larger PLANNER_EMIT_MAX_TOKENS, a larger context in LM Studio, or a "
                "smaller workflow.",
            )
        return parsed

    async def _ask_json(
        self, messages: list[Message], schema: dict, *, constrain: bool = True
    ) -> Any:
        """One JSON answer, constrained if the server can manage it; None if none parses.

        Grammar-constrained decoding is what makes this reliable, but support for
        it varies by server and engine version -- LM Studio's json_schema handling
        has changed across releases, and a complex schema compiles to a large
        grammar. So an unparseable constrained result falls back to asking plainly
        for JSON rather than failing the session, and says which path produced the
        answer.
        """
        text_parts: list[str] = []
        # A server that cannot apply a schema (Ollama cloud) writes it into the
        # prompt instead. There the plain retry still needs it, or the model is
        # asked for JSON without being told its shape.
        send_schema = constrain or not self.provider.constrains(self.emit_model)
        async for chunk in self.provider.stream(
            messages,
            model=self.emit_model,
            json_schema=schema if send_schema else None,
            temperature=self.settings.emit_temperature,
            # Without a cap Qwen3-8B, which LM Studio cannot stop from thinking
            # here, thought for 8,000+ tokens and wrote no JSON (13 Dec 2026).
            max_tokens=self.settings.emit_max_tokens,
            think=False,  # the thinking already happened in phase A
        ):
            if self.cancelled:
                return None
            if isinstance(chunk, ContentDelta):
                text_parts.append(chunk.text)

        raw = "".join(text_parts).strip()
        parsed = _parse_json(raw)
        if parsed is not None or not constrain:
            return parsed

        # Either the server ignored the schema or the grammar produced something
        # truncated. Worth one plain attempt before giving up.
        await self._note("[constrained output failed; retrying without it]")
        fallback = list(messages) + [
            user(
                "Return the answer as a single JSON object and nothing else. "
                "No explanation, no code fence."
            )
        ]
        return await self._ask_json(fallback, schema, constrain=False)

    def _check(
        self, raw: Any, *, keep_imagined: dict[str, str] | None = None
    ) -> tuple[Workflow | None, list[ValidationIssue]]:
        """Structural parse, then the executor's own validator.

        Imagined blocks are checked as blocks that take and give anything, so the
        real blocks around them are still checked properly; each is reported as
        a warning. ``keep_imagined`` carries the ones already on the page through
        a revise whose answer left ``meta`` out. A value read from a step that
        does not exist is read from the step meant, or from an imagined block
        added for it (``guided.supply_missing_sources``); an output a block does
        not list is read from where it clearly is (``guided.fix_output_paths``);
        a link that makes steps wait for each other, against the plan's order,
        is cut (``guided.break_loops``). A cut is also passed back with the
        errors, so a retry knows why an input it gave has gone.
        """
        real = set(self.catalog.names())
        raw = _fill_defaults(raw)
        repairs = guided.settle_missing_targets(raw, real) + _drop_dangling_edges(raw)
        try:
            workflow = Workflow.model_validate(raw)
        except ValidationError as exc:
            return None, _from_pydantic(exc)

        workflow = self._settle_imagined(workflow, keep_imagined or {})
        workflow, supplied = guided.supply_missing_sources(workflow, real)
        manifest = self._manifest_for(workflow)
        workflow, rerouted = guided.fix_output_paths(workflow, manifest)
        workflow, looped = guided.loop_over_lists(workflow, manifest)
        workflow, dropped = guided.drop_mistyped_inputs(workflow, manifest)
        workflow, unlooped = guided.break_loops(workflow)
        repairs += supplied + rerouted + looped + dropped + unlooped
        report = validate(workflow, manifest)
        if not report.ok:
            self._draft = _join_by_data(workflow)
            return None, report.errors + unlooped
        warnings = repairs + self._imagined_warnings(workflow) + report.warnings
        return _join_by_data(workflow), warnings

    # -- imagined blocks ------------------------------------------------------- #

    def _settle_imagined(self, workflow: Workflow, keep: dict[str, str]) -> Workflow:
        """Which blocks are imagined: listed as such, and no real agent by that name."""
        listed = {**keep, **workflow.meta.imagined}
        settled = {
            node.id: listed[node.id]
            for node in workflow.agent_nodes()
            if node.id in listed and self.catalog.get(node.agent) is None
        }
        if settled == workflow.meta.imagined:
            return workflow
        meta = workflow.meta.model_copy(update={"imagined": settled})
        return workflow.model_copy(update={"meta": meta})

    def _manifest_for(self, workflow: Workflow) -> AgentManifest:
        """The real agents, plus stand-ins for this workflow's imagined blocks."""
        imagined = {
            node.agent: workflow.meta.imagined[node.id]
            for node in workflow.agent_nodes()
            if node.id in workflow.meta.imagined
        }
        if not imagined:
            return self.catalog.manifest
        agents = [*self.catalog.manifest.agents, *guided.imagined_specs(imagined)]
        return self.catalog.manifest.model_copy(update={"agents": agents})

    # -- edited by hand ----------------------------------------------------------- #

    def adopt(self, raw: Any, edits: list[str] | None = None) -> list[ValidationIssue]:
        """Take the workflow as edited on the page as the one to revise from.

        Raises ``editing.EditedWorkflowError`` when it does not parse; the
        session's own workflow is then left as it was. One that parses is
        adopted even with check errors (returned), since a revise can fix them.
        Step words are kept only for blocks that are still the same kind of
        block with the same agent, so a revise is not told a replaced block
        still does what the old one did. Imagined blocks added by hand are in
        ``meta.imagined``, where the revise keeps them like the planner's own.
        """
        result = editing.adopt(raw, self.catalog)
        workflow = result.workflow
        assert workflow is not None

        before = self.workflow.node_map() if self.workflow is not None else {}
        now = workflow.node_map()

        def same(step: guided.Step) -> bool:
            old, new = before.get(step.id), now.get(step.id)
            if old is None or new is None or type(old) is not type(new):
                return False
            return getattr(old, "agent", None) == getattr(new, "agent", None)

        self._steps = [step for step in self._steps if same(step)]
        self.workflow = workflow
        if self.revision == 0:
            self.revision = 1
        said = "; ".join(e.strip() for e in (edits or []) if str(e).strip())[:600]
        self._changes.append(
            f"edited by hand on the page ({said})" if said else "edited by hand on the page"
        )
        return result.errors

    @staticmethod
    def _imagined_warnings(workflow: Workflow) -> list[ValidationIssue]:
        return [
            ValidationIssue(
                code="imagined_block",
                message=(
                    f"{node.agent!r} is imagined: no real block does this yet "
                    f"({workflow.meta.imagined[node.id]}). It is drawn so the gap "
                    f"shows; build it, or change this step, before running."
                ),
                node_id=node.id,
                severity="warning",
            )
            for node in workflow.agent_nodes()
            if node.id in workflow.meta.imagined
        ]

    # -- guided design ----------------------------------------------------------- #

    async def _design_guided(self, plan: str) -> Workflow | None | object:
        """Steps, a real block for each, the wiring, then the order (planner/guided.py).

        Returns ``_NOT_GUIDED`` when the model could not list the steps at all, so
        the caller can fall back to writing the workflow in one go.
        """
        await self._note("[design 1 of 4: listing the steps]")
        raw = await self._ask_json(
            [system(prompts.STEPS_SYSTEM), user(prompts.steps_prompt(self.goal, plan))],
            guided.steps_schema(),
        )
        if self.cancelled:
            return None
        name, steps = guided.read_steps(raw)
        if not steps:
            return _NOT_GUIDED

        blocks = await self._pick_blocks(steps)
        if self.cancelled:
            return None
        return await self._wire(name, steps, blocks, plan)

    async def _pick_blocks(
        self,
        steps: list[guided.Step],
        *,
        keep: dict[str, AgentSpec | None] | None = None,
        goal: str | None = None,
        stage: str = "design",
    ) -> dict[str, AgentSpec | None]:
        """Step id -> its real block, or None where the step gets an imagined one.

        ``keep`` holds the blocks of steps a revise left as they were: those
        are not picked again.
        """
        keep = keep or {}
        actions = [step for step in steps if step.type == "action"]
        lists = matching.shortlists(
            self.catalog, {step.id: step.words for step in actions if step.id not in keep}
        )
        options = {step_id: [s.name for s in specs] for step_id, specs in lists.items() if specs}

        picked: dict[str, str | None] = {}
        if options:
            await self._note(f"[{stage} 2 of 4: picking a real block for each new or changed step]"
                             if keep else f"[{stage} 2 of 4: picking a real block for each step]")
            raw = await self._ask_json(
                [
                    system(prompts.CHOOSE_SYSTEM),
                    user(
                        prompts.choose_prompt(
                            goal or self.goal,
                            [
                                (
                                    step.id,
                                    step.words,
                                    [(s.name, _first_sentence(s.description)) for s in lists[step.id]],
                                )
                                for step in actions
                                if step.id in options
                            ],
                        )
                    ),
                ],
                guided.choice_schema(options),
            )
            picked = guided.read_choices(raw, options)

        blocks = {
            step.id: keep[step.id]
            if step.id in keep
            else self.catalog.get(picked[step.id]) if picked.get(step.id) else None
            for step in actions
        }
        await self._note(
            "[blocks: "
            + "; ".join(
                f"{step_id} -> {spec.name if spec else 'imagined (no real block)'}"
                for step_id, spec in blocks.items()
            )
            + "]"
        )
        return blocks

    async def _wire(
        self,
        name: str,
        steps: list[guided.Step],
        blocks: dict[str, AgentSpec | None],
        plan: str,
        *,
        goal: str | None = None,
        current: Workflow | None = None,
        show_draft: bool = True,
        stage: str = "design",
    ) -> Workflow | None:
        """Ask for every step's inputs, build the graph, check it, retry with the problems.

        A graph that checks out is then put in order (``_order``) before it is sent.
        ``current`` is the workflow a revise starts from: each step it already
        had is shown with the inputs it has now, to keep what the change does
        not touch.
        """
        goal = goal or self.goal
        await self._note(f"[{stage} 3 of 4: connecting the steps]")
        schema = guided.wiring_schema(steps, blocks)
        messages: list[Message] = [
            system(prompts.WIRE_SYSTEM),
            user(
                prompts.wire_prompt(
                    goal,
                    plan,
                    [self._describe_step(step, blocks, steps, current) for step in steps],
                )
            ),
        ]
        real = set(self.catalog.names())
        total = self.settings.max_emit_attempts
        issues: list[ValidationIssue] = []

        for attempt in range(1, total + 1):
            raw = await self._ask_json(messages, schema)
            if self.cancelled:
                return None
            if raw is None:
                issues = [ValidationIssue(code="not_json", message="the answer was not JSON")]
            else:
                built = guided.assemble(name, steps, blocks, raw, real_names=real)
                workflow, issues = self._check(built)
                if workflow is not None:
                    workflow, issues = await self._order(workflow, issues, steps, goal, stage=stage)
                    if self.cancelled:
                        return None
                    self._steps = steps
                    await self._send_final(workflow, issues, self.revision + 1)
                    return workflow

            if attempt < total:
                await self._announce_retry(attempt, issues)
                if raw is not None:
                    messages.append(assistant(json.dumps(raw)[:4000]))
                messages.append(user(prompts.wire_retry_prompt(issues, attempt, total)))

        await self._give_up(issues, show_draft=show_draft)
        return None

    async def _order(
        self,
        workflow: Workflow,
        issues: list[ValidationIssue],
        steps: list[guided.Step],
        goal: str | None = None,
        *,
        stage: str = "design",
    ) -> tuple[Workflow, list[ValidationIssue]]:
        """Step 4: the blocks in the order the rules of the workflow's business areas call for.

        The model numbers the blocks, given only the rules of the areas this
        workflow works in; the code then makes the run and the drawing follow
        those numbers (``guided.apply_order``). An answer that gives no usable
        number keeps the order the plan listed. Ordering never costs a design
        that already checked out: if the ordered graph failed the check, the
        connected one is sent as it was. The checker's warnings are those of the
        ordered graph, since a line can join a block that had none.
        """
        # The goal, not the step titles: those are the model's words, and "Read
        # the scan order" brought in the rules of retail orders.
        goal = goal or self.goal
        agents = [node.agent for node in workflow.agent_nodes()]
        rules, areas = self.catalog.rules_for(self.catalog.areas_of(agents, goal))
        by = f", by the rules of {'; '.join(areas)}" if areas else ""
        await self._note(f"[{stage} 4 of 4: putting the blocks in order{by}]")

        raw = await self._ask_json(
            [
                system(prompts.ORDER_SYSTEM),
                user(
                    prompts.order_prompt(
                        goal, rules, guided.order_lines(workflow, self._what_blocks_do(workflow, steps))
                    )
                ),
            ],
            guided.order_schema(workflow),
        )
        if self.cancelled:
            return workflow, issues
        places = guided.read_order(raw, workflow)
        if places is None:
            await self._note("[order: no usable answer; keeping the order the plan listed]")
            places = guided.plan_order(workflow)

        ordered = guided.apply_order(workflow, places)
        manifest = self._manifest_for(workflow)
        report = validate(ordered.workflow, manifest)
        if not report.ok:
            await self._note("[order: the ordered workflow did not check out; keeping it as connected]")
            return workflow, issues
        before = validate(workflow, manifest).warnings
        await self._note(f"[order: {guided.order_text(ordered)}]")
        return ordered.workflow, [i for i in issues if i not in before] + report.warnings

    def _what_blocks_do(self, workflow: Workflow, steps: list[guided.Step]) -> dict[str, str]:
        """Block id -> what it does: its step's words, else why it was added, else its block's."""
        does = {step.id: step.does for step in steps}
        for node_id, why in workflow.meta.imagined.items():
            does.setdefault(node_id, why)
        for node in workflow.agent_nodes():
            spec = self.catalog.get(node.agent)
            if node.id not in does and spec is not None:
                does[node.id] = _first_sentence(spec.description)
        return does

    def _describe_step(
        self,
        step: guided.Step,
        blocks: dict[str, AgentSpec | None],
        steps: list[guided.Step],
        current: Workflow | None = None,
    ) -> str:
        head = f"- {step.id} ({step.type}) \"{step.title}\": {step.does}"
        if step.inside:
            head += f"\n  repeats inside: {step.inside}"
        now = _wiring_now(current, step, blocks.get(step.id))
        if now:
            head += f"\n  given now (keep this unless the change needs otherwise): {now}"
        if step.type == "decision":
            later = ", ".join(s.id for s in steps[steps.index(step) + 1 :]) or "nothing (it is the last step)"
            return f"{head}\n  can go to: {later}"
        if step.type == "for_each":
            inside = ", ".join(s.id for s in steps if s.inside == step.id) or "nothing yet"
            return f"{head}\n  repeats: {inside}"
        spec = blocks.get(step.id)
        if spec is None:
            return (
                f"{head}\n  block: IMAGINED -- no real block does this. Give it the "
                f"inputs it would sensibly need."
            )
        described = self.catalog.describe(spec).replace("\n", "\n  ")
        return f"{head}\n  block:\n  {described}"

    # -- reporting a design ----------------------------------------------------- #

    async def _send_final(
        self, workflow: Workflow, issues: list[ValidationIssue], revision: int
    ) -> None:
        await self._send(
            "graph.final",
            {
                "session_id": self.id,
                "workflow": workflow.model_dump(mode="json", by_alias=True),
                "warnings": [i.model_dump(mode="json") for i in issues],
                "revision": revision,
            },
        )

    async def _announce_retry(self, attempt: int, issues: list[ValidationIssue]) -> None:
        # Each try is a fresh request, so the model server's counter starts again
        # from zero. Without this line the page shows nothing, and the restarts
        # look like a model that will not stop thinking (13 Dec 2026).
        problems = sum(1 for i in issues if i.severity == "error")
        await self._note(
            f"[try {attempt} of {self.settings.max_emit_attempts}: the workflow had "
            f"{problems} problem(s); asking the model to fix them]"
        )

    async def _give_up(
        self, issues: list[ValidationIssue], *, show_draft: bool = True
    ) -> None:
        """Out of tries: show the last draft, if one parsed, then the problems."""
        errors = [i for i in issues if i.severity == "error"] or [
            ValidationIssue(code="no_workflow", message="no usable workflow came back")
        ]
        if show_draft and self._draft is not None:
            draft = self._draft
            await self._send(
                "graph.draft",
                {
                    "session_id": self.id,
                    "workflow": draft.model_dump(mode="json", by_alias=True),
                    "errors": [i.model_dump(mode="json") for i in errors],
                    "warnings": [
                        i.model_dump(mode="json") for i in self._imagined_warnings(draft)
                    ],
                },
            )
        await self._send(
            "validation.failed",
            {
                "session_id": self.id,
                "errors": [i.model_dump(mode="json") for i in errors],
                "attempt": self.settings.max_emit_attempts,
                "max_attempts": self.settings.max_emit_attempts,
            },
        )

    async def _note(self, text: str) -> None:
        """A line of progress in the page's narration."""
        await self._send("assistant.delta", {"session_id": self.id, "text": f"\n{text}\n"})

    # -- revision -------------------------------------------------------------- #

    async def revise(self, instruction: str) -> Workflow | None:
        """Change an existing graph without re-planning it from scratch.

        In the guided design mode a change goes through the same four short
        answers as a new design (``_revise_guided``), so it gets the same
        templates that only allow real blocks and real outputs, and the same
        ordering step. Before 29 Dec 2026 a revise asked for the whole graph
        in one answer, with no template and no ordering: it failed often, and
        a change that did check out was drawn in whatever order it came back.

        Either way, the workflow on the page stays as it was when the change
        fails: a failed change is reported, not drawn over the last good one.
        """
        if self.workflow is None:
            await self._error("nothing_to_revise", "no workflow has been produced yet")
            return None

        await self._phase(Phase.designing)
        workflow: Workflow | None = None
        guided_answer: Workflow | None | object = _NOT_GUIDED
        if self.settings.design_mode == "guided":
            guided_answer = await self._revise_guided(instruction)
            if guided_answer is _NOT_GUIDED and not self.cancelled:
                await self._note(
                    "[could not list the changed steps; rewriting the whole workflow in one go instead]"
                )
        if guided_answer is _NOT_GUIDED:
            workflow = await self._revise_single(instruction)
        else:
            workflow = guided_answer  # type: ignore[assignment]

        if workflow is None:
            return None
        self.workflow = workflow
        self.revision += 1
        self._changes.append(instruction)
        await self._phase(Phase.done)
        return workflow

    def _goal_with(self, instruction: str) -> str:
        """The request as it stands after this change and every earlier one."""
        changes = [*self._changes, instruction]
        listed = "\n".join(f"- {change}" for change in changes)
        # Not "in order": the ordering step reads this text for business areas,
        # and "order" brought in the rules of retail orders for every revise.
        return f"{self.goal}\n\nChanged since, oldest first:\n{listed}"

    async def _revise_guided(self, instruction: str) -> Workflow | None | object:
        """The change as a new list of steps, then blocks, wiring and order, as a design is made.

        Steps the change leaves as they were keep their blocks (no second pick)
        and are shown with the inputs they have now. Returns ``_NOT_GUIDED``
        when the steps cannot be listed or changed this way, so the caller can
        fall back to rewriting the graph in one go.
        """
        current = self.workflow
        assert current is not None
        if any(isinstance(node, WhileNode) for node in current.nodes):
            return _NOT_GUIDED  # the step list has no "repeat while"

        before = guided.steps_of(current, self._what_blocks_do(current, self._steps))
        goal = self._goal_with(instruction)
        await self._note("[change 1 of 4: changing the list of steps]")
        raw = await self._ask_json(
            [
                system(prompts.REVISE_STEPS_SYSTEM),
                user(prompts.revise_steps_prompt(self.goal, self._changes, instruction, before)),
            ],
            guided.steps_schema(),
        )
        if self.cancelled:
            return None
        name, steps = guided.read_steps(raw)
        if not steps:
            return _NOT_GUIDED
        if not (isinstance(raw, dict) and str(raw.get("name") or "").strip()):
            name = current.name

        keep = guided.kept_blocks(before, steps, current, self.catalog.get)
        blocks = await self._pick_blocks(steps, keep=keep, goal=goal, stage="change")
        if self.cancelled:
            return None
        plan = f"{self.plan_text}\n\nThe change asked for now: {instruction}".strip()
        return await self._wire(
            name, steps, blocks, plan, goal=goal, current=current, show_draft=False, stage="change"
        )

    async def _revise_single(self, instruction: str) -> Workflow | None:
        """The whole changed graph in one answer, then put in order (``PLANNER_DESIGN_MODE=single``)."""
        assert self.workflow is not None
        current = json.dumps(self.workflow.model_dump(mode="json", by_alias=True), indent=2)
        messages: list[Message] = [
            system(prompts.REVISE_SYSTEM),
            user(prompts.revise_prompt(instruction, current, self.catalog.full_text())),
        ]

        schema = _graph_schema()
        issues: list[ValidationIssue] = []
        imagined = dict(self.workflow.meta.imagined)

        for attempt in range(1, self.settings.max_emit_attempts + 1):
            raw = await self._emit_once(messages, schema)
            if raw is None:
                return None

            workflow, issues = self._check(raw, keep_imagined=imagined)
            if workflow is not None:
                workflow, issues = await self._order(
                    workflow, issues, [], self._goal_with(instruction), stage="change"
                )
                if self.cancelled:
                    return None
                self._steps = []  # written whole: no step words to keep
                await self._send_final(workflow, issues, self.revision + 1)
                return workflow

            if attempt < self.settings.max_emit_attempts:
                await self._announce_retry(attempt, issues)
                messages.append(assistant(json.dumps(raw)[:4000]))
                messages.append(
                    user(prompts.retry_prompt(issues, attempt, self.settings.max_emit_attempts))
                )

        await self._give_up(issues, show_draft=False)
        return None

    # -- streaming ------------------------------------------------------------- #

    async def _stream(
        self, messages: list[Message], tools: list, *, think: bool = True
    ) -> tuple[str, list[ToolCall]]:
        """One model turn, with reasoning forwarded as it arrives.

        ``think=False`` turns the model's thinking off for this turn. ``True``
        leaves it to the provider, which turns it on for a model that can think.
        """
        content: list[str] = []
        calls: list[ToolCall] = []
        self._frame = []
        self._frame_deadline = time.monotonic() + self.settings.thinking_frame_ms / 1000

        stream = self.provider.stream(
            messages,
            model=self.model,
            tools=tools or None,
            temperature=self.settings.temperature,
            think=None if think else False,
        )

        try:
            async for chunk in stream:
                if self.cancelled:
                    # Closing the generator aborts the HTTP request, so the model
                    # server actually stops generating.
                    await stream.aclose()
                    break

                if isinstance(chunk, ThinkingDelta):
                    await self._thinking(chunk.text)
                    if self._out_of_thinking:
                        # Over budget. Closing the stream stops the model
                        # generating; the session then goes on to the graph
                        # with whatever plan it has.
                        await stream.aclose()
                        break
                elif isinstance(chunk, ContentDelta):
                    content.append(chunk.text)
                    await self._send(
                        "assistant.delta", {"session_id": self.id, "text": chunk.text}
                    )
                elif isinstance(chunk, ToolCall):
                    calls.append(chunk)
                elif isinstance(chunk, StreamDone):
                    break
        finally:
            await self._flush_thinking()

        return "".join(content), calls

    async def _thinking(self, text: str) -> None:
        """Batch reasoning into frames.

        Per-token socket emits will lock up a browser on a twenty-thousand-token
        trace, and the user cannot read that fast anyway.
        """
        self._thinking_tokens += max(1, len(text) // 4)
        self._frame.append(text)

        if time.monotonic() >= self._frame_deadline:
            await self._flush_thinking()

        if (
            self._thinking_tokens > self.settings.max_thinking_tokens
            and not self._out_of_thinking
        ):
            # Wrapping up means moving on to the graph, not cancelling. A cancel
            # here used to end the session with no graph, after telling the page
            # it was wrapping up.
            self._out_of_thinking = True
            await self._send(
                "assistant.delta",
                {
                    "session_id": self.id,
                    "text": "\n[the model is still deliberating; wrapping up]\n",
                },
            )

    async def _flush_thinking(self) -> None:
        if not self._frame:
            return
        text = "".join(self._frame)
        self._frame = []
        self._frame_deadline = time.monotonic() + self.settings.thinking_frame_ms / 1000
        await self._send("thinking.delta", {"session_id": self.id, "text": text})

    # -- emitting -------------------------------------------------------------- #

    async def _send(self, event: str, payload: dict[str, Any]) -> None:
        await self._emit(event, payload)

    async def _phase(self, phase: Phase) -> None:
        await self._send("phase", {"session_id": self.id, "phase": phase.value})

    async def _error(self, code: str, message: str) -> None:
        await self._send("error", {"session_id": self.id, "code": code, "message": message})


#: What ``_design_guided`` returns when the model could not list the steps.
_NOT_GUIDED = object()


#: How much of a step's present wiring a revise shows, so one large constant
#: cannot crowd out the rest of the prompt.
_WIRING_SHOWN = 1200


def _wiring_now(current: Workflow | None, step: guided.Step, spec: AgentSpec | None) -> str:
    """What a step of the workflow on the page is given now, as JSON.

    Empty for a step the workflow did not have, or one that is now of another
    kind or uses another block: its old inputs would only mislead.
    """
    node = current.get(step.id) if current is not None else None
    if node is None:
        return ""
    if step.type == "decision" and isinstance(node, BranchNode):
        fields = {"inputs", "cases", "default"}
    elif step.type == "for_each" and isinstance(node, ForeachNode):
        fields = {"over"}
    elif step.type == "action" and isinstance(node, AgentNode) and (spec is None or node.agent == spec.name):
        fields = {"inputs", "config"}
    else:
        return ""
    given = node.model_dump(mode="json", by_alias=True, include=fields, exclude_defaults=True)
    text = json.dumps(given) if given else ""
    return text if len(text) <= _WIRING_SHOWN else text[: _WIRING_SHOWN - 1] + "…"


def _first_sentence(text: str, limit: int = 160) -> str:
    """A block's description cut to what fits on one line of a pick list."""
    first = text.strip().split(". ", 1)[0].rstrip(".")
    return first if len(first) <= limit else first[: limit - 1].rstrip() + "…"


# --------------------------------------------------------------------------- #
# Schema helpers
# --------------------------------------------------------------------------- #


def _graph_schema() -> dict[str, Any]:
    """The workflow schema, trimmed for grammar-constrained decoding.

    Canvas positions are removed: they are advisory, the frontend lays the graph
    out itself, and every field in the schema is one more thing a small model can
    spend tokens getting wrong.
    """
    schema = Workflow.model_json_schema()
    for name, definition in (schema.get("$defs") or {}).items():
        properties = definition.get("properties") or {}
        properties.pop("position", None)
    return schema


def _parse_json(raw: str) -> Any:
    """Parse a model's JSON, tolerating the two things they wrap it in.

    A code fence and a sentence of preamble are the common failures when a
    constraint did not apply. Recovering from them is cheaper than a whole
    correction round, and costs nothing when the output was already clean.
    """
    import re

    if not raw:
        return None

    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass

    fenced = re.search(r"```(?:json)?\s*(.+?)```", raw, re.DOTALL)
    if fenced:
        try:
            return json.loads(fenced.group(1).strip())
        except json.JSONDecodeError:
            pass

    start, end = raw.find("{"), raw.rfind("}")
    if 0 <= start < end:
        try:
            return json.loads(raw[start : end + 1])
        except json.JSONDecodeError:
            pass

    return None


def _fill_defaults(raw: Any) -> Any:
    """Forgive the two things models reliably leave out.

    Neither carries meaning -- an id and a version the model has no opinion about
    -- so rejecting a graph over them would burn a correction round on nothing.
    """
    if not isinstance(raw, dict):
        return raw
    raw.setdefault("version", "1.0")
    raw.setdefault("id", f"wf_{uuid.uuid4().hex[:8]}")
    raw.setdefault("name", "Workflow")
    return raw


def _drop_dangling_edges(raw: Any) -> list[ValidationIssue]:
    """Remove drawn lines that point at a node the graph does not have.

    Lines are for the canvas: the run order comes from the data each node reads
    (see ``infinity_shared.graph.deps``). A line to a node that does not exist
    can mean nothing, yet it failed whole graphs: Qwen3-8B spent five tries on
    "edge 'n1' has source 'n1', which is not a node in this graph" (13 Dec 2026).
    Each line removed is reported as a warning.
    """
    if not isinstance(raw, dict):
        return []
    nodes, edges = raw.get("nodes"), raw.get("edges")
    if not isinstance(nodes, list) or not isinstance(edges, list):
        return []
    ids = {n["id"] for n in nodes if isinstance(n, dict) and isinstance(n.get("id"), str)}

    kept: list[Any] = []
    issues: list[ValidationIssue] = []
    for edge in edges:
        if not isinstance(edge, dict):
            kept.append(edge)  # malformed: left for the parse to report
            continue
        missing = [
            end for end in (edge.get("source"), edge.get("target"))
            if not (isinstance(end, str) and end in ids)
        ]
        if not missing:
            kept.append(edge)
            continue
        issues.append(
            ValidationIssue(
                code="edge_dropped",
                message=(
                    f"removed the line {edge.get('id')!r} from {edge.get('source')!r} "
                    f"to {edge.get('target')!r}: there is no node called {missing[0]!r}"
                ),
                severity="warning",
            )
        )
    raw["edges"] = kept
    return issues


def _join_by_data(workflow: Workflow) -> Workflow:
    """Draw a line wherever one node reads another's output and none is drawn.

    The run order already follows the data, so this changes nothing about how
    the workflow runs. It is for the canvas, which draws only ``edges``: a graph
    whose lines were removed, or never written, showed as loose blocks. Lines are
    only added between nodes in the same container, as a line across a
    container's border is not one the canvas lays out.
    """
    by_id = workflow.node_map()
    joined = {(edge.source, edge.target) for edge in workflow.edges}
    taken = {edge.id for edge in workflow.edges}
    added: list[Edge] = []

    for node in workflow.nodes:
        bindings = list((getattr(node, "inputs", {}) or {}).values())
        if isinstance(node, ForeachNode):
            bindings.append(node.over)
        sources = sorted({ref.node_id for b in bindings for ref in extract_refs(b)})
        for source in sources:
            other = by_id.get(source)
            if other is None or source == node.id or other.parent != node.parent:
                continue
            if (source, node.id) in joined:
                continue
            edge_id, n = f"{source}_to_{node.id}", 2
            while edge_id in taken:
                edge_id, n = f"{source}_to_{node.id}_{n}", n + 1
            added.append(Edge(id=edge_id, source=source, target=node.id, kind="data"))
            joined.add((source, node.id))
            taken.add(edge_id)

    if not added:
        return workflow
    return workflow.model_copy(update={"edges": [*workflow.edges, *added]})


def _from_pydantic(exc: ValidationError) -> list[ValidationIssue]:
    """Turn structural parse errors into the same shape as validation issues."""
    issues: list[ValidationIssue] = []
    for error in exc.errors()[:12]:
        location = ".".join(str(part) for part in error["loc"])
        node_id = None
        parts = error["loc"]
        if len(parts) >= 2 and parts[0] == "nodes":
            node_id = str(parts[1])
        issues.append(
            ValidationIssue(
                code="schema",
                message=f"{location}: {error['msg']}",
                node_id=node_id,
            )
        )
    return issues
