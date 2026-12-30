"""The socket server, and the HTTP app it is mounted on.

The planner has a socket layer where the executor does not, for two reasons the
executor does not have: reasoning arrives as a continuous stream of tokens, and
clarification answers have to travel back the other way *while the model is
waiting on them*. Polling can do neither.

One session per connected client. When a client disconnects its session is
cancelled -- which closes the HTTP stream to the model server, so a browser tab
being closed actually stops the laptop generating rather than leaving it running
for a reader that no longer exists.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

import socketio
from fastapi import Body, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from infinity_shared.events.models import CLIENT_EVENTS, NAMESPACE
from infinity_shared.search import provider_status
from pydantic import ValidationError

from planner import __version__
from planner import editing
from planner.catalog import Catalog
from planner.config import PROJECT_ROOT, Settings, get_settings
from planner.session import PlanSession, SessionOutcome

log = logging.getLogger(__name__)

__all__ = ["create_app", "PlannerNamespace"]

#: The contract's event names (``session.start``) to the names python-socketio
#: looks handlers up by (``on_session_start``).
_HANDLER_EVENTS = {name: name.replace(".", "_") for name in CLIENT_EVENTS}


class PlannerNamespace(socketio.AsyncNamespace):
    """Everything that happens on ``/planner``."""

    def __init__(self, settings: Settings, catalog: Catalog) -> None:
        super().__init__(NAMESPACE)
        self.settings = settings
        self.catalog = catalog
        self._sessions: dict[str, PlanSession] = {}
        self._tasks: dict[str, asyncio.Task[str]] = {}

    async def trigger_event(self, event: str, *args: Any) -> Any:
        """Route the contract's dotted event names to their handlers.

        The shared contract names client events ``session.start``,
        ``session.answer`` and so on, and that is what the page and
        scripts/smoke_socket.py send. python-socketio finds a handler by putting
        ``on_`` in front of the event name, and a method name cannot contain a
        dot -- so without this, every event from the page was dropped silently.
        """
        return await super().trigger_event(_HANDLER_EVENTS.get(event, event), *args)

    # -- connection ---------------------------------------------------------- #

    async def on_connect(self, sid: str, environ: dict, auth: Any = None) -> None:
        log.info("planner client connected: %s", sid)

    async def on_disconnect(self, sid: str) -> None:
        # Cancelling here is what stops a closed browser tab leaving a model
        # generating into nothing.
        session = self._sessions.pop(sid, None)
        if session is not None:
            session.cancel()
            await session.aclose()
        task = self._tasks.pop(sid, None)
        if task is not None:
            task.cancel()
        log.info("planner client disconnected: %s", sid)

    # -- events -------------------------------------------------------------- #

    async def on_session_start(self, sid: str, data: dict[str, Any]) -> None:
        if sid in self._tasks and not self._tasks[sid].done():
            await self._fail(sid, "already_running", "this connection already has a session")
            return

        goal = str((data or {}).get("goal", "")).strip()
        if not goal:
            await self._fail(sid, "no_goal", "a goal is required to start planning")
            return

        session = PlanSession(
            goal,
            catalog=self.catalog,
            settings=self.settings,
            emit=self._emitter(sid),
            model=(data or {}).get("model"),
            allow_web_search=bool((data or {}).get("allow_web_search", True)),
            max_clarification_rounds=(data or {}).get("max_clarification_rounds"),
        )
        self._sessions[sid] = session
        self._tasks[sid] = asyncio.create_task(self._drive(sid, session))

    async def on_session_answer(self, sid: str, data: dict[str, Any]) -> None:
        session = self._sessions.get(sid)
        if session is None:
            await self._fail(sid, "no_session", "there is no session to answer")
            return

        question_id = str((data or {}).get("question_id", ""))
        answers = (data or {}).get("answers") or {}
        if not session.answer(question_id, answers):
            # Usually a stale answer arriving after a timeout. Worth saying so,
            # rather than silently dropping it and leaving the UI stuck.
            await self._fail(
                sid, "no_pending_question", f"nothing is waiting on {question_id!r}"
            )

    async def on_session_cancel(self, sid: str, data: dict[str, Any] | None = None) -> None:
        session = self._sessions.get(sid)
        if session is not None:
            session.cancel()

    async def on_session_revise(self, sid: str, data: dict[str, Any]) -> None:
        """Change the workflow on the page.

        When the page has been edited by hand it sends the edited workflow as
        ``workflow`` (and a short list of what was done as ``edits``): the
        session adopts it first, so the change starts from what the person
        sees rather than the planner's own copy. An edited workflow that does
        not parse is refused, and nothing changes.
        """
        data = data or {}
        if sid in self._tasks and not self._tasks[sid].done():
            await self._fail(sid, "busy", "wait for the current step to finish")
            return

        instruction = str(data.get("instruction", "")).strip()
        if not instruction:
            await self._fail(sid, "no_instruction", "say what should change")
            return

        edited = data.get("workflow")
        session = self._sessions.get(sid)
        if session is None and isinstance(edited, dict):
            # The planner restarted, or the page reconnected: a new session
            # around the edited workflow, with its name or description as the goal.
            goal = str(edited.get("description") or edited.get("name") or "Workflow").strip()
            session = PlanSession(
                goal, catalog=self.catalog, settings=self.settings, emit=self._emitter(sid)
            )
            self._sessions[sid] = session
        if session is None:
            await self._fail(sid, "no_session", "there is nothing to revise")
            return

        if edited is not None:
            edits = data.get("edits")
            try:
                session.adopt(edited, [str(e) for e in edits] if isinstance(edits, list) else None)
            except editing.EditedWorkflowError as exc:
                await self._fail(sid, "edited_workflow_invalid", str(exc))
                return

        async def go() -> str:
            # A revise ends with "session.done" like a plan does; without it the
            # page kept showing the change as running after it had finished.
            try:
                changed = await session.revise(instruction)
            except asyncio.CancelledError:
                return SessionOutcome.cancelled
            if changed is not None:
                reason = SessionOutcome.completed
            elif session.cancelled:
                reason = SessionOutcome.cancelled
            else:
                reason = SessionOutcome.failed
            await self.emit(
                "session.done",
                {"session_id": session.id, "reason": reason},
                to=sid,
                namespace=NAMESPACE,
            )
            return reason

        self._tasks[sid] = asyncio.create_task(go())

    # -- plumbing ------------------------------------------------------------- #

    def _emitter(self, sid: str):
        async def emit(event: str, payload: dict[str, Any]) -> None:
            await self.emit(event, payload, to=sid, namespace=NAMESPACE)

        return emit

    async def _drive(self, sid: str, session: PlanSession) -> str:
        try:
            reason = await asyncio.wait_for(
                session.run(), timeout=self.settings.session_timeout_s
            )
        except asyncio.TimeoutError:
            session.cancel()
            reason = SessionOutcome.timeout
        except asyncio.CancelledError:
            return SessionOutcome.cancelled
        except Exception as exc:  # pragma: no cover - defensive
            log.exception("planning session failed")
            await self._fail(sid, "planner_crashed", str(exc))
            reason = SessionOutcome.failed

        await self.emit(
            "session.done",
            {"session_id": session.id, "reason": reason},
            to=sid,
            namespace=NAMESPACE,
        )
        return reason

    async def _fail(self, sid: str, code: str, message: str) -> None:
        await self.emit(
            "error", {"code": code, "message": message}, to=sid, namespace=NAMESPACE
        )

    async def shutdown(self) -> None:
        for session in list(self._sessions.values()):
            session.cancel()
            await session.aclose()
        for task in list(self._tasks.values()):
            task.cancel()


def create_app(settings: Settings | None = None, catalog: Catalog | None = None):
    resolved = settings or get_settings()
    loaded = catalog or Catalog.load(
        resolved.manifest_path, resolved.catalog_inline_threshold
    )

    namespace = PlannerNamespace(resolved, loaded)
    sio = socketio.AsyncServer(
        async_mode="asgi",
        cors_allowed_origins=resolved.cors_origins or "*",
        logger=False,
        engineio_logger=False,
    )
    sio.register_namespace(namespace)

    api = FastAPI(
        title="Workflow Planner",
        version=__version__,
        description="Turns a stated goal into a workflow graph, reasoning out loud.",
    )
    api.add_middleware(
        CORSMiddleware,
        allow_origins=resolved.cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @api.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "ok": True,
            "version": __version__,
            "model": resolved.backend().model,
            "provider": resolved.backend().provider,
            "agents": len(loaded),
            "catalog_inline": loaded.inline,
            "search_providers": provider_status(),
            "manifest_path": str(resolved.manifest_path),
        }

    @api.get("/agents")
    async def agents() -> dict[str, Any]:
        """What this planner believes it can compose with.

        Useful when a graph references something unexpected: the answer is
        usually that the manifest on disk is older than the executor.
        """
        return {
            "count": len(loaded),
            "inline": loaded.inline,
            "agents": [
                {
                    "name": s.name,
                    "description": s.description,
                    "tags": s.tags,
                    # The canvas colours each block by its business area.
                    "domain": s.domain,
                    "subdomain": s.subdomain,
                    # For editing by hand: each input, output and config option
                    # as a plain list (name, type, required, description, ...).
                    **editing.agent_fields(s),
                }
                for s in loaded.manifest.live()
            ],
        }

    @api.post("/workflows/check")
    async def check_workflow(body: dict[str, Any] = Body(...)) -> dict[str, Any]:
        """Check a workflow edited by hand, with the planner's own checker.

        Takes ``{"workflow": {...}}`` (or the workflow itself). Imagined blocks
        are checked as blocks that take and give anything, and each is a
        warning here; the executor will not run them. Always answers 200: a
        workflow that does not parse comes back with ``parsed: false`` and the
        reasons, as errors.
        """
        raw = body.get("workflow", body) if isinstance(body, dict) else body
        return editing.check(raw, loaded).to_json()

    @api.on_event("shutdown")
    async def _shutdown() -> None:
        await namespace.shutdown()

    _serve_frontend(api, PROJECT_ROOT)

    app = socketio.ASGIApp(sio, other_asgi_app=api, socketio_path="socket.io")
    app.api = api  # type: ignore[attr-defined]
    app.sio = sio  # type: ignore[attr-defined]
    app.namespace = namespace  # type: ignore[attr-defined]
    return app


def _serve_frontend(app, project_root) -> None:
    """Serve the built UI, if it has been built.

    Node is a build-time tool here, not a runtime one: `npm run build` produces
    a static bundle and uvicorn serves it, so a deployed instance is one Python
    process with no node_modules anywhere near it.

    Absent silently when `dist/` does not exist, because during development the
    UI is served by Vite on its own port and this would only get in the way.
    """
    dist = project_root / "frontend" / "dist"
    if not dist.is_dir():
        return

    from fastapi.staticfiles import StaticFiles

    app.mount("/", StaticFiles(directory=dist, html=True), name="ui")
