"""The executor's HTTP API.

There is no socket layer here, and that is a decision rather than an omission.
Run state already lives in one object holding every node's status, resolved
inputs, output, log tail and timings, so ``GET /runs/{id}`` returns the whole
picture and the UI diffs it. With one local user and an in-memory store that is
less machinery than a socket namespace and behaves identically to the eye.

``revision`` on the run makes polling cheap: a client holding revision 41 can
skip re-rendering when the poll returns 41 again, which is most polls during a
slow model call.

Everything submitted is validated against the live registry before it runs, even
though the planner already validated it. The planner's pass is a convenience, not
a trust boundary -- a graph can arrive from a file, a paste, or an older planner.
"""

from __future__ import annotations

import asyncio
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from infinity_shared.graph.models import Workflow, dump
from infinity_shared.run.models import RunState, RunStatus
from infinity_shared.search import provider_status
from pydantic import BaseModel, Field, ValidationError

from executor import __version__
from executor.config import PROJECT_ROOT, Settings, get_settings
from executor.context import Credentials, LLMGate
from executor.engine import Scheduler
from executor.errors import GraphInvalid, RegistryError
from executor import domains as domains_mod
from executor.registry import discover
from executor.store import InMemoryRunStore, RunStore
from executor.store.memory import MAX_RUNS
from executor.validator import validate
from executor.webhook import WebhookNotifier

__all__ = ["create_app"]


class RunRequest(BaseModel):
    workflow: Workflow
    run_id: str | None = None


class ValidateResponse(BaseModel):
    ok: bool
    errors: list[dict[str, Any]] = Field(default_factory=list)
    warnings: list[dict[str, Any]] = Field(default_factory=list)


class InvokeRequest(BaseModel):
    """One agent in isolation, for the UI's test bench."""

    inputs: dict[str, Any] = Field(default_factory=dict)
    config: dict[str, Any] = Field(default_factory=dict)


class Runner:
    """Owns the in-flight runs and the resources they share."""

    def __init__(self, settings: Settings, store: RunStore) -> None:
        self.settings = settings
        self.store = store
        self.registry = discover()
        # Computed once: the switches cannot change without a restart, and every
        # validation and every manifest read needs the same answer.
        self.selection = settings.enabled_areas()
        self.areas = domains_mod.areas_for(self.selection)
        self.domain_specs = domains_mod.enabled_specs(self.selection)
        self.credentials = Credentials.from_env()
        # One gate for the whole process, so the model-call ceiling holds across
        # concurrent runs rather than per run.
        self.llm_gate = LLMGate(settings)
        self.webhook = WebhookNotifier(
            settings.run_webhook_url, timeout_s=settings.run_webhook_timeout_s
        )
        self._active: dict[str, Scheduler] = {}
        self._tasks: dict[str, asyncio.Task[RunState]] = {}
        # The graph each run was started with. The run state holds results only;
        # the UI's run report needs the graph too (which steps sit inside a loop,
        # which outputs nothing else reads). Bounded like the in-memory store.
        self.workflows: OrderedDict[str, Workflow] = OrderedDict()

    def manifest(self):
        """What this executor publishes, given the domains switched on."""
        return self.registry.manifest(
            domains=set(self.selection),
            domain_specs=self.domain_specs,
            areas=self.areas,
        )

    def switched_off(self) -> dict[str, str]:
        return self.registry.switched_off(set(self.selection), self.areas)

    def start(self, workflow: Workflow, run_id: str | None = None) -> str:
        scheduler = Scheduler(
            workflow,
            run_id=run_id or f"run_{uuid.uuid4().hex[:12]}",
            registry=self.registry,
            store=self.store,
            settings=self.settings,
            credentials=self.credentials,
            llm_gate=self.llm_gate,
            webhook=self.webhook,
        )
        self._active[scheduler.run_id] = scheduler
        self.workflows[scheduler.run_id] = workflow
        self.workflows.move_to_end(scheduler.run_id)
        while len(self.workflows) > MAX_RUNS:
            self.workflows.popitem(last=False)

        async def go() -> RunState:
            try:
                return await scheduler.run()
            finally:
                self._active.pop(scheduler.run_id, None)
                self._tasks.pop(scheduler.run_id, None)

        self._tasks[scheduler.run_id] = asyncio.create_task(go())
        return scheduler.run_id

    def cancel(self, run_id: str) -> bool:
        scheduler = self._active.get(run_id)
        if scheduler is None:
            return False
        scheduler.cancel()
        return True

    async def aclose(self) -> None:
        for scheduler in list(self._active.values()):
            scheduler.cancel()
        if self._tasks:
            await asyncio.wait(set(self._tasks.values()), timeout=10)
        await self.llm_gate.aclose()
        await self.webhook.aclose()


def create_app(settings: Settings | None = None, store: RunStore | None = None) -> FastAPI:
    resolved = settings or get_settings()
    runner = Runner(resolved, store or InMemoryRunStore())

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        await runner.aclose()

    app = FastAPI(
        title="Workflow Executor",
        version=__version__,
        description="Runs workflow graphs. Every block is an agent implemented here.",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=resolved.cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.runner = runner

    # -- introspection ------------------------------------------------------ #

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "ok": True,
            "version": __version__,
            "agents": len(runner.registry),
            "llm": {
                "provider": resolved.backend().provider,
                "model": resolved.backend().model,
                "concurrency": resolved.llm_concurrency,
            },
            "search_providers": provider_status(),
            "python_code_enabled": resolved.allow_python_code,
            "domains": {
                domain: sorted(subs) if subs else "all"
                for domain, subs in runner.selection.items()
            },
            "domains_off": sorted(resolved.known_domains() - set(runner.selection)),
        }

    @app.get("/agents/manifest")
    async def manifest() -> dict[str, Any]:
        return runner.manifest().model_dump(mode="json")

    @app.get("/agents")
    async def agents() -> list[dict[str, Any]]:
        # Only what is switched on: the UI's test bench should not offer an
        # agent that a run would refuse.
        return [
            {
                "name": entry.name,
                "version": entry.version,
                "description": entry.description,
                "tags": list(entry.tags),
                "domain": entry.domain,
                "subdomain": entry.subdomain,
                "aliases": list(entry.aliases),
                "deprecated": entry.deprecated,
            }
            for entry in runner.registry.enabled(set(runner.selection), runner.areas)
        ]

    @app.get("/domains")
    async def domains() -> list[dict[str, Any]]:
        """The business areas this executor covers, and what each contains."""
        manifest = runner.manifest()
        by_area = manifest.by_area()
        return [
            {
                "name": spec.name,
                "label": spec.label,
                "description": spec.description,
                "subdomains": [
                    {
                        "name": sub.name,
                        "label": sub.label,
                        "description": sub.description,
                        "covers": sub.covers,
                        "agents": [
                            a.name for a in by_area.get(f"{spec.name}/{sub.name}", [])
                        ],
                    }
                    for sub in spec.subdomains
                ],
            }
            for spec in manifest.domains
        ]

    @app.get("/agents/{name}")
    async def agent_detail(name: str) -> dict[str, Any]:
        entry = runner.registry.find(name)
        if entry is None:
            raise HTTPException(404, f"no agent called {name!r}")
        return entry.spec().model_dump(mode="json")

    # -- validation --------------------------------------------------------- #

    @app.post("/workflows/validate", response_model=ValidateResponse)
    async def validate_workflow(workflow: Workflow) -> ValidateResponse:
        report = validate(
            workflow, runner.manifest(), switched_off=runner.switched_off()
        )
        return ValidateResponse(
            ok=report.ok,
            errors=[i.model_dump(mode="json") for i in report.errors],
            warnings=[i.model_dump(mode="json") for i in report.warnings],
        )

    # -- running ------------------------------------------------------------ #

    @app.post("/runs", status_code=202)
    async def start_run(request: RunRequest) -> dict[str, str]:
        try:
            run_id = runner.start(request.workflow, request.run_id)
        except GraphInvalid as exc:
            # A structured list rather than a sentence, so the UI can show each
            # problem against the node it belongs to.
            raise HTTPException(
                400,
                detail={
                    "message": "the workflow did not validate against this executor",
                    "issues": [i.model_dump(mode="json") for i in exc.issues],
                },
            ) from exc
        return {"run_id": run_id, "status": "accepted"}

    @app.get("/runs")
    async def list_runs(limit: int = Query(50, ge=1, le=200)) -> list[dict[str, Any]]:
        runs = await runner.store.list(limit)
        # The summary omits node detail; a list of two hundred runs each carrying
        # every node's output would be megabytes for a sidebar.
        return [
            {
                "run_id": run.run_id,
                "workflow_id": run.workflow_id,
                "workflow_name": run.workflow_name,
                "status": run.status.value,
                "revision": run.revision,
                "started_at": run.started_at,
                "ended_at": run.ended_at,
                "duration_ms": run.duration_ms,
                "counts": run.counts(),
            }
            for run in runs
        ]

    @app.get("/runs/{run_id}", response_model=RunState)
    async def get_run(run_id: str) -> RunState:
        run = await runner.store.get(run_id)
        if run is None:
            raise HTTPException(404, f"no run called {run_id!r}")
        return run

    @app.get("/runs/{run_id}/workflow")
    async def get_run_workflow(run_id: str) -> dict[str, Any]:
        """The graph a run was started with, for the UI's run report."""
        workflow = runner.workflows.get(run_id)
        if workflow is None:
            raise HTTPException(404, f"no workflow held for run {run_id!r}")
        return dump(workflow)

    @app.post("/runs/{run_id}/cancel")
    async def cancel_run(run_id: str) -> dict[str, Any]:
        run = await runner.store.get(run_id)
        if run is None:
            raise HTTPException(404, f"no run called {run_id!r}")
        if run.status in (RunStatus.succeeded, RunStatus.failed, RunStatus.cancelled):
            return {"cancelled": False, "reason": f"the run already {run.status.value}"}
        return {"cancelled": runner.cancel(run_id)}

    # -- the test bench ----------------------------------------------------- #

    @app.post("/agents/{name}/invoke")
    async def invoke_agent(name: str, request: InvokeRequest) -> dict[str, Any]:
        """Run one agent on its own. What the executor UI's Agents tab calls."""
        try:
            entry = runner.registry.get(name)
        except RegistryError as exc:
            raise HTTPException(404, str(exc)) from exc

        try:
            payload = entry.cls.Input.model_validate(request.inputs)
            config = entry.cls.Config.model_validate(request.config)
        except ValidationError as exc:
            raise HTTPException(422, detail={"errors": exc.errors(include_url=False)}) from exc

        logs: list[dict[str, Any]] = []
        from executor.context import NodeEvent, RunContext

        def record(event: NodeEvent) -> None:
            logs.append({"kind": event.kind, **event.payload})

        ctx = RunContext(
            run_id="invoke",
            node_id=name,
            agent=name,
            credentials=runner.credentials,
            llm_gate=runner.llm_gate,
            settings=resolved,
            on_event=record,
        )

        try:
            result = await entry.instantiate().run(payload, config, ctx)
        except Exception as exc:
            return {
                "ok": False,
                "error": str(exc),
                "error_type": type(exc).__name__,
                "logs": logs,
            }

        output = result.model_dump(mode="json") if hasattr(result, "model_dump") else result
        return {"ok": True, "output": output, "logs": logs}

    # Mounted last: a catch-all at / would otherwise shadow the API routes.
    _serve_frontend(app, PROJECT_ROOT)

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


app = create_app()
