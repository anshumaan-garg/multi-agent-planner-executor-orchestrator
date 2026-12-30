"""Running a workflow.

Scheduling is dependency-driven rather than level-by-level. Each node is a task
that waits on its own prerequisites, so independent branches pipeline instead of
queueing behind the slowest node of a tier. With one branch doing a 90-second
model call and another doing three quick HTTP fetches, a level-barriered
scheduler would leave the fast branch idle for most of the run.

Containers execute recursively. A ``foreach`` resolves its list, then runs its
children once per item in a fresh scope carrying ``item`` and ``index``; a
``while`` runs its children repeatedly. So the same code path handles the top
level and the inside of a loop, and nesting comes out for free.

Three limits are enforced here rather than trusted to the graph: a global
concurrency ceiling, a per-loop concurrency cap, and the iteration cap the model
must declare on every ``while``. A generated graph should not be able to spawn
unbounded work on a laptop.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from typing import Any

from infinity_shared.graph.mapping import MappingError, resolve, resolve_inputs
from infinity_shared.graph.models import (
    AgentNode,
    BranchNode,
    ForeachNode,
    WhileNode,
    Workflow,
)
from infinity_shared.run.models import NodeState, NodeStatus, RunState, RunStatus
from pydantic import ValidationError

from executor import deps as deps_mod
from executor import domains as domains_mod
from executor.config import Settings, get_settings
from executor.context import Credentials, LLMGate, NodeEvent, RunContext
from executor.errors import (
    AgentFailed,
    ExpressionError,
    GraphInvalid,
    NodeTimeout,
    RunCancelled,
)
from executor.expressions import is_true
from executor.registry import Registry, discover
from executor.store.base import RunStore
from executor.store.memory import InMemoryRunStore
from executor.validator import validate
from executor.webhook import WebhookNotifier

__all__ = ["Scheduler", "run_workflow"]


class _Skip(Exception):
    """Raised internally when a node should not run at all."""


class Scheduler:
    """Executes one workflow.

    A Scheduler is single-use: build it, await :meth:`run`, read the store.
    """

    def __init__(
        self,
        workflow: Workflow,
        *,
        run_id: str | None = None,
        registry: Registry | None = None,
        store: RunStore | None = None,
        settings: Settings | None = None,
        credentials: Credentials | None = None,
        llm_gate: LLMGate | None = None,
        webhook: WebhookNotifier | None = None,
        validate_first: bool = True,
    ) -> None:
        self.workflow = workflow
        self.run_id = run_id or f"run_{uuid.uuid4().hex[:12]}"
        self.settings = settings or get_settings()
        self.registry = registry if registry is not None else discover()
        self.store = store if store is not None else InMemoryRunStore()
        self.credentials = credentials or Credentials.from_env()
        self.llm_gate = llm_gate or LLMGate(self.settings)
        self.webhook = webhook or WebhookNotifier(
            self.settings.run_webhook_url, timeout_s=self.settings.run_webhook_timeout_s
        )

        if validate_first:
            # The submitted graph is re-checked here even though the planner
            # already did: a graph can arrive from a file, a paste, or an older
            # planner, so its validation is a convenience and not a guarantee.
            selection = self.settings.enabled_areas()
            report = validate(
                workflow,
                self.registry.manifest(
                    domains=set(selection),
                    domain_specs=domains_mod.enabled_specs(selection),
                    areas=domains_mod.areas_for(selection),
                ),
                switched_off=self.registry.switched_off(
                    set(selection), domains_mod.areas_for(selection)
                ),
            )
            if not report.ok:
                raise GraphInvalid(report.issues)

        self._nodes = workflow.node_map()
        self._deps = deps_mod.dependencies(workflow)
        self._gate = asyncio.Semaphore(self.settings.max_concurrency)
        self._cancel = asyncio.Event()

    # -- lifecycle ---------------------------------------------------------- #

    def cancel(self) -> None:
        """Ask the run to stop. In-flight nodes see it at their next check."""
        self._cancel.set()

    async def run(self) -> RunState:
        state = RunState(
            run_id=self.run_id,
            workflow_id=self.workflow.id,
            workflow_name=self.workflow.name,
            status=RunStatus.running,
            started_at=time.time(),
            nodes={
                node.id: NodeState(
                    node_id=node.id,
                    agent=getattr(node, "agent", None),
                    status=NodeStatus.pending,
                )
                for node in self.workflow.nodes
            },
        )
        await self.store.create(state)

        values: dict[str, dict[str, Any]] = {}
        error: str | None = None

        try:
            await self._run_scope(None, values)
            status = RunStatus.cancelled if self._cancel.is_set() else RunStatus.succeeded
        except RunCancelled:
            status = RunStatus.cancelled
        except Exception as exc:
            status = RunStatus.failed
            error = str(exc)

        # A run is only a success if nothing failed. A node with
        # on_error="continue" keeps the run going but must not make it look clean.
        current = await self.store.get(self.run_id)
        if status is RunStatus.succeeded and current and current.failures():
            status = RunStatus.failed
            error = error or f"{len(current.failures())} node(s) failed"

        await self.store.update_run(
            self.run_id, status=status, ended_at=time.time(), error=error
        )
        await self.webhook.drain()
        return await self.store.get(self.run_id)  # type: ignore[return-value]

    # -- scopes ------------------------------------------------------------- #

    async def _run_scope(
        self, container_id: str | None, values: dict[str, dict[str, Any]]
    ) -> None:
        """Run every node directly inside a container (or the top level)."""
        scope = deps_mod.scope_of(self.workflow, container_id)
        if not scope:
            return

        ids = {node.id for node in scope}
        local_deps = deps_mod.restrict(self._deps, ids)

        done: dict[str, asyncio.Event] = {node_id: asyncio.Event() for node_id in ids}
        skipped: set[str] = set()
        failed: set[str] = set()

        async def run_one(node: Any) -> None:
            try:
                for dep in sorted(local_deps[node.id]):
                    await done[dep].wait()

                if self._cancel.is_set():
                    await self._mark(node, NodeStatus.cancelled)
                    return

                blocked = (local_deps[node.id] & skipped) | (local_deps[node.id] & failed)
                if blocked:
                    # Nothing upstream produced a value, so there is nothing for
                    # this node to run on. Skipped, not failed -- the distinction
                    # is what makes an untaken branch readable in the UI.
                    skipped.add(node.id)
                    await self._mark(
                        node,
                        NodeStatus.skipped,
                        error=f"upstream {', '.join(sorted(blocked))} did not produce a value",
                    )
                    return

                if node.id in skipped:
                    await self._mark(node, NodeStatus.skipped)
                    return

                await self._run_node(node, values, skipped, failed)
            finally:
                done[node.id].set()

        tasks = [asyncio.create_task(run_one(node)) for node in scope]
        try:
            await asyncio.gather(*tasks)
        except BaseException:
            for task in tasks:
                task.cancel()
            raise

    # -- one node ----------------------------------------------------------- #

    async def _run_node(
        self,
        node: Any,
        values: dict[str, dict[str, Any]],
        skipped: set[str],
        failed: set[str],
    ) -> None:
        started = time.time()
        await self.store.mutate_node(
            self.run_id, node.id, status=NodeStatus.running, started_at=started
        )

        try:
            async with self._gate:
                if isinstance(node, BranchNode):
                    output = await self._run_branch(node, values, skipped)
                elif isinstance(node, ForeachNode):
                    output = await self._run_foreach(node, values)
                elif isinstance(node, WhileNode):
                    output = await self._run_while(node, values)
                else:
                    output = await self._run_agent(node, values)
        except RunCancelled:
            await self._mark(node, NodeStatus.cancelled, started_at=started)
            raise
        except Exception as exc:
            failed.add(node.id)
            await self._mark(node, NodeStatus.failed, error=str(exc), started_at=started)

            on_error = getattr(node, "on_error", "fail")
            if on_error == "fail":
                raise
            if on_error.startswith("route:"):
                target = on_error.split(":", 1)[1]
                await self.store.append_log(
                    self.run_id, node.id, "warning", f"failed; routing to {target}"
                )
            # "continue" lets sibling branches finish; the run still reports as
            # failed at the end, because a node did fail.
            return

        values[node.id] = {"output": output}
        await self._mark(node, NodeStatus.succeeded, output=output, started_at=started)

    async def _inputs_of(
        self, node: Any, values: dict[str, Any], *, log: bool = True
    ) -> dict[str, Any]:
        """A node's inputs, resolved.

        A value found under another name than the plan used (an id the plan
        called ``transaction_ref`` that arrived as the reply's ``id``; see
        ``infinity_shared.graph.mapping.find_key``) is written to the node's log
        as a warning, so a guess is never silent.
        """
        notes: list[str] = []
        resolved = resolve_inputs(node.inputs, values, notes)
        if log:
            for note in notes:
                await self.store.append_log(self.run_id, node.id, "warning", note)
        return resolved

    async def _run_agent(self, node: AgentNode, values: dict[str, Any]) -> Any:
        entry = self.registry.get(node.agent, node.agent_version)

        try:
            resolved = await self._inputs_of(node, values)
        except MappingError as exc:
            raise AgentFailed(str(exc), node_id=node.id, agent=node.agent) from exc

        await self.store.mutate_node(self.run_id, node.id, resolved_inputs=_safe(resolved))

        try:
            payload = entry.cls.Input.model_validate(resolved)
            config = entry.cls.Config.model_validate(node.config)
        except ValidationError as exc:
            raise AgentFailed(
                f"{node.agent} rejected its arguments: {_first_error(exc)}",
                node_id=node.id,
                agent=node.agent,
            ) from exc

        instance = entry.instantiate()
        timeout = node.timeout_s or self.settings.default_node_timeout_s
        attempts = node.retry.max + 1
        last: Exception | None = None

        for attempt in range(attempts):
            if self._cancel.is_set():
                raise RunCancelled(f"run {self.run_id} was cancelled")

            ctx = self._context(node, attempt)
            await self.store.mutate_node(self.run_id, node.id, attempt=attempt)

            try:
                result = await asyncio.wait_for(
                    instance.run(payload, config, ctx), timeout=timeout
                )
                return _as_data(result)
            except TimeoutError as exc:
                last = NodeTimeout(
                    f"{node.agent} exceeded its {timeout}s timeout",
                    node_id=node.id,
                    agent=node.agent,
                )
            except RunCancelled:
                raise
            except Exception as exc:
                last = exc

            if attempt + 1 < attempts:
                delay = node.retry.backoff_s * (2**attempt)
                await self.store.append_log(
                    self.run_id,
                    node.id,
                    "warning",
                    f"attempt {attempt + 1} failed ({last}); retrying in {delay:.1f}s",
                )
                await asyncio.sleep(delay)

        raise last or AgentFailed("failed for an unknown reason", node_id=node.id)

    # -- control flow ------------------------------------------------------- #

    async def _run_branch(
        self, node: BranchNode, values: dict[str, Any], skipped: set[str]
    ) -> dict[str, Any]:
        scope = await self._inputs_of(node, values)
        # Recorded for the inspector: "why did it choose that path" is answered
        # by what the condition's inputs evaluated to, not by the graph text.
        await self.store.mutate_node(self.run_id, node.id, resolved_inputs=_safe(scope))
        chosen: str | None = None
        index: int | None = None

        for i, case in enumerate(node.cases):
            try:
                if is_true(case.when, scope):
                    chosen, index = case.target, i
                    break
            except ExpressionError as exc:
                raise AgentFailed(f"case {i} ({case.when!r}): {exc}", node_id=node.id) from exc

        if chosen is None:
            chosen = node.default

        # Every path this branch could have taken but did not is marked here, so
        # the untaken side of the graph reports as skipped rather than sitting at
        # pending forever.
        for case in node.cases:
            if case.target != chosen:
                skipped.add(case.target)
        if node.default and node.default != chosen:
            skipped.add(node.default)

        await self.store.append_log(
            self.run_id,
            node.id,
            "info",
            f"chose {chosen}" if chosen else "no case matched and there is no default",
        )
        return {"chosen": chosen, "case": index, "matched": index is not None}

    async def _run_foreach(self, node: ForeachNode, values: dict[str, Any]) -> dict[str, Any]:
        notes: list[str] = []
        try:
            items = resolve(node.over, values, notes)
        except MappingError as exc:
            raise AgentFailed(str(exc), node_id=node.id) from exc
        for note in notes:
            await self.store.append_log(self.run_id, node.id, "warning", f"over: {note}")

        if not isinstance(items, list):
            raise AgentFailed(
                f"{node.over} is {type(items).__name__}, not a list", node_id=node.id
            )

        await self.store.mutate_node(
            self.run_id, node.id, resolved_inputs=_safe({"over": items})
        )

        total = len(items)
        if total > node.max_items:
            await self.store.append_log(
                self.run_id,
                node.id,
                "warning",
                f"{total} items exceeds max_items={node.max_items}; "
                f"the remaining {total - node.max_items} are not processed",
            )
            items = items[: node.max_items]

        body = deps_mod.scope_of(self.workflow, node.id)
        collected: list[Any] = [None] * len(items)
        gate = asyncio.Semaphore(node.max_concurrency)
        finished = 0

        async def one(index: int, item: Any) -> None:
            nonlocal finished
            async with gate:
                if self._cancel.is_set():
                    raise RunCancelled(f"run {self.run_id} was cancelled")
                # Each iteration gets its own value scope, so two items running
                # concurrently cannot see each other's intermediate outputs.
                scope = dict(values)
                scope[node.id] = {"item": item, "index": index}
                await self._run_scope(node.id, scope)
                collected[index] = _collect(body, scope)
                finished += 1
                await self.store.set_progress(self.run_id, node.id, finished, len(items))

        await self.store.append_log(
            self.run_id,
            node.id,
            "info",
            f"{len(items)} items, up to {node.max_concurrency} at a time",
        )
        await asyncio.gather(*(one(i, item) for i, item in enumerate(items)))

        return {node.collect_as: collected, "count": len(collected), "total": total}

    async def _run_while(self, node: WhileNode, values: dict[str, Any]) -> dict[str, Any]:
        iterations = 0
        hit_cap = False

        for iteration in range(node.max_iterations):
            if self._cancel.is_set():
                raise RunCancelled(f"run {self.run_id} was cancelled")

            # The same pick would repeat every round; it is logged once.
            scope_values = await self._inputs_of(node, values, log=iteration == 0)
            if iteration == 0:
                await self.store.mutate_node(
                    self.run_id, node.id, resolved_inputs=_safe(scope_values)
                )
            try:
                if not is_true(node.cond, scope_values):
                    break
            except ExpressionError as exc:
                raise AgentFailed(f"condition {node.cond!r}: {exc}", node_id=node.id) from exc

            scope = dict(values)
            scope[node.id] = {"index": iteration}
            await self._run_scope(node.id, scope)
            iterations += 1
            await self.store.set_progress(
                self.run_id, node.id, iterations, node.max_iterations
            )
        else:
            hit_cap = iterations >= node.max_iterations

        if hit_cap:
            # Reported rather than silent: a loop that stopped because it ran out
            # of allowance produced different results than one that finished.
            await self.store.append_log(
                self.run_id,
                node.id,
                "warning",
                f"stopped at max_iterations={node.max_iterations}, not because the "
                f"condition became false",
            )

        return {"iterations": iterations, "hit_max_iterations": hit_cap}

    # -- plumbing ----------------------------------------------------------- #

    def _context(self, node: Any, attempt: int) -> RunContext:
        def on_event(event: NodeEvent) -> None:
            # Fired from inside a running agent, so it cannot await. The store
            # writes are scheduled and picked up by the next poll.
            if event.kind == "log":
                asyncio.create_task(
                    self.store.append_log(
                        self.run_id,
                        event.node_id,
                        event.payload["level"],
                        event.payload["message"],
                    )
                )
            elif event.kind == "progress":
                asyncio.create_task(
                    self.store.set_progress(
                        self.run_id,
                        event.node_id,
                        event.payload["done"],
                        event.payload["total"],
                    )
                )

        return RunContext(
            run_id=self.run_id,
            node_id=node.id,
            agent=getattr(node, "agent", node.id),
            attempt=attempt,
            credential_id=getattr(node, "credential_id", None),
            credentials=self.credentials,
            llm_gate=self.llm_gate,
            settings=self.settings,
            on_event=on_event,
            cancel=self._cancel,
        )

    async def _mark(self, node: Any, status: NodeStatus, **fields: Any) -> None:
        fields.setdefault("ended_at", time.time())
        await self.store.mutate_node(self.run_id, node.id, status=status, **fields)

        run = await self.store.get(self.run_id)
        if run and (state := run.nodes.get(node.id)):
            self.webhook.notify(self.run_id, self.workflow.id, state)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _as_data(result: Any) -> Any:
    return result.model_dump(mode="json") if hasattr(result, "model_dump") else result


def _safe(value: Any) -> dict[str, Any]:
    """Resolved inputs are shown in the UI, so keep them JSON-shaped."""
    out: dict[str, Any] = {}
    for key, item in value.items():
        try:
            out[key] = item if _jsonable(item) else repr(item)
        except Exception:  # pragma: no cover - defensive
            out[key] = "<unrepresentable>"
    return out


def _jsonable(value: Any) -> bool:
    return isinstance(value, (str, int, float, bool, type(None), list, dict))


def _collect(body: list[Any], scope: dict[str, dict[str, Any]]) -> Any:
    """What one loop iteration produced.

    The body's terminal node -- the one nothing else in the body reads -- is what
    the loop collects, because "the loop produces what its last step produced" is
    what anyone reading the graph expects. If the body ends in several
    independent nodes there is no single answer, so all of them are returned
    keyed by node id.
    """
    if not body:
        return None

    ids = {node.id for node in body}
    consumed: set[str] = set()
    for node in body:
        for binding in (getattr(node, "inputs", {}) or {}).values():
            from infinity_shared.graph.mapping import extract_refs

            for ref in extract_refs(binding):
                if ref.node_id in ids:
                    consumed.add(ref.node_id)

    terminals = [node.id for node in body if node.id not in consumed]
    if len(terminals) == 1:
        return (scope.get(terminals[0]) or {}).get("output")
    return {node_id: (scope.get(node_id) or {}).get("output") for node_id in terminals}


def _first_error(exc: ValidationError) -> str:
    error = exc.errors()[0]
    where = ".".join(str(part) for part in error["loc"])
    return f"{where}: {error['msg']}" if where else error["msg"]


async def run_workflow(
    workflow: Workflow,
    *,
    store: RunStore | None = None,
    **kwargs: Any,
) -> RunState:
    """Run a workflow to completion and return its final state."""
    scheduler = Scheduler(workflow, store=store, **kwargs)
    return await scheduler.run()
