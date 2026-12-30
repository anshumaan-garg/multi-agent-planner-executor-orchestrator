"""Telling something outside that a node finished.

Fire and forget, with a short timeout, and every failure swallowed. That is the
whole design: this is a notification channel for integrations -- Slack, waking
the planner, chaining a run into something else -- and the UI does not depend on
it at all, because the UI polls.

Which means a dead webhook endpoint must never stall or fail a run. If notifying
were allowed to block, pointing this at a URL that hangs would quietly turn every
node into a timeout, and the failure would look like the workflow's fault.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

import httpx

from infinity_shared.run.models import NodeState, WebhookPayload

log = logging.getLogger(__name__)

__all__ = ["WebhookNotifier", "summarise"]

#: Output previews are truncated hard. This is a notification, not a data
#: channel; anything that wants the real output can fetch the run.
MAX_SUMMARY_CHARS = 500


def summarise(value: Any) -> str | None:
    if value is None:
        return None
    try:
        text = value if isinstance(value, str) else json.dumps(value, default=str)
    except (TypeError, ValueError):  # pragma: no cover - defensive
        text = str(value)
    return text[:MAX_SUMMARY_CHARS] + ("..." if len(text) > MAX_SUMMARY_CHARS else "")


class WebhookNotifier:
    """POSTs node completions to a configured URL, if there is one."""

    def __init__(
        self,
        url: str | None,
        *,
        timeout_s: float = 5.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.url = url
        self.timeout_s = timeout_s
        self._client = client
        self._owns_client = client is None
        self._pending: set[asyncio.Task[None]] = set()

    @property
    def enabled(self) -> bool:
        return bool(self.url)

    def _ensure(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self.timeout_s)
        return self._client

    def notify(self, run_id: str, workflow_id: str, node: NodeState) -> None:
        """Schedule a POST. Returns immediately; nothing waits on the result."""
        if not self.enabled:
            return

        payload = WebhookPayload(
            run_id=run_id,
            workflow_id=workflow_id,
            node_id=node.node_id,
            agent=node.agent,
            status=node.status,
            duration_ms=node.duration_ms,
            output_summary=summarise(node.output),
            error=node.error,
        )

        task = asyncio.create_task(self._post(payload))
        # Held so the task is not garbage collected mid-flight, and so the run
        # can wait for stragglers at the end rather than cancelling them.
        self._pending.add(task)
        task.add_done_callback(self._pending.discard)

    async def _post(self, payload: WebhookPayload) -> None:
        try:
            await self._ensure().post(
                self.url, json=payload.model_dump(mode="json"), timeout=self.timeout_s
            )
        except Exception as exc:
            # Deliberately broad. A misconfigured webhook is an inconvenience;
            # letting it surface would make it a run failure.
            log.warning("webhook to %s failed for node %s: %s", self.url, payload.node_id, exc)

    async def drain(self, timeout: float = 5.0) -> None:
        """Give in-flight notifications a moment to land at the end of a run."""
        if not self._pending:
            return
        await asyncio.wait(set(self._pending), timeout=timeout)

    async def aclose(self) -> None:
        await self.drain()
        if self._owns_client and self._client is not None:
            await self._client.aclose()
            self._client = None
