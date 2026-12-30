"""What an agent gets handed while it runs.

``ctx.log()`` and ``ctx.progress()` are the reason the executor can get away with
polling instead of sockets. A node that says nothing for ninety seconds looks
frozen no matter how often the UI asks; one that appends "fetched 12/50" looks
alive. That difference lives in the agents, not the transport -- so any agent
that loops should say so.

``ctx.llm()`` hands back a provider wrapped in a semaphore. Graph parallelism is
authored for HTTP and file work; four ``llm_summarize`` nodes fanning out of a
foreach onto one local model server will either serialise badly or exhaust
unified memory. Throttling here rather than by narrowing the graph keeps the
non-model parallelism intact.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

from infinity_shared.llm import BaseProvider, make_provider
from infinity_shared.run.models import LogLevel

from executor.config import Settings, get_settings
from executor.errors import CredentialMissing, RunCancelled

__all__ = ["Credentials", "LLMGate", "NodeEvent", "RunContext"]


@dataclass(frozen=True)
class NodeEvent:
    """Something worth recording about a node in flight."""

    kind: str  # "log" | "progress"
    node_id: str
    payload: dict[str, Any]


class Credentials:
    """Resolves ``credential_id`` to a secret.

    Graphs carry ids, never values, so a workflow JSON on the wire -- or pasted
    into a chat, or committed by accident -- contains no secrets.
    """

    ENV_PREFIX = "EXECUTOR_CRED_"

    def __init__(self, values: dict[str, str] | None = None) -> None:
        self._values = dict(values or {})

    @classmethod
    def from_env(cls, environ: dict[str, str] | None = None) -> Credentials:
        import os

        source = environ if environ is not None else dict(os.environ)
        return cls(
            {
                key[len(cls.ENV_PREFIX) :].lower(): value
                for key, value in source.items()
                if key.startswith(cls.ENV_PREFIX)
            }
        )

    def get(self, credential_id: str) -> str:
        key = credential_id.lower()
        if key not in self._values:
            raise CredentialMissing(
                f"no value for credential {credential_id!r}; set "
                f"{self.ENV_PREFIX}{credential_id.upper()} in the environment"
            )
        return self._values[key]

    def has(self, credential_id: str) -> bool:
        return credential_id.lower() in self._values

    def known(self) -> list[str]:
        return sorted(self._values)


class LLMGate:
    """Shares one throttled model provider across a whole process."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._semaphore = asyncio.Semaphore(settings.llm_concurrency)
        self._provider: BaseProvider | None = None

    @property
    def model(self) -> str:
        return self._settings.backend().model

    def _ensure(self) -> BaseProvider:
        if self._provider is None:
            backend = self._settings.backend()
            self._provider = make_provider(
                backend.provider,
                backend.base_url,
                api_key=backend.api_key,
                context_window=self._settings.llm_context_window,
            )
        return self._provider

    @asynccontextmanager
    async def acquire(self):
        """Hold a slot on the model server for the duration of one call."""
        async with self._semaphore:
            yield self._ensure()

    async def aclose(self) -> None:
        if self._provider is not None:
            await self._provider.aclose()
            self._provider = None


@dataclass
class RunContext:
    """Per-node handle onto the run."""

    run_id: str
    node_id: str
    agent: str
    iteration: int | None = None
    attempt: int = 0

    #: The credential this node declared, if any. Agents ask for the value with
    #: ctx.credential(ctx.credential_id) -- the graph never carries the secret.
    credential_id: str | None = None

    credentials: Credentials = field(default_factory=Credentials)
    llm_gate: LLMGate | None = None
    settings: Settings = field(default_factory=get_settings)

    #: Called for every log line and progress update. The scheduler points this
    #: at the run store, the log tail and the outbound webhook; the CLI points it
    #: at stdout; tests point it at a list.
    on_event: Callable[[NodeEvent], None] = lambda event: None

    #: Set when the run is cancelled. Long-running agents should check it.
    cancel: asyncio.Event = field(default_factory=asyncio.Event)

    # -- reporting ---------------------------------------------------------- #

    def log(self, message: str, level: LogLevel | str = LogLevel.info) -> None:
        """Append a line to this node's log tail, visible on the next poll."""
        self.on_event(
            NodeEvent(
                kind="log",
                node_id=self.node_id,
                payload={"message": str(message), "level": LogLevel(level).value},
            )
        )

    def progress(self, done: int, total: int | None = None) -> None:
        """Report a counter. Anything that loops should call this."""
        self.on_event(
            NodeEvent(
                kind="progress",
                node_id=self.node_id,
                payload={"done": int(done), "total": None if total is None else int(total)},
            )
        )

    # -- resources ---------------------------------------------------------- #

    def credential(self, credential_id: str) -> str:
        return self.credentials.get(credential_id)

    def llm(self) -> LLMGate:
        if self.llm_gate is None:
            raise RuntimeError(
                f"agent {self.agent!r} asked for a model, but this context has no LLM gate"
            )
        return self.llm_gate

    # -- cancellation ------------------------------------------------------- #

    @property
    def cancelled(self) -> bool:
        return self.cancel.is_set()

    def raise_if_cancelled(self) -> None:
        """Agents with a loop should call this between iterations."""
        if self.cancelled:
            raise RunCancelled(f"run {self.run_id} was cancelled")

    def child(
        self,
        *,
        node_id: str,
        agent: str,
        iteration: int | None = None,
        credential_id: str | None = None,
    ) -> RunContext:
        """A context for another node, sharing this run's resources."""
        return RunContext(
            run_id=self.run_id,
            node_id=node_id,
            agent=agent,
            iteration=iteration,
            credential_id=credential_id,
            credentials=self.credentials,
            llm_gate=self.llm_gate,
            settings=self.settings,
            on_event=self.on_event,
            cancel=self.cancel,
        )
