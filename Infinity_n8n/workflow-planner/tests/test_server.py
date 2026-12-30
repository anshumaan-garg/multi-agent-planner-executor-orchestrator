"""Tests for the socket server in planner/server.py.

No real server is started and no model is called. The ASGI app is driven
in-process over Engine.IO's long-polling transport -- plain HTTP requests through
httpx's ASGI transport -- so each event goes through the same socket.io packet
parsing and handler lookup a browser's would. The model is the scripted one.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pytest
from infinity_shared.events.models import CLIENT_EVENTS, NAMESPACE

import planner.server as server_mod
from planner.config import Settings
from planner.server import create_app
from planner.session import PlanSession

from planner_testkit import GOOD_GRAPH, ScriptedProvider, ScriptedSearch, Turn

#: Engine.IO v4 separates packets in one polling response with this.
PACKET_SEPARATOR = "\x1e"


class PollingClient:
    """Just enough of a socket.io client, over Engine.IO long-polling.

    python-socketio's own client needs aiohttp, which is not installed; this
    speaks the wire protocol directly instead.
    """

    def __init__(self, app, origin: str | None = None) -> None:
        self.http = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8001"
        )
        self.headers = {"Origin": origin} if origin else {}
        self.sid: str | None = None

    def _query(self) -> dict[str, str]:
        query = {"EIO": "4", "transport": "polling"}
        if self.sid:
            query["sid"] = self.sid
        return query

    async def handshake(self) -> httpx.Response:
        response = await self.http.get(
            "/socket.io/", params=self._query(), headers=self.headers
        )
        if response.status_code == 200:
            self.sid = json.loads(response.text[1:])["sid"]
        return response

    async def connect(self) -> None:
        response = await self.handshake()
        assert response.status_code == 200, response.text
        await self._post(f"40{NAMESPACE},")
        packets = await asyncio.wait_for(self._poll(), timeout=5)
        assert any(p.startswith(f"40{NAMESPACE},") for p in packets), packets

    async def emit(self, event: str, data: dict[str, Any]) -> None:
        await self._post(f"42{NAMESPACE}," + json.dumps([event, data]))

    async def events(self) -> list[tuple[str, dict[str, Any]]]:
        """Whatever the server has sent since the last poll, decoded."""
        prefix = f"42{NAMESPACE},"
        received = []
        for packet in await self._poll():
            if packet.startswith(prefix):
                name, payload = json.loads(packet[len(prefix) :])
                received.append((name, payload))
        return received

    async def until(self, event: str, timeout: float = 10.0) -> list[tuple[str, dict]]:
        """Poll until ``event`` arrives; returns everything received on the way."""
        seen: list[tuple[str, dict]] = []
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while not any(name == event for name, _ in seen):
            remaining = deadline - loop.time()
            try:
                assert remaining > 0
                seen += await asyncio.wait_for(self.events(), timeout=remaining)
            except (AssertionError, PollClosed):
                # Engine.IO answers a long-poll cancelled by the timeout with a
                # 400 rather than letting the cancellation through.
                pytest.fail(f"{event!r} never arrived; got {[n for n, _ in seen]}")
        return seen

    async def close(self) -> None:
        if self.sid:
            await self.http.post(
                "/socket.io/", params=self._query(), content="1", headers=self.headers
            )
        await self.http.aclose()

    async def _post(self, body: str) -> None:
        response = await self.http.post(
            "/socket.io/", params=self._query(), content=body, headers=self.headers
        )
        assert response.status_code == 200, response.text

    async def _poll(self) -> list[str]:
        response = await self.http.get(
            "/socket.io/", params=self._query(), headers=self.headers
        )
        if response.status_code != 200:
            raise PollClosed(response.text)
        return response.text.split(PACKET_SEPARATOR)


class PollClosed(Exception):
    """The server ended the long-poll instead of sending anything."""


class Harness:
    """Builds apps and clients, and shuts all of them down afterwards."""

    def __init__(self, catalog, settings: Settings) -> None:
        self.catalog = catalog
        self.settings = settings
        self.apps: list[Any] = []
        self.clients: list[PollingClient] = []

    def app(self, settings: Settings | None = None):
        app = create_app(settings or self.settings, self.catalog)
        self.apps.append(app)
        return app

    def client(self, app, origin: str | None = None) -> PollingClient:
        client = PollingClient(app, origin)
        self.clients.append(client)
        return client

    async def aclose(self) -> None:
        for client in self.clients:
            await client.close()
        for app in self.apps:
            await app.namespace.shutdown()
            await app.sio.shutdown()


@pytest.fixture
async def harness(catalog, settings):
    built = Harness(catalog, settings)
    yield built
    await built.aclose()


def scripted(monkeypatch, turns: list[Turn]) -> list[ScriptedProvider]:
    """Make the server's sessions use the scripted model instead of a real one."""
    providers: list[ScriptedProvider] = []

    def factory(*args, **kwargs):
        provider = ScriptedProvider(turns)
        providers.append(provider)
        return PlanSession(*args, provider=provider, search=ScriptedSearch(), **kwargs)

    monkeypatch.setattr(server_mod, "PlanSession", factory)
    return providers


# --------------------------------------------------------------------------- #
# Event names: the contract's dotted names are the ones that work
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
@pytest.mark.parametrize("event", sorted(CLIENT_EVENTS))
async def test_every_contract_event_name_reaches_its_handler(harness, event):
    # The page and scripts/smoke_socket.py send exactly these names, because the
    # shared contract declares them. python-socketio looks handlers up as
    # on_<event>, and a method name cannot contain a dot -- so these used to be
    # dropped without a word.
    namespace = harness.app().namespace
    calls: list[tuple[str, Any]] = []

    async def record(sid, data=None):
        calls.append((sid, data))

    setattr(namespace, "on_" + event.replace(".", "_"), record)

    await namespace.trigger_event(event, "sid-1", {"x": 1})

    assert calls == [("sid-1", {"x": 1})]


@pytest.mark.asyncio
async def test_a_dotted_session_start_over_the_socket_plans_a_workflow(
    harness, monkeypatch
):
    scripted(
        monkeypatch,
        [
            Turn(thinking="Two steps.", content="1. set_value 2. fetch_page"),
            Turn(json_body=GOOD_GRAPH),
        ],
    )
    client = harness.client(harness.app())
    await client.connect()

    await client.emit("session.start", {"goal": "Read a web page", "allow_web_search": False})
    received = await client.until("session.done")

    names = [name for name, _ in received]
    assert names[0] == "session.ready"
    assert "thinking.delta" in names
    final = next(payload for name, payload in received if name == "graph.final")
    assert [n["id"] for n in final["workflow"]["nodes"]] == ["seed", "page"]
    assert names[-1] == "session.done"
    assert received[-1][1]["reason"] == "completed"


@pytest.mark.asyncio
async def test_a_dotted_answer_reaches_the_waiting_question(harness, monkeypatch):
    providers = scripted(
        monkeypatch,
        [
            Turn(tool=("ask_user", {"questions": [{"text": "Which page?", "kind": "text"}]})),
            Turn(content="1. set_value 2. fetch_page"),
            Turn(json_body=GOOD_GRAPH),
        ],
    )
    client = harness.client(harness.app())
    await client.connect()

    await client.emit("session.start", {"goal": "Read a web page", "allow_web_search": False})
    received = await client.until("clarification.request")
    request = next(p for n, p in received if n == "clarification.request")

    # Sent the way the page sends it: no session id, the connection is the key.
    await client.emit(
        "session.answer",
        {"question_id": request["question_id"], "answers": {"q1": "https://example.com"}},
    )
    received = await client.until("session.done")

    assert "graph.final" in [name for name, _ in received]
    assert "error" not in [name for name, _ in received]
    # The model's next turn saw the answer, so it came through the socket rather
    # than the session giving up on waiting.
    assert "https://example.com" in json.dumps(providers[0].calls[1]["messages"])


def test_payloads_the_clients_send_match_the_contract():
    # The page sends no session id on answer, revise and cancel, because the
    # server keys sessions by connection. The contract has to accept exactly
    # what the clients send, or it is describing some other protocol.
    sent_by_the_page = {
        "session.start": {"goal": "g", "allow_web_search": True},
        "session.answer": {"question_id": "q_1", "answers": {"q1": "b"}},
        "session.revise": {"instruction": "add a step"},
        "session.cancel": {},
    }
    assert set(sent_by_the_page) == set(CLIENT_EVENTS)
    for name, payload in sent_by_the_page.items():
        CLIENT_EVENTS[name].model_validate(payload)


# --------------------------------------------------------------------------- #
# Origins: the built page on port 8001 may open its socket
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "origin",
    ["http://localhost:5173", "http://localhost:8001", "http://127.0.0.1:8001"],
)
def test_the_default_origins_cover_the_dev_server_and_the_built_page(
    origin, monkeypatch, tmp_path
):
    monkeypatch.delenv("PLANNER_CORS_ORIGINS", raising=False)
    monkeypatch.chdir(tmp_path)  # no stray .env
    assert origin in Settings().cors_origins


@pytest.mark.asyncio
async def test_the_built_page_can_open_its_socket_by_default(
    harness, monkeypatch, tmp_path
):
    monkeypatch.delenv("PLANNER_CORS_ORIGINS", raising=False)
    monkeypatch.chdir(tmp_path)
    app = harness.app(Settings())

    page = harness.client(app, origin="http://127.0.0.1:8001")
    assert (await page.handshake()).status_code == 200

    # Still a list, not a wildcard: an unrelated site is refused.
    stranger = harness.client(app, origin="http://elsewhere.example")
    assert (await stranger.handshake()).status_code == 400


@pytest.mark.asyncio
async def test_the_agent_list_names_each_agents_business_area(harness):
    # The canvas colours each block by this; without it every block is "General".
    app = harness.app()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8001"
    ) as http:
        agents = {a["name"]: a for a in (await http.get("/agents")).json()["agents"]}

    assert agents["fx_convert"]["domain"] == "fintech"
    assert agents["fx_convert"]["subdomain"] == "payments"
    assert agents["set_value"]["domain"] is None  # a general block has no area
