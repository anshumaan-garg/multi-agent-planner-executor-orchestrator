"""Tests for the shipped plumbing agents.

HTTP is faked rather than reaching the network, so the suite stays fast and works
offline. What is being checked is the agent's translation and error handling, not
that httpx can make a request.
"""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from executor.errors import AgentFailed
from executor.registry import discover


async def invoke(name: str, ctx, *, inputs=None, config=None, client=None):
    entry = discover().get(name)
    payload = entry.cls.Input.model_validate(inputs or {})
    cfg = entry.cls.Config.model_validate(config or {})
    instance = entry.instantiate()
    if client is not None:
        instance._client = client  # type: ignore[attr-defined]
    return await instance.run(payload, cfg, ctx)


# --------------------------------------------------------------------------- #
# set_value
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
@pytest.mark.parametrize("value", ["text", 42, None, {"a": 1}, [1, 2]])
async def test_set_value_returns_exactly_what_it_was_given(ctx, value):
    result = await invoke("set_value", ctx, inputs={"value": value})
    assert result.value == value


# --------------------------------------------------------------------------- #
# json_transform
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_json_transform_selects_with_jmespath(ctx):
    result = await invoke(
        "json_transform",
        ctx,
        config={"expression": "results[?score > `0.5`].url"},
        inputs={
            "data": {
                "results": [
                    {"url": "https://a.example", "score": 0.9},
                    {"url": "https://b.example", "score": 0.2},
                ]
            }
        },
    )
    assert result.result == ["https://a.example"]
    assert result.matched is True


@pytest.mark.asyncio
async def test_json_transform_can_reshape_keys(ctx):
    result = await invoke(
        "json_transform",
        ctx,
        config={"expression": "{title: name, link: url}"},
        inputs={"data": {"name": "Alpha", "url": "https://a.example", "extra": 1}},
    )
    assert result.result == {"title": "Alpha", "link": "https://a.example"}


@pytest.mark.asyncio
async def test_json_transform_reports_when_nothing_matched(ctx, logs):
    # Distinguishing "matched nothing" from "matched null" matters: a downstream
    # branch usually wants to know which happened.
    result = await invoke(
        "json_transform",
        ctx,
        config={"expression": "missing", "default": []},
        inputs={"data": {"present": 1}},
    )
    assert result.matched is False
    assert result.result == []
    assert "matched nothing" in logs


@pytest.mark.asyncio
async def test_json_transform_rejects_a_broken_expression(ctx):
    with pytest.raises(AgentFailed, match="invalid JMESPath"):
        await invoke(
            "json_transform", ctx, config={"expression": "results["}, inputs={"data": {}}
        )


# --------------------------------------------------------------------------- #
# python_code
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_python_code_evaluates_a_bare_expression(ctx):
    result = await invoke(
        "python_code", ctx, config={"code": "data['n'] * 2"}, inputs={"data": {"n": 21}}
    )
    assert result.result == 42


@pytest.mark.asyncio
async def test_python_code_runs_a_multi_line_script(ctx):
    result = await invoke(
        "python_code",
        ctx,
        config={"code": "total = sum(data)\nresult = total / len(data)"},
        inputs={"data": [2, 4, 6]},
    )
    assert result.result == 4


@pytest.mark.asyncio
async def test_python_code_reports_a_failure_with_the_exception_type(ctx):
    with pytest.raises(AgentFailed, match="KeyError"):
        await invoke(
            "python_code", ctx, config={"code": "data['absent']"}, inputs={"data": {}}
        )


@pytest.mark.asyncio
async def test_python_code_refuses_to_run_when_the_setting_is_off(ctx, settings):
    # The one-line kill switch. If this stops working, disabling the agent in a
    # shared deployment silently does nothing.
    settings.allow_python_code = False
    with pytest.raises(AgentFailed, match="disabled"):
        await invoke("python_code", ctx, config={"code": "1"}, inputs={"data": None})


# --------------------------------------------------------------------------- #
# delay
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_delay_waits_and_passes_its_input_through(ctx):
    result = await invoke(
        "delay", ctx, config={"seconds": 0.05}, inputs={"passthrough": "kept"}
    )
    assert result.passthrough == "kept"
    assert result.waited_s >= 0.05


@pytest.mark.asyncio
async def test_delay_stops_early_when_the_run_is_cancelled(ctx):
    # Sleeping through a cancellation would leave the UI showing a dead node for
    # the full duration, and hold a concurrency slot for no reason.
    entry = discover().get("delay")
    payload = entry.cls.Input.model_validate({})
    cfg = entry.cls.Config.model_validate({"seconds": 30})

    task = asyncio.create_task(entry.instantiate().run(payload, cfg, ctx))
    await asyncio.sleep(0.05)
    ctx.cancel.set()

    with pytest.raises(Exception) as exc:
        await asyncio.wait_for(task, timeout=2)
    assert "cancelled" in str(exc.value).lower()


# --------------------------------------------------------------------------- #
# http_request
# --------------------------------------------------------------------------- #


def fake_http(handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


class PatchedHttp:
    """Swap httpx.AsyncClient for one backed by a mock transport."""

    def __init__(self, monkeypatch, handler):
        self.captured: list[httpx.Request] = []

        def record(request: httpx.Request) -> httpx.Response:
            self.captured.append(request)
            return handler(request)

        transport = httpx.MockTransport(record)
        original = httpx.AsyncClient

        def build(*args, **kwargs):
            kwargs["transport"] = transport
            return original(*args, **kwargs)

        monkeypatch.setattr(httpx, "AsyncClient", build)


@pytest.mark.asyncio
async def test_http_request_parses_a_json_response(ctx, monkeypatch):
    PatchedHttp(
        monkeypatch,
        lambda req: httpx.Response(
            200, json={"ok": True, "items": [1, 2]}, headers={"content-type": "application/json"}
        ),
    )
    result = await invoke("http_request", ctx, inputs={"url": "https://api.example/x"})

    assert result.status == 200
    assert result.ok is True
    assert result.json_body == {"ok": True, "items": [1, 2]}


@pytest.mark.asyncio
async def test_http_request_fails_the_node_on_an_error_status(ctx, monkeypatch):
    PatchedHttp(monkeypatch, lambda req: httpx.Response(503, text="upstream is down"))
    with pytest.raises(AgentFailed, match="503"):
        await invoke("http_request", ctx, inputs={"url": "https://api.example/x"})


@pytest.mark.asyncio
async def test_http_request_can_return_an_error_status_instead_of_failing(ctx, monkeypatch):
    # Some workflows want to branch on the status rather than stop.
    PatchedHttp(monkeypatch, lambda req: httpx.Response(404, text="nope"))
    result = await invoke(
        "http_request",
        ctx,
        config={"raise_for_status": False},
        inputs={"url": "https://api.example/x"},
    )
    assert result.status == 404
    assert result.ok is False


@pytest.mark.asyncio
async def test_http_request_attaches_a_credential_as_a_bearer_token(ctx, monkeypatch):
    patched = PatchedHttp(monkeypatch, lambda req: httpx.Response(200, text="ok"))
    ctx.credential_id = "tavily"

    await invoke("http_request", ctx, inputs={"url": "https://api.example/x"})

    assert patched.captured[0].headers["authorization"] == "Bearer secret-value"


@pytest.mark.asyncio
async def test_http_request_can_put_the_credential_in_a_query_parameter(ctx, monkeypatch):
    patched = PatchedHttp(monkeypatch, lambda req: httpx.Response(200, text="ok"))
    ctx.credential_id = "tavily"

    await invoke(
        "http_request",
        ctx,
        config={"auth_style": "query", "auth_name": "api_key"},
        inputs={"url": "https://api.example/x"},
    )

    assert "api_key=secret-value" in str(patched.captured[0].url)


@pytest.mark.asyncio
async def test_http_request_sends_a_json_body(ctx, monkeypatch):
    patched = PatchedHttp(monkeypatch, lambda req: httpx.Response(200, text="ok"))

    await invoke(
        "http_request",
        ctx,
        config={"method": "POST"},
        inputs={"url": "https://api.example/x", "json_body": {"name": "alpha"}},
    )

    request = patched.captured[0]
    assert request.method == "POST"
    assert json.loads(request.content) == {"name": "alpha"}


@pytest.mark.asyncio
async def test_http_request_reports_an_unreachable_host_clearly(ctx, monkeypatch):
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    PatchedHttp(monkeypatch, refuse)
    with pytest.raises(AgentFailed, match="could not reach"):
        await invoke("http_request", ctx, inputs={"url": "https://api.example/x"})


@pytest.mark.asyncio
async def test_http_request_truncates_an_enormous_body(ctx, monkeypatch):
    from executor.agents.core.http_request import MAX_BODY_CHARS

    PatchedHttp(monkeypatch, lambda req: httpx.Response(200, text="x" * (MAX_BODY_CHARS + 500)))
    result = await invoke("http_request", ctx, inputs={"url": "https://api.example/big"})

    # Node outputs are held in memory for the whole run and rendered in the UI.
    assert result.truncated is True
    assert len(result.text) == MAX_BODY_CHARS


@pytest.mark.asyncio
async def test_agents_report_progress_so_slow_nodes_do_not_look_frozen(ctx, events):
    await invoke("delay", ctx, config={"seconds": 2.1}, inputs={})
    progress = [e for e in events if e.kind == "progress"]
    assert progress, "a multi-second agent reported no progress at all"
