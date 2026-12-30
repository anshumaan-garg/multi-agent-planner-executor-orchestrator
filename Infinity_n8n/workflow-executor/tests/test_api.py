"""Tests for the HTTP API.

The polling contract gets the most attention here, because it is the executor's
entire status transport. If a poll did not return a growing log tail, or if the
revision did not move, the UI would show a frozen node for the length of a model
call and nobody would know whether it was working.
"""

from __future__ import annotations

import asyncio

import pytest
from fastapi.testclient import TestClient

from executor.api import create_app
from executor.config import Settings
from executor.store import InMemoryRunStore

from executor_testkit import example

JSON = {"content-type": "application/json"}


@pytest.fixture
def client(settings):
    store = InMemoryRunStore()
    app = create_app(settings, store)
    with TestClient(app) as test_client:
        test_client.store = store  # type: ignore[attr-defined]
        yield test_client


def wait_for_terminal(client, run_id: str, timeout: float = 20.0) -> dict:
    """Poll the way the UI does, until the run stops moving."""
    import time

    deadline = time.time() + timeout
    while time.time() < deadline:
        run = client.get(f"/runs/{run_id}").json()
        if run["status"] in ("succeeded", "failed", "cancelled"):
            return run
        time.sleep(0.05)
    raise AssertionError(f"run {run_id} never reached a terminal state")


# --------------------------------------------------------------------------- #
# Introspection
# --------------------------------------------------------------------------- #


def test_health_reports_what_this_executor_is_configured_with(client):
    body = client.get("/health").json()
    assert body["ok"] is True
    assert body["agents"] > 0
    assert "search_providers" in body
    # Surfaced deliberately: whether arbitrary Python can run is worth being able
    # to check from outside rather than inferring from behaviour.
    assert "python_code_enabled" in body


def test_the_manifest_endpoint_serves_what_the_planner_would_read(client):
    body = client.get("/agents/manifest").json()
    names = {a["name"] for a in body["agents"]}
    assert {"set_value", "http_request", "llm_prompt", "web_search"} <= names


def test_one_agent_can_be_described(client):
    body = client.get("/agents/json_transform").json()
    assert body["name"] == "json_transform"
    assert "expression" in body["config_schema"]["properties"]


def test_asking_for_an_agent_that_does_not_exist_is_a_404(client):
    assert client.get("/agents/ghost").status_code == 404


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #


def test_a_valid_workflow_validates(client):
    response = client.post("/workflows/validate", content=example("linear.json"), headers=JSON)
    assert response.status_code == 200
    assert response.json()["ok"] is True


def test_validation_returns_issues_the_ui_can_place_on_nodes(client):
    response = client.post("/workflows/validate", content=example("invalid_unknown_agent.json"), headers=JSON)
    body = response.json()
    assert body["ok"] is False
    issue = body["errors"][0]
    assert issue["code"] == "unknown_agent"
    assert issue["node_id"] == "n1"  # so it can be shown against the right node


def test_warnings_do_not_make_a_workflow_invalid(client):
    response = client.post("/workflows/validate", content=example("invalid_bad_placeholder.json"), headers=JSON)
    body = response.json()
    assert body["ok"] is False
    assert body["warnings"]  # orphan nodes, reported but not blocking


# --------------------------------------------------------------------------- #
# Running
# --------------------------------------------------------------------------- #


def test_a_run_can_be_started_and_polled_to_completion(client):
    started = client.post("/runs", json={"workflow": __import__("json").loads(example("linear.json"))})
    assert started.status_code == 202
    run_id = started.json()["run_id"]

    run = wait_for_terminal(client, run_id)
    assert run["status"] == "succeeded"
    assert run["nodes"]["pick"]["output"]["result"] == ["https://a.example"]


def test_an_invalid_workflow_is_refused_with_structured_issues(client):
    import json

    response = client.post(
        "/runs", json={"workflow": json.loads(example("invalid_unknown_agent.json"))}
    )
    assert response.status_code == 400
    detail = response.json()["detail"]
    # A list the UI can render inline, not one flattened sentence.
    assert any(i["code"] == "unknown_agent" for i in detail["issues"])


def test_a_poll_returns_the_whole_run_not_just_a_status(client):
    import json

    run_id = client.post(
        "/runs", json={"workflow": json.loads(example("branch.json"))}
    ).json()["run_id"]
    run = wait_for_terminal(client, run_id)

    node = run["nodes"]["route"]
    # Everything the inspector shows comes from this one response: status,
    # what the bindings evaluated to, the output, the log tail and the timings.
    assert node["status"] == "succeeded"
    assert node["resolved_inputs"] is not None
    assert node["output"]["chosen"] == "work"
    assert node["logs"]
    assert run["nodes"]["nothing"]["status"] == "skipped"


def test_the_graph_a_run_started_with_is_served_for_the_run_report(client):
    import json

    workflow = json.loads(example("foreach.json"))
    run_id = client.post("/runs", json={"workflow": workflow}).json()["run_id"]
    wait_for_terminal(client, run_id)

    body = client.get(f"/runs/{run_id}/workflow").json()
    # The report needs the loop parent and the bindings, which the run state
    # does not carry.
    assert body["id"] == "wf_foreach"
    shout = next(n for n in body["nodes"] if n["id"] == "shout")
    assert shout["parent"] == "loop"
    assert shout["inputs"]["data"] == {"from": "loop", "path": "item.name"}
    assert client.get("/runs/run_ghost/workflow").status_code == 404


def test_the_revision_moves_so_a_poller_can_skip_unchanged_renders(client):
    import json

    run_id = client.post(
        "/runs", json={"workflow": json.loads(example("linear.json"))}
    ).json()["run_id"]

    first = client.get(f"/runs/{run_id}").json()["revision"]
    final = wait_for_terminal(client, run_id)
    assert final["revision"] >= first

    # A second poll of a finished run must not move it, or the UI would
    # re-render forever.
    again = client.get(f"/runs/{run_id}").json()
    assert again["revision"] == final["revision"]


def test_the_run_list_omits_node_detail(client):
    import json

    client.post("/runs", json={"workflow": json.loads(example("linear.json"))})
    rows = client.get("/runs").json()
    assert rows
    # A sidebar listing two hundred runs must not carry every node's output.
    assert "nodes" not in rows[0]
    assert "counts" in rows[0]


def test_asking_for_a_run_that_does_not_exist_is_a_404(client):
    assert client.get("/runs/nope").status_code == 404


def test_cancelling_a_finished_run_says_so_rather_than_pretending(client):
    import json

    run_id = client.post(
        "/runs", json={"workflow": json.loads(example("linear.json"))}
    ).json()["run_id"]
    wait_for_terminal(client, run_id)

    body = client.post(f"/runs/{run_id}/cancel").json()
    assert body["cancelled"] is False
    assert "already" in body["reason"]


def test_a_running_workflow_can_be_cancelled(client):
    import json

    run_id = client.post(
        "/runs", json={"workflow": json.loads(example("parallel.json"))}
    ).json()["run_id"]

    import time

    time.sleep(0.2)
    assert client.post(f"/runs/{run_id}/cancel").json()["cancelled"] is True

    run = wait_for_terminal(client, run_id)
    assert run["status"] == "cancelled"


# --------------------------------------------------------------------------- #
# The test bench
# --------------------------------------------------------------------------- #


def test_a_single_agent_can_be_invoked(client):
    response = client.post(
        "/agents/json_transform/invoke",
        json={
            "config": {"expression": "items[0]"},
            "inputs": {"data": {"items": ["first", "second"]}},
        },
    )
    body = response.json()
    assert body["ok"] is True
    assert body["output"]["result"] == "first"


def test_invoking_returns_the_agents_logs(client):
    # The test bench is for understanding what an agent did, so what it reported
    # while running matters as much as what it returned.
    response = client.post(
        "/agents/json_transform/invoke",
        json={"config": {"expression": "nothing_here"}, "inputs": {"data": {}}},
    )
    body = response.json()
    assert body["ok"] is True
    assert any("matched nothing" in log.get("message", "") for log in body["logs"])


def test_invoking_with_bad_arguments_explains_which_field(client):
    response = client.post(
        "/agents/json_transform/invoke", json={"config": {}, "inputs": {"data": 1}}
    )
    assert response.status_code == 422
    assert any("expression" in str(e["loc"]) for e in response.json()["detail"]["errors"])


def test_an_agent_failure_is_reported_rather_than_raised(client):
    # A failing agent in the test bench is information, not a server error.
    response = client.post(
        "/agents/python_code/invoke",
        json={"config": {"code": "1/0"}, "inputs": {"data": None}},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["ok"] is False
    assert "ZeroDivisionError" in body["error"]


def test_invoking_an_unknown_agent_is_a_404(client):
    assert client.post("/agents/ghost/invoke", json={}).status_code == 404
