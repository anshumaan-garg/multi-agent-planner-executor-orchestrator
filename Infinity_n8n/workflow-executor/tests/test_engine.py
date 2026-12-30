"""Tests for the scheduler.

The behaviours worth protecting here are the ones that are easy to get subtly
wrong and hard to notice: that parallel branches really overlap rather than
merely finishing, that an untaken branch reports skipped rather than pending
forever, that a loop's iterations cannot see each other's values, and that the
caps on loops actually bind.
"""

from __future__ import annotations

import asyncio
import time

import pytest
from infinity_shared.graph.models import Workflow
from infinity_shared.run.models import LogLevel, NodeStatus, RunStatus
from pydantic import BaseModel

from executor.engine import Scheduler
from executor.errors import GraphInvalid
from executor.registry import Agent, agent
from executor.store import InMemoryRunStore

from executor_testkit import example

DESC = "Do the thing. Use this when the next block needs the thing done."


@pytest.fixture
def bench(registry, settings):
    """A registry of test doubles: things that fail, count, and take time."""
    calls: dict[str, int] = {}

    @agent(name="echo", description=DESC, registry=registry)
    class Echo(Agent):
        class Input(BaseModel):
            value: object = None

        class Output(BaseModel):
            value: object = None

        async def run(self, i, cfg, ctx):
            calls[ctx.node_id] = calls.get(ctx.node_id, 0) + 1
            return self.Output(value=i.value)

    @agent(name="boom", description=DESC, registry=registry)
    class Boom(Agent):
        class Config(BaseModel):
            fail_times: int = 999

        class Input(BaseModel):
            value: object = None

        class Output(BaseModel):
            value: object = None

        async def run(self, i, cfg, ctx):
            calls[ctx.node_id] = calls.get(ctx.node_id, 0) + 1
            if calls[ctx.node_id] <= cfg.fail_times:
                raise RuntimeError(f"attempt {calls[ctx.node_id]} failed on purpose")
            return self.Output(value="recovered")

    @agent(name="slow", description=DESC, registry=registry)
    class Slow(Agent):
        class Config(BaseModel):
            seconds: float = 0.2

        class Input(BaseModel):
            value: object = None

        class Output(BaseModel):
            started: float
            ended: float

        async def run(self, i, cfg, ctx):
            started = time.monotonic()
            await asyncio.sleep(cfg.seconds)
            return self.Output(started=started, ended=time.monotonic())

    return registry, calls


async def execute(nodes, bench, **extra):
    registry, _ = bench
    workflow = Workflow.model_validate({"id": "wf", "name": "T", "nodes": nodes, **extra})
    scheduler = Scheduler(
        workflow, registry=registry, store=InMemoryRunStore(), validate_first=False
    )
    return await scheduler.run()


# --------------------------------------------------------------------------- #
# Ordering
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_a_linear_graph_passes_values_forward(bench):
    state = await execute(
        [
            {"id": "a", "agent": "echo", "inputs": {"value": {"value": "hello"}}},
            {
                "id": "b",
                "agent": "echo",
                "inputs": {"value": {"from": "a", "path": "output.value"}},
            },
        ],
        bench,
    )
    assert state.status is RunStatus.succeeded
    assert state.nodes["b"].output["value"] == "hello"


def _reply_then_read(reply, path):
    """A step whose reply is ``reply``, then a step reading ``path`` from it."""
    return [
        {"id": "pay", "agent": "echo", "inputs": {"value": {"value": reply}}},
        {"id": "log", "agent": "echo", "inputs": {"value": {"from": "pay", "path": path}}},
    ]


@pytest.mark.asyncio
async def test_a_value_under_another_name_is_used_and_the_pick_is_logged(bench):
    # The plan said "transaction_ref" before anyone saw the reply, which calls
    # it plain "id". Any domain, any id: the run goes on, and says what it read.
    state = await execute(
        _reply_then_read({"id": "tx_9", "status": "ok"}, "output.value.transaction_ref"), bench
    )
    assert state.status is RunStatus.succeeded
    assert state.nodes["log"].output["value"] == "tx_9"
    warnings = [line.message for line in state.nodes["log"].logs if line.level is LogLevel.warning]
    assert warnings == [
        "input 'value': pay.output.value.transaction_ref is not there as written; "
        "read pay.output.value.id (the only identifier here)"
    ]


@pytest.mark.asyncio
async def test_a_value_that_could_be_either_of_two_stops_the_step_and_says_so(bench):
    state = await execute(
        _reply_then_read({"id": "a", "order_id": "b"}, "output.value.transaction_ref"), bench
    )
    assert state.status is RunStatus.failed
    assert state.nodes["log"].status is NodeStatus.failed
    error = state.nodes["log"].error
    assert "transaction_ref" in error and "id, order_id" in error  # what was there


@pytest.mark.asyncio
async def test_independent_branches_actually_overlap(bench):
    # The point of dependency-driven scheduling rather than level barriers. If
    # these serialised the run would take 0.4s; overlapping it takes ~0.2s.
    state = await execute(
        [
            {"id": "left", "agent": "slow", "config": {"seconds": 0.2}},
            {"id": "right", "agent": "slow", "config": {"seconds": 0.2}},
        ],
        bench,
    )
    left, right = state.nodes["left"].output, state.nodes["right"].output
    overlap = min(left["ended"], right["ended"]) - max(left["started"], right["started"])
    assert overlap > 0, "the two branches ran one after the other"


@pytest.mark.asyncio
async def test_a_node_waits_for_a_dependency_it_only_reads_from(bench):
    # No edges are drawn at all; the reference alone establishes the order.
    state = await execute(
        [
            {
                "id": "second",
                "agent": "echo",
                "inputs": {"value": {"from": "first", "path": "output.value"}},
            },
            {"id": "first", "agent": "echo", "inputs": {"value": {"value": 1}}},
        ],
        bench,
    )
    assert state.status is RunStatus.succeeded
    assert state.nodes["second"].output["value"] == 1


@pytest.mark.asyncio
async def test_an_explicit_edge_orders_nodes_that_share_no_data(bench):
    state = await execute(
        [
            {"id": "a", "agent": "slow", "config": {"seconds": 0.1}},
            {"id": "b", "agent": "slow", "config": {"seconds": 0.01}},
        ],
        bench,
        edges=[{"id": "e", "source": "a", "target": "b", "kind": "data"}],
    )
    assert state.nodes["b"].output["started"] >= state.nodes["a"].output["ended"]


# --------------------------------------------------------------------------- #
# Failure handling
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_a_failing_node_fails_the_run_by_default(bench):
    state = await execute([{"id": "a", "agent": "boom"}], bench)
    assert state.status is RunStatus.failed
    assert state.nodes["a"].status is NodeStatus.failed
    assert "on purpose" in state.nodes["a"].error


@pytest.mark.asyncio
async def test_retries_happen_and_are_counted(bench):
    _, calls = bench
    state = await execute(
        [
            {
                "id": "a",
                "agent": "boom",
                "config": {"fail_times": 2},
                "retry": {"max": 3, "backoff_s": 0},
            }
        ],
        bench,
    )
    assert state.status is RunStatus.succeeded
    assert calls["a"] == 3  # two failures then a success
    assert state.nodes["a"].output["value"] == "recovered"


@pytest.mark.asyncio
async def test_retries_give_up_after_the_configured_number(bench):
    _, calls = bench
    state = await execute(
        [{"id": "a", "agent": "boom", "retry": {"max": 2, "backoff_s": 0}}], bench
    )
    assert state.status is RunStatus.failed
    assert calls["a"] == 3  # the first attempt plus two retries


@pytest.mark.asyncio
async def test_on_error_continue_lets_a_sibling_branch_finish(bench):
    state = await execute(
        [
            {"id": "bad", "agent": "boom", "on_error": "continue"},
            {"id": "good", "agent": "echo", "inputs": {"value": {"value": "fine"}}},
        ],
        bench,
    )
    assert state.nodes["good"].status is NodeStatus.succeeded
    # ...but the run still reports failed, because a node did fail. A green run
    # with a failed node inside it would be worse than useless.
    assert state.status is RunStatus.failed


@pytest.mark.asyncio
async def test_nodes_downstream_of_a_failure_are_skipped_not_failed(bench):
    state = await execute(
        [
            {"id": "bad", "agent": "boom", "on_error": "continue"},
            {
                "id": "after",
                "agent": "echo",
                "inputs": {"value": {"from": "bad", "path": "output.value"}},
            },
        ],
        bench,
    )
    # Nothing upstream produced a value, so there was nothing to run on. That is
    # a different situation from the node itself breaking.
    assert state.nodes["after"].status is NodeStatus.skipped


@pytest.mark.asyncio
async def test_a_node_that_times_out_is_reported_as_a_timeout(bench):
    state = await execute(
        [{"id": "a", "agent": "slow", "config": {"seconds": 5}, "timeout_s": 0.1}], bench
    )
    assert state.status is RunStatus.failed
    assert "timeout" in state.nodes["a"].error.lower()


@pytest.mark.asyncio
async def test_an_unresolvable_reference_fails_that_node_clearly(bench):
    state = await execute(
        [
            {"id": "a", "agent": "echo", "inputs": {"value": {"value": {"x": 1}}}},
            {
                "id": "b",
                "agent": "echo",
                "inputs": {"value": {"from": "a", "path": "output.value.missing"}},
            },
        ],
        bench,
    )
    assert state.status is RunStatus.failed
    assert "missing" in state.nodes["b"].error


# --------------------------------------------------------------------------- #
# Branching
# --------------------------------------------------------------------------- #


def branch_graph(value):
    return [
        {"id": "seed", "agent": "echo", "inputs": {"value": {"value": value}}},
        {"id": "yes", "agent": "echo", "inputs": {"value": {"value": "taken"}}},
        {"id": "no", "agent": "echo", "inputs": {"value": {"value": "untaken"}}},
        {
            "id": "route",
            "kind": "control",
            "control": "branch",
            "inputs": {"items": {"from": "seed", "path": "output.value"}},
            "cases": [{"when": "len(items) > 0", "target": "yes"}],
            "default": "no",
        },
    ]


@pytest.mark.asyncio
async def test_a_branch_runs_the_matching_case(bench):
    state = await execute(branch_graph([1, 2]), bench)
    assert state.nodes["route"].output["chosen"] == "yes"
    assert state.nodes["yes"].status is NodeStatus.succeeded
    assert state.nodes["no"].status is NodeStatus.skipped


@pytest.mark.asyncio
async def test_a_branch_falls_through_to_the_default(bench):
    state = await execute(branch_graph([]), bench)
    assert state.nodes["route"].output["chosen"] == "no"
    assert state.nodes["route"].output["matched"] is False
    assert state.nodes["yes"].status is NodeStatus.skipped
    assert state.nodes["no"].status is NodeStatus.succeeded


@pytest.mark.asyncio
async def test_an_untaken_branch_never_sits_at_pending(bench):
    # If skipping were not propagated the untaken node would stay pending, and
    # the run would look like it was still going forever.
    state = await execute(branch_graph([1]), bench)
    assert all(n.status is not NodeStatus.pending for n in state.nodes.values())


# --------------------------------------------------------------------------- #
# Loops
# --------------------------------------------------------------------------- #


def foreach_graph(items, **loop):
    node = {
        "id": "loop",
        "kind": "control",
        "control": "foreach",
        "over": {"from": "seed", "path": "output.value"},
        **loop,
    }
    return [
        {"id": "seed", "agent": "echo", "inputs": {"value": {"value": items}}},
        node,
        {
            "id": "body",
            "agent": "echo",
            "parent": "loop",
            "inputs": {"value": {"from": "loop", "path": "item"}},
        },
    ]


@pytest.mark.asyncio
async def test_a_foreach_runs_once_per_item_and_collects_in_order(bench):
    state = await execute(foreach_graph(["a", "b", "c"]), bench)
    assert state.status is RunStatus.succeeded
    collected = state.nodes["loop"].output["results"]
    # Order follows the input list, not completion order -- otherwise a fast
    # third item would overtake a slow first one and scramble the results.
    assert [item["value"] for item in collected] == ["a", "b", "c"]


@pytest.mark.asyncio
async def test_a_foreach_over_an_empty_list_succeeds_doing_nothing(bench):
    state = await execute(foreach_graph([]), bench)
    assert state.status is RunStatus.succeeded
    assert state.nodes["loop"].output["count"] == 0


@pytest.mark.asyncio
async def test_max_items_caps_the_work_and_says_so(bench):
    state = await execute(foreach_graph(list(range(10)), max_items=3), bench)
    assert state.nodes["loop"].output["count"] == 3
    assert state.nodes["loop"].output["total"] == 10
    messages = " ".join(line.message for line in state.nodes["loop"].logs)
    assert "not processed" in messages  # silent truncation would be worse


@pytest.mark.asyncio
async def test_foreach_concurrency_is_capped(bench):
    # A generated graph must not be able to open fifty simultaneous connections
    # just because it iterates fifty items.
    nodes = foreach_graph(list(range(6)), max_concurrency=2)
    nodes[2] = {
        "id": "body",
        "agent": "slow",
        "parent": "loop",
        "config": {"seconds": 0.1},
    }
    state = await execute(nodes, bench)

    spans = [(r["started"], r["ended"]) for r in state.nodes["loop"].output["results"]]
    for start, _ in spans:
        overlapping = sum(1 for s, e in spans if s <= start < e)
        assert overlapping <= 2


@pytest.mark.asyncio
async def test_each_iteration_gets_its_own_scope(bench):
    state = await execute(foreach_graph([{"n": 1}, {"n": 2}]), bench)
    collected = state.nodes["loop"].output["results"]
    # If iterations shared a scope, concurrent items would overwrite each
    # other's values and both entries would show the same number.
    assert [item["value"]["n"] for item in collected] == [1, 2]


@pytest.mark.asyncio
async def test_a_while_loop_stops_at_its_iteration_cap(bench):
    state = await execute(
        [
            {"id": "seed", "agent": "echo", "inputs": {"value": {"value": True}}},
            {
                "id": "loop",
                "kind": "control",
                "control": "while",
                "inputs": {"go": {"from": "seed", "path": "output.value"}},
                "cond": "go",
                "max_iterations": 4,
            },
            {"id": "body", "agent": "echo", "parent": "loop"},
        ],
        bench,
    )
    assert state.nodes["loop"].output["iterations"] == 4
    assert state.nodes["loop"].output["hit_max_iterations"] is True
    messages = " ".join(line.message for line in state.nodes["loop"].logs)
    assert "max_iterations" in messages


@pytest.mark.asyncio
async def test_a_while_loop_whose_condition_is_false_never_runs_its_body(bench):
    _, calls = bench
    state = await execute(
        [
            {"id": "seed", "agent": "echo", "inputs": {"value": {"value": False}}},
            {
                "id": "loop",
                "kind": "control",
                "control": "while",
                "inputs": {"go": {"from": "seed", "path": "output.value"}},
                "cond": "go",
                "max_iterations": 5,
            },
            {"id": "body", "agent": "echo", "parent": "loop"},
        ],
        bench,
    )
    assert state.nodes["loop"].output["iterations"] == 0
    assert state.nodes["loop"].output["hit_max_iterations"] is False
    assert "body" not in calls


# --------------------------------------------------------------------------- #
# Cancellation and reporting
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_cancelling_stops_the_run(bench):
    registry, _ = bench
    workflow = Workflow.model_validate(
        {
            "id": "wf",
            "name": "T",
            "nodes": [
                {"id": "a", "agent": "slow", "config": {"seconds": 5}},
            ],
        }
    )
    scheduler = Scheduler(
        workflow, registry=registry, store=InMemoryRunStore(), validate_first=False
    )

    task = asyncio.create_task(scheduler.run())
    await asyncio.sleep(0.1)
    scheduler.cancel()

    state = await asyncio.wait_for(task, timeout=5)
    assert state.status is RunStatus.cancelled


@pytest.mark.asyncio
async def test_resolved_inputs_are_recorded_for_debugging(bench):
    # The single most useful thing when a node misbehaves is seeing what its
    # bindings actually evaluated to, rather than what they were written as.
    state = await execute(
        [
            {"id": "a", "agent": "echo", "inputs": {"value": {"value": "x"}}},
            {
                "id": "b",
                "agent": "echo",
                "inputs": {"value": "got {{ a.output.value }}"},
            },
        ],
        bench,
    )
    assert state.nodes["b"].resolved_inputs == {"value": "got x"}


@pytest.mark.asyncio
async def test_the_revision_advances_as_the_run_progresses(bench):
    # This is what lets the polling UI skip re-rendering when nothing changed.
    registry, _ = bench
    store = InMemoryRunStore()
    workflow = Workflow.model_validate(
        {"id": "wf", "name": "T", "nodes": [{"id": "a", "agent": "echo"}]}
    )
    scheduler = Scheduler(workflow, registry=registry, store=store, validate_first=False)
    final = await scheduler.run()
    assert final.revision > 0


@pytest.mark.asyncio
async def test_an_invalid_graph_is_refused_before_anything_runs():
    # The executor re-validates rather than trusting the planner, because a graph
    # can arrive from a file or a paste.
    workflow = Workflow.model_validate_json(example("invalid_unknown_agent.json"))
    with pytest.raises(GraphInvalid) as exc:
        Scheduler(workflow, store=InMemoryRunStore())
    assert any(i.code == "unknown_agent" for i in exc.value.issues)


# --------------------------------------------------------------------------- #
# The shipped examples
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_the_linear_example_runs():
    workflow = Workflow.model_validate_json(example("linear.json"))
    state = await Scheduler(workflow, store=InMemoryRunStore()).run()
    assert state.status is RunStatus.succeeded
    assert state.nodes["pick"].output["result"] == ["https://a.example"]


@pytest.mark.asyncio
async def test_the_branch_example_skips_the_path_it_did_not_take():
    workflow = Workflow.model_validate_json(example("branch.json"))
    state = await Scheduler(workflow, store=InMemoryRunStore()).run()
    assert state.nodes["work"].status is NodeStatus.succeeded
    assert state.nodes["nothing"].status is NodeStatus.skipped


@pytest.mark.asyncio
async def test_the_foreach_example_collects_every_item():
    workflow = Workflow.model_validate_json(example("foreach.json"))
    state = await Scheduler(workflow, store=InMemoryRunStore()).run()
    collected = state.nodes["loop"].output["names"]
    assert [item["result"] for item in collected] == ["ALPHA", "BETA", "GAMMA"]


@pytest.mark.asyncio
async def test_the_parallel_example_overlaps_its_branches():
    workflow = Workflow.model_validate_json(example("parallel.json"))
    started = time.monotonic()
    state = await Scheduler(workflow, store=InMemoryRunStore()).run()
    elapsed = time.monotonic() - started

    assert state.status is RunStatus.succeeded
    # Two one-second delays. Serialised that is two seconds; overlapped it is one.
    assert elapsed < 1.8, f"the branches did not overlap ({elapsed:.2f}s)"
