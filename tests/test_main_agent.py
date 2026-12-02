"""The main agent, assembled by the application, running whole turns with a scripted model.

The model's side is the script (`ScriptedProvider`); everything else is the real thing: the application, the
storage, the runtime with its node processes, the tools, and the fake simulation where the robot is used. The
script reads what the tools answered where its next step depends on it, as a model would.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from pathlib import Path

import pytest

from emerge.agent.agent import STALE_CALL, StaleCallGuard
from emerge.agent.state import TurnContext
from emerge.agent.tool import ToolResult
from emerge.application import Application
from emerge.events import EventType
from emerge.models.types import ModelRequest, ModelResponse, ToolCall
from robot.base.protocol.actions import ActionFile
from robot.base.protocol.paths import body_dir, robot_dir

from tests.conftest import Events
from tests.fakes.model import draw, reply
from tests.fakes.simulation import simulation_process
from tests.waiting import eventually, nodes_ended

OpenApp = Callable[..., Awaitable[Application]]

# A producer feeding a consumer, and a step once the consumer is done.
GRAPH = {
    "produce": {"type": "test_producer", "description": "publish 7", "params": {"value": 7}},
    "consume": {
        "type": "test_consumer",
        "description": "read what produce published",
        "inputs": {"value": "produce.value"},
        "start_when": {"any_of": [{"all_of": {"produce": "done"}}]},
    },
    "check": {
        "type": "test_step",
        "description": "end after consume",
        "start_when": {"any_of": [{"all_of": {"consume": "done"}}]},
    },
}


async def test_the_model_is_offered_its_own_tools_and_the_librarys(open_app: OpenApp) -> None:
    app = await open_app()
    await app.agent.submit("hello")
    await app.agent.wait_until_idle(timeout=30)
    names = [tool.name for tool in app.provider.requests[0].tools]
    for name in ("start_run", "commit_graph", "write_file", "list_bodies", "send_action", "read_file", "add_memory"):
        assert name in names, f"{name} missing from {names}"
    assert "use_skill" not in names
    assert "finish" not in names


async def test_a_turn_draws_a_graph_the_runtime_runs(open_app: OpenApp, events: Events) -> None:
    app = await open_app([reply(calls=[("start_run", {})]), draw(GRAPH), reply("committed")])
    await app.agent.submit("produce 7 and read it back")
    await eventually(lambda: app.agent.current_run_id, "a run to start")
    run_id = app.agent.current_run_id
    nodes = await nodes_ended(app.runtime, run_id, set(GRAPH))

    assert {node_id: (node.state, node.outcome) for node_id, node in nodes.items()} == {
        "produce": ("finished", "done"), "consume": ("finished", "done"), "check": ("finished", "done"),
    }
    assert nodes["consume"].reason == "got 7"
    results = app.provider.tool_results()
    assert results[0].startswith(f"started run {run_id}")
    assert "committed" in results[2].lower()
    # The runtime tells the main agent how its run went, which wakes it for another turn: the last node's end
    # reaches the model in a later request.
    await eventually(lambda: any("check" in message.text for request in app.provider.requests[3:]
                                 for message in request.messages if message.role == "user"),
                     "the main agent to be told that check ended")
    # The main agent's events after start_run are stamped with the run, as the nodes' are.
    started = next(i for i, event in enumerate(events.events)
                   if event.type == EventType.TOOL_FINISHED and event.payload.get("tool") == "start_run")
    commits = [event for event in events.events[started:]
               if event.type == EventType.TOOL_FINISHED and event.payload.get("tool") == "commit_graph"]
    assert commits and all(event.run_id == run_id for event in commits)
    assert {event.node_id for event in events.of(EventType.NODE_STATE) if event.run_id == run_id} == set(GRAPH)


async def test_a_graph_it_cannot_run_is_refused_and_nothing_starts(open_app: OpenApp) -> None:
    bad = {"main_agent": {"type": "test_step", "description": "takes the main agent's id"}}
    app = await open_app([reply(calls=[("start_run", {})]), draw(bad), reply("refused")])
    await app.agent.submit("draw a bad graph")
    await app.agent.wait_until_idle(timeout=30)
    commit = app.provider.tool_results()[2]
    assert "RESERVED_ID" in commit
    assert (await app.runtime.status(app.agent.current_run_id)).nodes == ()


async def test_the_main_agent_acts_on_the_robot_as_main_agent_and_only_in_a_run(open_app: OpenApp) -> None:
    hold = ("hold", {"body": "left", "arm": "left_arm"})
    app = await open_app([reply(calls=[hold]), reply(calls=[("start_run", {})]), reply(calls=[hold]), reply("held")])
    with simulation_process(app.session_dir):
        await app.agent.submit("hold the left arm")
        await app.agent.wait_until_idle(timeout=30)
        holder = ActionFile.read(body_dir(robot_dir(app.session_dir), "left")).arm("left_arm").holder
    no_run, _, held = app.provider.tool_results()
    assert "there is no run yet; start_run creates one" in no_run
    assert held == "holding left_arm of body 'left'"
    assert (holder.run, holder.node) == (app.agent.current_run_id, "main_agent")


async def test_a_node_moves_the_robot_from_its_own_process(open_app: OpenApp) -> None:
    pose = [0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0]
    move = {"move": {"type": "test_mover", "description": "move the left arm", "params": {"pose": pose}}}
    app = await open_app([reply(calls=[("start_run", {})]), draw(move), reply("moving")])
    with simulation_process(app.session_dir):
        await app.agent.submit("move the left arm")
        await eventually(lambda: app.agent.current_run_id, "a run to start")
        nodes = await nodes_ended(app.runtime, app.agent.current_run_id, {"move"})
    assert (nodes["move"].state, nodes["move"].outcome) == ("finished", "done")
    assert json.loads(nodes["move"].reason) == pytest.approx(pose)


async def test_a_node_that_raises_fails_and_what_waits_on_it_never_starts(open_app: OpenApp) -> None:
    graph = {
        "crash": {"type": "test_crash", "description": "raise"},
        "after": {
            "type": "test_step",
            "description": "never",
            "start_when": {"any_of": [{"all_of": {"crash": "done"}}]},
        },
    }
    app = await open_app([reply(calls=[("start_run", {})]), draw(graph), reply("drawn")])
    await app.agent.submit("crash")
    await eventually(lambda: app.agent.current_run_id, "a run to start")
    nodes = await nodes_ended(app.runtime, app.agent.current_run_id, set(graph))
    assert nodes["crash"].state == "failed"
    assert "the test node crashed" in (nodes["crash"].error or "")
    assert nodes["after"].state == "skipped"
    log = next((app.session_dir / "runs" / app.agent.current_run_id / "nodes" / "crash").rglob("node.log"))
    assert "the test node crashed" in log.read_text()


async def test_a_call_decided_before_the_users_latest_message_is_not_run() -> None:
    intent = 0
    guard = StaleCallGuard(lambda: intent)
    ctx = TurnContext.create(Path("."))
    response = reply(calls=[("send_action", {})])

    async def model(ctx: TurnContext, request: ModelRequest) -> ModelResponse:
        return response

    async def tool(ctx: TurnContext, call: ToolCall) -> ToolResult:
        return ToolResult(content="ran")

    await guard.wrap_model_call(ctx, ModelRequest(messages=[]), model)
    intent = 1
    result = await guard.wrap_tool_call(ctx, response.message.tool_calls[0], tool)
    assert result.is_error
    assert STALE_CALL in result.content

