"""`robot_agent` nodes end to end: the main agent places them, each runs its agent in its own process, talks to
a model over HTTP and works the fake simulation.

The node's agent makes its client from the workspace's config, so its model is `FakeChatServer`, scripted per node
by a marker in the node's task. The main agent's model is scripted in the main process (`ScriptedProvider`); it also
answers what a node asks it, in a side request (`tool_choice` "none"). The simulation runs as its own process, as
the TUI starts it.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Awaitable, Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import pytest

from emerge.application import Application
from emerge.events import EventType
from emerge.models.types import ModelRequest, ModelResponse
from robot import RobotClient
from robot.base.protocol.actions import ActionFile
from robot.base.protocol.paths import body_dir, robot_dir

from tests.conftest import Events
from tests.fakes.chat_server import FakeChatServer, WireAnswer
from tests.fakes.model import draw, reply
from tests.fakes.simulation import simulation_process
from tests.waiting import eventually, nodes_ended

OpenApp = Callable[..., Awaitable[Application]]
ChatServer = Callable[[dict[str, Sequence[WireAnswer]]], FakeChatServer]

POSE = [0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0]
# What the main agent answers a node that asks it.
ANSWER = "Use the left arm and keep the gripper open."


def robot_agent(marker: str, task: str = "Use body left, arm left_arm. Move it over the cube.") -> dict[str, Any]:
    """A robot_agent node of the graph file, its agent scripted under `marker`."""
    return {"type": "robot_agent", "description": f"robot agent {marker}", "params": {"task": f"{marker} {task}"}}


def main_agent(nodes: dict[str, Any]) -> list[Any]:
    """The main agent's script: start a run, draw `nodes` in it, then answer whatever a node asks with ANSWER."""

    def afterwards(request: ModelRequest) -> ModelResponse:
        return reply(ANSWER if request.tool_choice == "none" else "noted")

    return [reply(calls=[("start_run", {})]), draw(nodes), reply("drawn"), *[afterwards] * 20]


def tool_results(server: FakeChatServer, marker: str) -> list[str]:
    """Every tool result the agent scripted under `marker` has been shown, in order."""
    seen = {message["tool_call_id"]: message["content"]
            for body in server.requests[marker] for message in body["messages"] if message["role"] == "tool"}
    return [content if isinstance(content, str) else json.dumps(content) for content in seen.values()]


def holder(session_dir: Path) -> Any:
    return ActionFile.read(body_dir(robot_dir(session_dir), "left")).arm("left_arm").holder


@pytest.fixture
def released() -> Iterator[threading.Event]:
    """Lets go of a model answer the test held back; let go at the end in any case."""
    event = threading.Event()
    yield event
    event.set()


async def run_graph(open_app: OpenApp, server: FakeChatServer, nodes: dict[str, Any]) -> tuple[Application, str]:
    """The application with the main agent asked to run `nodes`, and the run it started."""
    app = await open_app(main_agent(nodes), base_url=server.base_url)
    await app.agent.submit("do the task")
    run_id = await eventually(lambda: app.agent.current_run_id, "a run to start")
    return app, run_id


async def test_an_agent_works_the_robot_and_ends_with_the_outcome_it_finished_with(
    open_app: OpenApp, chat_server: ChatServer, events: Events
) -> None:
    server = chat_server({"[agent:a]": [
        reply(calls=[("list_bodies", {}), ("use_skill", {"name": "point-and-grasp"})]),
        reply(calls=[("hold", {"body": "left", "arm": "left_arm"}),
                     ("send_action", {"body": "left", "actions": {"left_arm": {
                         "action_type": "move_ee", "parameters": {"pose": POSE}}}})]),
        reply(calls=[("ask_main_agent", {"question": "Which arm?"})]),
        reply(calls=[("finish", {"outcome": "victory", "reason": "moved"})]),
        reply(calls=[("finish", {"outcome": "success", "reason": "the arm is over the cube"})]),
        reply("Done."),
    ]})
    app = await open_app(main_agent({"a": robot_agent("[agent:a]")}), base_url=server.base_url)
    session_dir = app.session_dir
    with simulation_process(session_dir):
        await app.agent.submit("do the task")
        run_id = await eventually(lambda: app.agent.current_run_id, "a run to start")
        nodes = await nodes_ended(app.runtime, run_id, {"a"})
        # Its arm is let go when it ends, and the move it sent is carried out.
        assert holder(session_dir) is None
        await eventually(lambda: RobotClient(session_dir, "left").read_state()["arms"]["left_arm"]["ee_pose"]
                         == pytest.approx(POSE), "the arm to get where it was sent")

    assert (nodes["a"].state, nodes["a"].outcome) == ("finished", "success")
    assert nodes["a"].reason == "the arm is over the cube"

    first = server.requests["[agent:a]"][0]
    names = [tool["function"]["name"] for tool in first["tools"]]
    for name in ("list_bodies", "send_action", "use_skill", "ask_main_agent", "report_to_main_agent", "finish"):
        assert name in names, f"{name} missing from {names}"
    assert first["messages"][-1]["content"].startswith("[Task from the main agent]\n[agent:a]")

    bodies, skill, held, sent, answer, refused, recorded = tool_results(server, "[agent:a]")
    assert list(json.loads(bodies)) == ["left", "right"]
    assert skill.startswith("Skill point-and-grasp")
    assert held == "holding left_arm of body 'left'"
    assert "left_arm" in json.loads(sent)
    assert answer == ANSWER
    assert "'victory' is not an outcome of this task" in refused
    assert recorded.startswith("recorded outcome 'success'")
    # The node's tool calls reach the trace and its log, under the node.
    calls = [event.payload["tool"] for event in events.of(EventType.TOOL_FINISHED) if event.node_id == "a"]
    assert calls[:3] == ["list_bodies", "use_skill", "hold"]
    log = next((session_dir / "runs" / run_id / "nodes" / "a").rglob("node.log")).read_text()
    assert "send_action" in log and "the arm is over the cube" in log


async def test_an_agent_that_ends_without_finishing_fails(open_app: OpenApp, chat_server: ChatServer) -> None:
    server = chat_server({"[agent:b]": [reply("I cannot see the cube.")]})
    app, run_id = await run_graph(open_app, server, {"b": robot_agent("[agent:b]")})
    nodes = await nodes_ended(app.runtime, run_id, {"b"})
    assert nodes["b"].state == "failed"
    assert "without calling finish" in (nodes["b"].error or "")


async def test_an_agent_stopped_during_a_model_call_stops_and_lets_go_of_its_arm(
    open_app: OpenApp, chat_server: ChatServer, released: threading.Event
) -> None:
    def held_back(body: dict[str, Any]) -> ModelResponse:
        released.wait(60)
        return reply("too late")

    server = chat_server({"[agent:c]": [reply(calls=[("hold", {"body": "left", "arm": "left_arm"})]), held_back]})
    app = await open_app(main_agent({"c": robot_agent("[agent:c]")}), base_url=server.base_url)
    with simulation_process(app.session_dir):
        await app.agent.submit("do the task")
        run_id = await eventually(lambda: app.agent.current_run_id, "a run to start")
        await eventually(lambda: len(server.requests.get("[agent:c]", [])) == 2 and holder(app.session_dir),
                         "the agent to hold its arm and call the model again")
        await app.runtime.stop(run_id, "c")
        nodes = await nodes_ended(app.runtime, run_id, {"c"}, timeout=5)
    assert nodes["c"].state == "stopped"
    assert holder(app.session_dir) is None
