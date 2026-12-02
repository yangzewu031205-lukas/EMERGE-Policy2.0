"""The tools library's robot tools on the fake simulator, called as any agent calls them: with its deps.

Reading needs only the conversation's folder; acting takes who acts from the deps (`LibraryDeps`): the run and the
node. The main agent's deps say in their own words that there is no run yet. The tools never raise into the agent's
loop: a refusal comes back as an error result the model reads.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from emerge.agent.state import TurnContext
from emerge.agent.tool import Tool, ToolResult
from emerge.agent.tools import MainAgentDeps
from emerge.tools_library import robot as library_robot

from tests.fakes.simulation import simulating
from tests.waiting import until


@dataclass(frozen=True, slots=True)
class AgentDeps:
    """An agent's deps as the library reads them (`LibraryDeps`)."""

    session_dir: Path
    run_id: str
    node_id: str


@pytest.fixture
def session_dir(tmp_path: Path) -> Iterator[Path]:
    folder = tmp_path / "session"
    with simulating(folder):
        yield folder


def call(tool: Tool, deps: Any, **arguments: Any) -> ToolResult:
    """`tool` called as an agent with `deps` calls it."""
    return asyncio.run(tool.invoke(arguments, TurnContext.create(deps.session_dir, deps=deps)))


def main_agent_deps(session_dir: Path) -> MainAgentDeps:
    """The main agent's deps in a conversation with no run yet; the library's tools read nothing else of them."""
    session = SimpleNamespace(current_run_id=None)
    return MainAgentDeps(session_dir=session_dir, runtime=None, registry=None, session=session)


def payload(result: ToolResult) -> Any:
    assert not result.is_error, result.content
    return json.loads(result.content)


def test_without_a_simulation_there_are_no_bodies(tmp_path: Path) -> None:
    result = call(library_robot.list_bodies, AgentDeps(tmp_path, "run1", "picker"))
    assert result.content.startswith("This conversation has no robot bodies")


def test_reading_needs_no_run(session_dir: Path) -> None:
    deps = main_agent_deps(session_dir)
    bodies = payload(call(library_robot.list_bodies, deps))
    state = payload(call(library_robot.read_state, deps, body="left"))
    assert list(bodies) == ["left", "right"]
    assert list(state["arms"]) == ["left_arm"]


def test_an_observation_hands_out_paths_in_the_conversation(session_dir: Path) -> None:
    result = call(library_robot.read_observation, AgentDeps(session_dir, "run1", "picker"), body="left")
    observation = payload(result)
    images = [camera["image"] for camera in observation["cameras"].values()]
    assert result.images == images
    for camera in observation["cameras"].values():
        assert not Path(camera["image"]).is_absolute()
        assert (session_dir / camera["image"]).is_file()
        assert (session_dir / camera["depth"]).is_file()


def test_the_main_agent_without_a_run_is_told_so_in_its_own_words(session_dir: Path) -> None:
    deps = main_agent_deps(session_dir)
    result = call(library_robot.hold, deps, body="left", arm="left_arm")
    assert result.is_error
    assert "there is no run yet; start_run creates one" in result.content


def test_who_acts_is_taken_from_the_deps(session_dir: Path) -> None:
    picker, placer = AgentDeps(session_dir, "run1", "picker"), AgentDeps(session_dir, "run1", "placer")
    assert not call(library_robot.hold, picker, body="left", arm="left_arm").is_error
    refused = call(library_robot.send_action, placer, body="left", actions={"left_arm": {"action_type": "stay"}})
    assert refused.is_error
    assert "ArmHeld" in refused.content and "'picker'" in refused.content
    ids = payload(call(library_robot.send_action, picker, body="left", actions={"left_arm": {"action_type": "stay"}}))
    action = until(lambda: (a := payload(call(library_robot.read_action, placer, body="left", arm="left_arm")))
                   and a["status"] == "completed" and a, "the stay to end")
    assert action["id"] == ids["left_arm"]
    assert not call(library_robot.release, picker, body="left", arm="left_arm").is_error


def test_an_arm_of_another_body_is_refused(session_dir: Path) -> None:
    result = call(library_robot.hold, AgentDeps(session_dir, "run1", "picker"), body="left", arm="right_arm")
    assert result.is_error
    assert "BodyViolation" in result.content


def test_sending_asks_approval_in_words_a_person_reads(session_dir: Path) -> None:
    deps = AgentDeps(session_dir, "run1", "picker")
    arguments = {"body": "left", "actions": {"left_arm": {"action_type": "set_gripper", "parameters": {"gripper": 0}}}}
    text = asyncio.run(library_robot.send_action.approval(arguments, TurnContext.create(session_dir, deps=deps)))
    assert text == 'body left:\n  left_arm: set_gripper {"gripper": 0}'
    assert asyncio.run(library_robot.read_state.approval({"body": "left"})) is None


def test_located_pixels_come_with_the_image_marked(session_dir: Path) -> None:
    deps = AgentDeps(session_dir, "run1", "picker")
    image = payload(call(library_robot.read_observation, deps, body="left"))["cameras"]["cam_head"]["image"]
    result = call(library_robot.locate_pixels, deps, body="left", image=image, pixels=[[16, 12]])
    located = payload(result)
    assert located["points"][0]["point"] == pytest.approx([0.5, 0.0, 0.5])
    assert result.images == [located["marked_image"]]
    assert (session_dir / located["marked_image"]).is_file()
