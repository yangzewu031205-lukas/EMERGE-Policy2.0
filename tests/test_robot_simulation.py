"""The robot layer on the fake simulator: what the simulation writes, and what a `RobotClient` may do.

The simulation runs on a thread over the conversation's robot folder (`simulating`), as `python -m robot` would in
its own process; nodes are stood in for by clients made with a run and a node. See docs/robot-interface.md for the
rules checked here.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from robot import ArmBusy, ArmHeld, BodyViolation, ManifestError, RobotClient, RobotError, body_names, run_simulation
from robot.base.protocol.fileio import read_json
from robot.base.protocol.paths import body_dir, history_path, robot_dir, scene_path, status_path

from tests.fakes.driver import DEPTH, INSTRUCTION, MANIFEST, MOVE_TICKS, FakeDriver
from tests.fakes.simulation import simulating
from tests.waiting import until

# A pose in the left body's frame, and the same pose in the world's: the body's base is 0.5 m to the world's -x.
POSE = [0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0]
POSE_IN_WORLD = [-0.4, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0]


@pytest.fixture
def session_dir(tmp_path: Path) -> Path:
    return tmp_path / "session"


def ended(robot: RobotClient, arm: str) -> dict[str, Any]:
    """The arm's action, once it has ended."""
    return until(lambda: (action := robot.read_action(arm)) and action["status"] in {"completed", "failed"} and action,
                 f"{arm}'s action to end")


def test_a_manifest_unlike_the_driver_is_refused(session_dir: Path) -> None:
    manifest = {"bodies": {"left": MANIFEST["bodies"]["left"]}}
    driver = FakeDriver(manifest)
    with pytest.raises(ManifestError, match="right_arm"):
        run_simulation(driver, session_dir)
    assert driver.closed


def test_each_body_is_described_by_its_own_share(session_dir: Path) -> None:
    with simulating(session_dir):
        assert body_names(session_dir) == ["left", "right"]
        body = RobotClient(session_dir, "left").read_body()
    assert list(body["arms"]) == ["left_arm"]
    assert list(body["cameras"]) == ["cam_head", "cam_left_wrist"]
    assert list(body["actions"]) == ["move_ee", "set_gripper", "stay"]
    assert body["base_pose"] == MANIFEST["bodies"]["left"]["base_pose"]


def test_no_body_is_refused_by_name(session_dir: Path) -> None:
    with simulating(session_dir), pytest.raises(RobotError, match="the robot's bodies are"):
        RobotClient(session_dir, "middle")


def test_a_snapshot_shows_a_body_its_own_arms_and_cameras_in_its_own_frame(session_dir: Path) -> None:
    with simulating(session_dir):
        robot = RobotClient(session_dir, "left")
        state = robot.read_state()
        observation = robot.read_observation()
    assert state["tick"] == 0
    # The arm starts at [-0.5, 0.3, 0.2] in the world, which is the body's origin in x.
    assert state["arms"]["left_arm"]["ee_pose"] == pytest.approx([0.0, 0.3, 0.2, 1.0, 0.0, 0.0, 0.0])
    assert list(observation["cameras"]) == ["cam_head", "cam_left_wrist"]
    assert observation["extra"] == {"instruction": INSTRUCTION}
    for camera in observation["cameras"].values():
        assert Path(camera["image"]).is_file()
        assert Path(camera["depth"]).is_file()


def test_status_shows_the_latest_tick_and_the_episode(session_dir: Path) -> None:
    with simulating(session_dir):
        status = read_json(status_path(robot_dir(session_dir)))
    assert status == {"tick": 0, "score": 0.0, "success": False, "ended": False, "end_reason": None,
                      "steps": 0, "step_limit": None}


def test_an_action_runs_its_ticks_in_the_world_frame_and_ends(session_dir: Path) -> None:
    with simulating(session_dir) as driver:
        robot = RobotClient(session_dir, "left", run="run1", node="picker")
        ids = robot.send_action({"left_arm": {"action_type": "move_ee", "parameters": {"pose": POSE}}})
        action = ended(robot, "left_arm")
        state = until(lambda: (s := robot.read_state()) and s["tick"] == MOVE_TICKS and s,
                      "the snapshot after the move")
    assert action["id"] == ids["left_arm"]
    assert (action["status"], action["result"]) == ("completed", "move_ee done")
    assert state["arms"]["left_arm"]["ee_pose"] == pytest.approx(POSE)
    assert driver.executed[0]["left_arm"]["parameters"]["pose"] == pytest.approx(POSE_IN_WORLD)
    history = history_path(body_dir(robot_dir(session_dir), "left")).read_text().splitlines()
    assert [json.loads(line)["id"] for line in history] == [ids["left_arm"]]


def test_an_action_the_driver_cannot_carry_out_fails(session_dir: Path) -> None:
    with simulating(session_dir):
        robot = RobotClient(session_dir, "left", run="run1", node="picker")
        robot.send_action({"left_arm": {"action_type": "set_gripper", "parameters": {"gripper": 2}}})
        action = ended(robot, "left_arm")
    assert action["status"] == "failed"
    assert action["result"].startswith("Failed: gripper")


def test_acting_needs_a_run_and_a_node(session_dir: Path) -> None:
    with simulating(session_dir):
        robot = RobotClient(session_dir, "left")
        with pytest.raises(RobotError, match="needs to know who acts"):
            robot.hold("left_arm")


def test_a_body_uses_only_its_own_arms_and_action_types(session_dir: Path) -> None:
    with simulating(session_dir):
        robot = RobotClient(session_dir, "left", run="run1", node="picker")
        with pytest.raises(BodyViolation, match="'right_arm' is not an arm of body 'left'"):
            robot.hold("right_arm")
        with pytest.raises(BodyViolation, match="may not send 'move_joints'"):
            robot.send_action({"left_arm": {"action_type": "move_joints"}})
        assert robot.read_action("left_arm") is None


def test_a_held_arm_is_its_holders_alone(session_dir: Path) -> None:
    with simulating(session_dir):
        holder = RobotClient(session_dir, "left", run="run1", node="picker")
        other = RobotClient(session_dir, "left", run="run1", node="placer")
        holder.hold("left_arm")
        with pytest.raises(ArmHeld, match="held by 'picker'"):
            other.send_action({"left_arm": {"action_type": "stay"}})
        with pytest.raises(ArmHeld):
            other.release("left_arm")
        # A holder of another run counts as nobody.
        RobotClient(session_dir, "left", run="run2", node="placer").hold("left_arm")


def test_the_simulation_waits_for_every_held_arm_then_starts_them_together(session_dir: Path) -> None:
    with simulating(session_dir) as driver:
        left = RobotClient(session_dir, "left", run="run1", node="picker")
        right = RobotClient(session_dir, "right", run="run1", node="placer")
        right.hold("right_arm")
        left.send_action({"left_arm": {"action_type": "stay"}})
        # right_arm is held and has no action: its node is still deciding, so nothing starts.
        with pytest.raises(TimeoutError):
            until(lambda: left.read_action("left_arm")["status"] != "pending", "left_arm's action to start",
                  timeout=0.3)
        with pytest.raises(ArmBusy, match="still has action"):
            left.send_action({"left_arm": {"action_type": "stay"}})
        right.send_action({"right_arm": {"action_type": "stay"}})
        ended(left, "left_arm")
        ended(right, "right_arm")
    assert set(driver.executed[0]) == {"left_arm", "right_arm"}


def test_a_new_run_clears_what_the_last_one_left(session_dir: Path) -> None:
    with simulating(session_dir):
        # Seen together, the run whose id comes first is served: whenever the simulation looks, run_a takes over.
        first = RobotClient(session_dir, "left", run="run_b", node="picker")
        RobotClient(session_dir, "right", run="run_b", node="placer").hold("right_arm")
        first.send_action({"left_arm": {"action_type": "stay"}})
        RobotClient(session_dir, "right", run="run_a", node="placer").hold("right_arm")
        action = ended(first, "left_arm")
    assert (action["status"], action["result"]) == ("failed", "Failed: run ended.")


def test_stopping_fails_what_has_not_ended(session_dir: Path) -> None:
    with simulating(session_dir):
        robot = RobotClient(session_dir, "left", run="run1", node="picker")
        RobotClient(session_dir, "right", run="run1", node="placer").hold("right_arm")
        robot.send_action({"left_arm": {"action_type": "stay"}})
    action = robot.read_action("left_arm")
    assert (action["status"], action["result"]) == ("failed", "Failed: simulation stopped.")


def test_a_simulation_started_again_carries_on_from_its_saved_scene(session_dir: Path) -> None:
    with simulating(session_dir):
        robot = RobotClient(session_dir, "left", run="run1", node="picker")
        robot.send_action({"left_arm": {"action_type": "move_ee", "parameters": {"pose": POSE}}})
        ended(robot, "left_arm")
        until(lambda: robot.read_state()["tick"] == MOVE_TICKS, "the snapshot after the move")
    assert scene_path(robot_dir(session_dir)).is_file()
    with simulating(session_dir) as driver:
        state = RobotClient(session_dir, "left").read_state()
    assert driver.steps == MOVE_TICKS
    assert state["tick"] == MOVE_TICKS + 1
    assert state["arms"]["left_arm"]["ee_pose"] == pytest.approx(POSE)


def test_a_pixel_is_located_by_the_depth_taken_with_its_image(session_dir: Path) -> None:
    with simulating(session_dir):
        robot = RobotClient(session_dir, "left")
        image = robot.read_observation()["cameras"]["cam_head"]["image"]
        located = robot.locate_pixels(image, [[16, 12]])
        with pytest.raises(RobotError, match="outside"):
            robot.locate_pixels(image, [[100, 12]])
    (point,) = located["points"]
    assert located["camera"] == "cam_head"
    assert point["depth"] == pytest.approx(DEPTH)
    # The camera is 1 m above the world's origin looking down: the centre pixel is DEPTH below it, on the world's z
    # axis, which is 0.5 m along the left body's x.
    assert np.allclose(point["point"], [0.5, 0.0, 1.0 - DEPTH])
