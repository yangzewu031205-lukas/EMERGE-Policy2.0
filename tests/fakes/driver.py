"""`FakeDriver`: a simulator that needs nothing, behind the robot folder, for tests.

It has the shape of the RoboDojo driver (robot/robodojo/driver.py): two arms, a fixed head camera and a camera on
each wrist, two bodies `left` and `right` with their own base pose, and the action types `move_ee`, `set_gripper`
and `stay`. What it does is fixed and readable from the tests:

    move_ee      takes MOVE_TICKS ticks; the end effector is then at the pose given, the gripper too when given
    set_gripper  takes one tick
    stay         takes one tick
    a pose or an opening it cannot take ends the action at once with "Failed: ..."

Its joints are the end effector's position, the gripper opening and two zeros, so a move shows in both. Every
camera sees a flat image of its own colour and measures a depth of DEPTH metres everywhere. The episode never ends;
the test ends the simulation by setting `finished`. A saved scene is JSON of the arms and the tick count.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import numpy as np

from robot.base.protocol.manifest import Manifest
from robot.base.protocol.snapshots import EndReason
from robot.base.simulation.driver import ActionSpec, RobotDriver

# The ticks a move_ee lasts.
MOVE_TICKS = 3
# The depth every camera measures, metres.
DEPTH = 0.5
# Every camera's image, in pixels.
WIDTH, HEIGHT = 32, 24

ARMS = {
    "left_arm": "fake arm: 6 joints, parallel gripper",
    "right_arm": "fake arm: 6 joints, parallel gripper",
}
CAMERAS = {
    "cam_head": "fixed, above the table, looking down",
    "cam_left_wrist": "on the wrist of left_arm",
    "cam_right_wrist": "on the wrist of right_arm",
}
ACTIONS = {
    "move_ee": ActionSpec(
        "pose: [x, y, z, qw, qx, qy, qz] of the end effector in this body's frame, metres; gripper: 0..1, optional.",
        poses=("pose",),
    ),
    "set_gripper": ActionSpec("gripper: 0..1, 1 is fully open."),
    "stay": ActionSpec("No parameters. Keeps the arm where it is, for one tick."),
}
# The bodies, as robot/robodojo/manifest.json has them: each one's base half a metre from the world's origin.
MANIFEST = {
    "bodies": {
        "left": {
            "arms": ["left_arm"],
            "cameras": ["cam_head", "cam_left_wrist"],
            "extra": ["instruction"],
            "base_pose": [-0.5, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            "allowed_actions": ["move_ee", "set_gripper", "stay"],
        },
        "right": {
            "arms": ["right_arm"],
            "cameras": ["cam_head", "cam_right_wrist"],
            "extra": ["instruction"],
            "base_pose": [0.5, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            "allowed_actions": ["move_ee", "set_gripper", "stay"],
        },
    }
}
INSTRUCTION = "put the cube in the bowl"
# Each camera's colour, RGB.
_COLOURS = {"cam_head": (200, 40, 40), "cam_left_wrist": (40, 200, 40), "cam_right_wrist": (40, 40, 200)}
# Where each arm's end effector starts, world frame.
_HOME = {
    "left_arm": [-0.5, 0.3, 0.2, 1.0, 0.0, 0.0, 0.0],
    "right_arm": [0.5, 0.3, 0.2, 1.0, 0.0, 0.0, 0.0],
}


class FakeDriver(RobotDriver):
    """The fake simulator; `manifest` replaces MANIFEST, for a test of one that does not match."""

    def __init__(self, manifest: dict[str, Any] | None = None) -> None:
        self._manifest = Manifest.from_json(manifest if manifest is not None else MANIFEST)
        # Set by the test to end the simulation.
        self.finished = threading.Event()
        # Each arm's end-effector pose (world frame) and gripper opening.
        self.poses = {arm: list(pose) for arm, pose in _HOME.items()}
        self.grippers = dict.fromkeys(ARMS, 1.0)
        self.steps = 0
        # The actions under way, by id: (arm, ticks left, what the arm is once it ends).
        self._running: dict[str, tuple[str, int, dict[str, Any]]] = {}
        # Every execute_action call, as the simulation made it: what the tests check the world frame against.
        self.executed: list[dict[str, dict[str, Any]]] = []
        self.closed = False

    # -- the robot ---------------------------------------------------------------------

    def arms(self) -> dict[str, str]:
        return dict(ARMS)

    def cameras(self) -> dict[str, str]:
        return dict(CAMERAS)

    def actions(self) -> dict[str, ActionSpec]:
        return dict(ACTIONS)

    def manifest(self) -> Manifest:
        return self._manifest

    def tick_seconds(self) -> float:
        return 0.04

    # -- one snapshot ------------------------------------------------------------------

    def get_joint_positions(self, arm: str) -> list[float]:
        return [*self.poses[arm][:3], self.grippers[arm], 0.0, 0.0]

    def get_ee_pose(self, arm: str) -> list[float]:
        return list(self.poses[arm])

    def get_gripper(self, arm: str) -> float:
        return self.grippers[arm]

    def get_images(self) -> dict[str, np.ndarray]:
        return {camera: np.full((HEIGHT, WIDTH, 3), colour, dtype=np.uint8) for camera, colour in _COLOURS.items()}

    def get_depths(self) -> dict[str, np.ndarray]:
        return {camera: np.full((HEIGHT, WIDTH), DEPTH, dtype=np.float32) for camera in CAMERAS}

    def get_intrinsics(self, camera: str) -> np.ndarray:
        return np.array([[20.0, 0.0, WIDTH / 2], [0.0, 20.0, HEIGHT / 2], [0.0, 0.0, 1.0]])

    def get_extrinsics(self, camera: str) -> np.ndarray:
        # Every camera sits one metre above the world's origin, looking straight down.
        return np.array([[1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, -1.0, 1.0], [0.0, 0.0, 0.0, 1.0]])

    def get_extra(self) -> dict[str, Any]:
        return {"instruction": INSTRUCTION}

    # -- the task's episode ------------------------------------------------------------

    def get_score(self) -> float:
        return 0.0

    def is_success(self) -> bool:
        return False

    def get_steps(self) -> int:
        return self.steps

    def get_step_limit(self) -> int | None:
        return None

    def get_end_reason(self) -> EndReason | None:
        return None

    # -- execution ---------------------------------------------------------------------

    def execute_action(self, actions: dict[str, dict[str, Any]]) -> dict[str, str]:
        self.executed.append(actions)
        self.steps += 1
        results: dict[str, str] = {}
        for arm, action in actions.items():
            if action["id"] not in self._running:
                planned = self._plan(arm, action)
                if isinstance(planned, str):
                    results[arm] = planned
                    continue
                self._running[action["id"]] = planned
            _, ticks, target = self._running[action["id"]]
            if ticks > 1:
                self._running[action["id"]] = (arm, ticks - 1, target)
                continue
            del self._running[action["id"]]
            self.poses[arm] = target.get("pose", self.poses[arm])
            self.grippers[arm] = target.get("gripper", self.grippers[arm])
            results[arm] = f"{action['action_type']} done"
        return results

    def _plan(self, arm: str, action: dict[str, Any]) -> tuple[str, int, dict[str, Any]] | str:
        """The action as (arm, ticks it lasts, the arm's pose and gripper once it ends), or the "Failed: ..." it ends
        with at once."""
        parameters = action["parameters"]
        target: dict[str, Any] = {}
        if "gripper" in parameters:
            gripper = parameters["gripper"]
            if not isinstance(gripper, int | float) or not 0 <= gripper <= 1:
                return f"Failed: gripper must be between 0 and 1, got {gripper!r}."
            target["gripper"] = float(gripper)
        if action["action_type"] == "move_ee":
            pose = parameters.get("pose")
            if not isinstance(pose, list) or len(pose) != 7:
                return f"Failed: pose must be [x, y, z, qw, qx, qy, qz], got {pose!r}."
            target["pose"] = [float(value) for value in pose]
            return arm, MOVE_TICKS, target
        if action["action_type"] == "set_gripper" and "gripper" not in target:
            return "Failed: set_gripper needs a gripper opening."
        return arm, 1, target

    # -- scenes ------------------------------------------------------------------------

    def save_scene(self, path: Path) -> None:
        path.write_text(json.dumps({"poses": self.poses, "grippers": self.grippers, "steps": self.steps}))

    def load_scene(self, path: Path) -> None:
        scene = json.loads(path.read_text())
        self.poses, self.grippers, self.steps = scene["poses"], scene["grippers"], scene["steps"]

    # -- lifecycle ---------------------------------------------------------------------

    def start(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True

    def is_finished(self) -> bool:
        return self.finished.is_set()
