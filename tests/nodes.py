"""Node types for tests: small, quick and predictable, one per thing a node can do.

The workspace of a test registers them as a configured node module (`"nodes": ["tests.nodes"]`), and node
processes import them from here by module, as they would any configured type. They are not decorated: the
application registers the node classes of a module it imports (application.py `_register_imported`).

    test_step      ends at once with the outcome its params name
    test_producer  publishes its `value` on output `value`, then ends
    test_consumer  waits for a message on input `value`, then ends saying what it got
    test_waiter    keeps running until it is stopped
    test_crash     raises
    test_mover     moves the left body's arm to `pose` through the robot client, then ends with where it is
"""

from __future__ import annotations

import asyncio

from pydantic import BaseModel, ConfigDict
from robot import RobotClient

from emerge.graph.node import Node, NodeContext, Outcome
from emerge.graph.ports import Port


class _Params(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Step(Node):
    name = "test_step"
    description = "Ends at once with the outcome its params name."
    outcomes = ("done", "failed")

    class Params(_Params):
        outcome: str = "done"
        reason: str = ""

    async def run(self, ctx: NodeContext) -> Outcome:
        assert isinstance(self.params, Step.Params)
        return Outcome(self.params.outcome, self.params.reason)


class Producer(Node):
    name = "test_producer"
    description = "Publishes its value on output `value`, then ends."
    outputs = (Port(name="value", type_tag="number"),)
    outcomes = ("done",)

    class Params(_Params):
        value: int = 0

    async def run(self, ctx: NodeContext) -> Outcome:
        assert isinstance(self.params, Producer.Params)
        await ctx.publish_output_message("value", data={"value": self.params.value})
        return Outcome("done")


class Consumer(Node):
    name = "test_consumer"
    description = "Waits for a message on input `value`, then ends saying what it got."
    inputs = (Port(name="value", type_tag="number"),)
    outcomes = ("done",)

    async def run(self, ctx: NodeContext) -> Outcome:
        message = await ctx.wait_for_input_message("value", timeout=30)
        return Outcome("done", f"got {message.data['value']}")


class Waiter(Node):
    name = "test_waiter"
    description = "Keeps running until it is stopped."
    outcomes = ("done",)

    async def run(self, ctx: NodeContext) -> Outcome:
        while await ctx.wait_for_run_permission():
            await asyncio.sleep(0.05)
        return Outcome("done", "asked to stop")


class Crash(Node):
    name = "test_crash"
    description = "Raises."
    outcomes = ("done",)

    async def run(self, ctx: NodeContext) -> Outcome:
        raise RuntimeError("the test node crashed")


class Mover(Node):
    name = "test_mover"
    description = "Moves the left body's arm to `pose`, then ends with where the arm is."
    acts_on_environment = True
    outcomes = ("done", "failed")

    class Params(_Params):
        pose: list[float]

    async def run(self, ctx: NodeContext) -> Outcome:
        assert isinstance(self.params, Mover.Params)
        robot = RobotClient(ctx.session_dir, "left", run=ctx.run_id, node=ctx.node_id)
        robot.hold("left_arm")
        robot.send_action({"left_arm": {"action_type": "move_ee", "parameters": {"pose": self.params.pose}}})
        while (action := robot.read_action("left_arm"))["status"] in {"pending", "running"}:
            await asyncio.sleep(0.02)
        robot.release("left_arm")
        if action["status"] == "failed":
            return Outcome("failed", action["result"])
        return Outcome("done", str(robot.read_state()["arms"]["left_arm"]["ee_pose"]))


NODES: tuple[type[Node], ...] = (Step, Producer, Consumer, Waiter, Crash, Mover)
