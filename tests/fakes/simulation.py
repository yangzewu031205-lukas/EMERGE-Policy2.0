"""The fake simulator serving a conversation's robot folder, for as long as a test needs it, in one of two ways.

    simulating           on a thread of the test's process: the test can look into the driver (what it was asked
                         to execute, whether it closed). For tests without an event loop: the simulation takes
                         Ctrl+C back on start (`run_simulation`), which only the main thread may do once asyncio
                         has installed its own handler.
    simulation_process   as a process of its own, recorded and started as the TUI does (`record_launch`,
                         `SimulationProcess`) and stopped as Ctrl+C stops it. For tests of the application.

The two sides only ever share files, so either serves the nodes and the tools the same. Entering waits until the first
snapshots of this start are out (a simulation started again over the same folder publishes them at the tick after
the last one), so the bodies are there to read; leaving ends the simulation as a finished episode would, and
raises what stopped it, if anything did.
"""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from robot import Launch, SimulationProcess, read_launch, record_launch, run_simulation
from robot.base.protocol.fileio import read_json
from robot.base.protocol.paths import robot_dir, status_path
from robot.base.protocol.snapshots import next_tick

from tests.fakes.driver import FakeDriver

# Seconds the simulation gets to publish its first snapshots, and to close.
TIMEOUT = 10.0
# The repository's root, where the simulation process imports the fake driver from.
_ROOT = Path(__file__).resolve().parents[2]


@contextmanager
def simulating(session_dir: Path, driver: FakeDriver | None = None) -> Iterator[FakeDriver]:
    """`driver` (a new `FakeDriver` when None) serving the conversation in `session_dir`, until the block ends."""
    driver = driver if driver is not None else FakeDriver()
    errors: list[BaseException] = []

    def serve() -> None:
        try:
            run_simulation(driver, session_dir, poll_interval=0.005)
        except BaseException as e:  # handed to the test's thread, which raises it
            errors.append(e)

    first = next_tick(robot_dir(session_dir))
    status = status_path(robot_dir(session_dir))
    thread = threading.Thread(target=serve, name="fake-simulation", daemon=True)
    thread.start()
    deadline = time.monotonic() + TIMEOUT
    while ((read_json(status) or {}).get("tick", -1) < first) and thread.is_alive():
        if time.monotonic() > deadline:
            raise TimeoutError(f"the simulation published no snapshot within {TIMEOUT} s")
        time.sleep(0.01)
    try:
        if errors:
            raise errors[0]
        yield driver
    finally:
        driver.finished.set()
        thread.join(TIMEOUT)
    if errors:
        raise errors[0]


@contextmanager
def simulation_process(session_dir: Path) -> Iterator[SimulationProcess]:
    """A `FakeDriver` serving the conversation in `session_dir` from a process of its own, until the block ends."""
    record_launch(session_dir, Launch(f"{FakeDriver.__module__}:{FakeDriver.__name__}"))
    previous = os.environ.get("PYTHONPATH")
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [str(_ROOT), previous]))
    try:
        process = SimulationProcess(session_dir, read_launch(session_dir))
    finally:
        if previous is None:
            del os.environ["PYTHONPATH"]
        else:
            os.environ["PYTHONPATH"] = previous
    try:
        deadline = time.monotonic() + 60
        while process.status.phase == "starting":
            if time.monotonic() > deadline:
                raise TimeoutError("the simulation process published no snapshot within 60 s")
            time.sleep(0.05)
        if process.status.phase == "exited":
            raise RuntimeError(
                f"the simulation process exited with {process.status.exit_code}; see robot/simulation.log"
            )
        yield process
    finally:
        process.stop(TIMEOUT)
