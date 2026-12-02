"""Waiting in tests for what another thread or process brings about: a snapshot, an action's end, a node's state.

`until` and `eventually` look again every `interval` seconds and raise TimeoutError, naming what was waited for,
once `timeout` has gone.
"""

from __future__ import annotations

import asyncio
import inspect
import time
from collections.abc import Awaitable, Callable
from typing import TypeVar

from emerge.runtime.service import NodeView, RuntimeService

T = TypeVar("T")

# The states a node does not leave.
_ENDED = frozenset({"finished", "failed", "stopped", "skipped"})


def until(check: Callable[[], T], what: str, timeout: float = 10.0, interval: float = 0.01) -> T:
    """The first truthy value `check` returns."""
    deadline = time.monotonic() + timeout
    while not (value := check()):
        if time.monotonic() > deadline:
            raise TimeoutError(f"{what}: not within {timeout} s")
        time.sleep(interval)
    return value


async def eventually(
    check: Callable[[], T | Awaitable[T]], what: str, timeout: float = 30.0, interval: float = 0.05
) -> T:
    """The first truthy value `check` gives, awaited when it is awaitable, waiting without holding up the event loop."""
    deadline = time.monotonic() + timeout
    while not (value := await _value(check())):
        if time.monotonic() > deadline:
            raise TimeoutError(f"{what}: not within {timeout} s")
        await asyncio.sleep(interval)
    return value


async def nodes_ended(
    runtime: RuntimeService, run_id: str, node_ids: set[str], timeout: float = 60.0
) -> dict[str, NodeView]:
    """Every node of the run, by id, once all of `node_ids` have ended."""

    async def check() -> dict[str, NodeView] | None:
        nodes = {node.node_id: node for node in (await runtime.status(run_id)).nodes}
        return nodes if all(nodes[node_id].state in _ENDED for node_id in node_ids) else None

    return await eventually(check, f"nodes {sorted(node_ids)} of run {run_id} to end", timeout)


async def _value(value: T | Awaitable[T]) -> T:
    return await value if inspect.isawaitable(value) else value
