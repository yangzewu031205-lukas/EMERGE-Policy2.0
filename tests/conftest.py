"""Fixtures the tests share: a workspace, the application on it with a scripted model, a fake model service for
node processes, and what the application's events were.

Everything a test makes goes under its own `tmp_path`.
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Sequence
from pathlib import Path

import pytest

from emerge.application import Application
from emerge.callbacks import CallbackHandler
from emerge.events import Event

from tests.fakes.chat_server import FakeChatServer, WireAnswer
from tests.fakes.model import Answer, ScriptedProvider
from tests.fakes.workspace import NO_MODEL_SERVICE, make_workspace

# The module of the test node types, which every test workspace registers.
NODES_MODULE = "tests.nodes"


class Events(CallbackHandler):
    """Every event the application emits, in order."""

    def __init__(self) -> None:
        self.events: list[Event] = []

    async def on_event(self, event: Event) -> None:
        self.events.append(event)

    def of(self, event_type: str) -> list[Event]:
        return [event for event in self.events if event.type == event_type]


@pytest.fixture
def events() -> Events:
    return Events()


@pytest.fixture
def chat_server(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[Callable[[dict[str, Sequence[WireAnswer]]], FakeChatServer]]:
    """Makes the fake model service node processes talk to; closed after the test.

    A proxy in the environment would take the requests to localhost too, so localhost is kept out of it, in this
    process and in the node processes it starts.
    """
    servers: list[FakeChatServer] = []
    for name in ("no_proxy", "NO_PROXY"):
        monkeypatch.setenv(name, ",".join(filter(None, [os.environ.get(name), "127.0.0.1", "localhost"])))

    def make(scripts: dict[str, Sequence[WireAnswer]]) -> FakeChatServer:
        servers.append(FakeChatServer(scripts))
        return servers[-1]

    yield make
    for server in servers:
        server.close()


@pytest.fixture
async def open_app(tmp_path: Path, events: Events) -> AsyncIterator[Callable[..., Awaitable[Application]]]:
    """Opens the application on a new test workspace, in a new conversation, its main agent answering from
    `script`; node processes reach the model at `base_url`. Closed after the test."""
    apps: list[Application] = []

    async def open_(script: Sequence[Answer] = (), base_url: str = NO_MODEL_SERVICE) -> Application:
        config = make_workspace(tmp_path / f"workspace{len(apps)}", base_url, nodes=[NODES_MODULE])
        app = await Application.create(
            config=config, provider=ScriptedProvider(script), new_session=True, check_model=False, handlers=(events,)
        )
        apps.append(app)
        return app

    yield open_
    for app in apps:
        await app.aclose()
