"""`ScriptedProvider`: a model provider that answers from a script, in the main process, for tests.

It takes the place of the configured provider where the application takes one (`Application.create(provider=...)`,
`create_client(provider=...)`), so the main agent runs as it does for real, without any service. Each request
takes the next entry of the script: a `ModelResponse` (`reply` makes one), or a function of the request that
returns one, for an answer that depends on what came before (a run id a tool gave, say). Once the script is used up
it answers "done" with no tool calls, which ends a turn. Every request is kept in `requests`, in order.

`draw` is the step a main agent takes after `start_run`: drawing the run's graph file and committing it.

Nodes run in processes of their own and make their own provider from the workspace's config: they talk to
`chat_server.FakeChatServer` instead.
"""

from __future__ import annotations

import itertools
import json
import re
from collections.abc import AsyncIterator, Callable, Sequence
from typing import Any

from emerge.models.base import ModelProvider, events_of_response
from emerge.models.types import Message, ModelRequest, ModelResponse, StreamEvent, TextPart, ToolCall, Usage

# One entry of a script.
Answer = ModelResponse | Callable[[ModelRequest], ModelResponse]

_CALL_IDS = itertools.count(1)
# How start_run's answer begins.
_STARTED = re.compile(r"started run (?P<run_id>\w+)")


def reply(text: str = "", calls: Sequence[tuple[str, dict[str, Any]]] = ()) -> ModelResponse:
    """An assistant reply: `text`, then a call of each (tool name, arguments) in `calls`, in order."""
    message = Message(
        role="assistant",
        content=[TextPart(text=text)] if text else [],
        tool_calls=[ToolCall(id=f"call_{next(_CALL_IDS)}", name=name, arguments=arguments)
                    for name, arguments in calls],
    )
    return ModelResponse(
        message=message,
        usage=Usage(input_tokens=100, output_tokens=10, total_tokens=110),
        finish_reason="tool_calls" if calls else "stop",
    )


def draw(nodes: dict[str, Any]) -> Callable[[ModelRequest], ModelResponse]:
    """The answer after a `start_run` call: write `nodes` into the graph file of the run it started, then commit it."""

    def answer(request: ModelRequest) -> ModelResponse:
        started = next(message.text for message in reversed(request.messages) if message.role == "tool")
        match = _STARTED.match(started)
        assert match is not None, f"the last tool result is not start_run's: {started!r}"
        content = json.dumps({"format": "emerge.graph-spec/v1", "nodes": nodes})
        return reply(calls=[("write_file", {"path": f"runs/{match['run_id']}/graph.json", "content": content}),
                            ("commit_graph", {})])

    return answer


class ScriptedProvider(ModelProvider):
    """Answers each request with the next entry of `script`."""

    provider = "openai"
    api_mode = "chat_completions"

    def __init__(self, script: Sequence[Answer] = ()) -> None:
        self.script = list(script)
        self.requests: list[ModelRequest] = []

    def tool_results(self) -> list[str]:
        """Every tool result the model has been shown, in the order they came back."""
        seen = {message.tool_call_id: message.text
                for request in self.requests for message in request.messages if message.role == "tool"}
        return list(seen.values())

    def _answer(self, request: ModelRequest) -> ModelResponse:
        self.requests.append(request)
        if not self.script:
            return reply("done")
        answer = self.script.pop(0)
        return answer(request) if callable(answer) else answer

    async def _stream_once(self, request: ModelRequest) -> AsyncIterator[StreamEvent]:
        for event in events_of_response(self._answer(request)):
            yield event

    async def _generate_once(self, request: ModelRequest) -> ModelResponse:
        return self._answer(request)

    def _refuses_streaming(self, error: Exception) -> bool:
        return False

    async def probe_api_compatibility(self) -> None:
        pass
