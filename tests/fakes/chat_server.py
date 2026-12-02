"""`FakeChatServer`: an OpenAI Chat Completions endpoint on localhost that answers from scripts, for tests.

A node's agent runs in the node's own process and makes its client from the workspace's config, so a provider
handed to the main process never reaches it. Pointing the config at this server (`base_url`, api_mode
"chat_completions") gives every node a model that answers as the test wrote, streamed as the real service
streams, through the real provider and SDK. It streams only: the provider asks without streaming only after a
service refused to stream.

Several agents may talk to it at once, so it keeps one script per agent, chosen by a marker the agent's first user
message holds (a robot agent's task, say):

    server = FakeChatServer({"[agent:a]": [reply(calls=[("finish", {...})]), reply("done")]})

An entry is a `ModelResponse` (`model.reply` makes one) or a function of the request's JSON body that returns one;
such a function may take its time, standing for a model call still under way. A request no script's marker matches,
or one that comes after its script is used up, answers "done" with no tool calls. Every request body is kept in
`requests`, by marker.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Mapping, Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from emerge.models.types import ModelResponse, TextPart

from tests.fakes.model import reply

# One entry of a script.
WireAnswer = ModelResponse | Callable[[dict[str, Any]], ModelResponse]


class FakeChatServer:
    """The server, serving on a thread of its own from construction until `close()`."""

    def __init__(self, scripts: Mapping[str, Sequence[WireAnswer]]) -> None:
        self.scripts = {marker: list(script) for marker, script in scripts.items()}
        self.requests: dict[str | None, list[dict[str, Any]]] = {}
        self._lock = threading.Lock()
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _handler(self))
        self._server.daemon_threads = True
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    @property
    def base_url(self) -> str:
        """What the workspace's config takes as the provider's base_url."""
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}/v1"

    def close(self) -> None:
        """Stop serving."""
        self._server.shutdown()
        self._server.server_close()
        self._thread.join()

    def answer(self, body: dict[str, Any]) -> ModelResponse:
        """The next answer of the script whose marker `body` holds."""
        first = next((message for message in body["messages"] if message["role"] == "user"), None)
        text = json.dumps(first["content"]) if first is not None else ""
        marker = next((marker for marker in self.scripts if marker in text), None)
        with self._lock:
            self.requests.setdefault(marker, []).append(body)
            script = self.scripts.get(marker, [])
            entry = script.pop(0) if script else reply("done")
        return entry(body) if callable(entry) else entry


def _handler(server: FakeChatServer) -> type[BaseHTTPRequestHandler]:
    """The request handler class of `server`: http.server takes a class, made here around the one server."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            chunks = _chunks(server.answer(body), body["model"])
            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for chunk in chunks:
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")
            except (BrokenPipeError, ConnectionResetError):
                # The node stopped while its answer was being made: nobody is reading any more.
                pass

        def log_message(self, format: str, *args: Any) -> None:
            pass

    return Handler


def _chunks(response: ModelResponse, model: str) -> list[dict[str, Any]]:
    """`response` as the chunks of a streamed chat completion: the text, each tool call, the finish, the usage."""
    message = response.message
    deltas: list[dict[str, Any]] = [{"role": "assistant", "content": ""}]
    text = "".join(part.text for part in message.content if isinstance(part, TextPart))
    if text:
        deltas.append({"content": text})
    for index, call in enumerate(message.tool_calls):
        deltas.append({"tool_calls": [{
            "index": index,
            "id": call.id,
            "type": "function",
            "function": {"name": call.name, "arguments": json.dumps(call.arguments)},
        }]})
    finish = "tool_calls" if message.tool_calls else "stop"
    chunks = [_chunk(model, [{"index": 0, "delta": delta, "finish_reason": None}]) for delta in deltas]
    chunks.append(_chunk(model, [{"index": 0, "delta": {}, "finish_reason": finish}]))
    usage = response.usage
    tokens = {"prompt_tokens": usage.input_tokens, "completion_tokens": usage.output_tokens,
              "total_tokens": usage.total_tokens}
    chunks.append(_chunk(model, [], usage=tokens))
    return chunks


def _chunk(model: str, choices: list[dict[str, Any]], **fields: Any) -> dict[str, Any]:
    return {"id": "chatcmpl-fake", "object": "chat.completion.chunk", "created": 0, "model": model,
            "choices": choices, **fields}
