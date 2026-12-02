"""`make_workspace`: a workspace for tests, from the template, its config pointing at a fake model.

The model is OpenAI Chat Completions at `base_url`, `FakeChatServer`'s for a test whose nodes call a model; the
main agent's provider is replaced in the main process anyway (`ScriptedProvider`). Permissions are "full", so no
call waits for a user nobody plays, and the stop timeout is short, so a node that does not stop is killed soon.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from emerge.config import WorkspaceConfig, init_workspace, load_config

# A model service nothing answers at: a node that calls a model fails at once.
NO_MODEL_SERVICE = "http://127.0.0.1:9/v1"


def make_workspace(
    workspace: Path, base_url: str = NO_MODEL_SERVICE, nodes: Sequence[str] = ()
) -> WorkspaceConfig:
    """A new workspace at `workspace` and its config; `nodes` are the modules of node types it registers."""
    init_workspace(workspace)
    config = {
        "providers": {"openai": {"base_url": base_url, "api_key": "test-key", "timeout": 30000}},
        "model": {
            "provider": "openai",
            "api_mode": "chat_completions",
            "name": "fake-model",
            "limit": {"context": 200000, "output": 8192},
            "options": {"max_output_tokens": 4096, "reasoning_effort": ""},
        },
        "agent": {"max_context_tokens": 100000, "permission_mode": "full", "max_retries": 0},
        "runtime": {"stop_timeout": 5},
        "nodes": list(nodes),
    }
    (workspace / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    return load_config(workspace)
