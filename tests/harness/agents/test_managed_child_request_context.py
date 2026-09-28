"""Managed children own their requests' prompt-cache context (design 4.5, D2).

An ``agent_tool`` child that does not fork runs through the AgentService in a
session of its own. Its run binds a request context for that child session on
the main lane: on an Anthropic-family route its requests carry cache markers,
and on a key route they carry the child session's own key, never the parent's.
The owner's snapshots end with each run. The real AgentScheduler runs against
the loopback capture server, for a synchronous child under a streamed and an
unstreamed parent, and for a background child.
"""

from __future__ import annotations

import json
import threading
from contextlib import contextmanager

import pytest

from koder_agent.agentic.prompt_cache import session_prompt_cache_key
from koder_agent.agentic.request_context import prompt_cache_state
from tests.fixtures.prefix_capture import (
    ROUTES,
    CaptureServer,
    Reply,
    SchedulerDriver,
    ToolCall,
    prepare_environment,
)

# LiteLLM's stream chunk check reads Pydantic's deprecated instance attributes
# (litellm_core_utils/model_response_utils.py; third-party, can't fix).
pytestmark = pytest.mark.filterwarnings(
    "ignore:Accessing the 'model_(computed_)?fields' attribute on the instance"
    ":DeprecationWarning:litellm"
)

CHILD_TASK = "Delegated check: confirm the gamma notes are unchanged."
RUNS = [
    pytest.param("stream", id="stream"),
    pytest.param("no-stream", id="no-stream"),
    pytest.param("background", id="background"),
]


def _spawn(background: bool) -> ToolCall:
    """A non-fork agent_tool call with every field, as a strict-schema model sends it."""
    return ToolCall(
        "agent_tool",
        {
            "description": "Delegated check",
            "prompt": CHILD_TASK,
            "subagent_type": None,
            "model": None,
            "run_in_background": background or None,
            "name": None,
            "team_name": None,
            "mode": None,
            "isolation": None,
            "context": None,
            "resume": None,
        },
    )


def _is_child(request) -> bool:
    """A child request: its task is a user message (the parent only sends it as a tool argument)."""
    entries = request.body.get("input" if request.wire == "responses" else "messages")
    for entry in entries if request.has_tools and isinstance(entries, list) else ():
        if isinstance(entry, dict) and entry.get("role") == "user":
            if CHILD_TASK in json.dumps(entry.get("content")):
                return True
    return False


class _Script:
    """The parent spawns one child, then answers; the child answers at once."""

    def __init__(self, background: bool):
        self._lock = threading.Lock()
        self._plan = [[_spawn(background)]]

    def __call__(self, request) -> Reply:
        if not request.has_tools:
            return Reply(text="Synthetic auxiliary answer")
        if _is_child(request):
            return Reply(text="Child final.")
        with self._lock:
            calls = self._plan.pop(0) if self._plan else None
        return Reply(tool_calls=tuple(calls)) if calls else Reply(text="Main final.")


@contextmanager
def _capture(script):
    try:
        server = CaptureServer(script)
    except OSError as exc:
        pytest.skip(f"cannot bind a loopback port: {exc}")
    with server:
        yield server


async def _run(tmp_path, monkeypatch, route, run: str):
    """Drive one parent turn that spawns a child; return the requests and child session ids."""
    from koder_agent.harness.agents import service as service_module

    child_sessions: list[str] = []
    execute = service_module._execute_agent_run

    async def recording_execute(**kwargs):
        child_sessions.append(kwargs["session_id"])
        return await execute(**kwargs)

    monkeypatch.setattr(service_module, "_execute_agent_run", recording_execute)
    background = run == "background"
    with _capture(_Script(background)) as server:
        prepare_environment(monkeypatch, tmp_path, route, server)
        workspace = tmp_path / "workspace"
        driver = SchedulerDriver(
            server, workspace, f"managed-child-{route.name}-{run}", streaming=run != "no-stream"
        )
        try:
            await driver.turn("Delegate a check.")
            if background:
                service = driver._state.scheduler.get_agent_service()
                [record] = service.list_records()
                assert (await service.wait(record.id)).state == "completed"
        finally:
            await driver.close()
        driver.skip_if_date_changed()
    assert server.errors == []
    children = [r for r in server.requests if _is_child(r)]
    main = [r for r in server.requests if r.has_tools and r not in children]
    return main, children, child_sessions


def _marked(body) -> list[str]:
    """Texts of the Anthropic system and message blocks that carry a cache marker."""
    blocks = list(body.get("system") or ()) if isinstance(body.get("system"), list) else []
    for message in body.get("messages") or ():
        if isinstance(message.get("content"), list):
            blocks += message["content"]
    return [
        block.get("text", "")
        for block in blocks
        if isinstance(block, dict) and "cache_control" in block
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("run", RUNS)
async def test_non_fork_child_on_an_anthropic_route_gets_cache_markers(tmp_path, monkeypatch, run):
    main, (child,), (child_session,) = await _run(tmp_path, monkeypatch, ROUTES["anthropic"], run)
    assert main and all(_marked(request.body) for request in main)
    marked = _marked(child.body)
    # The child's own tail, its task, is where its first request writes the cache.
    assert any(CHILD_TASK in text for text in marked)
    # The owner's snapshot and baselines ended with the child's run.
    assert prompt_cache_state().snapshots.latest(child_session, "main") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("run", RUNS)
@pytest.mark.parametrize("route", ["responses", "chat"])
async def test_non_fork_child_on_a_key_route_sends_its_own_session_key(
    tmp_path, monkeypatch, route, run
):
    main, (child,), (child_session,) = await _run(tmp_path, monkeypatch, ROUTES[route], run)
    parent_key = main[0].body["prompt_cache_key"]
    assert child.body["prompt_cache_key"] == session_prompt_cache_key(child_session)
    assert child.body["prompt_cache_key"] != parent_key
    assert prompt_cache_state().snapshots.latest(child_session, "main") is None
