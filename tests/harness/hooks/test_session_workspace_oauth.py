"""Live session events retain the selected workspace's model authority."""

from __future__ import annotations

import asyncio
import inspect
import json
import os
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
from agents import Agent

from koder_agent.agentic.agent import RetryingLitellmModel
from koder_agent.harness import session_flow
from koder_agent.harness.hooks import runtime as hooks
from koder_agent.harness.sandbox import provider_auth
from koder_agent.harness.sandbox.control import current_workspace_owner
from tests.auth.test_oauth_vault import setup as setup
from tests.auth.test_oauth_vault_refresh import MODELS
from tests.auth.test_oauth_vault_refresh import sdk_logging as sdk_logging
from tests.auth.test_oauth_vault_refresh import sdk_state as sdk_state
from tests.auth.test_oauth_vault_refresh import server as server
from tests.auth.test_oauth_vault_refresh import unexpected_native_calls as unexpected_native_calls
from tests.harness.hooks.test_workspace_oauth import offline_model_budget as offline_model_budget
from tests.harness.sandbox.test_provider_auth import binding as binding
from tests.harness.test_session_flow_stdin import (
    _FakeInteractivePrompt,
    _FakeScheduler,
    _FakeTerminalHost,
    _patch_session_flow,
)


@pytest.mark.asyncio
@pytest.mark.parametrize("server", [True], indirect=True)
@pytest.mark.parametrize("mode", ["print", "interactive"])
async def test_live_session_events_use_active_workspace_oauth(
    binding, server, sdk_state, monkeypatch, tmp_path, mode
):
    _patch_session_flow(monkeypatch, "", stdin_is_tty=mode == "interactive")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(provider_auth, "provider_origins", lambda _: (server.base,))
    await binding.helper.bind("claude")
    access = binding.helper._consumer._bindings["claude"].tokens.access_token
    observed = []
    turns = []

    class Scheduler(_FakeScheduler):
        def __init__(self, *args, **kwargs):
            parameters = inspect.signature(_FakeScheduler).parameters
            super().__init__(
                *args, **{key: value for key, value in kwargs.items() if key in parameters}
            )
            self.sandbox = None
            self.composition = SimpleNamespace(active_node=SimpleNamespace(sandbox=binding.sandbox))

        async def handle(self, *args, **kwargs):
            turns.append(args[0])
            raise RuntimeError("synthetic main turn failure")

    class Prompt(_FakeInteractivePrompt):
        delivered = False

        async def get_input(self):
            if self.delivered:
                raise EOFError
            self.delivered = True
            return "owned input"

        def mark_response_start(self):
            pass

    async def create_agent(tools, *, name, model_override=None, **_kwargs):
        observed.append((current_workspace_owner(), asyncio.get_running_loop()))
        return Agent(
            name=name,
            model=RetryingLitellmModel(model=model_override, context_window=200_000),
            tools=tools,
        )

    monkeypatch.setattr("koder_agent.core.scheduler.AgentScheduler", Scheduler)
    monkeypatch.setattr("koder_agent.core.interactive.InteractivePrompt", Prompt)

    @asynccontextmanager
    async def capture_stream(_host, _queue):
        yield SimpleNamespace()

    monkeypatch.setattr(_FakeTerminalHost, "capture_stream", capture_stream, raising=False)
    monkeypatch.setattr("koder_agent.agentic.agent.create_dev_agent", create_agent)
    monkeypatch.setattr(hooks, "_watched_paths", {})
    watched = tmp_path / "watched.txt"
    watched.write_text("before")
    hooks.update_watch_paths([str(watched)])
    previous = watched.stat()
    watched.write_text("after")
    os.utime(watched, ns=(previous.st_atime_ns, previous.st_mtime_ns + 1_000_000_000))
    events = ["FileChanged", "UserPromptSubmit", "StopFailure"]
    declarations = {
        event: [{"hooks": [{"type": "prompt", "prompt": event, "model": MODELS["claude"]}]}]
        for event in events
    }
    with hooks.active_skill_hooks("session-fixture", declarations, tmp_path):
        if mode == "print":
            with pytest.raises(RuntimeError, match="synthetic main turn failure"):
                await session_flow.run_harness_session_flow(
                    first_arg=None, argv=["--print", "owned input"]
                )
        else:
            assert await session_flow.run_harness_session_flow(first_arg=None, argv=[]) == 0
    assert turns == ["owned input"]
    assert len(server.requests) == len(events)
    for event, request in zip(events, server.requests, strict=True):
        assert request["path"] == "/model/claude/messages"
        assert request["auth"] == f"Bearer {access}"
        assert event in json.dumps(request["body"])
    assert observed == [(binding.sandbox, asyncio.get_running_loop())] * len(events)
    assert await hooks.poll_file_change_hooks_async(tmp_path) == 0
    assert not binding.source._get_token_path("claude").exists()


@pytest.mark.asyncio
async def test_interleaved_file_polls_do_not_repeat_a_recorded_change(tmp_path, monkeypatch):
    paths = [tmp_path / name for name in ("first.txt", "second.txt")]
    monkeypatch.setattr(hooks, "_watched_paths", {})
    for path in paths:
        path.write_text("before")
    hooks.update_watch_paths([str(path) for path in paths])
    for path in paths:
        previous = path.stat()
        path.write_text("after")
        os.utime(path, ns=(previous.st_atime_ns, previous.st_mtime_ns + 1_000_000_000))
    started, release = asyncio.Event(), asyncio.Event()
    calls = []

    async def dispatch(**arguments):
        calls.append(arguments["match_value"])
        if arguments["match_value"] == "first.txt":
            started.set()
            await release.wait()
        return hooks.HookDispatchResult(matched_hooks=1)

    monkeypatch.setattr(hooks, "dispatch_command_hooks_async", dispatch)
    first = asyncio.create_task(hooks.poll_file_change_hooks_async(tmp_path))
    try:
        await asyncio.wait_for(started.wait(), 2)
        assert await hooks.poll_file_change_hooks_async(tmp_path) == 1
        release.set()
        assert await asyncio.wait_for(first, 2) == 1
    finally:
        release.set()
        await asyncio.gather(first, return_exceptions=True)
    assert calls == ["first.txt", "second.txt"]
