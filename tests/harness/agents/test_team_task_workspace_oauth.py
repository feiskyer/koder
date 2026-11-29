"""Team task hooks retain their workspace loop and transactional task state."""

from __future__ import annotations

import asyncio
import json

import pytest
from agents import Agent

from koder_agent.agentic.agent import RetryingLitellmModel
from koder_agent.auth.base import OAuthTokens
from koder_agent.harness.agents.teams.task_service import TeamTaskService
from koder_agent.harness.hooks import runtime as hooks
from koder_agent.harness.sandbox import provider_auth
from koder_agent.harness.sandbox.control import current_workspace_owner, workspace_authority_scope
from tests.harness.hooks.test_workspace_oauth import MODELS, tokens
from tests.harness.hooks.test_workspace_oauth import binding as binding
from tests.harness.hooks.test_workspace_oauth import offline_model_budget as offline_model_budget
from tests.harness.hooks.test_workspace_oauth import sdk_logging as sdk_logging
from tests.harness.hooks.test_workspace_oauth import sdk_state as sdk_state
from tests.harness.hooks.test_workspace_oauth import server as server
from tests.harness.hooks.test_workspace_oauth import setup as setup
from tests.harness.hooks.test_workspace_oauth import (
    unexpected_native_calls as unexpected_native_calls,
)


@pytest.mark.asyncio
@pytest.mark.parametrize("server", [True], indirect=True)
async def test_task_creation_and_completion_use_workspace_oauth(
    binding, server, sdk_state, monkeypatch, tmp_path
):
    monkeypatch.setattr(provider_auth, "provider_origins", lambda _: (server.base,))
    await binding.helper.bind("claude")
    old = binding.helper._consumer._bindings["claude"].tokens.access_token
    monkeypatch.setattr(OAuthTokens, "is_expired", lambda self, *args: self.access_token == old)
    observed = []

    async def create_agent(tools, *, name, model_override=None, **_kwargs):
        observed.append((current_workspace_owner(), asyncio.get_running_loop()))
        return Agent(
            name=name,
            model=RetryingLitellmModel(model=model_override, context_window=200_000),
            tools=tools,
        )

    monkeypatch.setattr("koder_agent.agentic.agent.create_dev_agent", create_agent)
    declarations = {
        event: [{"hooks": [{"type": "prompt", "prompt": event, "model": MODELS["claude"]}]}]
        for event in ("TaskCreated", "TaskCompleted")
    }
    tasks = TeamTaskService.for_test("owned", root=tmp_path / "tasks", cwd=tmp_path)
    with (
        workspace_authority_scope(binding.sandbox),
        hooks.active_skill_hooks("task-fixture", declarations, tmp_path),
    ):
        task = await asyncio.wait_for(tasks.create_task_async("owned task"), 10)
        claimed = tasks.claim_task(task.id, "worker").task
        await tasks.update_task_async(task.id, description="edited while claimed")
        finished = await asyncio.wait_for(
            tasks.finish_claim_async(task.id, "worker", claimed.claim_id, "completed"), 10
        )
        # A repeated administrative completion edits the record without replaying its hook.
        final = await tasks.update_status_async(task.id, "completed")
    assert finished.status == final.status == "completed"
    assert final.description == "edited while claimed"
    assert final.claim_id is None
    assert tasks.get_task(task.id) == final
    assert [item["path"] for item in server.requests] == [
        "/token/claude",
        "/model/claude/messages",
        "/model/claude/messages",
    ]
    for event, request in zip(("TaskCreated", "TaskCompleted"), server.requests[1:], strict=True):
        assert event in json.dumps(request["body"])
        assert request["auth"] == f"Bearer {tokens('claude', fresh=True).access_token}"
    assert observed == [(binding.sandbox, asyncio.get_running_loop())] * 2
    assert not binding.source._get_token_path("claude").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("blocked", [False, True])
async def test_async_completion_cannot_overwrite_a_newer_attempt(
    binding, tmp_path, monkeypatch, blocked
):
    tasks = TeamTaskService.for_test("owned", root=tmp_path / "tasks", cwd=tmp_path)
    other = TeamTaskService.for_test("owned", root=tmp_path / "tasks", cwd=tmp_path)
    task = tasks.create_task("work")
    claimed = tasks.claim_task(task.id, "worker").task
    entered, release = asyncio.Event(), asyncio.Event()
    calls = []

    async def hook(**arguments):
        calls.append(arguments["event_name"])
        entered.set()
        await release.wait()
        return hooks.HookDispatchResult(matched_hooks=1, blocked=blocked, block_reason="refused")

    monkeypatch.setattr(
        "koder_agent.harness.agents.teams.task_service.dispatch_project_hook_event_async", hook
    )
    with workspace_authority_scope(binding.sandbox):
        completion = asyncio.create_task(
            tasks.finish_claim_async(task.id, "worker", claimed.claim_id, "completed")
        )
        try:
            await asyncio.wait_for(entered.wait(), 2)
            # A second service/thread must acquire the storage lock while the hook awaits.
            replacement = await asyncio.wait_for(
                asyncio.to_thread(other.update_task, task.id, status="pending", owner="new"), 2
            )
            release.set()
            with pytest.raises(RuntimeError, match="refused" if blocked else "Task changed"):
                await asyncio.wait_for(completion, 2)
            with pytest.raises(RuntimeError, match="Task claim is no longer current"):
                await tasks.finish_claim_async(task.id, "worker", claimed.claim_id, "completed")
        finally:
            release.set()
            await asyncio.gather(completion, return_exceptions=True)
    assert tasks.get_task(task.id) == replacement
    assert calls == ["TaskCompleted"]
