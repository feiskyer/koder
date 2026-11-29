"""Owned agent worktrees retain the parent's model-hook authorization."""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path

import aiohttp
import pytest
from agents import Agent

from koder_agent.agentic.agent import RetryingLitellmModel
from koder_agent.auth.base import OAuthTokens
from koder_agent.harness.agents.service import AgentService
from koder_agent.harness.hooks import runtime as hooks
from koder_agent.harness.sandbox import provider_auth
from koder_agent.harness.sandbox.control import current_workspace_owner, workspace_authority_scope
from koder_agent.harness.worktree.service import WorktreeService
from tests.auth.test_oauth_vault import setup as setup
from tests.auth.test_oauth_vault_refresh import MODELS
from tests.auth.test_oauth_vault_refresh import sdk_logging as sdk_logging
from tests.auth.test_oauth_vault_refresh import sdk_state as sdk_state
from tests.auth.test_oauth_vault_refresh import server as server
from tests.auth.test_oauth_vault_refresh import unexpected_native_calls as unexpected_native_calls
from tests.harness.agents.test_worktree_lifecycle import _definition
from tests.harness.agents.test_worktree_lifecycle import isolated_repo as isolated_repo
from tests.harness.hooks.test_workspace_oauth import offline_model_budget as offline_model_budget
from tests.harness.sandbox.test_provider_auth import binding as binding


@pytest.mark.asyncio
@pytest.mark.parametrize("server", [True], indirect=True)
@pytest.mark.parametrize("run_mode", ["sync", "background", "setup-failed"])
async def test_nested_agent_worktree_hooks_refresh_and_close_on_parent_loop(
    binding, server, isolated_repo, tmp_path, monkeypatch, sdk_state, run_mode
):
    monkeypatch.setattr(provider_auth, "provider_origins", lambda _: (server.base,))
    await binding.helper.bind("claude")
    old = binding.helper._consumer._bindings["claude"].tokens.access_token
    monkeypatch.setattr(OAuthTokens, "is_expired", lambda self, *args: self.access_token == old)
    session = aiohttp.ClientSession

    def bounded_session(**kwargs):
        # A synchronous dispatch blocks the issuer's loop; keep that failure bounded.
        kwargs["timeout"] = aiohttp.ClientTimeout(total=1)
        return session(**kwargs)

    monkeypatch.setattr(aiohttp, "ClientSession", bounded_session)
    loops, worktrees = [], []

    async def hook_agent(tools, *, name, model_override=None, **_kwargs):
        assert current_workspace_owner() is binding.sandbox
        loops.append(asyncio.get_running_loop())
        return Agent(name=name, model=RetryingLitellmModel(model=model_override), tools=tools)

    async def execute(*, cwd, **kwargs):
        worktrees.append(Path(cwd))
        assert (Path(cwd) / "README.md").read_text() == "original\n"
        return "worktree complete"

    monkeypatch.setattr("koder_agent.agentic.agent.create_dev_agent", hook_agent)
    monkeypatch.setattr("koder_agent.harness.agents.service._execute_agent_run", execute)
    declarations = {
        event: [{"hooks": [{"type": "prompt", "prompt": "Allow", "model": MODELS["claude"]}]}]
        for event in ("WorktreeCreate", "WorktreeRemove")
    }
    service = AgentService.for_test(tmp_path / "agents")
    try:
        with (
            workspace_authority_scope(binding.sandbox),
            hooks.active_skill_hooks("worktree-fixture", declarations, isolated_repo),
        ):
            if run_mode == "sync":
                result = await service.run_sync(
                    agent_definition=_definition(),
                    prompt="Inspect the owned checkout",
                    cwd=isolated_repo,
                )
                assert result == "worktree complete"
            else:

                def fail_setup(_record):
                    raise RuntimeError("fixture setup failed")

                arguments = dict(
                    agent_definition=_definition(),
                    prompt="Inspect the owned checkout",
                    description="Owned worktree",
                    cwd=isolated_repo,
                )
                if run_mode == "setup-failed":
                    with pytest.raises(RuntimeError, match="fixture setup failed"):
                        await service.launch_background(
                            **arguments, team_context_builder=fail_setup
                        )
                    (record,) = service._agents.values()
                    assert record.state == "failed" and record.worktree_path is None
                else:
                    record = await service.launch_background(**arguments)
                    await service.wait(record.id)
                    assert service.get(record.id).worktree_path is None
                    await service.resume_background(
                        agent_id=record.id,
                        agent_definition=_definition(),
                        prompt="Resume",
                        cwd=isolated_repo,
                    )
                    await service.wait(record.id)
                    assert service.get(record.id).worktree_path is None
        count = 4 if run_mode == "background" else 2
        assert loops == [asyncio.get_running_loop()] * count
        assert [item["path"] for item in server.requests] == [
            "/token/claude",
            *["/model/claude/messages"] * count,
        ]
        assert len(worktrees) == {"sync": 1, "background": 2, "setup-failed": 0}[run_mode]
        assert all(not path.exists() for path in worktrees)
        assert (isolated_repo / "README.md").read_text() == "original\n"
    finally:
        await service.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("dirty", [False, True])
async def test_cancelled_creation_joins_git_and_preserves_modified_work(
    binding, isolated_repo, tmp_path, monkeypatch, dirty
):
    service = WorktreeService(tmp_path / "worktrees", repo_root=isolated_repo)
    create = service._create
    entered, release = threading.Event(), threading.Event()
    created = []

    def held_create(branch):
        result = create(branch)
        created.append(result)
        if dirty:
            (result.path / "README.md").write_text("preserve this work\n")
        entered.set()
        assert release.wait(5)
        return result

    monkeypatch.setattr(service, "_create", held_create)
    with workspace_authority_scope(binding.sandbox):
        task = asyncio.create_task(service.create_async("owned-cancel"))
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done()  # The physical create still owns its result.
            release.set()
            with pytest.raises(asyncio.CancelledError) as caught:
                await asyncio.wait_for(task, 5)
        finally:
            release.set()
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)
    (result,) = created
    if dirty:
        assert (result.path / "README.md").read_text() == "preserve this work\n"
        assert any(str(result.path) in note for note in caught.value.__notes__)
    else:
        assert not result.path.exists()
        assert service._git(isolated_repo, "branch", "--list", "owned-cancel") == ""


@pytest.mark.asyncio
async def test_aborted_setup_settles_record_before_releasing_its_claim(
    binding, isolated_repo, tmp_path, monkeypatch
):
    service = AgentService.for_test(tmp_path / "agents")
    cleanup = service._cleanup_clean_worktree_async
    entered, release = asyncio.Event(), asyncio.Event()

    async def held_cleanup(record):
        entered.set()
        await release.wait()
        return await cleanup(record)

    def failed_setup(record):
        raise RuntimeError("fixture setup failed")

    monkeypatch.setattr(service, "_cleanup_clean_worktree_async", held_cleanup)
    with workspace_authority_scope(binding.sandbox):
        task = asyncio.create_task(
            service.launch_background(
                agent_definition=_definition(),
                prompt="Owned work",
                description="Owned work",
                cwd=isolated_repo,
                team_context_builder=failed_setup,
            )
        )
        try:
            await asyncio.wait_for(entered.wait(), 5)
            for _ in range(2):
                task.cancel()
                await asyncio.sleep(0)
                assert not task.done()
            (record,) = service._agents.values()
            assert record.id in service._run_claims
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await task
            settled = service.get(record.id)
            assert settled.state == "failed" and settled.worktree_path is None
            assert record.id not in service._run_claims
        finally:
            release.set()
            await asyncio.gather(task, return_exceptions=True)
            await service.aclose()


@pytest.mark.asyncio
async def test_cancelled_background_cleanup_records_confirmed_worktree_removal(
    binding, isolated_repo, tmp_path, monkeypatch
):
    service = AgentService.for_test(tmp_path / "agents")
    cleanup = service._cleanup_clean_worktree_async
    entered, release = asyncio.Event(), asyncio.Event()

    async def execute(**kwargs):
        return "completed work"

    async def held_cleanup(record):
        entered.set()
        await release.wait()
        return await cleanup(record)

    monkeypatch.setattr("koder_agent.harness.agents.service._execute_agent_run", execute)
    monkeypatch.setattr(service, "_cleanup_clean_worktree_async", held_cleanup)
    with workspace_authority_scope(binding.sandbox):
        record = await service.launch_background(
            agent_definition=_definition(),
            prompt="Owned work",
            description="Owned work",
            cwd=isolated_repo,
        )
        task = service._tasks[record.id]
        try:
            await asyncio.wait_for(entered.wait(), 5)
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done()
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await task
            current = service.get(record.id)
            assert current.state == "cancelled" and current.worktree_path is None
            assert not Path(record.worktree_path).exists()
        finally:
            release.set()
            await asyncio.gather(task, return_exceptions=True)
            await service.aclose()
