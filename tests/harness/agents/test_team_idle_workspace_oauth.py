"""Team lifecycle hooks retain workspace OAuth and commit after awaited approval."""

import asyncio
from types import SimpleNamespace

import pytest
from agents import Agent

from koder_agent.agentic.agent import RetryingLitellmModel
from koder_agent.auth import oauth_session
from koder_agent.auth.base import OAuthTokens
from koder_agent.auth.oauth_vault import ProviderOAuthVault
from koder_agent.harness.agents.definitions import AgentDefinition
from koder_agent.harness.agents.service import AgentService
from koder_agent.harness.agents.teams.in_process import InProcessTeammateRunner
from koder_agent.harness.agents.teams.service import TeamService
from koder_agent.harness.hooks import runtime as hooks
from koder_agent.harness.sandbox import provider_auth
from koder_agent.harness.sandbox.control import (
    WorkspaceIdentity,
    current_workspace_owner,
    workspace_authority_scope,
)
from tests.auth.test_oauth_vault import setup as setup
from tests.auth.test_oauth_vault_refresh import MODELS, tokens
from tests.auth.test_oauth_vault_refresh import sdk_logging as sdk_logging
from tests.auth.test_oauth_vault_refresh import sdk_state as sdk_state
from tests.auth.test_oauth_vault_refresh import server as server
from tests.auth.test_oauth_vault_refresh import unexpected_native_calls as unexpected_native_calls
from tests.harness.hooks.test_workspace_oauth import offline_model_budget as offline_model_budget
from tests.harness.sandbox.test_provider_auth import binding as binding


@pytest.mark.asyncio
@pytest.mark.parametrize("server", [True], indirect=True)
async def test_teammate_idle_completion_and_shutdown_hooks_use_rebound_parent_oauth(
    binding, server, tmp_path, monkeypatch, sdk_state
):
    monkeypatch.setattr(provider_auth, "provider_origins", lambda _: (server.base,))
    await binding.helper.bind("claude")
    old = binding.helper._consumer._bindings["claude"].tokens.access_token
    monkeypatch.setattr(OAuthTokens, "is_expired", lambda self, *args: self.access_token == old)
    loops = []
    hook_owners = []
    hook_consumers = []
    work = []
    identity = binding.owner.identity
    first_consumer = binding.helper._consumer

    async def hook_agent(tools, *, name, model_override=None, **_kwargs):
        owner = current_workspace_owner()
        hook_owners.append((owner, owner.control.identity))
        hook_consumers.append(oauth_session._consumers.get())
        loops.append(asyncio.get_running_loop())
        return Agent(name=name, tools=tools, model=RetryingLitellmModel(model=model_override))

    async def execute(**kwargs):
        work.append(kwargs["prompt"])
        return "completed owned work"

    monkeypatch.setattr("koder_agent.agentic.agent.create_dev_agent", hook_agent)
    monkeypatch.setattr("koder_agent.harness.agents.service._execute_agent_run", execute)
    monkeypatch.setattr(
        "koder_agent.harness.agents.service._redacted_model_config_snapshot", lambda _: {}
    )
    teams = TeamService.for_test(root=tmp_path / "team", cwd=tmp_path)
    team_id = teams.create_team("owned")
    agents = AgentService.for_test(tmp_path / "agents")
    runner = InProcessTeammateRunner(agent_service=agents, team_service=teams)
    definition = AgentDefinition(
        agent_type="worker",
        when_to_use="Owned test",
        system_prompt="Synthetic worker",
        source="built-in",
    )
    declarations = {
        event: [{"hooks": [{"type": "prompt", "prompt": "Allow", "model": MODELS["claude"]}]}]
        for event in ("TeammateIdle", "TaskCompleted")
    }
    try:
        with hooks.active_skill_hooks("idle", declarations, tmp_path):
            with workspace_authority_scope(binding.sandbox):
                spawned = await runner.spawn_teammate(
                    team_id=team_id,
                    name="worker",
                    agent_definition=definition,
                    prompt="Run once",
                    cwd=tmp_path,
                )
                async with asyncio.timeout(30):
                    while not teams.mailbox_entries(team_id):
                        await asyncio.sleep(0.01)
            assert len(loops) == 1
            assert "now idle" in teams.mailbox_entries(team_id)[-1].content
            assert server.requests[-1]["auth"] == (
                f"Bearer {tokens('claude', fresh=True).access_token}"
            )

            await binding.owner.lock_network("fixture-rotation")
            adapter = ProviderOAuthVault(binding.source, binding.vault)
            previous = await adapter.load("claude")
            replacement = tokens("claude", fresh=True, account="rebound-account")
            assert await adapter.replace(previous, replacement)
            await binding.owner.clear_lock("fixture-rotation")
            scope = await binding.helper.bind("claude")
            assert binding.helper._consumer is not first_consumer
            assert scope["identity"] == {
                "runtime_id": identity.runtime_id,
                "session_id": identity.session_id,
                "node_id": identity.node_id,
                "generation": identity.generation,
            }
            tasks = teams.task_service(team_id)
            with workspace_authority_scope(binding.sandbox):
                task = await tasks.create_task_async("Run after rebind")
            other = SimpleNamespace(
                _provider_auth=None,
                control=SimpleNamespace(
                    identity=WorkspaceIdentity("runtime", "session", "other", "other-generation")
                ),
            )
            with workspace_authority_scope(other):
                async with asyncio.timeout(30):
                    while len(teams.mailbox_entries(team_id)) < 2:
                        await asyncio.sleep(0.01)
                assert current_workspace_owner() is other
            assert work == ["Run once", "Run after rebind"]
            assert tasks.get_task(task.id).status == "completed", {
                "uses_rebound_consumer": [
                    consumer is binding.helper._consumer for consumer in hook_consumers
                ],
                "hook_identities": [owner_identity for _, owner_identity in hook_owners],
                "request_paths": [item["path"] for item in server.requests],
            }
            assert len(loops) == 3

            with workspace_authority_scope(binding.sandbox):
                teams.request_shutdown(team_id, agent_id=spawned.agent_id, reason="test complete")
                await teams.respond_shutdown(
                    team_id, agent_id=spawned.agent_id, approved=True, agent_service=agents
                )
                await runner.terminate(spawned.agent_id)
        assert loops == [asyncio.get_running_loop()] * 4
        assert hook_owners == [(binding.sandbox, identity)] * 4
        assert hook_consumers == [first_consumer] + [binding.helper._consumer] * 3
        assert [item["path"] for item in server.requests] == [
            "/token/claude",
            "/model/claude/messages",
            "/model/claude/messages",
            "/model/claude/messages",
            "/model/claude/messages",
        ]
        assert all(
            item["auth"] == f"Bearer {replacement.access_token}" for item in server.requests[2:]
        )
        assert not teams.member_records(team_id)[0].is_active
        assert teams._read_config(team_id)["shutdown_requests"] == {}
    finally:
        await runner.aclose()
        await agents.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["request", "membership"])
async def test_shutdown_hook_releases_lock_and_rechecks_selected_lifetime(
    binding, tmp_path, monkeypatch, change
):
    teams = TeamService.for_test(root=tmp_path / "team", cwd=tmp_path)
    other = TeamService.for_test(root=tmp_path / "team", cwd=tmp_path)
    team_id = teams.create_team("owned")
    teams.add_member(team_id, "worker", name="worker")
    teams.request_shutdown(team_id, agent_id="worker", reason="original")
    entered, release = asyncio.Event(), asyncio.Event()

    async def held_hook(*args):
        entered.set()
        await release.wait()

    monkeypatch.setattr(teams, "_dispatch_teammate_idle_hook_async", held_hook)
    with workspace_authority_scope(binding.sandbox):
        task = asyncio.create_task(
            teams.respond_shutdown(team_id, agent_id="worker", approved=True)
        )
        try:
            await asyncio.wait_for(entered.wait(), 5)
            if change == "request":
                await asyncio.wait_for(
                    asyncio.to_thread(
                        other.request_shutdown, team_id, agent_id="worker", reason="replacement"
                    ),
                    6,
                )
            else:
                await asyncio.wait_for(
                    asyncio.to_thread(other.add_member, team_id, "worker", name="worker"), 6
                )
            release.set()
            with pytest.raises(RuntimeError, match="changed during hook approval"):
                await task
        finally:
            release.set()
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)
    assert teams.member_records(team_id)[0].is_active
    assert "worker" in teams._read_config(team_id)["shutdown_requests"]
