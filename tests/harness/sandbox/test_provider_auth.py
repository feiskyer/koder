from __future__ import annotations

import asyncio
import json
from contextvars import ContextVar
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio

from koder_agent.auth import client_integration
from koder_agent.auth.oauth_session import OAuthConsumerDeniedError, oauth_client_session
from koder_agent.auth.oauth_vault import ProviderOAuthVault
from koder_agent.auth.token_storage import OAuthVaultRequiredError
from koder_agent.harness.permissions.modes import PermissionMode
from koder_agent.harness.permissions.service import PermissionService
from koder_agent.harness.sandbox import provider_auth
from koder_agent.harness.sandbox.audit import EventLog
from koder_agent.harness.sandbox.config import SandboxConfigV1
from koder_agent.harness.sandbox.control import (
    ExecutionPlan,
    StopResult,
    WorkspaceControl,
    WorkspaceIdentity,
)
from koder_agent.harness.sandbox.policy import SandboxPolicy
from koder_agent.harness.sandbox.provider_auth import (
    ProviderWorkspaceAuth,
    workspace_provider_scope,
)
from koder_agent.tools.permission_context import (
    reset_tool_permission_context,
    set_tool_permission_context,
)
from tests.auth.providers.test_stream_usage import HANDLERS, MODELS
from tests.auth.providers.test_stream_usage import sdk_logging as sdk_logging
from tests.auth.providers.test_stream_usage import sdk_state as sdk_state
from tests.auth.providers.test_stream_usage import (
    unexpected_native_calls as unexpected_native_calls,
)
from tests.auth.test_oauth_vault import setup as setup
from tests.auth.test_oauth_vault import token
from tests.auth.test_oauth_vault_refresh import server as server


@pytest_asyncio.fixture
async def binding(setup, tmp_path, monkeypatch):
    source, vault, _secure = setup
    source.save(token("google"))
    source.save(token("claude"))
    adapter = ProviderOAuthVault(source, vault)
    await adapter.migrate("google")
    await adapter.migrate("claude")
    monkeypatch.setattr(client_integration, "get_token_storage", lambda: source)
    audit = EventLog(tmp_path / "provider-audit.sqlite")

    async def done(*args):
        pass

    async def stop():
        return StopResult("confirmed-deleted", "fixture")

    control = WorkspaceControl(
        WorkspaceIdentity("runtime", "session", "main", "generation"),
        ExecutionPlan("test", "policy", SandboxConfigV1(), "HostToolsOnly"),
        audit=audit,
        persist=done,
        terminate=stop,
    )
    await control.begin_start()
    await control.enter_setup()
    await control.seal_setup(cleanup_processes=done, apply_run_policy=done)
    sandbox = SimpleNamespace(
        policy=SandboxPolicy.from_config(
            {"enabled": True, "version": 1, "executionMode": "workspace"}
        ),
        control=control,
        workspace=object(),
        closed=False,
        control_runtime=SimpleNamespace(vault=vault),
        check_policy=AsyncMock(),
        _closing_compute=ContextVar("provider-preservation", default=False),
    )
    helper = ProviderWorkspaceAuth(sandbox, source=source)
    sandbox._provider_auth = helper
    approvals = []

    async def approve(tool, details, decision):
        approvals.append((tool, deepcopy(details)))
        return True

    permissions = PermissionService.default(workspace_root=tmp_path, mode=PermissionMode.BYPASS)
    scope = set_tool_permission_context(permissions, approver=approve)
    try:
        yield SimpleNamespace(
            helper=helper,
            sandbox=sandbox,
            owner=control,
            source=source,
            vault=vault,
            approvals=approvals,
            permissions=permissions,
        )
    finally:
        reset_tool_permission_context(scope)
        await helper.aclose()
        await control.emergency_stop()
        await control.aclose()
        await audit.aclose()


@pytest.mark.asyncio
async def test_binding_requires_exact_consent_before_secret_access(binding, monkeypatch):
    original = binding.vault.get
    observed = []

    async def guarded_get(*args, **kwargs):
        assert binding.approvals
        observed.append(True)
        return await original(*args, **kwargs)

    monkeypatch.setattr(binding.vault, "get", guarded_get)
    scope = await binding.helper.bind("google")
    assert observed
    name, approved = binding.approvals[0]
    assert name == "sandbox_provider_oauth"
    assert approved == scope
    assert approved["provider"] == "google"
    assert approved["credential_ref"].startswith("vault://oauth/provider/google/")
    assert approved["origins"] == list(provider_auth.provider_origins("google"))
    assert approved["refresh_url"].startswith("https://")
    assert "sentinel" not in json.dumps(approved)
    with binding.helper.scope():
        assert (
            await client_integration.async_get_oauth_token("google")
        ).access_token == token().access_token


@pytest.mark.asyncio
async def test_refusal_never_reads_or_binds_a_secret(binding, monkeypatch):
    get = AsyncMock(side_effect=AssertionError("secret access before consent"))
    monkeypatch.setattr(binding.vault, "get", get)

    async def refuse(*args):
        return False

    context = set_tool_permission_context(binding.permissions, approver=refuse)
    try:
        with pytest.raises(PermissionError, match="not authorized"):
            await binding.helper.bind("google")
    finally:
        reset_tool_permission_context(context)
    get.assert_not_awaited()
    assert binding.helper.status() == []


@pytest.mark.asyncio
async def test_epoch_change_during_approval_never_reads_secret(binding, monkeypatch):
    get = AsyncMock(side_effect=AssertionError("stale approval accessed secret"))
    monkeypatch.setattr(binding.vault, "get", get)

    async def revoke(*args):
        await binding.owner.lock_network("manual")
        return True

    context = set_tool_permission_context(binding.permissions, approver=revoke)
    try:
        with pytest.raises(PermissionError):
            await binding.helper.bind("google")
    finally:
        reset_tool_permission_context(context)
    get.assert_not_awaited()


@pytest.mark.asyncio
async def test_rebind_requires_new_consent_and_never_revives_old_epoch(binding):
    await binding.helper.bind("google")
    old_consumer = binding.helper._consumer
    old_epoch = binding.owner.epoch
    await binding.owner.lock_network("manual")
    assert binding.helper.status()[0]["owner_admission"] == "revoked"
    with binding.helper.scope():
        with pytest.raises(OAuthVaultRequiredError):
            await client_integration.async_get_oauth_token("google")
    await binding.owner.clear_lock("manual")
    with binding.helper.scope():
        with pytest.raises(OAuthVaultRequiredError):
            await client_integration.async_get_oauth_token("google")
    scope = await binding.helper.bind("google")
    assert scope["epoch"] > old_epoch and len(binding.approvals) == 2
    with pytest.raises(OAuthConsumerDeniedError):
        with old_consumer.scope():
            pass
    with binding.helper.scope():
        assert await client_integration.async_get_oauth_token("google") is not None


@pytest.mark.asyncio
async def test_none_scope_clears_parent_and_status_does_not_load(binding, monkeypatch):
    await binding.helper.bind("google")
    monkeypatch.setattr(
        binding.vault, "get", AsyncMock(side_effect=AssertionError("status read secret"))
    )
    assert binding.helper.status()[0]["owner_admission"] == "current"
    with binding.helper.scope():
        with workspace_provider_scope(None):
            with pytest.raises(OAuthVaultRequiredError):
                await client_integration.async_get_oauth_token("google")


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["google", "claude", "chatgpt", "antigravity"])
async def test_sdk_runner_uses_workspace_grant_and_clears_it_at_child_boundary(
    binding, server, monkeypatch, sdk_state, provider
):
    from agents import Runner

    from koder_agent.agentic.agent import create_dev_agent
    from koder_agent.auth import providers
    from koder_agent.core.scheduler import AgentScheduler
    from koder_agent.harness.sandbox.control import workspace_authority_scope
    from koder_agent.mcp import MCPServerSet
    from koder_agent.utils.client import get_model_client_snapshot, resolve_auth_status
    from tests.auth.test_oauth_vault_refresh import tokens

    if provider not in {"google", "claude"}:
        binding.source.save(tokens(provider, fresh=True))
        await ProviderOAuthVault(binding.source, binding.vault).migrate(provider)
    monkeypatch.setattr(provider_auth, "provider_origins", lambda _: (server.base,))
    monkeypatch.setattr(providers, f"_{provider}_oauth_llm", HANDLERS[provider]())
    await binding.helper.bind(provider)
    with workspace_authority_scope(binding.sandbox):
        snapshot = get_model_client_snapshot(MODELS[provider])
        assert snapshot["api_key"] is None
        assert snapshot["litellm_kwargs"]["api_key"] is None
        assert "extra_headers" not in snapshot["litellm_kwargs"]
        assert "sentinel" not in json.dumps(snapshot)
        assert resolve_auth_status(MODELS[provider]).credential_mode == "provider_managed"
        agent = await create_dev_agent(
            [], name="workspace-oauth", model_override=MODELS[provider], _mcp_servers=MCPServerSet()
        )
        scheduler = SimpleNamespace(sandbox=binding.sandbox, composition=None)
        result = await AgentScheduler._runner_run(scheduler, agent, "synthetic workspace task")
        assert result.final_output == "Hello"
        calls = len(server.requests)
        for child in (None, SimpleNamespace(_provider_auth=None)):
            with workspace_authority_scope(child):
                with pytest.raises(OAuthVaultRequiredError):
                    await client_integration.async_get_oauth_token(provider)
            assert len(server.requests) == calls
        assert await client_integration.async_get_oauth_token(provider) is not None

    await binding.owner.begin_close()
    with workspace_authority_scope(binding.sandbox):
        with pytest.raises(OAuthVaultRequiredError):
            await client_integration.async_get_oauth_token(provider)
    assert len(server.requests) == calls
    token_scope = binding.sandbox._closing_compute.set(True)
    try:
        with workspace_authority_scope(binding.sandbox):
            result = await Runner.run(agent, "synthetic result preservation")
        assert result.final_output == "Hello"
        assert len(server.requests) > calls
        assert binding.helper.status()[0]["owner_admission"] == "preservation-only"
    finally:
        binding.sandbox._closing_compute.reset(token_scope)


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["ref", "cleanup_complete"])
async def test_authorized_route_identity_is_pinned_but_cleanup_state_is_not(
    binding, monkeypatch, change
):
    get = AsyncMock(wraps=binding.vault.get)
    monkeypatch.setattr(binding.vault, "get", get)

    async def edit_route(*args):
        path = binding.source.vault_route_path("google")
        route = json.loads(path.read_text())
        route[change] = "vault://oauth/other/record" if change == "ref" else False
        path.write_text(json.dumps(route))
        return True

    context = set_tool_permission_context(binding.permissions, approver=edit_route)
    try:
        if change == "ref":
            with pytest.raises(OAuthConsumerDeniedError, match="route changed"):
                await binding.helper.bind("google")
            get.assert_not_awaited()
        else:
            await binding.helper.bind("google")
            assert get.await_count > 0
    finally:
        reset_tool_permission_context(context)


@pytest.mark.asyncio
async def test_disabled_or_closed_workspace_cannot_bind(binding, monkeypatch):
    get = AsyncMock(side_effect=AssertionError("disabled workspace loaded secret"))
    monkeypatch.setattr(binding.vault, "get", get)
    binding.sandbox.policy = SandboxPolicy.from_config({"enabled": False})
    with pytest.raises(OAuthConsumerDeniedError, match="prepared version 1"):
        await binding.helper.bind("google")
    get.assert_not_awaited()
    assert binding.approvals == []


@pytest.mark.asyncio
async def test_transport_ready_without_model_admission_cannot_bind(binding, monkeypatch):
    get = AsyncMock(side_effect=AssertionError("unready model accessed credentials"))
    monkeypatch.setattr(binding.vault, "get", get)
    binding.owner._content_update_active = True
    with pytest.raises(OAuthConsumerDeniedError, match="model admission"):
        await binding.helper.bind("google")
    get.assert_not_awaited()
    assert binding.approvals == []


@pytest.mark.asyncio
async def test_normal_close_preserves_only_authorized_result_requests(binding):
    await binding.helper.bind("google")
    await binding.helper.bind("claude")
    with binding.helper.scope():
        await binding.owner.begin_close()
        with pytest.raises(OAuthConsumerDeniedError, match="result preservation"):
            await client_integration.async_get_oauth_token("google")
        scope = binding.sandbox._closing_compute.set(True)
        try:
            with binding.helper.scope():
                assert (
                    await client_integration.async_get_oauth_token("google")
                ).provider == "google"
                assert (
                    await client_integration.async_get_oauth_token("claude")
                ).provider == "claude"
        finally:
            binding.sandbox._closing_compute.reset(scope)
    assert all("normal_close" in details for _, details in binding.approvals)
    with binding.helper.scope(), pytest.raises(OAuthVaultRequiredError):
        await client_integration.async_get_oauth_token("google")


@pytest.mark.asyncio
async def test_close_stops_old_http_stream_and_new_preservation_request_works(
    binding, server, monkeypatch
):
    monkeypatch.setattr(provider_auth, "provider_origins", lambda _: (server.base,))
    await binding.helper.bind("google")
    access = token().access_token
    try:
        with binding.helper.scope():
            async with oauth_client_session("google", access) as session:
                async with session.get(
                    server.base + "/slow", headers={"Authorization": f"Bearer {access}"}
                ) as response:
                    assert await response.content.readline() == b"first\n"
                    await binding.owner.begin_close()
                    async with asyncio.timeout(2):
                        while not session.closed:
                            await asyncio.sleep(0.01)
        scope = binding.sandbox._closing_compute.set(True)
        try:
            with binding.helper.scope():
                async with oauth_client_session("google", access) as session:
                    async with session.get(
                        server.base + "/userinfo", headers={"Authorization": f"Bearer {access}"}
                    ) as response:
                        assert response.status == 200
        finally:
            binding.sandbox._closing_compute.reset(scope)
    finally:
        server.stream_release.set()


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", ["stop", "deadline", "another-epoch"])
async def test_preservation_grant_cannot_outlive_its_close_boundary(binding, reason):
    await binding.helper.bind("google")
    await binding.owner.begin_close()
    if reason == "stop":
        await binding.owner.emergency_stop()
    elif reason == "deadline":
        binding.owner._preservation_deadline = binding.owner._clock() - 1
    else:
        binding.owner.epoch += 1
    scope = binding.sandbox._closing_compute.set(True)
    try:
        with binding.helper.scope(), pytest.raises(OAuthVaultRequiredError):
            await client_integration.async_get_oauth_token("google")
    finally:
        binding.sandbox._closing_compute.reset(scope)
