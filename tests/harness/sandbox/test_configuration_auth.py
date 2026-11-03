"""Reload revokes real Vault/MCP grants; compute allocation remains a test adapter."""

import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from koder_agent.auth.oauth_session import OAuthConsumerDeniedError
from koder_agent.harness.sandbox.control import ExecutionPlan, Phase, StopResult, WorkspaceControl
from koder_agent.harness.sandbox.enforcement import sandbox_policy_digest
from koder_agent.mcp import oauth
from koder_agent.mcp.oauth_session import MCPOAuthConsumerDeniedError
from tests.harness.sandbox.test_mcp_active_migration import legacy_runtime as legacy_runtime
from tests.harness.sandbox.test_mcp_active_migration import tool_calls
from tests.harness.sandbox.test_mcp_auth import binding as binding
from tests.harness.sandbox.test_mcp_runtime_auth import runtime_binding as runtime_binding
from tests.harness.sandbox.test_mixed_auth_runtime import mixed as mixed
from tests.mcp.test_managed_http import fixture as fixture


def reload_compute(env, monkeypatch):
    control = env.runtime.control
    adapter = SimpleNamespace(check_required_capabilities=Mock(), aclose=AsyncMock())

    def compile_plan(policy, state):
        return ExecutionPlan(
            control.plan.backend,
            sandbox_policy_digest(policy),
            policy.enhancement,
            control.plan.network_path,
        ), adapter

    monkeypatch.setattr(
        "koder_agent.harness.sandbox.configuration_update.prepare_backend_plan", compile_plan
    )
    monkeypatch.setattr(
        "koder_agent.harness.sandbox.backend_control.prepare_backend_plan", compile_plan
    )
    monkeypatch.setattr(env.compute, "apply_limits", AsyncMock(), raising=False)
    monkeypatch.setattr(env.compute, "verify", AsyncMock(), raising=False)
    monkeypatch.setattr(env.runtime, "request_saved_allocation_cleanup", AsyncMock())
    env.settings_data["sandbox"]["network"]["allowedHosts"].append("new-scope.test")
    env.settings.write_text(json.dumps(env.settings_data))


@pytest.mark.asyncio
async def test_reload_requires_new_binds_and_restores_retained_mcp_owner(mixed, monkeypatch):
    env = mixed
    runtime, control = env.runtime, env.runtime.control
    old_provider = env.provider._consumer
    old_mcp = runtime.mcp_oauth_consumer(env.selected_config)
    handle = env.owner[0]
    old_transport = handle._koder_current_transport()
    reload_compute(env, monkeypatch)
    with pytest.raises(PermissionError, match="settings changed"):
        await runtime.check_policy()

    result = await runtime.reload_configuration()

    assert result.stage == "complete" and control.phase == Phase.RUN
    await runtime.check_policy()
    compiled = runtime._declared_execution_plan()
    saved = json.loads((runtime.data_root / "state.json").read_text())
    assert runtime.digest == saved["policy_digest"] == sandbox_policy_digest(runtime.policy)
    assert control.plan.policy_digest == compiled.policy_digest == saved["control"]["policy_digest"]
    assert compiled.policy_digest != runtime.digest  # Frozen MCP identity is included only here.
    assert compiled.required_mcp == control.plan.required_mcp == (env.selected_config.name,)
    restored = WorkspaceControl(
        replace(control.identity, generation="reload-recovery-shape"),
        compiled,
        audit=control.audit,
        persist=AsyncMock(),
        terminate=AsyncMock(return_value=StopResult("confirmed-deleted", "no-process-test-double")),
    )
    try:
        await restored.begin_start(recovery=saved["control"])
        assert restored.absolute_expires_at == control.absolute_expires_at
        assert not restored.model_allowed  # Control receipt validation does not restore grants.
    finally:
        await restored.emergency_stop()
        await restored.aclose()
    assert not control.model_allowed and not control.ready_mcp
    assert env.owner.pending_servers == (env.selected_config.name,)
    assert old_transport.session is None
    with pytest.raises(OAuthConsumerDeniedError):
        await old_provider.tokens("google")
    with pytest.raises(MCPOAuthConsumerDeniedError):
        await old_mcp.prepare_request("POST", env.selected_config.url, (), b"{}")
    assert runtime.mcp_oauth_consumer(env.selected_config) is None
    assert env.provider._transition is None

    assert (await env.command("bind-mcp", env.selected_config.name)).startswith("MCP OAuth bound:")
    assert control.model_allowed
    assert env.owner[0] is handle and env.owner.pending_servers == ()
    assert (await handle.call_tool("echo", {})).content[0].text == "HTTP_MCP_OK"
    assert (await env.command("bind-provider", "google")).startswith("Provider OAuth bound:")
    assert (
        await env.provider._consumer.tokens("google")
    ).access_token == env.provider_token.access_token


@pytest.mark.asyncio
@pytest.mark.parametrize("binding", ["legacy"], indirect=True)
async def test_reload_restarts_legacy_mcp_without_vault_migration_or_call_replay(
    legacy_runtime, monkeypatch
):
    env = legacy_runtime
    owner = await env.load()
    runtime = env.runtime
    selected = owner.reconnection_managers["selected"].server
    old_transport = selected._koder_current_transport()
    old_use = runtime._legacy_mcp_uses["selected"]
    cache = oauth._token_file(old_use.identity)
    before = cache.read_bytes()
    assert (await selected.call_tool("echo", {})).content[0].text == "HTTP_MCP_OK"
    assert len(tool_calls(env, "/mcp")) == 1
    reload_compute(env, monkeypatch)
    with pytest.raises(PermissionError, match="settings changed"):
        await runtime.check_policy()

    result = await runtime.reload_configuration()

    assert result.stage == "complete" and runtime.control.model_allowed
    assert owner.pending_servers == () and not runtime._mcp_migration_pending
    assert owner.reconnection_managers["selected"].server is selected
    assert old_transport.session is None
    with pytest.raises(MCPOAuthConsumerDeniedError):
        old_use.require_current()
    current_use = runtime._legacy_mcp_uses["selected"]
    assert current_use is not old_use and old_use._released
    current_use.require_current()
    assert cache.read_bytes() == before
    assert not (oauth._token_dir(old_use.identity) / "vault-route.json").exists()
    assert len(tool_calls(env, "/mcp")) == 1
    assert (await selected.call_tool("echo", {})).content[0].text == "HTTP_MCP_OK"
    assert len(tool_calls(env, "/mcp")) == 2
    scope = next(
        details["configuration_reload"]
        for tool, details in env.approvals
        if tool == "sandbox_setup"
    )
    assert scope["vault_mcp_pending"] == []
    assert {item["name"] for item in scope["legacy_mcp_restarts"]} == {"selected", "unselected"}
