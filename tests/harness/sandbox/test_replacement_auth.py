"""Real OAuth/TLS consumers cross synthetic-provider compute replacement safely."""

from __future__ import annotations

import asyncio
import hashlib
import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import pytest_asyncio

import koder_agent.mcp as mcp
from koder_agent.auth.oauth_session import OAuthConsumerDeniedError
from koder_agent.auth.oauth_vault import ProviderOAuthVault
from koder_agent.auth.token_storage import TokenStorage
from koder_agent.harness.auth.vault_commands import vault_session_command
from koder_agent.harness.sandbox.control import Phase
from koder_agent.harness.sandbox.enforcement import sandbox_policy_digest
from koder_agent.harness.sandbox.policy import SandboxPolicy
from koder_agent.harness.sandbox.replacement_auth import ReplacementAuthRetirement
from koder_agent.harness.sandbox.sessions import SandboxSessionError
from koder_agent.mcp import oauth
from koder_agent.mcp.managed_http import managed_http_client_factory
from koder_agent.mcp.oauth_session import MCPOAuthConsumerDeniedError
from koder_agent.mcp.server_config import MCPExecution
from tests.auth.test_oauth_vault import Keychain, token
from tests.harness.sandbox.test_maintenance_replacement import replacement as replacement
from tests.harness.sandbox.test_maintenance_runtime import maintenance as maintenance
from tests.harness.sandbox.test_maintenance_runtime import write_command
from tests.harness.sandbox.test_mcp_active_migration import tool_calls
from tests.harness.sandbox.test_mcp_auth import binding as mcp_binding
from tests.harness.sandbox.test_sdk_binding import binding as binding
from tests.harness.sandbox.test_setup_commands import setup as setup
from tests.mcp.test_managed_http import fixture as fixture

oauth_binding = pytest_asyncio.fixture(mcp_binding.__wrapped__, name="oauth_binding")


@pytest_asyncio.fixture
async def authenticated_replacement(replacement, oauth_binding, tmp_path, monkeypatch):
    env, auth = replacement, oauth_binding
    runtime, control = env.runtime, env.owner
    raw = {
        "enabled": True,
        "version": 1,
        "backend": "unix-local",
        "network": {
            "mode": "restricted",
            "allowedHosts": ["mcp.test"],
            "rules": [
                {
                    "id": "mcp",
                    "host": "mcp.test",
                    "port": auth.port,
                    "methods": ["GET", "POST", "DELETE"],
                    "allowedNetworks": ["127.0.0.1/32"],
                }
            ],
        },
        "limits": {"workspaceTtlSeconds": 60},
    }
    env.settings.write_text(json.dumps({"sandbox": raw}))
    runtime.policy = SandboxPolicy.from_config(raw)
    runtime.digest = sandbox_policy_digest(runtime.policy)
    runtime.state = replace(runtime.state, policy=runtime.policy)
    config = auth.config.model_copy(
        update={"execution": MCPExecution(location="host", required=True)}
    )
    runtime._mcp_configs = (hashlib.sha256(config.model_dump_json().encode()).hexdigest(),)
    control.plan = replace(
        control.plan,
        policy_digest=runtime.digest,
        config=runtime.policy.enhancement,
        required_mcp=(config.name,),
    )
    runtime.execution_plan = control.plan
    control.phase = Phase.SETUP
    await control.seal_setup(cleanup_processes=AsyncMock(), apply_run_policy=AsyncMock())
    runtime.control_runtime._vault = auth.vault
    runtime.control_runtime._egress = auth.gate
    manager = SimpleNamespace(
        list_servers=AsyncMock(return_value=[config]), revalidate_project_config=lambda _: True
    )
    monkeypatch.setattr(mcp, "MCPServerManager", lambda: manager)
    monkeypatch.setattr(mcp, "_load_plugin_mcp_configs", lambda: [])
    monkeypatch.setattr(mcp, "get_allowed_channels", lambda: [])

    async def legacy_headers(name, url, configuration):
        owner = runtime.control
        factory = managed_http_client_factory(
            auth.gate, owner, owner.capture(), http_module="httpx"
        )
        flow = oauth.MCPOAuthFlow(
            name, url, oauth.MCPOAuthConfig.from_dict(configuration), http_client_factory=factory
        )
        return await flow.authenticate()

    monkeypatch.setattr(oauth, "resolve_oauth_headers", legacy_headers)
    owner = await mcp.load_mcp_servers(sandbox=runtime)
    if await runtime.mcp_oauth_required(config):
        await runtime.bind_mcp_oauth(config.name)
    secure = Keychain()
    monkeypatch.setattr("koder_agent.auth.token_storage.SecureStorage", lambda: secure)
    source = TokenStorage(tmp_path / "replacement-provider-tokens")
    source._use_keychain = False
    original = token("google", "replacement")
    source.save(original)
    await ProviderOAuthVault(source, auth.vault).migrate("google")
    await vault_session_command(
        runtime.control_runtime, ["bind-provider", "google"], sandbox=runtime, source=source
    )
    try:
        yield SimpleNamespace(
            **vars(env), auth=auth, connection_owner=owner, config=config, provider_token=original
        )
    finally:
        # Retire consumers before the reused OAuth fixture releases its Vault.
        await runtime.control.emergency_stop()
        await runtime.aclose()


@pytest.mark.asyncio
async def test_replacement_retires_vault_grants_until_explicit_new_generation_binds(
    authenticated_replacement,
):
    env = authenticated_replacement
    runtime, old = env.runtime, env.owner
    provider = runtime._provider_auth
    old_provider = provider._consumer
    old_mcp = runtime.mcp_oauth_consumer(env.config)
    server = env.connection_owner[0]
    transport = server._koder_current_transport()
    plan, deadline = old.plan, old.absolute_expires_at
    assert (await server.call_tool("echo", {})).content[0].text == "HTTP_MCP_OK"

    result = await runtime.maintain(write_command(), timeout=5)

    current = runtime.control
    assert result.stage == "complete" and current.phase == Phase.RUN
    assert old.phase == Phase.CLOSED and current.identity.generation != old.identity.generation
    assert current.plan is plan and current.absolute_expires_at == deadline
    assert not current.model_allowed and current.ready_mcp == set()
    assert env.connection_owner.pending_servers == (env.config.name,)
    from koder_agent.harness.commands.sandbox_control import maintenance_command

    current.capture_configuration()
    status = await maintenance_command(runtime, ["--status"])
    assert f"MCP OAuth bind required: {env.config.name}" in status
    assert "Provider OAuth bind required: google" in status
    assert runtime._mcp_owner_controls[id(env.connection_owner)] is current
    assert transport.session is None
    assert not old_provider._close_tasks and old_mcp._close_task.done()
    assert all(item["owner_admission"] == "revoked" for item in provider.status())
    assert runtime.mcp_oauth_consumer(env.config) is None
    with pytest.raises(OAuthConsumerDeniedError):
        await old_provider.tokens("google")
    with pytest.raises(MCPOAuthConsumerDeniedError):
        await old_mcp.prepare_request("POST", env.config.url, (), b"{}")
    assert len(tool_calls(env.auth, "/mcp")) == 1

    await runtime.bind_mcp_oauth(env.config.name)
    assert current.model_allowed and env.connection_owner[0] is server
    assert runtime.mcp_oauth_consumer(env.config).admission.identity == current.identity
    await vault_session_command(
        runtime.control_runtime, ["bind-provider", "google"], sandbox=runtime
    )
    assert provider._admission.identity == current.identity
    assert (
        await provider._consumer.tokens("google")
    ).access_token == env.provider_token.access_token
    assert (await server.call_tool("echo", {})).content[0].text == "HTTP_MCP_OK"
    assert len(tool_calls(env.auth, "/mcp")) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("oauth_binding", ["legacy"], indirect=True)
async def test_replacement_restarts_legacy_with_new_owner_without_migration_or_call_replay(
    authenticated_replacement,
):
    env = authenticated_replacement
    runtime, old = env.runtime, env.owner
    server = env.connection_owner[0]
    old_use = runtime._legacy_mcp_uses[env.config.name]
    cache = oauth._token_file(old_use.identity)
    before = cache.read_bytes()
    deadline = old.absolute_expires_at
    assert (await server.call_tool("echo", {})).content[0].text == "HTTP_MCP_OK"

    result = await runtime.maintain(write_command(), timeout=5)

    current = runtime.control
    assert result.stage == "complete" and current.model_allowed
    assert current.identity.generation != old.identity.generation
    assert current.absolute_expires_at == deadline
    assert not env.connection_owner.pending_servers and not runtime._mcp_migration_pending
    use = runtime._legacy_mcp_uses[env.config.name]
    assert old_use._released and use is not old_use and use.owner is current
    use.require_current()
    with pytest.raises(MCPOAuthConsumerDeniedError):
        old_use.require_current()
    assert cache.read_bytes() == before
    assert not (oauth._token_dir(use.identity) / "vault-route.json").exists()
    assert len(tool_calls(env.auth, "/mcp")) == 1
    assert (await server.call_tool("echo", {})).content[0].text == "HTTP_MCP_OK"
    assert len(tool_calls(env.auth, "/mcp")) == 2


@pytest.mark.asyncio
async def test_tree_retirement_freezes_owners_and_joins_children_after_cleanup_failure():
    revoked, settled = set(), set()
    waiting, release = asyncio.Event(), asyncio.Event()
    fail_parent = True

    async def close(name):
        assert revoked == {"parent-provider", "parent-mcp", "child-provider", "child-mcp"}
        if name == "child-mcp":
            waiting.set()
            await release.wait()
        settled.add(name)
        if name == "parent-provider" and fail_parent:
            raise RuntimeError("parent credential cleanup failed")

    class Node:
        def __init__(self, name):
            self.control = SimpleNamespace(
                plan=object(), capture=Mock(return_value=object()), recheck=Mock()
            )
            self.workspace = object()
            for attribute, kind in (("_provider_auth", "provider"), ("_mcp_auth", "mcp")):
                label = f"{name}-{kind}"
                setattr(
                    self,
                    attribute,
                    SimpleNamespace(
                        _transition=None,
                        _bind_lock=asyncio.Lock(),
                        revoke=lambda label=label: revoked.add(label),
                        abort_transition=lambda label=label: close(label),
                    ),
                )
            self._legacy_mcp_uses = {}
            self._mcp_oauth_lock = asyncio.Lock()
            self._legacy_mcp_lock = asyncio.Lock()
            self._mcp_configurations = (
                SimpleNamespace(name=name, oauth=True, url=f"https://{name}.test"),
            )
            self._mcp_owners = []
            self._mcp_migration_pending = set()
            self.mcp_oauth_consumer = Mock(return_value=object())
            self.mcp_unready = Mock()

    parent, child = Node("parent"), Node("child")
    tree = [parent, child]
    parent._active_authority_tree = lambda: tree
    retirement = await ReplacementAuthRetirement.resolve(parent)
    tree.pop()
    with pytest.raises(SandboxSessionError, match="descendants changed"):
        retirement.check()
    tree.append(child)
    original_control = child.control
    child.control = object()
    with pytest.raises(SandboxSessionError, match="ownership changed"):
        retirement.check()
    child.control = original_control
    original = child._provider_auth
    child._provider_auth = None
    with pytest.raises(SandboxSessionError, match="Credential consumers changed"):
        retirement.check()
    child._provider_auth = original
    retirement.check()
    retirement.capture()
    assert revoked == {"parent-provider", "parent-mcp", "child-provider", "child-mcp"}
    assert parent._mcp_migration_pending == {"parent"}
    assert child._mcp_migration_pending == {"child"}
    cleanup = asyncio.create_task(retirement.wait())
    try:
        await asyncio.wait_for(waiting.wait(), 1)
        assert not cleanup.done()
    finally:
        release.set()
    with pytest.raises(RuntimeError, match="parent credential cleanup failed"):
        await cleanup
    assert settled == revoked
    fail_parent = False
    await retirement.abort_unfinished()
    child.control.capture.reset_mock()
    parent.control.capture.reset_mock()
    await retirement.finish(child)
    child.control.capture.assert_called_once()
    parent.control.capture.assert_not_called()
    assert child._mcp_migration_pending == {"child"}
