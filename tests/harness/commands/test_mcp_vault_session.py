from contextlib import contextmanager
from contextvars import ContextVar
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from koder_agent.auth.vault import SecretStore, UnlockSource
from koder_agent.harness.auth.vault_commands import migrate_mcp
from koder_agent.harness.commands.interactive import HarnessInteractiveCommandHandler
from koder_agent.harness.sandbox.policy import SandboxPolicy
from koder_agent.mcp import oauth, oauth_vault
from koder_agent.tools.permission_context import get_tool_permission_context
from koder_agent.ui.interactions import InputPort, get_input_port
from tests.harness.auth.test_mcp_vault_commands import config, legacy_record


@pytest.fixture
def command(tmp_path, monkeypatch):
    port = InputPort("session", "ui-epoch", AsyncMock(return_value="unused"))
    service = SimpleNamespace(
        sandbox_runtime=SimpleNamespace(vault=SimpleNamespace(is_unlocked=True))
    )
    handler = HarnessInteractiveCommandHandler.__new__(HarnessInteractiveCommandHandler)
    handler.agent_service = service
    handler.interactive_prompt = SimpleNamespace(_terminal_host=SimpleNamespace(input_port=port))
    scheduler = SimpleNamespace(
        sandbox=None,
        composition=None,
        project_root=tmp_path,
        settings_origin=tmp_path,
        agent_definition=None,
        permission_service=object(),
        approver=AsyncMock(),
        _ensure_agent_initialized=AsyncMock(),
        refresh_mcp_tools=AsyncMock(),
    )
    monkeypatch.setattr(
        "koder_agent.harness.sandbox_settings.agent_sandbox_options", lambda *args, **kwargs: {}
    )
    return handler, scheduler, port


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["status", "mcp-status"])
async def test_status_never_initializes_compute_or_refreshes_tools(command, action):
    handler, scheduler, _ = command
    result = await handler._execute_vault(scheduler, [action])
    assert "unlocked" in result if action == "status" else "none" in result
    scheduler._ensure_agent_initialized.assert_not_awaited()
    scheduler.refresh_mcp_tools.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [False, True])
async def test_first_bind_initializes_only_enabled_workspace_with_owned_input_scope(
    command, monkeypatch, enabled
):
    handler, scheduler, port = command
    policy = SandboxPolicy.from_config({"enabled": enabled, "version": 1})
    monkeypatch.setattr(
        "koder_agent.harness.commands.interactive.resolve_sandbox_settings",
        lambda *args, **kwargs: SimpleNamespace(policy=policy),
    )
    scopes = []

    async def bind(name):
        assert get_input_port() is port
        assert get_tool_permission_context().permission_service is scheduler.permission_service
        scopes.append(name)
        return {
            "server": name,
            "credential_ref": "vault://synthetic/mcp",
            "identity": {"generation": "same-generation"},
            "epoch": 2,
        }

    async def initialize():
        assert get_input_port() is port
        scheduler.sandbox = SimpleNamespace(bind_mcp_oauth=bind)

    scheduler._ensure_agent_initialized.side_effect = initialize
    result = await handler._execute_vault(scheduler, ["bind-mcp", "selected"])
    if enabled:
        assert "MCP OAuth bound: selected" in result
        assert scopes == ["selected"]
        scheduler._ensure_agent_initialized.assert_awaited_once()
        scheduler.refresh_mcp_tools.assert_awaited_once()
    else:
        assert "requires a prepared version 1 workspace" in result
        assert scopes == []
        scheduler._ensure_agent_initialized.assert_not_awaited()
        scheduler.refresh_mcp_tools.assert_not_awaited()
    assert get_input_port() is None


@pytest.mark.asyncio
async def test_node_bind_uses_selected_scope_then_refreshes_original_graph(command):
    handler, scheduler, _ = command
    selected = ContextVar("vault-selected-node", default=None)

    @contextmanager
    def node_scope():
        token = selected.set("child")
        try:
            yield
        finally:
            selected.reset(token)

    async def bind(name):
        assert selected.get() == "child"
        return {
            "server": name,
            "credential_ref": "vault://synthetic/child",
            "identity": {"generation": "child-generation"},
            "epoch": 2,
        }

    async def refresh():
        assert selected.get() is None

    root = SimpleNamespace(bind_mcp_oauth=AsyncMock())
    child = SimpleNamespace(sandbox=SimpleNamespace(bind_mcp_oauth=bind), scope=node_scope)
    graph = SimpleNamespace(nodes={"child": child}, active_node=root)
    scheduler.sandbox, scheduler.composition = root, graph
    scheduler.refresh_mcp_tools.side_effect = refresh
    result = await handler._execute_vault(scheduler, ["node", "child", "bind-mcp", "selected"])
    assert "child-generation" in result
    assert scheduler.composition is graph and graph.active_node is root
    root.bind_mcp_oauth.assert_not_awaited()
    scheduler._ensure_agent_initialized.assert_not_awaited()
    scheduler.refresh_mcp_tools.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("selection", ["selected", "empty", "missing"])
async def test_node_migration_uses_only_child_configs_without_initializing_or_connecting(
    command, tmp_path, monkeypatch, selection
):
    handler, scheduler, _ = command
    (tmp_path / "home").mkdir()
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    parent_config = config(url="https://parent.example.invalid/resource")
    child_config = config(url="https://child.example.invalid/resource")
    parent_identity, parent_record = legacy_record(parent_config)
    child_identity, child_record = legacy_record(child_config)
    oauth.save_tokens(parent_identity, parent_record)
    oauth.save_tokens(child_identity, child_record)
    parent_bytes = oauth._token_file(parent_identity).read_bytes()
    child_bytes = oauth._token_file(child_identity).read_bytes()
    selected = ContextVar("migration-node", default=None)

    @contextmanager
    def node_scope():
        token = selected.set("child")
        try:
            yield
        finally:
            selected.reset(token)

    def no_global_configuration(*args, **kwargs):
        pytest.fail("selected native node migration scanned global MCP configuration")

    async def no_connection(*args, **kwargs):
        pytest.fail("migration initialized an MCP or HTTP connection")

    monkeypatch.setattr("koder_agent.mcp.server_manager.MCPServerManager", no_global_configuration)
    monkeypatch.setattr("httpx.AsyncClient.send", no_connection)
    monkeypatch.setattr(
        "koder_agent.mcp.server_factory.MCPServerFactory.create_and_connect_with_retry",
        no_connection,
    )
    original_open = oauth_vault._locked_token_store

    def selected_only(identity, *args, **kwargs):
        assert selected.get() == "child"
        assert identity == child_identity
        return original_open(identity, *args, **kwargs)

    policy = SandboxPolicy.from_config({"enabled": True, "version": 1})
    root = SimpleNamespace(policy=policy, _mcp_configurations=(parent_config,))
    child_configs = {
        "selected": (child_config,),
        "empty": (),
        "missing": (config("another-server"),),
    }[selection]
    child = SimpleNamespace(
        sandbox=SimpleNamespace(policy=policy, _mcp_configurations=child_configs), scope=node_scope
    )
    graph = SimpleNamespace(nodes={"child": child}, active_node=root)
    scheduler.sandbox, scheduler.composition = root, graph
    store = SecretStore(tmp_path / "vault.enc")
    await store.unlock(UnlockSource.passphrase(b"fixture-passphrase"))
    handler.agent_service.sandbox_runtime.vault = store

    async def migrate_selected(name):
        return await migrate_mcp(store, name, configs=child.sandbox._mcp_configurations)

    child.sandbox.migrate_mcp_oauth = migrate_selected
    try:
        with monkeypatch.context() as migration_patch:
            migration_patch.setattr(oauth_vault, "_locked_token_store", selected_only)
            result = await handler._execute_vault(
                scheduler, ["node", "child", "migrate-mcp", "selected"]
            )
        if selection == "selected":
            assert "Migrated MCP server selected" in result
            assert (
                await oauth_vault.MCPOAuthVault(child_identity, store).load()
            ).tokens == child_record
            assert not oauth._token_file(child_identity).exists()
        else:
            assert "No configured MCP server has that exact name" in result
            assert not (await store.list())
            assert oauth._token_file(child_identity).read_bytes() == child_bytes
        assert oauth._token_file(parent_identity).read_bytes() == parent_bytes
        assert "sentinel" not in result
        assert selected.get() is None and get_input_port() is None
        assert scheduler.composition is graph and graph.active_node is root
        scheduler._ensure_agent_initialized.assert_not_awaited()
        scheduler.refresh_mcp_tools.assert_not_awaited()
    finally:
        await store.lock()
