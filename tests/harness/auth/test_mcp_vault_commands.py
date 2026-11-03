"""Explicit MCP migration uses current config and synthetic legacy credentials."""

from __future__ import annotations

import json
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from koder_agent.auth.vault import SecretStore, UnlockSource, VaultError
from koder_agent.cli import _build_cli_parser
from koder_agent.harness.auth.vault_commands import (
    _mcp_migration_identity,
    migrate_mcp,
    vault_session_command,
)
from koder_agent.harness.sandbox.policy import SandboxPolicy
from koder_agent.mcp import oauth, oauth_vault
from koder_agent.mcp.server_config import MCPServerConfig
from tests.harness.auth.test_vault_commands import input_fd


def config(name="selected", **changes):
    return MCPServerConfig(
        **{
            "name": name,
            "transport_type": "http",
            "url": "https://mcp.example.invalid/resource",
            "oauth": {"scopes": ["read"]},
            **changes,
        }
    )


def legacy_record(server):
    flow = oauth.MCPOAuthFlow(server.name, server.url, oauth.MCPOAuthConfig.from_dict(server.oauth))
    binding = flow._server_binding(
        {
            "issuer": "https://issuer.example.invalid/",
            "authorization_endpoint": "https://issuer.example.invalid/authorize",
            "token_endpoint": "https://issuer.example.invalid/token",
            "registration_endpoint": "https://issuer.example.invalid/register",
        }
    )
    record = oauth._bound_tokens(
        {
            "access_token": "sentinel-access-" + server.name,
            "refresh_token": "sentinel-refresh-" + server.name,
            "token_type": "Bearer",
            "obtained_at": 1_900_000_000,
            "expires_in": 3600,
            "client_id": "synthetic-dcr-client",
            "client_secret": "sentinel-dcr-secret-" + server.name,
            "redirect_uri": "http://127.0.0.1:8765/callback",
            "resource": server.url,
            "scope": "read",
        },
        binding,
    )
    return flow.cache_identity, record


def write_project(path, servers):
    path.write_text(
        json.dumps(
            {
                "mcpServers": {
                    item.name: {
                        "type": item.transport_type.value,
                        "url": item.url,
                        "oauth": item.oauth,
                    }
                    for item in servers
                }
            }
        )
    )


def persist_yaml_server(server, scope, project_root):
    from koder_agent.config import ConfigManager, MCPLocalProjectConfigYaml
    from koder_agent.mcp.server_manager import MCPServerManager

    manager = MCPServerManager()
    manager.config_manager = ConfigManager()
    saved = manager.config_manager.load()
    entry = manager._mcp_config_to_yaml(server)
    if scope == "user":
        saved.mcp_servers = [entry]
    else:
        saved.mcp_local_projects = [
            MCPLocalProjectConfigYaml(project_root=str(project_root), servers=[entry])
        ]
    manager.config_manager.save(saved)


@pytest.mark.parametrize(
    ("servers", "message"),
    [
        ([], "exact name"),
        ([config("selected-more")], "exact name"),
        ([config(), config()], "Ambiguous"),
        ([config(oauth=None)], "no OAuth"),
        ([config(oauth={})], "no OAuth"),
        ([config(transport_type="stdio", command="unused", url=None)], "HTTP or SSE"),
        ([config(oauth={"clientSecret": 123})], "invalid"),
    ],
)
def test_identity_rejects_unselected_ambiguous_or_ineligible_servers(servers, message):
    with pytest.raises(VaultError, match=message):
        _mcp_migration_identity("selected", configs=servers)


def test_identity_matches_legacy_config_and_environment_fallback(monkeypatch):
    monkeypatch.setenv("MCP_CLIENT_SECRET", "synthetic-config-secret")
    monkeypatch.setenv("MCP_OAUTH_CALLBACK_PORT", "8765")
    server = config(oauth={"scopes": ["write", "read"], "clientId": "fixture-client"})
    expected, _ = legacy_record(server)
    assert _mcp_migration_identity("selected", configs=[server]) == expected
    assert "synthetic-config-secret" not in repr(expected)


def test_current_project_config_expands_selected_identity_and_rejects_collisions(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    from koder_agent.config import reset_config_manager

    reset_config_manager()
    (tmp_path / ".git").mkdir()
    nested = tmp_path / "nested"
    nested.mkdir()
    monkeypatch.setenv("SELECTED_MCP_ENDPOINT", config().url)
    source = tmp_path / ".mcp.json"
    write_project(source, [config(url="${SELECTED_MCP_ENDPOINT}")])
    assert _mcp_migration_identity("selected") == legacy_record(config())[0]
    monkeypatch.chdir(nested)
    write_project(nested / ".mcp.json", [config()])
    with pytest.raises(VaultError, match="Ambiguous"):
        _mcp_migration_identity("selected")
    reset_config_manager()


@pytest.mark.asyncio
async def test_session_migrates_only_selected_cache_without_binding_or_network(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("HOME", str(tmp_path))
    selected, record = legacy_record(config())
    other, other_record = legacy_record(config("other"))
    oauth.save_tokens(selected, record)
    oauth.save_tokens(other, other_record)
    original = oauth._token_file(other).read_bytes()
    store = SecretStore(tmp_path / "vault.enc")
    await store.unlock(UnlockSource.passphrase(b"fixture-passphrase"))
    runtime = SimpleNamespace(vault=store)

    async def forbidden(*args, **kwargs):
        pytest.fail("migration attempted OAuth discovery or HTTP")

    monkeypatch.setattr(oauth.MCPOAuthFlow, "_discover_metadata", forbidden)
    monkeypatch.setattr("httpx.AsyncClient.send", forbidden)
    original_open = oauth_vault._locked_token_store

    def selected_only(identity, *args, **kwargs):
        assert identity == selected, "unselected token cache was opened"
        return original_open(identity, *args, **kwargs)

    monkeypatch.setattr(oauth_vault, "_locked_token_store", selected_only)
    try:
        result = await vault_session_command(
            runtime, ["migrate-mcp", "selected"], configs=[config()]
        )
        assert "Migrated MCP server selected" in result
        assert "sentinel" not in result
        assert store.is_unlocked
        assert not hasattr(runtime, "_provider_auth")
        assert (await oauth_vault.MCPOAuthVault(selected, store).load()).tokens == record
        assert oauth._token_file(other).read_bytes() == original
        assert not oauth._token_file(selected).exists()
        assert "revision=1" in await migrate_mcp(store, "selected", configs=[config()])
        assert len(await store.list()) == 1
    finally:
        await store.lock()


@pytest.mark.asyncio
@pytest.mark.parametrize("source_kind", ["plugin", "userSettings", "flagSettings"])
@pytest.mark.parametrize("transport", ["http", "sse"])
async def test_session_migrates_loaded_plugin_and_inline_agent_oauth(
    tmp_path, monkeypatch, source_kind, transport
):
    import koder_agent.mcp as mcp_package
    from koder_agent.harness.agents.definitions import (
        parse_agent_from_json,
        parse_agent_markdown_file,
        resolve_agent_mcp_server_configs,
    )
    from koder_agent.harness.plugins.context import plugin_root_scope
    from koder_agent.harness.plugins.lifecycle import PluginLifecycleService

    (tmp_path / "home").mkdir()
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    server = config(
        transport_type=transport,
        oauth={
            "clientId": "fixture-client",
            "clientSecret": "sentinel-config-secret",
            "callbackPort": 8765,
            "scopes": ["write", "read", "read"],
            "authServerMetadataUrl": "https://issuer.example.invalid/metadata",
        },
    )
    selected, record = legacy_record(server)
    other, other_record = legacy_record(config("other"))
    oauth.save_tokens(selected, record)
    oauth.save_tokens(other, other_record)
    original_other = oauth._token_file(other).read_bytes()
    source_file = tmp_path / "source.json"
    mapping = {"type": transport, "url": server.url, "oauth": server.oauth}
    store = SecretStore(tmp_path / "vault.enc")
    await store.unlock(UnlockSource.passphrase(b"fixture-passphrase"))
    try:
        with ExitStack() as contexts:
            if source_kind == "plugin":
                source = tmp_path / "plugin-source"
                source.mkdir()
                (source / "plugin.json").write_text(
                    json.dumps({"name": "oauth-plugin", "version": "1.0.0"})
                )
                source_file = source / ".mcp.json"
                source_file.write_text(json.dumps({"mcpServers": {server.name: mapping}}))
                lifecycle = PluginLifecycleService(tmp_path / "plugins")
                assert lifecycle.install_from_dir(source).success
                contexts.enter_context(plugin_root_scope(tmp_path / "plugins"))
                loaded = contexts.enter_context(mcp_package._load_plugin_mcp_configs())
                source_paths = [
                    source_file,
                    lifecycle.resolve_plugin_target("oauth-plugin") / ".mcp.json",
                    Path(loaded[0].source_path),
                ]
            else:
                definition = {
                    "name": "oauth-agent",
                    "description": "Uses the selected OAuth server",
                    "prompt": "Use the selected server.",
                    "mcpServers": [{server.name: mapping}],
                }
                if source_kind == "userSettings":
                    source_file = tmp_path / "agent.md"
                    source_file.write_text(
                        "---\n" + yaml.safe_dump(definition) + "---\nUse the selected server.\n"
                    )
                    agent = parse_agent_markdown_file(
                        source_file, base_dir=tmp_path, source=source_kind
                    )
                else:
                    source_file.write_text(json.dumps(definition))
                    agent = parse_agent_from_json(
                        "oauth-agent", json.loads(source_file.read_text()), source=source_kind
                    )
                assert agent is not None
                loaded = resolve_agent_mcp_server_configs(agent)
                source_paths = [source_file]
            original_sources = {path: path.read_bytes() for path in source_paths}
            assert _mcp_migration_identity(server.name, configs=loaded) == selected

            def no_global_configuration(*args, **kwargs):
                pytest.fail("prepared migration scanned global MCP configuration")

            async def no_network(*args, **kwargs):
                pytest.fail("migration attempted OAuth discovery or HTTP")

            monkeypatch.setattr(
                "koder_agent.mcp.server_manager.MCPServerManager", no_global_configuration
            )
            monkeypatch.setattr(oauth.MCPOAuthFlow, "_discover_metadata", no_network)
            monkeypatch.setattr("httpx.AsyncClient.send", no_network)
            sandbox = SimpleNamespace(
                policy=SandboxPolicy.from_config({"enabled": True, "version": 1}),
                _mcp_configurations=tuple(item.model_copy(deep=True) for item in loaded),
            )

            async def migrate_selected(name):
                return await migrate_mcp(store, name, configs=sandbox._mcp_configurations)

            sandbox.migrate_mcp_oauth = migrate_selected
            result = await vault_session_command(
                SimpleNamespace(vault=store), ["migrate-mcp", server.name], sandbox=sandbox
            )
            assert "Migrated MCP server selected" in result and "sentinel" not in result
            assert (await oauth_vault.MCPOAuthVault(selected, store).load()).tokens == record
            assert not oauth._token_file(selected).exists()
            assert oauth._token_file(other).read_bytes() == original_other
            assert {path: path.read_bytes() for path in source_paths} == original_sources
            assert len(await store.list()) == 1
            assert b"sentinel" not in store.path.read_bytes()
    finally:
        await store.lock()


@pytest.mark.asyncio
async def test_legacy_sandbox_session_keeps_current_configuration_migration(tmp_path, monkeypatch):
    from koder_agent.config import reset_config_manager

    (tmp_path / "home").mkdir()
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    reset_config_manager()
    server = config()
    selected, record = legacy_record(server)
    oauth.save_tokens(selected, record)
    write_project(tmp_path / ".mcp.json", [server])
    store = SecretStore(tmp_path / "vault.enc")
    await store.unlock(UnlockSource.passphrase(b"fixture-passphrase"))
    try:
        result = await vault_session_command(
            SimpleNamespace(vault=store),
            ["migrate-mcp", server.name],
            sandbox=SimpleNamespace(policy=SandboxPolicy.from_config({"enabled": True})),
        )
        assert "Migrated MCP server selected" in result
        assert (await oauth_vault.MCPOAuthVault(selected, store).load()).tokens == record
    finally:
        await store.lock()
        reset_config_manager()


def test_cli_parser_requires_exact_server_and_keeps_protected_unlock_descriptor():
    parsed = _build_cli_parser("vault").parse_args(
        ["vault", "migrate-mcp", "selected", "--unlock-fd", "3"]
    )
    assert parsed.server == "selected" and parsed.unlock_fd == 3
    assert not hasattr(parsed, "token")


def test_cli_mcp_sources_are_mutually_exclusive():
    with pytest.raises(SystemExit) as error:
        _build_cli_parser("vault").parse_args(
            ["vault", "migrate-mcp", "selected", "--plugin", "fixture", "--agent-file", "a.md"]
        )
    assert error.value.code == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("selector", ["--plugin", "--agent-file"])
async def test_explicit_empty_source_does_not_fall_back_or_unlock(tmp_path, monkeypatch, selector):
    from unittest.mock import AsyncMock

    from koder_agent.harness.auth.vault_commands import handle_vault_subcommand

    monkeypatch.setenv("HOME", str(tmp_path))
    unlock = AsyncMock(side_effect=AssertionError("invalid selection attempted Vault unlock"))
    monkeypatch.setattr("koder_agent.harness.auth.vault_commands.unlock_vault", unlock)
    args = _build_cli_parser("vault").parse_args(["vault", "migrate-mcp", "selected", selector, ""])
    store = SecretStore(tmp_path / "vault.enc")
    assert await handle_vault_subcommand(args, store=store, configs=[config()]) == 1
    unlock.assert_not_awaited()
    assert not store.path.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("source_kind", ["plugin", "user-agent", "project-agent"])
async def test_actual_cli_migrates_explicit_source_without_changing_other_sources(
    tmp_path, monkeypatch, python_child_environment, source_kind
):
    from koder_agent.harness.plugins.lifecycle import PluginLifecycleService

    home = Path(python_child_environment["HOME"])
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".git").mkdir()
    server = config(oauth={"scopes": ["read"], "clientId": "selected-client"})
    selected, record = legacy_record(server)
    other, other_record = legacy_record(config(url="https://other.example.invalid/mcp"))
    oauth.save_tokens(selected, record)
    oauth.save_tokens(other, other_record)
    other_bytes = oauth._token_file(other).read_bytes()
    global_source = home / ".koder/config.yaml"
    global_source.write_text(
        yaml.safe_dump(
            {
                "mcp_servers": [
                    {
                        "name": server.name,
                        "transport_type": "http",
                        "url": "https://other.example.invalid/mcp",
                        "oauth": {"scopes": ["read"]},
                    }
                ]
            }
        )
    )
    mapping = {"type": "http", "url": server.url, "oauth": server.oauth}
    if source_kind == "plugin":
        source = tmp_path / "plugin-source"
        source.mkdir()
        (source / "plugin.json").write_text('{"name":"fixture","version":"1.0.0"}')
        (source / ".mcp.json").write_text(json.dumps({"mcpServers": {server.name: mapping}}))
        lifecycle = PluginLifecycleService(home / ".koder/plugins")
        assert lifecycle.install_from_dir(source).success
        selected_source = lifecycle.resolve_plugin_target("fixture") / ".mcp.json"
        arguments = ["--plugin", "fixture"]
        retained = [global_source, selected_source, home / ".koder/plugins/state.json"]
    else:
        selected_source = (
            home if source_kind == "user-agent" else tmp_path
        ) / ".koder/agents/fixture.md"
        selected_source.parent.mkdir(parents=True)
        selected_source.write_text(
            "---\n"
            + yaml.safe_dump(
                {
                    "name": "fixture",
                    "description": "Selected OAuth server",
                    "mcpServers": [{server.name: mapping}],
                }
            )
            + "---\nUse the selected server.\n"
        )
        arguments = ["--agent-file", str(selected_source)]
        retained = [global_source, selected_source]
    originals = {path: path.read_bytes() for path in retained}
    store = SecretStore()
    passphrase = b"sentinel-source-passphrase"
    await store.unlock(UnlockSource.passphrase(passphrase))
    await store.lock()
    with input_fd(tmp_path / "unlock", passphrase) as descriptor:
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "koder_agent.cli",
                "vault",
                "migrate-mcp",
                server.name,
                *arguments,
                "--unlock-fd",
                str(descriptor),
            ],
            pass_fds=(descriptor,),
            env=python_child_environment,
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=30,
        )
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "Migrated MCP server selected" in output
    assert str(selected_source) in output and str(store.path) in output
    assert str(oauth._token_file(selected)) in output
    assert "sentinel" not in output
    assert not oauth._token_file(selected).exists()
    assert oauth._token_file(other).read_bytes() == other_bytes
    assert {path: path.read_bytes() for path in retained} == originals
    await store.unlock(UnlockSource.passphrase(passphrase))
    try:
        assert (await oauth_vault.MCPOAuthVault(selected, store).load()).tokens == record
        assert len(await store.list()) == 1
    finally:
        await store.lock()


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", ["user", "local"])
async def test_user_local_oauth_configuration_roundtrip(tmp_path, monkeypatch, scope):
    from koder_agent.config import reset_config_manager
    from koder_agent.mcp.server_manager import MCPServerManager

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    reset_config_manager()
    server = config(
        oauth={
            "clientId": "fixture-client",
            "clientSecret": "sentinel-config-secret",
            "callbackPort": 8765,
            "scopes": ["write", "read"],
            "authServerMetadataUrl": "https://issuer.example.invalid/metadata",
            "custom_metadata": {"retain": True},
        }
    )
    try:
        persist_yaml_server(server, scope, tmp_path)
        reset_config_manager()
        loaded = await MCPServerManager().get_server(server.name, scope=scope, cwd=tmp_path)
        assert loaded.oauth == server.oauth
        assert _mcp_migration_identity(server.name) == legacy_record(server)[0]
    finally:
        reset_config_manager()


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", ["user", "local"])
async def test_user_local_actual_cli_migrates_persisted_configuration(
    tmp_path, monkeypatch, python_child_environment, scope
):
    child_home = Path(python_child_environment["HOME"])
    monkeypatch.setenv("HOME", str(child_home))
    monkeypatch.setenv("MCP_CLIENT_SECRET", "sentinel-config-secret")
    monkeypatch.delenv("MCP_OAUTH_CALLBACK_PORT", raising=False)
    python_child_environment["MCP_CLIENT_SECRET"] = "sentinel-config-secret"
    python_child_environment.pop("MCP_OAUTH_CALLBACK_PORT", None)
    server = config(
        oauth={
            "clientId": "fixture-client",
            "clientSecret": "sentinel-config-secret",
            "callbackPort": 8765,
        }
    )
    selected, record = legacy_record(server)
    other, other_record = legacy_record(config("other"))
    oauth.save_tokens(selected, record)
    oauth.save_tokens(other, other_record)
    original_other = oauth._token_file(other).read_bytes()
    original_selected = oauth._token_file(selected).read_bytes()
    passphrase = b"sentinel-scope-passphrase"

    def call(arguments, *, success=True, unlocking=False):
        with input_fd(tmp_path / "unlock", passphrase) as descriptor:
            command = [sys.executable, "-m", "koder_agent.cli", *arguments]
            if unlocking:
                command.extend(["--unlock-fd", str(descriptor)])
            result = subprocess.run(
                command,
                pass_fds=(descriptor,),
                env=python_child_environment,
                cwd=tmp_path,
                capture_output=True,
                text=True,
                timeout=30,
            )
        assert (result.returncode == 0) is success, result.stdout + result.stderr
        assert "sentinel" not in result.stdout + result.stderr
        return result.stdout + result.stderr

    persist_yaml_server(server, scope, tmp_path)
    saved = yaml.safe_load((child_home / ".koder/config.yaml").read_text())
    entries = saved["mcp_servers"] if scope == "user" else saved["mcp_local_projects"][0]["servers"]
    assert entries[0]["oauth"] == server.oauth
    call(["vault", "init"], unlocking=True)
    project_source = tmp_path / ".mcp.json"
    write_project(project_source, [server])
    assert "Ambiguous" in call(["vault", "migrate-mcp", server.name], unlocking=True, success=False)
    assert oauth._token_file(selected).read_bytes() == original_selected
    project_source.unlink()
    assert "Migrated MCP server selected" in call(
        ["vault", "migrate-mcp", server.name], unlocking=True
    )
    assert oauth._token_file(other).read_bytes() == original_other
    assert not oauth._token_file(selected).exists()
    store = SecretStore()
    await store.unlock(UnlockSource.passphrase(passphrase))
    try:
        assert (await oauth_vault.MCPOAuthVault(selected, store).load()).tokens == record
        assert len(await store.list()) == 1
        assert b"sentinel" not in store.path.read_bytes()
    finally:
        await store.lock()


@pytest.mark.asyncio
async def test_actual_cli_migrates_current_config_with_safe_failures_and_private_fd(
    tmp_path, monkeypatch, python_child_environment
):
    from koder_agent.auth.secure_storage import SecureStorage

    def no_keychain(*args, **kwargs):
        pytest.fail("native Keychain access is forbidden")

    monkeypatch.setattr(SecureStorage, "retrieve_checked", no_keychain)
    monkeypatch.setattr(SecureStorage, "store_checked", no_keychain)
    child_home = Path(python_child_environment["HOME"])
    monkeypatch.setenv("HOME", str(child_home))
    python_child_environment.pop("MCP_CLIENT_SECRET", None)
    python_child_environment.pop("MCP_OAUTH_CALLBACK_PORT", None)
    monkeypatch.delenv("MCP_CLIENT_SECRET", raising=False)
    monkeypatch.delenv("MCP_OAUTH_CALLBACK_PORT", raising=False)
    selected, record = legacy_record(config())
    other, other_record = legacy_record(config("other"))
    oauth.save_tokens(selected, record)
    oauth.save_tokens(other, other_record)
    original_other = oauth._token_file(other).read_bytes()
    original_selected = oauth._token_file(selected).read_bytes()
    source = tmp_path / ".mcp.json"
    write_project(source, [config(), config("other")])
    passphrase = b"sentinel-protected-passphrase"

    def call(action, *extra, success=True):
        with input_fd(tmp_path / "unlock", passphrase) as descriptor:
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "koder_agent.cli",
                    "vault",
                    action,
                    *extra,
                    "--unlock-fd",
                    str(descriptor),
                ],
                pass_fds=(descriptor,),
                env=python_child_environment,
                cwd=tmp_path,
                capture_output=True,
                text=True,
                timeout=30,
            )
        assert (result.returncode == 0) is success, result.stdout + result.stderr
        assert "sentinel" not in result.stdout + result.stderr
        return result.stdout + result.stderr

    call("init")
    assert "exact name" in call("migrate-mcp", "missing", success=False)
    write_project(source, [config(oauth=None)])
    assert "no OAuth" in call("migrate-mcp", "selected", success=False)
    source.write_text(
        '{"mcpServers":{"selected":{},"selected":{"oauth":{"clientSecret":"sentinel-invalid-secret"}}}}'
    )
    assert "Duplicate" in call("migrate-mcp", "selected", success=False)
    source.write_text(
        '{"mcpServers":{"selected":{"type":"http","url":"sentinel-invalid-url","oauth":{"clientSecret":123}}}}'
    )
    assert "invalid" in call("migrate-mcp", "selected", success=False)
    assert oauth._token_file(selected).read_bytes() == original_selected
    assert oauth._token_file(other).read_bytes() == original_other
    write_project(source, [config(), config("other")])
    assert "Migrated MCP server selected" in call("migrate-mcp", "selected")
    assert "revision=1" in call("migrate-mcp", "selected")
    assert not oauth._token_file(selected).exists()
    assert oauth._token_file(other).read_bytes() == original_other
    store = SecretStore()
    await store.unlock(UnlockSource.passphrase(passphrase))
    try:
        assert (await oauth_vault.MCPOAuthVault(selected, store).load()).tokens == record
        assert len(await store.list()) == 1
        assert b"sentinel" not in store.path.read_bytes()
        assert b"sentinel" not in (oauth._token_dir(selected) / "vault-route.json").read_bytes()
    finally:
        await store.lock()
