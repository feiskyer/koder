"""Explicit OAuth source selection reads declarations without runtime admission."""

from __future__ import annotations

import json
import os
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from koder_agent.auth.vault import VaultError
from koder_agent.harness.auth.mcp_sources import load_mcp_migration_config
from koder_agent.harness.plugins.context import plugin_root_scope
from koder_agent.mcp.oauth import MCPOAuthConfig, MCPOAuthFlow
from koder_agent.mcp.server_config import MCPServerScope
from koder_agent.mcp.server_manager import MCPServerManager


def declaration(**changes):
    return {
        "type": "http",
        "url": "https://mcp.example.invalid/resource",
        "oauth": {"clientId": "fixture-client", "scopes": ["read", "write", "read"]},
        **changes,
    }


def identity(config):
    return MCPOAuthFlow(
        config.name, config.url, MCPOAuthConfig.from_dict(config.oauth)
    ).cache_identity


def write_agent(path, declarations):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "---\n"
        + yaml.safe_dump(
            {"name": "selected-agent", "description": "Synthetic agent", "mcpServers": declarations}
        )
        + "---\nUse the selected MCP server.\n"
    )


def write_plugin(root, mapping, *, component="config/mcp.json"):
    plugin = root / "selected-plugin"
    source = plugin / component
    source.parent.mkdir(parents=True, exist_ok=True)
    (plugin / "plugin.json").write_text(
        json.dumps({"name": "selected-plugin", "version": "1.0.0", "mcpServers": component})
    )
    source.write_text(json.dumps({"mcpServers": mapping}))
    return plugin, source


@contextmanager
def only_read(monkeypatch, paths):
    allowed = {(path.stat().st_dev, path.stat().st_ino) for path in paths}
    original = Path.read_text

    def read(path, *args, **kwargs):
        stat = (
            os.fstat(int(path.name))
            if path.parent in {Path("/dev/fd"), Path("/proc/self/fd")}
            else path.stat()
        )
        if (stat.st_dev, stat.st_ino) not in allowed:
            pytest.fail("source selection read another file")
        return original(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_text", read)
        yield


@pytest.fixture
def environment(tmp_path, monkeypatch):
    home = tmp_path / "home"
    project = tmp_path / "project"
    user_agents = home / ".koder/agents"
    project_agents = project / ".koder/agents"
    user_agents.mkdir(parents=True)
    project_agents.mkdir(parents=True)
    (project / ".git").mkdir()
    cwd = project / "nested"
    cwd.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(cwd)

    def forbidden(*args, **kwargs):
        pytest.fail("static source selection attempted runtime discovery, approval or connection")

    for target in (
        "koder_agent.harness.plugins.lifecycle.PluginLifecycleService.__init__",
        "koder_agent.harness.plugins.state.PluginStateStore.__init__",
        "koder_agent.harness.agents.definitions.get_agent_definitions",
        "koder_agent.harness.agents.definitions.resolve_agent_mcp_server_configs",
        "koder_agent.mcp.server_manager.MCPServerManager.__init__",
        "koder_agent.mcp.server_manager.MCPServerManager._resolve_reviewed_executable",
        "koder_agent.mcp.server_manager.MCPServerManager._project_headers_helper_argv",
        "koder_agent.mcp.project_approvals.set_project_approval",
        "koder_agent.mcp.project_approvals.is_project_connect_allowed",
        "koder_agent.mcp.oauth.MCPOAuthFlow.authenticate",
        "koder_agent.mcp.oauth.MCPOAuthFlow._discover_metadata",
        "koder_agent.mcp.server_factory.MCPServerFactory.create_and_connect_with_retry",
        "httpx.AsyncClient.send",
    ):
        monkeypatch.setattr(target, forbidden)
    return SimpleNamespace(
        home=home,
        project=project,
        cwd=cwd,
        user_agents=user_agents,
        project_agents=project_agents,
        plugins=home / ".koder/plugins",
    )


def test_plugin_reads_only_selected_manifest_and_component_without_state_changes(
    environment, monkeypatch
):
    env = environment
    mapping = declaration(
        oauth={"clientId": "${UNEXPANDED_CLIENT}", "scopes": ["read"]},
        headersHelper="never-run-this-helper",
    )
    monkeypatch.setenv("UNEXPANDED_CLIENT", "another-client")
    plugin, source = write_plugin(
        env.plugins, {"selected": mapping, "unselected": {"url": "${MISSING_UNSELECTED}"}}
    )
    state = env.plugins / "state.json"
    state.write_text('{"Legacy":{"enabled":false}}')
    unrelated = env.plugins / "Legacy"
    unrelated.mkdir()
    (unrelated / "plugin.json").write_text("invalid unrelated manifest")
    originals = {path: path.read_bytes() for path in (source, state, plugin / "plugin.json")}
    with plugin_root_scope(env.plugins), only_read(monkeypatch, [source, plugin / "plugin.json"]):
        config = load_mcp_migration_config("selected", plugin="selected-plugin")
    assert config.source_path == str(source) and config.scope is None
    expected = MCPOAuthFlow(
        "selected", mapping["url"], MCPOAuthConfig.from_dict(mapping["oauth"])
    ).cache_identity
    assert identity(config) == expected
    assert {path: path.read_bytes() for path in originals} == originals
    assert "Legacy" in {entry.name for entry in env.plugins.iterdir()}
    assert not (env.plugins / "state.legacy.json").exists()


def test_project_agent_expands_only_selected_identity_without_execution_approval(
    environment, monkeypatch
):
    env = environment
    source = env.project_agents / "nested/reviewer.md"
    mapping = {
        "url": "${SELECTED_ENDPOINT}",
        "oauth": {"clientId": "${SELECTED_CLIENT}", "scopes": ["write", "read"]},
        "headersHelper": "${UNSET_HELPER}",
        "headers": {"unused": "${UNSET_HEADER}"},
    }
    write_agent(source, [{"selected": mapping}, {"other": {"oauth": "invalid-unselected"}}])
    monkeypatch.setenv("SELECTED_ENDPOINT", "https://project.example.invalid/mcp")
    monkeypatch.setenv("SELECTED_CLIENT", "project-client")
    original = source.read_bytes()
    with only_read(monkeypatch, [source]):
        config = load_mcp_migration_config(
            "selected", agent_file="../.koder/agents/nested/reviewer.md"
        )
    manager = object.__new__(MCPServerManager)
    expected = manager._config_from_mapping(
        "selected",
        {key: mapping[key] for key in ("url", "oauth")},
        scope=MCPServerScope.PROJECT,
        source_path=str(source),
        expand_env=True,
    )
    assert identity(config) == identity(expected)
    assert config.source_path == str(source) and config.scope == MCPServerScope.PROJECT
    assert not manager.revalidate_project_config(config)
    assert source.read_bytes() == original


def test_user_agent_keeps_inline_transport_and_oauth_semantics_without_global_config(
    environment, monkeypatch
):
    env = environment
    source = env.user_agents / "selected.md"
    mapping = declaration(
        transport_type="sse", oauth={"clientId": "${UNEXPANDED_CLIENT}", "scopes": ["read"]}
    )
    monkeypatch.setenv("UNEXPANDED_CLIENT", "another-client")
    write_agent(source, [{"selected": mapping}])
    global_config = env.home / ".koder/config.yaml"
    global_config.write_text("invalid global config that must not be read")
    original = global_config.read_bytes()
    with only_read(monkeypatch, [source]):
        config = load_mcp_migration_config("selected", agent_file=str(source))
    assert config.transport_type.value == "sse" and config.scope == MCPServerScope.USER
    assert config.source_path == str(source)
    assert (
        identity(config)
        == MCPOAuthFlow(
            "selected", mapping["url"], MCPOAuthConfig.from_dict(mapping["oauth"])
        ).cache_identity
    )
    assert global_config.read_bytes() == original


@pytest.mark.parametrize("kind", ["outside", "plugin-agent", "symlink"])
def test_agent_source_rejects_other_locations_before_reading(environment, monkeypatch, kind):
    env = environment
    outside = env.home / "outside.md"
    write_agent(outside, [{"selected": declaration()}])
    if kind == "plugin-agent":
        selected = env.plugins / "selected-plugin/agents/reviewer.md"
        write_agent(selected, [{"selected": declaration()}])
    elif kind == "symlink":
        selected = env.project_agents / "linked.md"
        selected.symlink_to(outside)
    else:
        selected = outside
    with only_read(monkeypatch, []), pytest.raises(VaultError):
        load_mcp_migration_config("selected", agent_file=str(selected))


@pytest.mark.parametrize("kind", ["named", "duplicate", "missing"])
def test_agent_selection_never_falls_back_to_another_declaration(environment, kind):
    source = environment.user_agents / "selected.md"
    entries = {
        "named": ["selected"],
        "duplicate": [{"selected": declaration()}, {"selected": declaration()}],
        "missing": [{"another": declaration()}],
    }[kind]
    write_agent(source, entries)
    with pytest.raises(VaultError, match="named MCP reference|unique inline MCP"):
        load_mcp_migration_config("selected", agent_file=str(source))


@pytest.mark.parametrize("kind", ["directory", "component"])
def test_plugin_rejects_symlink_sources(environment, monkeypatch, kind):
    env = environment
    plugin, source = write_plugin(env.plugins, {"selected": declaration()})
    if kind == "directory":
        moved = env.plugins / "moved-plugin"
        plugin.rename(moved)
        plugin.symlink_to(moved, target_is_directory=True)
        allowed = []
    else:
        moved = env.plugins / "outside.json"
        source.rename(moved)
        source.symlink_to(moved)
        allowed = [plugin / "plugin.json"]
    with plugin_root_scope(env.plugins), only_read(monkeypatch, allowed), pytest.raises(VaultError):
        load_mcp_migration_config("selected", plugin="selected-plugin")


@pytest.mark.parametrize("kind", ["duplicate", "missing", "invalid-oauth", "stdio"])
def test_plugin_selection_rejects_ambiguous_or_invalid_identity_without_echoing_values(
    environment, kind
):
    env = environment
    _plugin, source = write_plugin(env.plugins, {"selected": declaration()})
    if kind == "duplicate":
        source.write_text('{"mcpServers":{"selected":{},"selected":{"url":"sentinel-private"}}}')
    elif kind == "missing":
        source.write_text(json.dumps({"mcpServers": {"unselected": declaration()}}))
    else:
        mapping = declaration(
            oauth={"clientSecret": {"sentinel-private": True}}
            if kind == "invalid-oauth"
            else {"clientId": "sentinel-private"},
            type="stdio" if kind == "stdio" else "http",
        )
        source.write_text(json.dumps({"mcpServers": {"selected": mapping}}))
    with plugin_root_scope(env.plugins), pytest.raises(VaultError) as error:
        load_mcp_migration_config("selected", plugin="selected-plugin")
    assert "sentinel-private" not in str(error.value)


def test_source_selector_requires_one_explicit_source_without_reading(environment, monkeypatch):
    with only_read(monkeypatch, []):
        for selectors in ({}, {"plugin": "selected-plugin", "agent_file": "selected.md"}):
            with pytest.raises(VaultError, match="exactly one"):
                load_mcp_migration_config("selected", **selectors)
