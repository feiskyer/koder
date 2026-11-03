"""MCP config writers use the runtime service's lock and conflict checks."""

from __future__ import annotations

import asyncio
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from koder_agent.config import ConfigManager, reset_config_manager
from koder_agent.harness.config import service
from koder_agent.mcp.server_config import MCPServerConfig
from koder_agent.mcp.server_manager import MCPServerManager


@pytest.fixture
def manager(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(ConfigManager, "DEFAULT_CONFIG_PATH", tmp_path / ".koder/config.yaml")
    reset_config_manager()
    yield MCPServerManager()
    reset_config_manager()


def _server(name="selected"):
    return MCPServerConfig(
        name=name,
        transport_type="http",
        url="https://mcp.example.invalid/resource",
        oauth={"clientId": "fixture-client", "scopes": ["write", "read"]},
    )


@pytest.mark.parametrize("scope", ["user", "local"])
def test_cli_add_oauth_roundtrip_and_duplicate_preserves_config(
    tmp_path, python_child_environment, scope
):
    environment = python_child_environment
    environment["MCP_CLIENT_SECRET"] = "synthetic-client-secret"
    environment.pop("MCP_OAUTH_CALLBACK_PORT", None)
    config_path = Path(environment["HOME"]) / ".koder/config.yaml"
    config_path.parent.mkdir(parents=True)
    config_path.write_text("model:\n  name: preserved-model\n", encoding="utf-8")
    command = [
        sys.executable,
        "-m",
        "koder_agent.cli",
        "mcp",
        "add",
        "selected",
        "https://mcp.example.invalid/resource",
        "--transport",
        "http",
        "--scope",
        scope,
        "--client-id",
        "fixture-client",
        "--callback-port",
        "8765",
    ]
    result = subprocess.run(
        command, env=environment, cwd=tmp_path, capture_output=True, text=True, timeout=30
    )
    assert result.returncode == 0, result.stdout + result.stderr
    expected_oauth = {
        "clientId": "fixture-client",
        "clientSecret": "synthetic-client-secret",
        "callbackPort": 8765,
    }
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    entries = raw["mcp_servers"] if scope == "user" else raw["mcp_local_projects"][0]["servers"]
    assert entries[0]["oauth"] == expected_oauth
    manager = MCPServerManager()
    manager.config_manager = ConfigManager(config_path)
    loaded = asyncio.run(manager.get_server("selected", scope=scope, cwd=tmp_path))
    assert loaded is not None
    assert loaded.oauth == expected_oauth
    assert manager.config_manager.load().model.name == "preserved-model"
    original = config_path.read_bytes()
    duplicate = subprocess.run(
        command, env=environment, cwd=tmp_path, capture_output=True, text=True, timeout=30
    )
    assert duplicate.returncode != 0
    assert "already exists" in duplicate.stdout + duplicate.stderr
    assert config_path.read_bytes() == original


@pytest.mark.parametrize("scope", ["user", "local"])
def test_add_rejects_stale_config_and_preserves_winner(manager, tmp_path, monkeypatch, scope):
    original_load = manager.config_manager.load
    intervened = False

    def load_before_concurrent_writer():
        nonlocal intervened
        config = original_load()
        if not intervened:
            intervened = True
            winner = ConfigManager(manager.config_manager.config_path)
            winning_config = winner.load()
            winning_config.model.name = "concurrent-winner"
            winner.save(winning_config)
        return config

    monkeypatch.setattr(manager.config_manager, "load", load_before_concurrent_writer)
    with pytest.raises(RuntimeError, match="Config changed.*reload and retry"):
        asyncio.run(manager.add_server(_server(), scope=scope, cwd=tmp_path))
    assert manager.config_manager.load().model.name == "concurrent-winner"
    assert asyncio.run(manager.get_server("selected", scope=scope, cwd=tmp_path)) is None


@pytest.mark.parametrize("scope", ["user", "local"])
@pytest.mark.parametrize("operation", ["add", "remove"])
def test_rejected_mcp_write_preserves_file_and_cache(
    manager, tmp_path, monkeypatch, scope, operation
):
    asyncio.run(manager.add_server(_server(), scope=scope, cwd=tmp_path))
    path = manager.config_manager.config_path
    original = path.read_bytes()
    monkeypatch.setattr(
        service,
        "dispatch_command_hooks",
        lambda **_kwargs: SimpleNamespace(blocked=True, block_reason="controlled rejection"),
    )
    with pytest.raises(RuntimeError, match="controlled rejection"):
        if operation == "add":
            asyncio.run(manager.add_server(_server("new"), scope=scope, cwd=tmp_path))
        else:
            asyncio.run(manager.remove_server("selected", scope=scope, cwd=tmp_path))
    assert path.read_bytes() == original
    servers = asyncio.run(manager.list_servers(scope=scope, cwd=tmp_path))
    assert [server.name for server in servers] == ["selected"]


@pytest.mark.parametrize("scope", ["user", "local"])
def test_remove_persists_without_overwriting_unrelated_settings(manager, tmp_path, scope):
    config = manager.config_manager.load()
    config.model.name = "preserved-model"
    manager.config_manager.save(config)
    asyncio.run(manager.add_server(_server(), scope=scope, cwd=tmp_path))
    assert asyncio.run(manager.remove_server("selected", scope=scope, cwd=tmp_path))
    assert not asyncio.run(manager.remove_server("selected", scope=scope, cwd=tmp_path))
    assert asyncio.run(manager.list_servers(scope=scope, cwd=tmp_path)) == []
    assert manager.config_manager.reload().model.name == "preserved-model"
