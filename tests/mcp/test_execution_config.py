"""Execution location must survive parsing, persistence and project review."""

import json

import pytest

from koder_agent.mcp.server_config import (
    MCPAddRequest,
    MCPServerConfig,
    MCPServerScope,
    MCPServerType,
)
from koder_agent.mcp.server_manager import MCPServerManager


def execution(**updates):
    return {
        "location": "workspace",
        "package": "project_tools",
        "required": True,
        "launch": {
            "command": "python3",
            "args": ["${PACKAGE}/server.py", "--root", "${WORKSPACE}/repo"],
            "cwd": "${WORKSPACE}/repo",
        },
        **updates,
    }


def workspace(**updates):
    return MCPServerConfig(
        name="index", transport_type=MCPServerType.STDIO, execution=execution(), **updates
    )


def test_workspace_uses_independent_launch_and_preserves_target_variables(monkeypatch):
    monkeypatch.setenv("PACKAGE", "host-private-path")
    monkeypatch.setenv("WORKSPACE", "host-workspace")
    manager = object.__new__(MCPServerManager)
    config = manager._config_from_mapping(
        "index",
        {"type": "stdio", "execution": execution()},
        scope=MCPServerScope.USER,
        source_path="synthetic",
        expand_env=True,
    )
    assert config.command is None
    assert config.execution.launch.args == ["${PACKAGE}/server.py", "--root", "${WORKSPACE}/repo"]
    assert config.execution.launch.cwd == "${WORKSPACE}/repo"
    assert not config.env_vars


@pytest.mark.parametrize(
    "field,value",
    [
        ("command", "host-program"),
        ("args", ["host-path"]),
        ("env_vars", {"HOST_SECRET": "synthetic"}),
        ("headers_helper", "host-helper"),
        ("oauth", {"clientId": "host"}),
    ],
)
def test_workspace_rejects_mixed_host_fields(field, value):
    with pytest.raises(ValueError, match="cannot be mixed"):
        workspace(**{field: value})


@pytest.mark.parametrize(
    "settings",
    [
        {"location": "workspace"},
        {"location": "workspace", "package": "tools"},
        {"location": "host", "package": "tools"},
        {"location": "host", "launch": {"command": "python3"}},
        {"location": "remote"},
        {"location": "host", "dataScope": "project"},
        {"location": "host", "required": "true"},
    ],
)
def test_execution_fields_are_strict(settings):
    with pytest.raises(ValueError):
        MCPServerConfig(
            name="test", transport_type=MCPServerType.STDIO, execution=settings, command="python3"
        )


def test_workspace_http_is_explicitly_unsupported():
    with pytest.raises(ValueError, match="requires stdio"):
        MCPServerConfig(
            name="test",
            transport_type=MCPServerType.HTTP,
            execution=execution(),
            url="https://example.test",
        )


def test_location_and_launch_roundtrip_every_storage_mapping():
    manager = object.__new__(MCPServerManager)
    config = workspace()
    stored = manager._mcp_config_to_yaml(config)
    restored = manager._yaml_to_mcp_config(stored)
    assert restored.execution == config.execution
    restored = MCPServerConfig.from_db_dict(config.to_db_dict())
    assert restored.execution == config.execution
    mapping = manager._serialize_project_server(config)
    restored = manager._config_from_mapping(
        "index", mapping, scope=MCPServerScope.USER, source_path="synthetic", expand_env=True
    )
    assert restored.execution == config.execution


def test_project_workspace_review_does_not_resolve_or_inject_host_executables(
    tmp_path, monkeypatch
):
    project = tmp_path / "project"
    project.mkdir()
    source = project / ".mcp.json"
    mapping = {"index": {"type": "stdio", "execution": execution()}}
    source.write_text(json.dumps({"mcpServers": mapping}))
    manager = object.__new__(MCPServerManager)
    monkeypatch.setattr(
        manager,
        "_resolve_reviewed_executable",
        lambda *_args, **_kwargs: pytest.fail("workspace launch resolved on host"),
    )
    configs = manager.build_project_source_configs(
        mapping, source_path=source, project_root=project, execution_cwd=project
    )
    assert len(configs) == 1
    reviewed = configs[0]
    assert reviewed.execution_descriptor["location"] == "workspace"
    assert reviewed.execution.launch.args[0] == "${PACKAGE}/server.py"
    assert reviewed.env_vars == {} and reviewed.command is None


def test_legacy_and_explicit_host_still_use_host_fields():
    legacy = MCPServerConfig(name="old", transport_type=MCPServerType.STDIO, command="python3")
    explicit = MCPServerConfig(
        name="host",
        transport_type=MCPServerType.STDIO,
        command="python3",
        execution={"location": "host"},
    )
    assert legacy.execution is None
    assert explicit.execution.location == "host"
    assert legacy.command == explicit.command


def test_add_request_keeps_workspace_location_instead_of_silently_using_host():
    request = MCPAddRequest(name="workspace", execution=execution())
    config = request.to_server_config()
    assert config.execution.location == "workspace" and config.command is None
    with pytest.raises(ValueError, match="cannot be mixed"):
        MCPAddRequest(
            name="mixed", execution=execution(), command="host-program"
        ).to_server_config()


def test_plugin_workspace_declaration_never_gets_host_env_or_host_fallback(tmp_path, monkeypatch):
    import koder_agent.mcp as package
    from koder_agent.harness.plugins.lifecycle import PluginLifecycleService

    root = tmp_path / "plugins"
    source = tmp_path / "plugin-source"
    source.mkdir()
    (source / "plugin.json").write_text(
        json.dumps({"name": "workspace-plugin", "version": "1.0.0"})
    )
    (source / ".mcp.json").write_text(
        json.dumps({"mcpServers": {"portable": {"type": "stdio", "execution": execution()}}})
    )
    lifecycle = PluginLifecycleService(root)
    assert lifecycle.install_from_dir(source).success
    monkeypatch.setattr(package, "get_plugin_root", lambda: root)
    with package._load_plugin_mcp_configs() as configs:
        assert len(configs) == 1
        config = configs[0]
        assert config.execution.location == "workspace"
        assert config.command is None and config.env_vars == {}
        assert config.execution.launch.args[0] == "${PACKAGE}/server.py"


@pytest.mark.parametrize(
    "launch",
    [
        {"command": "python3", "unknown": True},
        {"command": "a\0b"},
        {"command": "python3", "env": {"A=B": "c"}},
    ],
)
def test_launch_has_bounded_explicit_fields(launch):
    with pytest.raises(ValueError):
        MCPServerConfig(
            name="test", transport_type=MCPServerType.STDIO, execution=execution(launch=launch)
        )
