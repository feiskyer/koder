"""Fixed MCP file contracts and their existing execution-config storage path."""

from dataclasses import FrozenInstanceError, replace

import pytest


def test_private_root_argument_binds_only_selected_workspace_adapter(tmp_path):
    from types import SimpleNamespace

    from koder_agent.harness.sandbox.mcp_file_bridge import bridge_stdio_arguments
    from koder_agent.mcp.file_adapters import BRIDGE_ROOT_ARGUMENT
    from koder_agent.mcp.server_config import MCPServerConfig, MCPServerType
    from koder_agent.mcp.server_factory import MCPServerFactory

    config = MCPServerConfig(
        name="files",
        transport_type=MCPServerType.STDIO,
        command="python3",
        args=["server.py", "--root", BRIDGE_ROOT_ARGUMENT],
        execution={"location": "host", "file_adapters": ["filesystem.edit_file"]},
    )
    runtime = SimpleNamespace(file_bridge=lambda: SimpleNamespace(copy_root=tmp_path))
    original = config.model_dump_json()
    assert bridge_stdio_arguments(runtime, config) == [
        "server.py",
        "--root",
        str(tmp_path.resolve()),
    ]
    assert config.model_dump_json() == original
    with pytest.raises(ValueError, match="enabled workspace"):
        MCPServerFactory._create_stdio_server(config)
    with pytest.raises(ValueError, match="standalone"):
        bridge_stdio_arguments(
            runtime, config.model_copy(update={"args": [BRIDGE_ROOT_ARGUMENT + "/other"]})
        )
    unselected = config.model_copy(
        update={"execution": config.execution.model_copy(update={"file_adapters": ()})}
    )
    with pytest.raises(ValueError, match="selected file adapters"):
        bridge_stdio_arguments(runtime, unselected)


from koder_agent.mcp.file_adapters import (
    FileAdapter,
    FileAdapterRegistry,
    InputField,
    OutputField,
)
from koder_agent.mcp.server_config import (
    MCPExecution,
    MCPServerConfig,
    MCPServerScope,
    MCPServerType,
)
from koder_agent.mcp.server_manager import MCPServerManager


def encoded_adapter():
    return FileAdapter(
        id="fixture.base64",
        tool_name="transform_bytes",
        inputs=(InputField("source", ("request", "data"), "base64"),),
        outputs=(OutputField("result", result_field=("data",), encoding="base64"),),
    )


def test_trusted_registration_cannot_replace_an_existing_contract():
    registry = FileAdapterRegistry()
    adapter = encoded_adapter()
    registry.register(adapter)
    assert registry.get(adapter.id) is adapter
    with pytest.raises(ValueError, match="already registered"):
        registry.register(replace(adapter, tool_name="different_tool"))
    assert registry.get(adapter.id).tool_name == "transform_bytes"
    with pytest.raises(FrozenInstanceError):
        adapter.tool_name = "different_tool"
    with pytest.raises(KeyError, match="unknown MCP file adapter"):
        registry.get("unregistered.adapter")
    with pytest.raises(TypeError, match="FileAdapter"):
        registry.register({"id": "injected", "input_path": "/host/private"})


@pytest.mark.parametrize("parameter", [("request",), ("request", "data")])
def test_injected_arguments_cannot_overlap_source_fields(parameter):
    adapter = encoded_adapter()
    with pytest.raises(ValueError, match="overlap"):
        replace(adapter, outputs=(OutputField("result", parameter=parameter),))


def test_result_sources_and_encodings_are_unambiguous():
    adapter = encoded_adapter()
    with pytest.raises(ValueError, match="exactly one source"):
        OutputField("result", parameter=("path",), result_field=("data",), encoding="utf8")
    with pytest.raises(ValueError, match="explicit encoding"):
        OutputField("result", result_field=("data",))
    with pytest.raises(ValueError, match="only to structured results"):
        OutputField("result", parameter=("path",), encoding="base64")
    with pytest.raises(ValueError, match="distinct path input"):
        replace(adapter, outputs=(OutputField("result", source_input="source"),))
    with pytest.raises(ValueError, match="path input"):
        InputField("source", ("data",), "base64", writable=True)
    with pytest.raises(ValueError, match="bounded tuple"):
        InputField("source", ["data"], "utf8")


def test_host_adapter_ids_roundtrip_existing_storage_mappings():
    manager = object.__new__(MCPServerManager)
    config = MCPServerConfig(
        name="files",
        transport_type=MCPServerType.STDIO,
        command="synthetic-mcp",
        execution={"location": "host", "file_adapters": ["filesystem.edit_file"]},
    )
    for restored in (
        MCPServerConfig.from_db_dict(config.to_db_dict()),
        manager._yaml_to_mcp_config(manager._mcp_config_to_yaml(config)),
        manager._config_from_mapping(
            config.name,
            manager._serialize_project_server(config),
            scope=MCPServerScope.USER,
            source_path="synthetic",
            expand_env=False,
        ),
    ):
        assert restored.execution == config.execution
        assert restored.execution.file_adapters == ("filesystem.edit_file",)
    with pytest.raises(ValueError, match="frozen"):
        config.execution.file_adapters = ("filesystem.move_file",)


def test_unselected_adapters_do_not_change_legacy_execution_serialization():
    execution = MCPExecution(location="host")
    assert "file_adapters" not in execution.model_dump(mode="json", exclude_none=True)
    assert "file_adapters" not in execution.model_dump_json(exclude_none=True)


@pytest.mark.parametrize(
    "adapters",
    [
        ["filesystem.edit_file", "filesystem.edit_file"],
        ["../host/path"],
        [{"id": "filesystem.edit_file", "parameter": "arbitrary"}],
    ],
)
def test_configuration_only_selects_distinct_adapter_ids(adapters):
    with pytest.raises(ValueError):
        MCPExecution(location="host", file_adapters=adapters)


def test_workspace_execution_cannot_select_host_file_adapters():
    with pytest.raises(ValueError, match="host execution"):
        MCPExecution(
            location="workspace",
            package="tools",
            launch={"command": "python3"},
            file_adapters=["filesystem.edit_file"],
        )
