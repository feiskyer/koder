from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

import koder_agent.mcp as mcp_package
from koder_agent.mcp.server_config import MCPServerConfig, MCPServerScope, MCPServerType


def remote(required=True, **extra):
    return MCPServerConfig(
        name="remote",
        transport_type=MCPServerType.HTTP,
        url="https://mcp.test/mcp",
        execution={"location": "host", "required": required},
        **extra,
    )


def sources(monkeypatch, configs, *, approved=True):
    manager = SimpleNamespace(
        list_servers=AsyncMock(return_value=configs), revalidate_project_config=lambda _: approved
    )
    monkeypatch.setattr(mcp_package, "MCPServerManager", lambda: manager)
    monkeypatch.setattr(mcp_package, "_load_plugin_mcp_configs", lambda: [])
    monkeypatch.setattr(mcp_package, "get_allowed_channels", lambda: [])
    monkeypatch.setattr(mcp_package, "_discover_prompts", AsyncMock())


@pytest.mark.asyncio
async def test_empty_mcp_list_records_plan_without_connections(monkeypatch):
    sources(monkeypatch, [])
    sandbox = SimpleNamespace(prepare_for_mcp=AsyncMock(), mcp_ready=AsyncMock())
    owner = await mcp_package.load_mcp_servers(sandbox=sandbox)
    try:
        sandbox.prepare_for_mcp.assert_awaited_once_with([])
        sandbox.mcp_ready.assert_not_awaited()
    finally:
        await owner.aclose()


@pytest.mark.asyncio
async def test_empty_mcp_plan_does_not_start_unselected_workspace(tmp_path, monkeypatch):
    from koder_agent.core.session import EnhancedSQLiteSession
    from koder_agent.harness.sandbox.sdk_binding import ManagedSandbox

    sources(monkeypatch, [])
    origin = tmp_path / "project"
    origin.mkdir()
    history = EnhancedSQLiteSession("empty-mcp-plan", db_path=tmp_path / "history.sqlite")
    runtime = await ManagedSandbox.from_settings(
        origin=origin,
        history=history,
        data_root=tmp_path / "workspace",
        allowed_tools=[SimpleNamespace(name="read_file")],
        overrides={
            "enabled": True,
            "version": 1,
            "backend": "unix-local",
            "network": {"mode": "disabled"},
        },
    )
    prepare = AsyncMock(side_effect=AssertionError("empty MCP plan allocated compute"))
    monkeypatch.setattr(runtime, "prepare", prepare)
    owner = None
    try:
        owner = await mcp_package.load_mcp_servers(sandbox=runtime)
        assert runtime._mcp_configs == () and runtime._mcp_server_names == frozenset()
        assert runtime.control is runtime.files is runtime.workspace is None
        prepare.assert_not_awaited()
    finally:
        if owner is not None:
            await owner.aclose()
        await runtime.aclose()
        history.close()


@pytest.mark.asyncio
async def test_required_mcp_ready_follows_preparation_connect_and_actual_tool_discovery(
    monkeypatch,
):
    configs = [remote()]
    sources(monkeypatch, configs)
    events = []

    async def prepare(values):
        assert values == configs
        events.append("prepare")

    async def ready(name):
        assert name == "remote"
        events.append("ready")

    async def discover():
        events.append("discover")
        return []

    server = SimpleNamespace(name="remote", list_tools=discover, cleanup=AsyncMock())
    sandbox = SimpleNamespace(prepare_for_mcp=prepare, mcp_ready=ready)

    async def connect(config, **kwargs):
        assert config is configs[0] and kwargs["sandbox"] is sandbox
        events.append("connect")
        return server, None

    monkeypatch.setattr(mcp_package.MCPServerFactory, "create_and_connect_with_retry", connect)
    owner = await mcp_package.load_mcp_servers(sandbox=sandbox)
    try:
        assert events == ["prepare", "connect", "discover", "ready"]
    finally:
        await owner.aclose()
    server.cleanup.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("required", [True, False])
async def test_failed_discovery_never_marks_required_mcp_ready(monkeypatch, required):
    sources(monkeypatch, [remote(required)])
    sandbox = SimpleNamespace(prepare_for_mcp=AsyncMock(), mcp_ready=AsyncMock())
    connect = AsyncMock(side_effect=ConnectionError("synthetic transport failed"))
    monkeypatch.setattr(mcp_package.MCPServerFactory, "create_and_connect_with_retry", connect)
    if required:
        with pytest.raises(RuntimeError, match="Required MCP server"):
            await mcp_package.load_mcp_servers(sandbox=sandbox)
    else:
        owner = await mcp_package.load_mcp_servers(sandbox=sandbox)
        assert len(owner.startup_issues) == 1
        await owner.aclose()
    sandbox.mcp_ready.assert_not_awaited()


@pytest.mark.asyncio
async def test_unapproved_project_required_mcp_cannot_trigger_preparation(monkeypatch):
    sources(monkeypatch, [remote(scope=MCPServerScope.PROJECT)], approved=False)
    sandbox = SimpleNamespace(prepare_for_mcp=AsyncMock(), mcp_ready=AsyncMock())
    with pytest.raises(RuntimeError, match="Approval required"):
        await mcp_package.load_mcp_servers(sandbox=sandbox)
    sandbox.prepare_for_mcp.assert_not_awaited()
