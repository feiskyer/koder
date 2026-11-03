"""Real SDK package MCP recovery through the public content refresh flow.

Unix SDK files and subprocess MCP negotiation are real; Docker attach and seal
use the existing local test adapter and do not establish Docker isolation.
"""

from __future__ import annotations

import asyncio
import json
import shutil
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio

import koder_agent.mcp as mcp
from koder_agent.harness.commands.sandbox_control import input_refresh_command
from koder_agent.harness.sandbox.control import ControlDeniedError
from koder_agent.harness.sandbox.docker_control import DockerStdioProcess
from koder_agent.mcp.server_config import MCPServerConfig, MCPServerType
from tests.harness.sandbox.test_capability_refresh import package_refresh as package_refresh
from tests.harness.sandbox.test_capability_update import prepare
from tests.harness.sandbox.test_configuration_declarations import save
from tests.harness.sandbox.test_input_refresh import refresh as refresh
from tests.harness.sandbox.test_package_refresh_runtime import runtime_package as runtime_package
from tests.harness.sandbox.test_sdk_binding import binding as binding
from tests.mcp.test_workspace_transport import DockerSocketFixture

MCP_SOURCE = (Path(__file__).resolve().parents[2] / "fixtures/package_refresh_mcp.py").read_text()


@pytest_asyncio.fixture
async def package_mcp(runtime_package, monkeypatch, python_child_environment, request):
    runtime, env, _ = runtime_package
    (env.entry.package / "server.py").write_text(MCP_SOURCE)
    (env.entry.package / "resource.txt").write_text("package-v1")
    await runtime.refresh_packages(["tools"])
    source_files = {
        path.name: path.read_bytes() for path in env.entry.package.iterdir() if path.is_file()
    }
    processes, owners = [], []

    async def prepare_stdio(workspace, *, cwd, user, env):
        assert workspace is runtime.workspace
        api = DockerSocketFixture(python_child_environment)
        processes.append(api)
        return DockerStdioProcess(
            api,
            {
                "container": "synthetic-package-attach",
                "workdir": cwd,
                "user": None,
                "environment": env,
                "privileged": False,
                "tty": False,
                "stdin": True,
                "stdout": True,
                "stderr": True,
            },
        )

    runtime.backend_control.prepare_stdio = prepare_stdio
    runtime.backend_control.workload_environment = {}
    config = MCPServerConfig(
        name="package-refresh",
        transport_type=MCPServerType.STDIO,
        execution={
            "location": "workspace",
            "package": "tools",
            "required": getattr(request, "param", True),
            "launch": {"command": "python3", "args": ["${PACKAGE}/server.py"]},
        },
    )
    required = (config.name,) if config.execution.required else ()
    env.owner.plan = replace(env.owner.plan, required_mcp=required)
    runtime.execution_plan = env.owner.plan
    runtime._required_mcp = required
    runtime._mcp_configurations = (config,)
    # The fixture installed the Control after creating its Unix SDK workspace.
    # Freeze the known plan here; retain the public loader and connection path.
    monkeypatch.setattr(runtime, "prepare_for_mcp", AsyncMock())
    config_manager = SimpleNamespace(
        list_servers=AsyncMock(return_value=[config]), revalidate_project_config=lambda _: True
    )
    monkeypatch.setattr(mcp, "MCPServerManager", lambda: config_manager)
    monkeypatch.setattr(mcp, "_load_plugin_mcp_configs", lambda: [])
    monkeypatch.setattr(mcp, "get_allowed_channels", lambda: [])

    async def load():
        owner = await mcp.load_mcp_servers(sandbox=runtime)
        owners.append(owner)
        return owner

    def restore_source():
        env.entry.package.mkdir()
        for name, data in source_files.items():
            (env.entry.package / name).write_bytes(data)
        (env.entry.package / "resource.txt").write_text("package-v2")

    try:
        yield SimpleNamespace(
            runtime=runtime,
            env=env,
            config=config,
            load=load,
            restore_source=restore_source,
            processes=processes,
        )
    finally:
        for owner in owners:
            await owner.aclose()
        for api in processes:
            await asyncio.to_thread(api.close)


@pytest.mark.asyncio
async def test_required_mcp_retires_missing_package_and_refresh_restores_schema(package_mcp):
    test = package_mcp
    runtime = test.runtime
    owner = await test.load()
    server = owner[0]
    transport = server._koder_current_transport()
    initial = json.loads((await server.call_tool("peek", {"v1": "probe"})).content[0].text)
    old_schema_revision = owner.schema_revision
    shutil.rmtree(test.env.entry.package)

    await input_refresh_command(runtime, ["--package", "tools"])

    assert owner.pending_servers == (test.config.name,)
    assert not owner and not owner.is_closed
    assert owner.schema_revision > old_schema_revision
    assert transport.session is None
    assert all(api.process.poll() is not None for api in test.processes)
    assert any("package 'tools' root is unavailable" in issue for issue in owner.startup_issues)
    with pytest.raises(ControlDeniedError, match="required MCP"):
        runtime.control.require_model()
    assert await mcp.reconnect_unhealthy_servers(owner) == {test.config.name: False}

    test.restore_source()
    await input_refresh_command(runtime, ["--package", "tools"])

    assert owner[0] is server and not owner.pending_servers
    assert not owner.startup_issues and runtime.control.model_allowed
    assert (await server.list_tools())[0].input_schema["required"] == ["v2"]
    current = json.loads((await server.call_tool("peek", {"v2": "probe"})).content[0].text)
    assert current["resource"] == "package-v2" and current["nonce"] != initial["nonce"]


@pytest.mark.asyncio
async def test_initial_unavailable_package_load_keeps_operator_recovery_available(package_mcp):
    test = package_mcp
    shutil.rmtree(test.env.entry.package)
    await test.runtime.refresh_packages(["tools"])

    owner = await test.load()

    assert owner.pending_servers == (test.config.name,)
    assert not owner and not owner.is_closed and not test.processes
    assert not test.runtime.control.model_allowed
    test.restore_source()
    await test.runtime.refresh_packages(["tools"])
    assert not owner.pending_servers and test.runtime.control.model_allowed
    assert (await owner[0].list_tools())[0].input_schema["required"] == ["v2"]


@pytest.mark.asyncio
@pytest.mark.parametrize("package_mcp", [False], indirect=True)
async def test_optional_package_removal_and_readd_restore_same_mcp_owner(package_mcp, monkeypatch):
    test = package_mcp
    runtime = test.runtime
    raw = await prepare(runtime, monkeypatch, {"tools": {"skillSource": "package-skill"}})
    owner = await test.load()
    server = owner[0]
    transport = server._koder_current_transport()
    initial = json.loads((await server.call_tool("peek", {"v1": "probe"})).content[0].text)
    declaration = raw["capabilities"].pop("tools")
    save(runtime, raw)

    result = await runtime.reload_configuration()

    assert result.stage == "complete" and runtime.control.model_allowed
    assert "tools" not in runtime.capability_packages.packages
    assert owner.pending_servers == (test.config.name,) and not owner
    assert transport.session is None
    assert not owner._pending_servers
    raw["capabilities"]["tools"] = declaration
    save(runtime, raw)

    result = await runtime.reload_configuration()

    assert result.stage == "complete" and runtime.control.model_allowed
    assert owner[0] is server and not owner.pending_servers
    current = json.loads((await server.call_tool("peek", {"v1": "probe"})).content[0].text)
    assert current["resource"] == initial["resource"] and current["nonce"] != initial["nonce"]
