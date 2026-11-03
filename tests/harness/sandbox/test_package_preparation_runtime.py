"""Package preparation through ManagedSandbox, real SDK I/O, Skills and MCP.

DockerSocketFixture runs real subprocesses behind a synthetic attach boundary.
The backend seal/verify callbacks are test adapters, not Docker or UID1000 proof.
"""

from __future__ import annotations

import asyncio
import io
import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio

from koder_agent.harness.permissions.modes import PermissionMode
from koder_agent.harness.sandbox.control import ControlDeniedError, Phase, StopResult
from koder_agent.harness.sandbox.docker_control import DockerStdioProcess
from koder_agent.harness.sandbox.package_preparation import PackagePreparationOperation
from koder_agent.mcp import MCPServerSet
from koder_agent.mcp.reconnection import ReconnectionConfig
from koder_agent.mcp.server_config import MCPServerConfig, MCPServerType
from koder_agent.mcp.server_factory import MCPServerFactory
from koder_agent.tools.permission_context import (
    reset_tool_permission_context,
    set_tool_permission_context,
)
from tests.harness.sandbox.test_capabilities import runtime_for
from tests.harness.sandbox.test_capability_refresh import package_refresh as package_refresh
from tests.harness.sandbox.test_input_refresh import refresh as refresh
from tests.harness.sandbox.test_package_preparation import BUILD
from tests.harness.sandbox.test_package_refresh_runtime import runtime_package as runtime_package
from tests.harness.sandbox.test_recovery import new_runtime
from tests.harness.sandbox.test_sdk_binding import binding as binding
from tests.mcp.test_workspace_transport import DockerSocketFixture

MCP_SOURCE = (Path(__file__).resolve().parents[2] / "fixtures/package_refresh_mcp.py").read_text()
PREPARE = (
    BUILD
    + "; Path('resource.txt').write_text('dependency-'+Path('value.bin').read_text()); "
    + f"Path('server.py').write_text({MCP_SOURCE!r}); "
    + "counter=Path('deps/attempts'); "
    + "counter.write_text(counter.read_text()+'run\\n' if counter.exists() else 'run\\n')"
)
DECLARATION = {
    "declaration": {
        "setup": [
            {
                "kind": "command",
                "network": "none",
                "argv": ["python3", "-c", PREPARE, "${PACKAGE}", "${WORKSPACE}"],
                "timeoutSeconds": 5,
            }
        ]
    }
}
FAILED_DECLARATION = deepcopy(DECLARATION)
FAILED_DECLARATION["declaration"]["setup"][0]["argv"][2] += "; raise SystemExit(7)"


async def local_preparation_environment(workspace):
    session = await workspace.start()
    result = await session.exec(
        "python3",
        "-c",
        "import json,sys; print(json.dumps({'test_adapter':'same-account-unix-sdk', "
        "'platform':sys.platform, 'python_version':sys.version}))",
        shell=False,
    )
    assert result.exit_code == 0
    return json.loads(result.stdout)


@pytest_asyncio.fixture
async def preparation_runtime(runtime_package, monkeypatch, python_child_environment):
    runtime, env, _ = runtime_package
    events, processes = [], []
    root = Path(env.session.state.manifest.root)
    package_root = root / env.workspace_path
    await env.session.mkdir(env.workspace_path / "deps")
    for relative, data in {
        "deps/installed": b"before",
        "deps/obsolete": b"old dependency",
        "resource.txt": b"dependency-v1",
        "server.py": MCP_SOURCE.encode(),
    }.items():
        await env.session.write(env.workspace_path / relative, io.BytesIO(data))
    await env.packages.seal_preparation()
    old = deepcopy(env.package.record)

    def record(stage):
        events.append((stage, env.owner.phase, env.owner.epoch))
        assert not env.owner.model_allowed
        with pytest.raises(ControlDeniedError):
            env.owner.require_model()

    async def seal(workspace):
        assert workspace is runtime.workspace
        if env.owner.maintenance is not None:
            record("stop")
        for api in processes:
            await asyncio.to_thread(api.kill)
            assert api.process.poll() is not None

    async def verify(workspace):
        assert workspace is runtime.workspace
        record("run-policy")

    async def closed_result(workspace):
        assert workspace is runtime.workspace and not root.exists()
        return StopResult("confirmed-deleted", "verified Unix SDK close")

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

    runtime.backend_control = SimpleNamespace(
        seal=seal,
        verify=verify,
        prepare_stdio=prepare_stdio,
        workload_environment={},
        preparation_environment=local_preparation_environment,
        closed_result=closed_result,
        aclose=AsyncMock(),
    )
    config = MCPServerConfig(
        name="package-preparation",
        transport_type=MCPServerType.STDIO,
        execution={
            "location": "workspace",
            "package": "tools",
            "required": True,
            "launch": {"command": "python3", "args": ["${PACKAGE}/server.py"]},
        },
    )
    # This fixture attaches its Control after the legacy Unix SDK workspace was
    # created. Declare the fixed MCP plan before starting any consumers.
    env.owner.plan = replace(env.owner.plan, required_mcp=(config.name,))
    runtime.execution_plan = env.owner.plan
    runtime._required_mcp = (config.name,)
    runtime._mcp_configurations = (config,)
    servers = None
    try:
        server, manager = await MCPServerFactory.create_and_connect_with_retry(
            config, sandbox=runtime, reconnection_config=ReconnectionConfig(max_attempts=1)
        )
        servers = MCPServerSet(reconnection_managers={config.name: manager})
        servers.adopt_server(server, server_name=config.name, reconnection_manager=manager)
        servers.bind_sandbox(runtime)
        await server.list_tools()
        await runtime.mcp_ready(config.name)
        assert env.owner.model_allowed

        for method in ("prepare_inputs", "setup", "seal", "refresh_skills"):
            original = getattr(PackagePreparationOperation, method)

            async def observe(operation, recheck, *, _method=method, _original=original):
                assert runtime._operation_check.get() is recheck
                record(_method)
                if _method in {"prepare_inputs", "seal"}:
                    assert env.owner.maintenance.cleanup_outcome == "confirmed"
                    assert all(api.process.poll() is not None for api in processes)
                result = await _original(operation, recheck)
                if _method == "refresh_skills":
                    assert "Version two" in runtime.skills.catalog["package-skill"].content
                    record("skills-indexed")
                return result

            monkeypatch.setattr(PackagePreparationOperation, method, observe)

        ready = runtime.mcp_ready

        async def observe_ready(name):
            record("mcp-ready")
            assert runtime.files.content.package_preparations[-1]["status"] == "complete"
            assert (
                runtime.files.content.package_preparations[-1]["skill_index"]["status"]
                == "complete"
            )
            assert (await server.list_tools())[0].input_schema["required"] == ["v2"]
            await ready(name)
            assert not env.owner.model_allowed

        monkeypatch.setattr(runtime, "mcp_ready", observe_ready)
        # Freeze through the production content-update entrypoint, preserving its
        # durable candidate layout and the actual runtime save callback.
        (env.entry.package / "value.bin").write_bytes(b"v2")
        env.entry.definition.write_text(
            env.entry.definition.read_text().replace("Version one", "Version two")
        )
        # Refresh itself restarts MCP using v1; preparation has not run yet.
        with monkeypatch.context() as before_preparation:
            before_preparation.setattr(runtime, "mcp_ready", ready)
            batch = await runtime.refresh_packages(["tools"])
        assert batch["packages"]["tools"]["status"] == "requires_setup"
        assert (await server.list_tools())[0].input_schema["required"] == ["v1"]
        first = json.loads((await server.call_tool("peek", {"v1": "probe"})).content[0].text)
        events.clear()
        yield SimpleNamespace(
            runtime=runtime,
            env=env,
            root=root,
            package_root=package_root,
            batch=batch,
            old=old,
            server=server,
            servers=servers,
            first=first,
            events=events,
            processes=processes,
        )
    finally:
        if servers is not None:
            await servers.aclose()
        for api in processes:
            await asyncio.to_thread(api.close)
            assert api.process.poll() is not None


def saved(env):
    return json.loads((env.runtime.data_root / "state.json").read_text())


@pytest.mark.asyncio
@pytest.mark.parametrize("package_refresh", [DECLARATION], indirect=True)
async def test_runtime_prepares_frozen_v2_before_skills_mcp_and_model(
    preparation_runtime, monkeypatch
):
    test = preparation_runtime
    runtime, env = test.runtime, test.env
    budget, expires, epoch = env.budget.summary(), env.owner.absolute_expires_at, env.owner.epoch
    (env.entry.package / "value.bin").write_bytes(b"unselected-v3")
    (test.package_root / "workspace-note").write_bytes(b"keep local work")
    env.binding.permissions.mode = PermissionMode.DEFAULT
    approvals = []

    async def approve(tool, arguments, decision):
        approvals.append((tool, arguments))
        return tool == "sandbox_setup"

    token = set_tool_permission_context(env.binding.permissions, approver=approve)
    try:
        result = await runtime.prepare_packages(test.batch["id"], ["tools"], timeout=4)
    finally:
        reset_tool_permission_context(token)

    assert result.stage == "complete" and result.exit_code == 0
    assert [name for name, _ in approvals] == ["sandbox_setup"]
    payload = approvals[0][1]
    assert payload["package_preparation"]["batch_id"] == test.batch["id"]
    assert payload["package_preparation"]["package_ids"] == ["tools"]
    assert payload["absolute_expires_at"] == expires
    assert payload["setup_network"]["mode"] == "disabled"
    assert (test.package_root / "deps/installed").read_bytes() == b"v2"
    assert (test.package_root / "deps/attempts").read_text() == "run\n"
    assert (test.package_root / "workspace-note").read_bytes() == b"keep local work"
    record = env.package.record
    assert record["revision"] != test.old["revision"]
    assert record["preparation_revision"] != test.old["preparation_revision"]
    assert record["workspace_revision"]
    assert "workspace-note" not in record["prepared_files"]
    assert record["preparation_context"]["input_files"]["workspace-note"]
    assert env.budget.summary() == budget and env.owner.absolute_expires_at == expires
    assert result.setup_expires_at <= expires
    assert test.events == [
        ("stop", Phase.SEALING, epoch + 1),
        ("prepare_inputs", Phase.SEALING, epoch + 1),
        ("setup", Phase.SETUP, epoch + 1),
        ("stop", Phase.SEALING, epoch + 2),
        ("seal", Phase.SEALING, epoch + 2),
        ("refresh_skills", Phase.SEALING, epoch + 2),
        ("skills-indexed", Phase.SEALING, epoch + 2),
        ("run-policy", Phase.SEALING, epoch + 2),
        ("mcp-ready", Phase.RUN, epoch + 2),
    ]
    tools = await test.server.list_tools()
    assert tools[0].input_schema["required"] == ["v2"]
    latest = json.loads((await test.server.call_tool("peek", {"v2": "probe"})).content[0].text)
    assert latest["resource"] == "dependency-v2"
    assert latest["nonce"] != test.first["nonce"]
    skill = await runtime.skills.get("package-skill", activate=False)
    assert "Version two" in skill.content and skill.allowed_tools == env.entry.skill.allowed_tools
    assert env.owner.model_allowed and not runtime._has_unresolved_content()
    assert await runtime.model_run_config() is not None
    state = saved(test)
    receipt = state["content"]["package_preparations"][-1]
    assert receipt["id"] == result.operation_id and receipt["status"] == "complete"
    assert state["control"]["maintenance"]["stage"] == "complete"
    assert state["control"]["maintenance"]["cleanup_outcome"] == "confirmed"
    assert not state["content"]["exports"] and not runtime.snapshots

    # The existing Unix fixture attaches Control after SDK preparation. Close
    # and restore the real SDK snapshot, then restore its package service; this
    # does not claim the unsupported production Unix v1 backend startup path.
    await runtime.aclose()
    assert not test.root.exists()
    closed = saved(test)
    assert closed["status"] == "closed"
    assert closed["sandbox_state"]["snapshot"]
    assert not closed["content"]["exports"]
    resumed = await new_runtime(env.binding, data_root=runtime.data_root)
    forbidden_setup = AsyncMock(side_effect=AssertionError("recovery must not rerun setup"))
    monkeypatch.setattr(resumed, "_run_bootstrap", forbidden_setup)
    monkeypatch.setattr(
        "koder_agent.harness.sandbox.package_preparation.run_setup_command", forbidden_setup
    )
    restored = runtime_for(
        SimpleNamespace(runtime=resumed, origin=env.binding.origin, history=env.binding.history),
        capabilities={"tools": {"skillSource": "package-skill", **DECLARATION["declaration"]}},
        local={"package-skill": env.entry},
        generation="restored",
        recovery=closed,
    )
    try:
        await resumed.prepare()
        session = await resumed.workspace.start()
        assert session is not env.session and Path(session.state.manifest.root).is_dir()
        restored.control.plan = env.owner.plan
        restored.workspace = resumed.workspace
        restored.backend_control = SimpleNamespace(
            preparation_environment=local_preparation_environment
        )
        await restored.capability_packages.configure({}, restoring=True)

        async def changed_environment(workspace):
            descriptor = await local_preparation_environment(workspace)
            return {**descriptor, "python_version": "different target environment"}

        restored.backend_control.preparation_environment = changed_environment
        with pytest.raises(ValueError, match="environment"):
            await restored.capability_packages.bind(session)
        restored.backend_control.preparation_environment = local_preparation_environment
        await restored.capability_packages.bind(session)
        recovered_package = restored.capability_packages.packages["tools"]
        assert recovered_package.record["preparation_revision"] == record["preparation_revision"]
        assert recovered_package.record["workspace_revision"] == record["workspace_revision"]
        for path, expected in (("deps/installed", b"v2"), ("deps/attempts", b"run\n")):
            assert await session.read_bounded(env.workspace_path / path, max_bytes=100) == expected
        forbidden_setup.assert_not_awaited()
        await session.exec("chmod", "u+w", env.workspace_path / "deps/installed", shell=False)
        await session.write(env.workspace_path / "deps/installed", io.BytesIO(b"corrupt output"))
        with pytest.raises(ValueError, match="manifest|content"):
            await restored.capability_packages._verify(recovered_package)
    finally:
        restored.capability_packages.cleanup()
        await resumed.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("package_refresh", [DECLARATION], indirect=True)
@pytest.mark.parametrize(
    "denied", ["sandbox_setup", "sandbox_input_refresh", "run_shell", "write_file"]
)
async def test_current_denial_is_not_bypassed_by_package_approval(preparation_runtime, denied):
    test = preparation_runtime
    approvals = []

    async def approve(tool, arguments, decision):
        approvals.append(tool)
        return tool == "sandbox_setup"

    token = set_tool_permission_context(
        test.env.binding.permissions,
        approver=approve,
        denied_tools={denied: "current explicit package denial"},
    )
    try:
        with pytest.raises(PermissionError, match="current explicit package denial"):
            await test.runtime.prepare_packages(test.batch["id"], ["tools"])
    finally:
        reset_tool_permission_context(token)
    assert not (test.package_root / "deps/attempts").exists()
    assert "mcp-ready" not in [event[0] for event in test.events]
    if denied == "sandbox_setup":
        assert not approvals and test.env.owner.model_allowed
    else:
        assert set(approvals) <= {"sandbox_setup"}
        assert test.env.owner.model_allowed == (not test.events)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "package_refresh,failure",
    [(FAILED_DECLARATION, "setup"), (DECLARATION, "capture"), (DECLARATION, "persist")],
    indirect=["package_refresh"],
)
async def test_runtime_failure_keeps_actual_preimage_and_never_replays(
    preparation_runtime, monkeypatch, failure
):
    test = preparation_runtime
    runtime, env = test.runtime, test.env
    (test.package_root / "workspace-note").write_bytes(b"workspace before setup")
    before_budget = env.budget.summary()
    if failure == "capture":
        monkeypatch.setattr(
            env.packages,
            "finish_preparation",
            AsyncMock(side_effect=OSError("output capture unavailable")),
        )
    elif failure == "persist":
        persist = runtime._save_content_record

        async def lost_acknowledgement():
            await persist()
            if runtime.files.content.package_preparations[-1]["status"] == "prepared":
                raise OSError("prepared record acknowledgement lost")

        monkeypatch.setattr(runtime, "_save_content_record", lost_acknowledgement)
    expected = (
        "status 7"
        if failure == "setup"
        else "capture unavailable"
        if failure == "capture"
        else "acknowledgement lost"
    )
    with pytest.raises((ControlDeniedError, OSError), match=expected):
        await runtime.prepare_packages(test.batch["id"], ["tools"])
    assert (test.package_root / "deps/attempts").read_text() == "run\n"
    assert (test.package_root / "deps/installed").read_bytes() == b"v2"
    assert not env.owner.model_allowed and env.owner.phase == Phase.LOCKED
    assert runtime._has_unresolved_content()
    assert env.budget.summary() == before_budget
    assert not env.packages._preparation_leases
    assert "mcp-ready" not in [event[0] for event in test.events]
    state = saved(test)
    receipt = state["content"]["package_preparations"][-1]
    assert receipt["status"] != "complete"
    assert receipt["skill_index"]["status"] == "not_started"
    assert state["control"]["maintenance"]["stage"] == "failed"
    assert state["control"]["maintenance"]["setup_outcome"] == (
        "failed" if failure == "setup" else "success"
    )
    index = (
        runtime.data_root
        / "package-preparations/preimages"
        / receipt["packages"]["tools"]["preimage"]
    )
    preimage = json.loads(index.read_text())
    assert preimage["record"]["preparation_revision"] == test.old["preparation_revision"]
    assert (index.parent / preimage["blobs"]["deps/installed"]).read_bytes() == b"before"
    assert (
        index.parent / preimage["blobs"]["workspace-note"]
    ).read_bytes() == b"workspace before setup"
    with pytest.raises(ControlDeniedError):
        await runtime.prepare_packages(test.batch["id"], ["tools"])
    with pytest.raises(ControlDeniedError):
        await runtime.model_run_config()
    assert (test.package_root / "deps/attempts").read_text() == "run\n"
    assert (
        saved(test)["content"]["package_preparations"] == state["content"]["package_preparations"]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("package_refresh", [DECLARATION], indirect=True)
async def test_mcp_discovery_failure_retains_prepared_files_but_blocks_model(
    preparation_runtime, monkeypatch
):
    test = preparation_runtime
    discover = test.server.list_tools

    async def failed_discovery():
        tools = await discover()
        assert tools[0].input_schema["required"] == ["v2"]
        raise ConnectionError("new MCP schema could not be published")

    monkeypatch.setattr(test.server, "list_tools", failed_discovery)
    with pytest.raises(ConnectionError, match="schema could not be published"):
        await test.runtime.prepare_packages(test.batch["id"], ["tools"])
    state = saved(test)
    receipt = state["content"]["package_preparations"][-1]
    assert receipt["status"] == "complete"
    assert receipt["skill_index"]["status"] == "complete"
    assert state["control"]["maintenance"]["stage"] == "failed"
    assert (test.package_root / "deps/installed").read_bytes() == b"v2"
    assert (test.package_root / "deps/attempts").read_text() == "run\n"
    assert not test.env.owner.model_allowed and test.env.owner.phase == Phase.LOCKED
    assert test.env.owner.ready_mcp == set()
    with pytest.raises(ControlDeniedError):
        await test.runtime.model_run_config()
    with pytest.raises(ControlDeniedError):
        await test.runtime.prepare_packages(test.batch["id"], ["tools"])
    assert (test.package_root / "deps/attempts").read_text() == "run\n"
