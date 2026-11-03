"""Maintenance replacement with real SDK snapshots and synthetic provider controls."""

from __future__ import annotations

import asyncio
import json
import uuid
from copy import copy, deepcopy
from dataclasses import replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio

from koder_agent.harness.sandbox import backend_control, sdk_binding
from koder_agent.harness.sandbox.control import (
    ControlDeniedError,
    Phase,
    SandboxControlRuntime,
    StopResult,
    WorkspaceControl,
)
from koder_agent.harness.sandbox.docker_control import DockerStdioProcess
from koder_agent.harness.sandbox.e2b_control import E2BBackendControl
from koder_agent.harness.sandbox.sessions import SandboxSessionError, SandboxWorkspace
from koder_agent.mcp import MCPServerSet
from koder_agent.mcp.reconnection import ReconnectionConfig
from koder_agent.mcp.server_config import MCPServerConfig, MCPServerType
from koder_agent.mcp.server_factory import MCPServerFactory
from tests.harness.sandbox.test_capabilities import local_skill, runtime_for
from tests.harness.sandbox.test_configuration_update import configure
from tests.harness.sandbox.test_maintenance_runtime import (
    maintenance as maintenance,
)
from tests.harness.sandbox.test_maintenance_runtime import (
    saved_maintenance,
    write_command,
)
from tests.harness.sandbox.test_sdk_binding import binding as binding
from tests.harness.sandbox.test_setup_commands import setup as setup
from tests.mcp.test_workspace_transport import PEER, DockerSocketFixture


@pytest_asyncio.fixture
async def replacement(maintenance, monkeypatch, python_child_environment):
    env = maintenance
    runtime, original = env.runtime, env.owner
    # The generic command fixture uses a readable generation label; the real
    # allocation journal requires the same UUID-shaped identities as production.
    generation = uuid.uuid4().hex
    original.identity = replace(original.identity, generation=generation)
    original.setup_receipt = replace(original.setup_receipt, generation=generation)
    original.seal_receipt = replace(original.seal_receipt, generation=generation)
    controls = SandboxControlRuntime()
    controls.runtime_id = original.identity.runtime_id
    controls.register(original)
    monkeypatch.setattr(runtime, "control_runtime", controls)
    original._persist = runtime._save_control
    original._terminate = partial(runtime._terminate_compute, generation=generation)
    original.plan = replace(
        original.plan,
        config=replace(
            original.plan.config,
            limits=replace(original.limits, workspace_ttl_seconds=60),
        ),
    )
    original._narrow_deadlines()
    runtime.execution_plan = original.plan
    state = SimpleNamespace(
        deletion_confirmed=True,
        create_started=asyncio.Event(),
        create_release=asyncio.Event(),
        create_count=0,
        snapshots=[],
        mcp_processes=[],
        adapters=[],
    )
    state.create_release.set()
    seal = runtime.backend_control.seal

    class Adapter:
        workload_environment = {}

        def __init__(self):
            self.control = None
            self.allocation_started = False
            self.plan = runtime.execution_plan
            self.proxy_configuration = None
            state.adapters.append(self)

        async def proxy_host(self, client=None):
            route = self.plan.config.network.proxy_route
            return route.advertised_address if route else "127.0.0.1"

        def configure_proxy(self, host, port, public_ca=None):
            self.proxy_configuration = (host, port, public_ca)

        def bind_control(self, control):
            self.control = control
            self.owner = control.identity.generation

        def configure(self, client, options, manifest):
            return client, options

        async def replacement_options(self, workspace, options):
            return options

        async def checkpoint(self, workspace, store):
            snapshot = await E2BBackendControl.checkpoint(self, workspace, store)
            state.snapshots.append(snapshot)
            return snapshot

        async def seal(self, workspace):
            await seal(workspace)
            for api in state.mcp_processes:
                await asyncio.to_thread(api.kill)

        async def prepare_stdio(self, workspace, *, cwd, user, env):
            api = DockerSocketFixture(python_child_environment)
            state.mcp_processes.append(api)
            return DockerStdioProcess(
                api,
                {
                    "container": "synthetic-maintenance-attach",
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

        async def verify(self, workspace):
            return ()

        async def preparation_environment(self, workspace):
            return {"test_adapter": "unix-sdk"}

        async def terminate(self, client, session):
            return StopResult(
                "confirmed-deleted" if state.deletion_confirmed else "unconfirmed",
                "synthetic-provider-result",
            )

        async def aclose(self):
            pass

        def allocation_identity(self):
            return {}

        def allocation_context_hint(self):
            return {}

        async def allocation_context(self):
            return {}

        async def control_updated(self, record):
            pass

    adapter = Adapter()
    adapter.bind_control(original)
    runtime.backend_control = adapter
    runtime.workspace._emergency_terminate = adapter.terminate
    await original._save()
    factory = sdk_binding.create_backend_client_and_options

    class Client:
        def __init__(self, client):
            self.client = client

        def __getattr__(self, name):
            return getattr(self.client, name)

        async def create(self, **kwargs):
            if runtime.execution_plan.network_path == "ForcedProxy":
                assert runtime.backend_control.proxy_configuration is not None
            state.create_count += 1
            state.create_started.set()
            await state.create_release.wait()
            return await self.client.create(**kwargs)

    def create_client(*args, **kwargs):
        client, options = factory(*args, **kwargs)
        return Client(client), options

    monkeypatch.setattr(sdk_binding, "create_backend_client_and_options", create_client)
    monkeypatch.setattr(
        backend_control, "prepare_backend_plan", lambda *args, **kwargs: (original.plan, Adapter())
    )
    try:
        yield SimpleNamespace(**vars(env), replacement=state, adapter_class=Adapter)
    finally:
        state.create_release.set()
        await runtime.control.emergency_stop()
        await runtime.control.aclose()
        # Close while this fixture's controlled generation still owns state.json;
        # the reusable setup fixture then restores its original legacy binding.
        await runtime.aclose()
        await controls.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("transport_reload", [False, True])
async def test_package_preparation_seals_before_replacement_without_replay(
    replacement, monkeypatch, transport_reload
):
    env = replacement
    runtime, old = env.runtime, env.owner
    old.plan = replace(old.plan, backend="unix-local")
    runtime.execution_plan = old.plan
    entry = local_skill(env.origin / "package-source")
    (entry.package / "data.txt").write_text("old input")
    declaration = {
        "skillSource": "package-skill",
        "setup": [
            {
                "kind": "command",
                "network": "none",
                "timeoutSeconds": 5,
                "argv": [
                    "python3",
                    "-c",
                    "from pathlib import Path; p=Path('built.txt'); "
                    "p.write_text(p.read_text()+'replayed' if p.exists() else Path('data.txt').read_text())",
                ],
            }
        ],
    }
    factory = runtime_for(
        env,
        capabilities={"tools": declaration},
        local={"package-skill": entry},
        generation=old.identity.generation,
    )
    packages = factory.capability_packages
    await packages.configure({}, budget=runtime.prepared.input_budget)
    await packages.bind(env.session)
    await packages.seal_preparation()
    runtime.capability_packages, runtime.skills = packages, factory.skills
    packages.runtime = runtime
    runtime.skills.runtime = runtime
    runtime.allowed = {*runtime.allowed, "get_skill"}
    await runtime.skills.bind(env.session)
    package = packages.packages["tools"]
    (env.root / package.root / "user-note").write_text("keep workspace work")
    (entry.package / "data.txt").write_text("new input")
    if transport_reload:
        controls = runtime.control_runtime
        raw, settings, _ = await configure(
            runtime, monkeypatch, backend="unix-local", capabilities={"tools": declaration}
        )
        runtime.control_runtime = controls
        proxy = SimpleNamespace(
            start=AsyncMock(return_value="http://127.0.0.1:12345"), ca_certificate="synthetic-ca"
        )
        monkeypatch.setattr(controls, "proxy_for", AsyncMock(return_value=proxy))
        raw["network"]["transport"] = "proxy"
        settings.write_text(json.dumps({"sandbox": raw}))
        work = env.root / package.root / "data.txt"
        work.chmod(0o644)
        work.write_text("current W")
    else:
        batch = await runtime.refresh_packages(["tools"])
        assert batch["packages"]["tools"]["status"] == "requires_setup"
    budget = runtime.prepared.input_budget.summary()
    expiry = old.absolute_expires_at

    result = (
        await runtime.reload_configuration()
        if transport_reload
        else await runtime.prepare_packages(batch["id"], ["tools"])
    )

    session = await runtime.workspace.start()
    root = Path(session.state.manifest.root) / package.root
    assert result.stage == "complete" and runtime.control.model_allowed
    assert (
        old.phase == Phase.CLOSED
        and package.record["generation"] == runtime.control.identity.generation
    )
    assert (root / "built.txt").read_text() == ("current W" if transport_reload else "new input")
    assert (root / "user-note").read_text() == "keep workspace work"
    assert runtime.prepared.input_budget.summary() == budget
    assert runtime.control.absolute_expires_at == expiry
    assert runtime.files.content.package_preparations[-1]["status"] == "complete"
    assert not packages._preparation_leases and not package.record.get("pending_preparation")
    if transport_reload:
        receipt = runtime.files.content.package_preparations[-1]
        assert receipt["identity"]["generation"] != old.identity.generation
        assert receipt["identity"]["generation"] != runtime.control.identity.generation
        assert (entry.package / "data.txt").read_text() == "new input"
    await packages._verify(package)


@pytest.mark.asyncio
@pytest.mark.parametrize("stop_during_retirement", [False, True])
@pytest.mark.parametrize("transport_reload", [False, True])
async def test_parent_replacement_keeps_child_workspace_and_rebinds_authority(
    replacement, monkeypatch, stop_during_retirement, transport_reload
):
    env = replacement
    runtime, old = env.runtime, env.owner
    if transport_reload:
        controls = runtime.control_runtime
        raw, settings, _ = await configure(runtime, monkeypatch, backend="unix-local")
        runtime.control_runtime = controls
        proxy = SimpleNamespace(
            start=AsyncMock(return_value="http://127.0.0.1:12345"), ca_certificate="synthetic-ca"
        )
        monkeypatch.setattr(controls, "proxy_for", AsyncMock(return_value=proxy))
    child = copy(runtime)
    child.node_id = "child"
    child.control = WorkspaceControl(
        replace(old.identity, node_id="child", generation=uuid.uuid4().hex),
        old.plan,
        parent=old,
        audit=old.audit,
        persist=AsyncMock(),
        terminate=AsyncMock(return_value=StopResult("confirmed-deleted", "fixture")),
    )
    runtime.control_runtime.register(child.control)
    await child.control.begin_start()
    await child.control.enter_setup()
    await child.control.seal_setup(cleanup_processes=AsyncMock(), apply_run_policy=AsyncMock())
    child.execution_plan = child.control.plan
    child.authority_parent, child.authority_children = runtime, set()
    child._handoff_lock = asyncio.Lock()
    child._command_activities, child._processes = {}, {}
    child._command_watchers = set()
    child._mcp_owners, child._legacy_mcp_uses = [], {}
    child._provider_auth = child._mcp_auth = None
    child._save_record = AsyncMock()
    child._prepare_phase_access = AsyncMock()
    if transport_reload:
        child.origin = child.settings_origin = runtime.origin.parent / "child-settings"
        (child.origin / ".koder").mkdir(parents=True)
        (child.origin / ".koder/settings.local.json").write_text(json.dumps({"sandbox": raw}))
        raw["network"]["transport"] = "proxy"
        settings.write_text(json.dumps({"sandbox": raw}))
    child.backend_control = SimpleNamespace(seal=AsyncMock(), apply_limits=AsyncMock())
    client, options = sdk_binding.create_backend_client_and_options(
        runtime.state.backend,
        policy=runtime.policy,
    )
    child.workspace = SandboxWorkspace(
        client=client, options=options, manifest=deepcopy(runtime.prepared.manifest)
    )
    session = await child.workspace.start()
    path = Path(session.state.manifest.root) / "repo/child-work.txt"
    path.write_text("unexported child work")
    runtime.authority_children.add(child)
    identity, expiry = child.control.identity, child.control.absolute_expires_at
    before = child.control.capture()
    lease_before = child.control.remaining_lease_seconds()
    created_before = env.replacement.create_count
    close = old.aclose

    async def observe_retirement():
        await close()
        assert old.phase == Phase.CLOSED and old.remaining_lease_seconds() == 0
        assert 0 < child.control.remaining_lease_seconds() <= lease_before
        lease = SimpleNamespace(control=child.control, _native_window=30)
        assert E2BBackendControl.lease_seconds(lease) > 0
        with pytest.raises(ControlDeniedError):
            child.control.capture()
        if stop_during_retirement:
            await old.emergency_stop()
            assert child.control.remaining_lease_seconds() == 0
        await asyncio.sleep(0)

    try:
        with monkeypatch.context() as observing:
            observing.setattr(old, "aclose", observe_retirement)
            operation = runtime.reload_configuration if transport_reload else runtime.maintain
            if stop_during_retirement:
                with pytest.raises(SandboxSessionError, match="replacement failed"):
                    await operation(write_command(), timeout=5)
                assert env.replacement.create_count == created_before
                assert runtime.control is old and child.control.phase == Phase.CLOSED
                return
            result = await operation(write_command(), timeout=5)
        assert result.stage == "complete" and child.control.model_allowed
        assert child.control.parent is runtime.control and child.control not in old.children
        assert child.control in runtime.control.children
        assert child.control.identity == identity and child.control.absolute_expires_at == expiry
        assert await child.workspace.start() is session
        assert path.read_text() == "unexported child work"
        child.backend_control.apply_limits.assert_awaited_once_with(child.control.plan)
        with pytest.raises(ControlDeniedError):
            child.control.recheck(before)
    finally:
        runtime.authority_children.discard(child)
        await child.control.emergency_stop()
        await child.workspace.aclose()


@pytest.mark.asyncio
async def test_configuration_reload_rebuilds_after_approved_setup(replacement, monkeypatch):
    env = replacement
    runtime, old = env.runtime, env.owner
    controls = runtime.control_runtime
    _, _, changed = await configure(
        runtime,
        monkeypatch,
        backend="unix-local",
        bootstrap={
            "steps": [
                {
                    "kind": "command",
                    "network": "none",
                    "argv": list(write_command()),
                    "timeoutSeconds": 5,
                }
            ]
        },
    )
    runtime.control_runtime = controls
    before = runtime.prepared.input_budget.summary()
    expiry = old.absolute_expires_at
    (env.root / "repo/sample.txt").write_text("preserve before reload")
    changed()

    result = await runtime.reload_configuration(bootstrap_step=1)

    root = Path((await runtime.workspace.start()).state.manifest.root)
    assert result.stage == "complete" and runtime.control.model_allowed
    assert old.phase == Phase.CLOSED and runtime.control.identity != old.identity
    assert result.previous_policy_digest != result.requested_policy_digest
    assert (root / "repo/installed").read_text() == "run\n"
    assert (root / "repo/sample.txt").read_text() == "preserve before reload"
    assert runtime.prepared.input_budget.summary() == before
    assert runtime.control.absolute_expires_at == expiry
    await runtime.check_policy()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["deletion", "cancelled_create", "unsafe_snapshot"])
async def test_transport_replacement_failure_never_starts_or_replays_setup(
    replacement, monkeypatch, failure
):
    env = replacement
    runtime = env.runtime
    controls = runtime.control_runtime
    raw, settings, _ = await configure(runtime, monkeypatch, backend="unix-local")
    runtime.control_runtime = controls
    proxy = SimpleNamespace(
        start=AsyncMock(return_value="http://127.0.0.1:12345"), ca_certificate="synthetic-ca"
    )
    monkeypatch.setattr(controls, "proxy_for", AsyncMock(return_value=proxy))
    raw["network"]["transport"] = "proxy"
    settings.write_text(json.dumps({"sandbox": raw}))
    env.replacement.deletion_confirmed = failure != "deletion"
    if failure == "cancelled_create":
        env.replacement.create_release.clear()
    if failure == "unsafe_snapshot":
        monkeypatch.delattr(env.adapter_class, "checkpoint")
        monkeypatch.delattr(env.adapter_class, "replacement_options")
        unsafe = env.root / "repo/unsafe"
        unsafe.symlink_to("/outside-workspace")
    task = asyncio.create_task(runtime.reload_configuration(write_command(), timeout=5))
    if failure == "cancelled_create":
        await asyncio.wait_for(env.replacement.create_started.wait(), timeout=3)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=3)
        env.replacement.create_release.set()
        await asyncio.wait_for(runtime.workspace._lifetime, timeout=3)
    elif failure == "deletion":
        with pytest.raises(SandboxSessionError, match="replacement failed"):
            await task
        assert env.replacement.create_count == 0
    else:
        try:
            with pytest.raises(ValueError, match="[Ss]ymlink"):
                await task
        finally:
            unsafe.unlink()
        assert env.replacement.create_count == 0
    owner = runtime.control
    assert not owner.model_allowed and owner.maintenance.stage == "failed"
    assert owner.maintenance.setup_outcome == "not_started"
    if failure != "unsafe_snapshot":
        assert not runtime.snapshots[runtime._last_snapshot["id"]]["control_sealed"]
    assert not (env.root / "repo/installed").exists()
    with pytest.raises(ControlDeniedError):
        await runtime.reload_configuration(write_command())


@pytest.mark.asyncio
@pytest.mark.parametrize("post_setup_replacement", [False, True])
@pytest.mark.parametrize("direction", ["to_proxy", "to_host_tools", "route"])
async def test_transport_reload_rebuilds_current_workspace_before_setup(
    replacement, monkeypatch, post_setup_replacement, direction
):
    env = replacement
    runtime, old = env.runtime, env.owner
    controls = runtime.control_runtime
    raw, settings, _ = await configure(
        runtime,
        monkeypatch,
        backend="unix-local",
        transport="host_tools" if direction == "to_proxy" else "proxy",
    )
    runtime.control_runtime = controls
    if not post_setup_replacement:
        monkeypatch.delattr(env.adapter_class, "checkpoint")
        monkeypatch.delattr(env.adapter_class, "replacement_options")
    proxy = SimpleNamespace(
        start=AsyncMock(return_value="http://127.0.0.1:12345"), ca_certificate="synthetic-ca"
    )
    monkeypatch.setattr(controls, "proxy_for", AsyncMock(return_value=proxy))
    before = runtime.prepared.input_budget.summary()
    expiry = old.absolute_expires_at
    (env.root / "repo/sample.txt").write_text("preserve before transport reload")
    (env.origin / "sample.txt").write_text("later host edit")
    raw["network"]["transport"] = "host_tools" if direction == "to_host_tools" else "proxy"
    if direction == "route":
        raw["network"]["proxyRoute"] = {
            "bindAddress": "127.0.0.1",
            "advertisedAddress": "127.0.0.2",
        }
    settings.write_text(json.dumps({"sandbox": raw}))
    execute = sdk_binding.ManagedSandbox._replace_setup_compute
    observations = []

    async def replacement_observed(*, adopt_maintenance):
        observations.append(runtime.control.maintenance.setup_outcome)
        await execute(runtime, adopt_maintenance=adopt_maintenance)
        assert runtime.backend_control.proxy_configuration == (
            None
            if direction == "to_host_tools"
            else ("127.0.0.2" if direction == "route" else "127.0.0.1", 12345, "synthetic-ca")
        )

    monkeypatch.setattr(runtime, "_replace_setup_compute", replacement_observed)
    env.approvals.clear()
    result = await runtime.reload_configuration(write_command(), timeout=5)

    root = Path((await runtime.workspace.start()).state.manifest.root)
    assert result.stage == "complete" and runtime.control.model_allowed
    assert observations == (
        ["not_started", "success"] if post_setup_replacement else ["not_started"]
    )
    assert env.replacement.create_count == len(observations)
    assert old.phase == Phase.CLOSED and runtime.control.identity != old.identity
    old_adapter = env.replacement.adapters[0]
    old_adapter.apply_limits.assert_not_awaited()
    assert (root / "repo/installed").read_text() == "run\n"
    assert (root / "repo/sample.txt").read_text() == "preserve before transport reload"
    assert (env.origin / "sample.txt").read_text() == "later host edit"
    assert runtime.prepared.input_budget.summary() == before
    assert runtime.control.absolute_expires_at == expiry
    assert runtime.snapshots[runtime._last_snapshot["id"]]["control_sealed"]
    assert [name for name, *_ in env.approvals] == ["sandbox_setup"]
    if direction == "route":
        controls.proxy_for.assert_awaited_with("127.0.0.2", bind_host="127.0.0.1")
    await runtime.check_policy()


@pytest.mark.asyncio
async def test_replacement_preserves_workspace_budget_and_restarts_consumers(
    replacement, monkeypatch
):
    env = replacement
    runtime, old = env.runtime, env.owner
    budget = runtime.prepared.input_budget
    summary = budget.summary()
    expiry = old.absolute_expires_at
    previous_admission = old.capture()
    (env.root / "repo/sample.txt").write_text("unexported workspace change")
    (env.root / "repo/output.bin").write_bytes(b"workspace output\x00\xff")
    (env.origin / "sample.txt").write_text("new host change must stay outside")
    old_artifacts = runtime.output_artifacts()
    artifact = await old_artifacts.capture(
        "output.bin", producer={"kind": "tool", "name": "test-output", "operation_id": "output"}
    )
    await old_artifacts.queue_save(artifact["id"])
    with pytest.raises(SandboxSessionError, match="pending output"):
        await runtime.maintain(write_command(), timeout=5)
    assert old.model_allowed and not (env.root / "repo/installed").exists()
    await old_artifacts.save(artifact["id"])
    (env.root / "repo/server.py").write_text(PEER)

    async def package_path(package):
        assert package == "synthetic"
        session = await runtime.workspace.start()
        return Path(session.state.manifest.root) / "repo"

    monkeypatch.setattr(runtime, "package_path", package_path)
    config = MCPServerConfig(
        name="synthetic",
        transport_type=MCPServerType.STDIO,
        execution={
            "location": "workspace",
            "package": "synthetic",
            "required": True,
            "launch": {"command": "python3", "args": ["${PACKAGE}/server.py"]},
        },
    )
    old.plan = replace(old.plan, required_mcp=("synthetic",))
    runtime.execution_plan = old.plan
    runtime._required_mcp = ("synthetic",)
    runtime._mcp_configurations = (config,)
    server, manager = await MCPServerFactory.create_and_connect_with_retry(
        config, sandbox=runtime, reconnection_config=ReconnectionConfig(max_attempts=1)
    )
    owner = MCPServerSet(reconnection_managers={config.name: manager})
    owner.adopt_server(server, server_name=config.name, reconnection_manager=manager)
    owner.bind_sandbox(runtime)
    await runtime.mcp_ready(config.name)
    try:
        result = await runtime.maintain(write_command(), timeout=5)
        current = runtime.control
        session = await runtime.workspace.start()
        root = Path(session.state.manifest.root)
        assert result.stage == "complete" and current.model_allowed
        assert old.phase == Phase.CLOSED and current.identity.generation != old.identity.generation
        assert current.absolute_expires_at == expiry
        assert runtime.prepared.input_budget is budget and budget.summary() == summary
        assert (root / "repo/sample.txt").read_text() == "unexported workspace change"
        assert (root / "repo/output.bin").read_bytes() == b"workspace output\x00\xff"
        assert (root / "repo/installed").read_text() == "run\n"
        assert (env.origin / "sample.txt").read_text() == "new host change must stay outside"
        assert len(env.replacement.mcp_processes) == 2
        assert env.replacement.mcp_processes[0].process.poll() is not None
        assert env.replacement.mcp_processes[1].process.poll() is None
        response = await server.call_tool("files", {"path": "sample.txt"})
        assert response.content[0].text == "unexported workspace change"
        assert runtime._mcp_owner_controls[id(owner)] is current
        assert old_artifacts.owner is old
        assert runtime.output_artifacts().owner is current
        historical = runtime.output_artifacts(generation=old.identity.generation)
        assert await historical.read_saved(artifact["id"]) == b"workspace output\x00\xff"
        assert saved_maintenance(env)["stage"] == "complete"
        assert runtime.snapshots[runtime._last_snapshot["id"]]["control_sealed"]
        with pytest.raises(ControlDeniedError):
            old.recheck(previous_admission)
    finally:
        await owner.aclose()


@pytest.mark.asyncio
async def test_unconfirmed_deletion_never_creates_or_replays_replacement(replacement):
    env = replacement
    env.replacement.deletion_confirmed = False
    with pytest.raises(SandboxSessionError, match="replacement failed"):
        await env.runtime.maintain(write_command(), timeout=5)
    assert env.replacement.create_count == 0
    assert len(env.replacement.snapshots) == 1
    assert env.runtime._last_snapshot == env.replacement.snapshots[0].model_dump(mode="json")
    assert not env.runtime.snapshots[env.runtime._last_snapshot["id"]]["control_sealed"]
    assert env.runtime.control is env.owner and not env.owner.model_allowed
    assert env.owner.maintenance.setup_outcome == "success"
    assert env.owner.maintenance.stage == "failed"
    with pytest.raises(ControlDeniedError):
        await env.runtime.maintain(write_command(), timeout=5)
    assert env.replacement.create_count == 0


@pytest.mark.asyncio
async def test_cancelled_retirement_cannot_publish_a_late_owner(replacement, monkeypatch):
    env = replacement
    retired, release = asyncio.Event(), asyncio.Event()
    close = env.owner.aclose

    async def delayed_retirement():
        await close()
        retired.set()
        await release.wait()

    monkeypatch.setattr(env.owner, "aclose", delayed_retirement)
    task = asyncio.create_task(env.runtime.maintain(write_command(), timeout=5))
    try:
        await asyncio.wait_for(retired.wait(), timeout=3)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=1)
        release.set()
        await asyncio.wait_for(env.runtime.workspace._lifetime, timeout=3)
        current = env.runtime.control
        assert current is env.owner
        assert current.phase == Phase.CLOSED and not current.model_allowed
        assert current.stop_result.status == "confirmed-deleted"
        assert current.maintenance.stage == "failed"
        assert current.maintenance.setup_outcome == "success"
        assert current.maintenance.reason == "maintenance_cancelled"
        assert saved_maintenance(env)["stage"] == "failed"
        assert env.replacement.create_count == 0
        with pytest.raises(ControlDeniedError):
            await env.runtime.maintain(write_command(), timeout=5)
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)
